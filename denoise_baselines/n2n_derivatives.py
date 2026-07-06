import sys, os
from functools import partial

from omegaconf import DictConfig, OmegaConf

sys.path.append(os.path.realpath(os.path.dirname(os.getcwd())))

from lib.utils.monai_helper import parse_dtype
from lib.utils.etc import (
    print0,
    remove_module_in_state_dict,
    get_ema_checkpoint,
    restore_from_checkpoint,
    src_tar_mask,
    echo_sequences,
    rms,
)
import matplotlib.pyplot as plt  # for debugging
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
import time
import argparse
from torch.cuda.amp import autocast
from torch.utils.tensorboard import SummaryWriter

from lib.utils.visualization import (
    save_grid,
    create_val_batch,
    create_val_guidance,
)
from lib.datasets import create_loaders
from lib.utils.run_utils import (
    add_arguments_from_config,
    create_run_dirs,
    link_arguments_regression,
    merge_cli_config,
    setup_ddp,
)
from lib.custom_nets.grad_scale import CoolDownGradScaler
from lib.custom_nets.regression import UNet
from lib.utils.etc import add_rician_noise
from generative.metrics import SSIMMetric
from ema_pytorch import EMA

# slight performance boost for persistent caching
torch.multiprocessing.set_sharing_strategy("file_system")
import resource

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (12142, rlimit[1]))

from torch import nn
import torch.nn.functional as F

# nan debugging
# torch.autograd.set_detect_anomaly(True)

# Script to train simple Noise2Noise derivatives:
# Noisier2Noise, (structured) Noise2Void / Noise2Self


def main(run_name, config, resume_ckpt=None):
    rank, world_size = setup_ddp()

    run_path, sample_path, ckpt_path, tb_path = create_run_dirs(run_name, config)
    train_loader, val_loader = create_loaders(**config["data"])
    target_sequence = config["data"]["target_sequence"]
    if isinstance(target_sequence, str):
        target_sequence = [target_sequence]
    guidance_sequence = config["data"]["guidance_sequences"]

    if world_size > 1:
        assert (
            config["trainer"]["num_val_samples"] >= world_size
        ), "num_examples must be >= world_size"
    if config.data.slice_thickness > 1:
        config.trainer.val_cache_path += f"_{config.data.slice_thickness}"
    const_val_batch = create_val_batch(
        num_examples=config["trainer"]["num_val_samples"],
        val_loader=val_loader,
        relevant_sequences=guidance_sequence + target_sequence,
        val_cache_path=config.trainer.val_cache_path,
        sample_path=sample_path,
    )
    val_guidance = create_val_guidance(config, const_val_batch, guidance_sequence)

    if rank == 0:
        writer = SummaryWriter(log_dir=tb_path)

    device = torch.device(f"cuda:{rank}")
    model = UNet(**config["model"]["unet"])
    start_epoch = 0
    if resume_ckpt is not None:
        print0(f"Resuming training from {resume_ckpt}")
        if "noema" not in resume_ckpt.lower():
            model.load_state_dict(
                remove_module_in_state_dict(
                    get_ema_checkpoint(
                        torch.load(
                            resume_ckpt,
                            map_location=device,  # avoid loading on GPU 0 in all DDP ranks
                        )
                    )
                ),
            )
            if "epoch" in resume_ckpt:
                start_epoch = (
                    int(os.path.basename(resume_ckpt).split(".")[0].split("_")[1]) + 1
                )
                print0(f"Starting from epoch {start_epoch}.")
    model = model.to(device)
    ema_beta = config["trainer"].get("ema_beta", 0)
    if ema_beta > 0:
        ema = EMA(
            model,
            beta=ema_beta,
            update_after_step=1000,
            update_every=1,
        )
    if world_size > 1:
        model = DDP(
            model, device_ids=[rank], output_device=rank, find_unused_parameters=True
        )
    if optim := config.trainer.get("optimizer", 0):
        optimizer = getattr(torch.optim, optim.which)(
            model.parameters(), **optim.init_args
        )
    else:
        print0(
            "Default optimizer config, should specify class and init_args in config.trainer.optimizer."
        )
        optimizer = torch.optim.Adam(
            params=model.parameters(), lr=config.trainer.lr, eps=1e-4
        )

    # if lr_sched := config.trainer.get("lr_schedule", 0):
    #     lr_sched = getattr(torch.optim.lr_scheduler, lr_sched.which)(
    #         optimizer, **lr_sched.init_args
    #     )
    # else:
    lr_sched = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1)

    loss_fn = (
        torch.nn.MSELoss(reduction="none")
        if config["model"]["loss"] == "l2"
        else torch.nn.L1Loss(reduction="none")
    )
    scaler = CoolDownGradScaler(
        init_scale=config.trainer.grad_scale_init,
        growth_interval=2000,
        max_scale=2**23,
        cooldown_factor=2,
        backoff_cooldown=2000,
    )
    best_ssim = 0

    if os.getenv("N2N_Use_Repeats", False):
        print0("Using actual physical repeats (meant as ablation setting)")

    if resume_ckpt and "noema" in resume_ckpt.lower():
        (model, optimizer, scaler, lr_sched, start_epoch) = restore_from_checkpoint(
            resume_ckpt, model, optimizer, scaler, lr_sched
        )

    total_start = time.time()
    for epoch in range(start_epoch, config["trainer"]["n_epochs"]):
        model.train()
        epoch_loss = torch.zeros(1, device=device)
        progress_bar = enumerate(train_loader)
        if rank == 0 and config["trainer"]["show_progress_bar"]:
            progress_bar = tqdm(
                enumerate(train_loader), total=len(train_loader), ncols=110
            )
            progress_bar.set_description(f"Epoch {epoch}")

        optimizer.zero_grad(set_to_none=True)
        for step, batch in progress_bar:
            loss, _, _ = shared_step(model, batch, config, loss_fn, device, epoch)
            scaler.scale(loss / config.trainer.gradient_accumulation_steps).backward()

            if (step + 1) % config.trainer.gradient_accumulation_steps == 0:
                max_norm = 10
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=max_norm
                )

                if rank == 0:
                    writer.add_scalar(
                        f"Loss/train_step", loss, epoch * len(train_loader) + step
                    )
                    writer.add_scalar(
                        f"GradNorm/norm", norm, epoch * len(train_loader) + step
                    )
                    writer.add_scalar(
                        f"GradNorm/grad_scale",
                        scaler._scale,
                        epoch * len(train_loader) + step,
                    )
                    if torch.isnan(norm) or torch.isinf(norm):
                        print(
                            f"Rank {rank}: Gradient norm is NaN or Inf ({norm}) in epoch {epoch}, step {step}."
                        )

                scaler.step(optimizer)  # Optimizer step with scaled gradients
                scaler.update()  # Update scaler
                optimizer.zero_grad()
                if ema_beta > 0:
                    ema.update()

            epoch_loss += loss.detach()
            if world_size > 1:
                dist.all_reduce(epoch_loss, op=dist.ReduceOp.AVG)

            if rank == 0 and config["trainer"]["show_progress_bar"]:
                progress_bar.set_postfix(
                    {
                        "loss": epoch_loss.item() / (step + 1),
                    }
                )

        if rank == 0:
            writer.add_scalar(
                "Loss/train", epoch_loss.item() / len(train_loader), epoch
            )
            writer.add_scalar("GradNorm/LR", lr_sched._last_lr[0], epoch)
        lr_sched.step()

        if (epoch + 1) % config["trainer"]["val_interval"] == 0:
            eval_model = ema if ema_beta > 0 else model
            eval_model.eval()
            with torch.no_grad():
                val_loss = torch.zeros(1, device=device)  # Initialize validation loss
                val_ssim = torch.zeros(1, device=device)
                val_psnr = torch.zeros(1, device=device)
                ssim_metric = SSIMMetric(2)

                n_val_epochs = min(200, config.trainer.val_interval)
                if not config.data.get("ddp_split", True):
                    n_val_epochs = n_val_epochs // world_size
                for _ in range(n_val_epochs):
                    for val_step, val_batch in enumerate(val_loader):
                        loss, x_hat, x = shared_step(
                            eval_model,
                            val_batch,
                            config,
                            loss_fn,
                            device,
                            epoch,
                            val=True,
                        )
                        val_loss += loss  # Accumulate the validation loss
                        val_ssim += ssim_metric(x_hat, x).mean()
                        val_psnr += 20 * torch.log10(
                            2.0 / (x_hat - x).abs().mean()
                        )  # PSNR calculation
                avg_val_loss = val_loss / len(val_loader) / config.trainer.val_interval
                val_ssim = val_ssim / len(val_loader) / config.trainer.val_interval
                val_psnr = val_psnr / len(val_loader) / config.trainer.val_interval

                if world_size > 1:
                    dist.all_reduce(avg_val_loss, op=dist.ReduceOp.AVG)
                    dist.all_reduce(val_ssim, op=dist.ReduceOp.AVG)
                    dist.all_reduce(val_psnr, op=dist.ReduceOp.AVG)

                if ema_beta == 0 and world_size > 1:
                    eval_model = eval_model.module

                with autocast(
                    enabled=True, dtype=parse_dtype(config["trainer"]["dtype"])
                ):
                    image_reg = eval_model(val_guidance.to(device))

            if world_size > 1:
                images = [torch.zeros_like(image_reg) for _ in range(world_size)]
                dist.all_gather(images, image_reg.contiguous())

                if rank == 0:
                    image_reg = torch.cat(images, dim=0)

            if rank == 0:
                writer.add_scalar("Loss/val", avg_val_loss, epoch)
                writer.add_scalar("Metrics/SSIM", val_ssim, epoch)
                writer.add_scalar("Metrics/PSNR", val_psnr, epoch)

                print0(f"saving samples to {sample_path}.")
                for i, seq in enumerate(target_sequence):
                    save_grid(
                        image_reg[:, [i]],
                        sample_path + f"/pred_{seq}_epoch_{epoch:04d}.png",
                        columns=4,
                    )

                # save last checkpoint
                torch.save(
                    eval_model.state_dict(), os.path.join(ckpt_path, f"last.pth")
                )
                # save last checkpoint
                ckpt = {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "lr_sched": lr_sched.state_dict(),
                    "scaler": scaler.state_dict(),
                }
                torch.save(ckpt, os.path.join(ckpt_path, f"last_noEMA.pth"))

                # save as best checkpoint if SSIM is better
                if val_ssim > best_ssim:
                    best_ssim = val_ssim
                    torch.save(
                        eval_model.state_dict(),
                        os.path.join(ckpt_path, f"best.pth"),
                    )
                    print0(f"new best SSIM: {best_ssim.item()}.")

                if (  # save checkpoint every n epochs
                    config["trainer"]["checkpoint_interval"] > 0
                    and (epoch + 1) % config["trainer"]["checkpoint_interval"] == 0
                ):
                    torch.save(
                        eval_model.state_dict(),
                        os.path.join(ckpt_path, f"epoch_{epoch:04d}.pth"),
                    )

    if rank == 0:
        writer.close()
        # delete as training completed successfully
        os.remove(os.path.join(ckpt_path, f"last_noEMA.pth"))
    if world_size > 1:
        dist.destroy_process_group()
    total_time = time.time() - total_start
    print0(f"train completed, total time: {total_time}.")


def shared_step(model, batch, config, loss_fn, device, epoch=None, val=False):
    target_sequence = config.data.target_sequence
    if isinstance(target_sequence, str):
        target_sequence = [target_sequence]

    # use tar as src per default
    guidance_sequences = (
        config.data.guidance_sequences
        if val or bool(os.getenv("N2N_Use_Repeats", False))  # Force use correct N2N
        else target_sequence
    )

    dtype = parse_dtype(config["trainer"]["dtype"])

    x, y, weight = prepare_batch(
        batch, config, device, guidance_sequences, target_sequence
    )

    if not val and epoch == 0:
        print0(f"Predict {target_sequence} from {guidance_sequences}")
        with torch.no_grad():
            print0(f"before: {torch.norm(x[:, 2] - y).item()}")

    if not val:  # degradation for Noise2Noise derived methods
        x, y, weight = optionally_degrade(x, y, weight, epoch, config)

    if not val and epoch == 0:
        print0(f"Predict {target_sequence} from {guidance_sequences}")
        with torch.no_grad():
            print0(f"after: {torch.norm(x[:, 2] - y).item()}")

    with autocast(enabled=True, dtype=dtype):
        y_hat = model(x)
        y_hat = torch.clamp(y_hat, -10, 10)
        loss = loss_fn(y_hat, y)
        if weight is not None:
            loss = loss * weight
        loss = loss.mean()
    return loss, y_hat, y


def optionally_degrade(x, y, weight, epoch, config):
    """Baseline degradation for single-image Noise2Noise derived methods."""

    # Noisier2Noise
    if sigma := config.trainer.get("noisier2noise", 0):
        x = add_rician_noise(x, sigma)

        if smooth_sigma := config.trainer.get("noisier2noise_smooth_sigma", 0):
            # hacked-in Gaussian blur for riReN2N ablation
            class GaussianBlur3D(nn.Module):
                def __init__(self, kernel_size=5, sigma=1.0):
                    super().__init__()
                    self.kernel_size = kernel_size
                    self.sigma = sigma

                    kernel = self.create_gaussian_kernel_3d(kernel_size, sigma)
                    self.register_buffer("gaussian_kernel", kernel)

                def create_gaussian_kernel_3d(self, kernel_size, sigma):
                    """
                    Create a 3D Gaussian kernel of shape (1, 1, kD, kH, kW)
                    """
                    coords = torch.arange(kernel_size, dtype=torch.float32)
                    coords -= (kernel_size - 1) / 2.0

                    z, y, x = torch.meshgrid(coords, coords, coords, indexing="ij")

                    gaussian = torch.exp(-(x**2 + y**2 + z**2) / (2 * sigma**2))
                    gaussian = gaussian / gaussian.sum()

                    return (
                        gaussian.unsqueeze(0).unsqueeze(0).to(torch.float16)
                    )  # (1, 1, kD, kH, kW)

                @torch.no_grad()
                def forward(self, x):
                    """
                    x: (B, C, D, H, W)
                    """
                    B, C, D, H, W = x.shape

                    # Repeat kernel for depthwise convolution
                    kernel = self.gaussian_kernel.repeat(C, 1, 1, 1, 1)

                    return F.conv3d(x, kernel, padding=self.kernel_size // 2, groups=C)

            gaussian_blur = GaussianBlur3D(kernel_size=5, sigma=smooth_sigma).to(
                x.device
            )
            x = torch.clamp(gaussian_blur(x.unsqueeze(1)).squeeze(1), -1, 1)

        y = y  # [:, [config.data.slice_thickness // 2]]

    # Noise2Void
    elif N := config.trainer.get("noise2void_patch_size", 0):
        D = config.trainer.get("noise2void_dilate_mask", 1)
        N *= D
        offset = x.shape[2] % N
        n_patches = x.shape[2] // N
        cor_grid = torch.repeat_interleave(
            torch.arange(0, n_patches * N, N, device=x.device), n_patches
        )
        cor_grid_y = torch.arange(0, n_patches * N, N, device=x.device).repeat(
            n_patches
        )

        # sample blind spot position
        blind_pos_x = torch.randint(0, N, (n_patches**2,), device=x.device)
        blind_pos_y = torch.randint(0, N, (n_patches**2,), device=x.device)
        blind_pos_x += cor_grid + offset // 2
        blind_pos_y += cor_grid_y + offset // 2
        # sample replacement positions
        replace_pos_x = torch.randint(0, N, (n_patches**2,), device=x.device)
        replace_pos_y = torch.randint(0, N, (n_patches**2,), device=x.device)
        replace_pos_x += cor_grid + offset // 2
        replace_pos_y += cor_grid_y + offset // 2

        t = config.data.slice_thickness // 2
        y = y  # [:, [t]]  # target is original pixel
        w_mask = torch.zeros_like(weight)

        for dx in range(D):
            for dy in range(D):
                x[:, t, blind_pos_x + dx - D // 2, blind_pos_y + dy - D // 2] = x[
                    :, t, replace_pos_x, replace_pos_y
                ]

                # predict everywhere but only take loss at blind spots

                w_mask[
                    :, :, blind_pos_x + dx - D // 2, blind_pos_y + dy - D // 2
                ] = 1.0  # weight only blind spots

        if config.trainer.get("noise2void_3D", 0):
            x[:, t - 1, blind_pos_x, blind_pos_y] = x[
                :, t, replace_pos_x, replace_pos_y
            ]
            x[:, t + 1, blind_pos_x, blind_pos_y] = x[
                :, t, replace_pos_x, replace_pos_y
            ]

        weight *= w_mask * (N**2) * (D**2)  # scale to keep loss magnitude

    elif N := config.trainer.get("noise2void_patch_size", 0):
        offset = x.shape[2] % N
        n_patches = x.shape[2] // N
        cor_grid = torch.repeat_interleave(
            torch.arange(0, n_patches * N, N, device=x.device), n_patches
        )
        cor_grid_y = torch.arange(0, n_patches * N, N, device=x.device).repeat(
            n_patches
        )

        # sample blind spot position
        blind_pos_x = torch.randint(0, N, (n_patches**2,), device=x.device)
        blind_pos_y = torch.randint(0, N, (n_patches**2,), device=x.device)
        blind_pos_x += cor_grid + offset // 2
        blind_pos_y += cor_grid_y + offset // 2
        # sample replacement positions
        replace_pos_x = torch.randint(0, N, (n_patches**2,), device=x.device)
        replace_pos_y = torch.randint(0, N, (n_patches**2,), device=x.device)
        replace_pos_x += cor_grid + offset // 2
        replace_pos_y += cor_grid_y + offset // 2

        t = config.data.slice_thickness // 2
        y = y  # x[:, [t]]  # target is original pixel
        x[:, t, blind_pos_x, blind_pos_y] = x[:, t, replace_pos_x, replace_pos_y]

        # predict everywhere but only take loss at blind spots
        w_mask = torch.zeros_like(weight)
        w_mask[:, :, blind_pos_x, blind_pos_y] = 1.0  # weight only blind spots
        weight *= w_mask * (N**2)  # scale to keep loss magnitude

    else:
        raise ValueError(
            "No degradation method specified for Noise2Noise derived training."
        )

    return x, y, weight


def prepare_batch(
    batch, config, device, guidance_sequences: list, target_sequence: list
):
    """
    Extract x (input/guidance), y (target), weight (optional) and class_labels (optional) from batch.
    """
    tar_ind = config.data.slice_thickness // 2

    weight = None
    if config.trainer.get("weighting", "") == "brain":
        weight = torch.Tensor(batch["mask"][:, [tar_ind]] > 0).to(device, torch.float16)
        weight = weight * 0.99 + 0.01

    if config.trainer.get("alternate_target", ""):
        seqs = target_sequence + guidance_sequences

        if config.trainer.get("alternate_target", "") == "aggregate_echos":
            echo_chans, other_chans = echo_sequences(seqs)
            tar_echo_ind = torch.randint(0, len(echo_chans), (1,)).item()
            in_echo = torch.stack(
                [batch[seq] for i, seq in enumerate(echo_chans) if i != tar_echo_ind],
                dim=0,
            ).to(device)
            x = rms(in_echo)  # aggregate echoes

            if other_chans:
                other_chans = torch.concat(
                    [batch[seq] for seq in other_chans], dim=1
                ).to(device)
                x = torch.concat([x, other_chans], dim=1)
            y = batch[echo_chans[tar_echo_ind]][:, [tar_ind]].to(device)
        else:
            images = torch.concat([batch[seq] for seq in seqs], dim=1).to(device)
            thick = config.data.slice_thickness
            chan_mask = src_tar_mask(len(seqs), images.shape[0], device, thick)
            x = images * chan_mask
            y = images[:, [thick // 2 + thick * i for i in range(len(seqs))]]
            chan_mask_weight = chan_mask[
                :, [thick // 2 + thick * i for i in range(len(seqs))]
            ]
            if weight is None:
                weight = torch.ones_like(batch[target_sequence[0]][:, [0]]).to(device)
            weight = weight * (1 - chan_mask_weight)

    else:
        y = torch.concat(
            [batch[seq][:, [tar_ind]] for seq in target_sequence],
            dim=1,
        ).to(device)
        x = torch.concat(
            [batch[seq] for seq in guidance_sequences],
            dim=1,
        ).to(device)

    return x.to(device), y.to(device), weight


# launch with n GPUS
# $ n=$(nvidia-smi -L | wc -l)  # all GPUs visible
# $ torchrun --nproc_per_node=$n denoise_baselines/n2n_derivatives.py [args]

if __name__ == "__main__":
    default_config_path = "configs/regression/defaults.yml"
    default_config = OmegaConf.load(default_config_path)

    parser = argparse.ArgumentParser(description="Merge multiple configuration files.")
    parser.add_argument(
        "-n", "--name", type=str, default="debug", help="Name of the run"
    )
    parser.add_argument(
        "--resume_ckpt",
        "-r",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "configs",
        nargs="*",
        type=str,
        help="Paths to configuration files",
    )

    add_arguments_from_config(parser, default_config)
    args = parser.parse_args()

    # merge individual configs and overwrite with CLI args
    merged_config = merge_cli_config(args, default_config_path)
    if "reg/" not in args.name:
        args.name = "reg/" + args.name

    merged_config = link_arguments_regression(merged_config)

    if args.resume_ckpt is None and "resume_ckpt" in merged_config:
        args.resume_ckpt = merged_config.resume_ckpt
    if args.resume_ckpt is not None:
        merged_config.resume_ckpt = args.resume_ckpt

    main(args.name, merged_config, args.resume_ckpt)
