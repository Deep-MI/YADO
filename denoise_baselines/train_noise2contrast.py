import sys, os

from omegaconf import DictConfig, OmegaConf

from lib.utils.monai_helper import parse_dtype
from lib.utils.schedulers import scheduler_factory
import lib.utils.etc
from lib.utils.etc import (
    print0,
    remove_module_in_state_dict,
    get_ema_checkpoint,
)
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
import time
import argparse
from lib.custom_nets.grad_scale import GradScaler
from torch.utils.tensorboard import SummaryWriter

from lib.datasets import create_loaders
from lib.utils.run_utils import (
    add_arguments_from_config,
    create_run_dirs,
    merge_cli_config,
    setup_ddp,
)
from lib.custom_nets.regression import UNet
from ema_pytorch import EMA

import matplotlib.pyplot as plt

# slight performance boost for persistent caching
torch.multiprocessing.set_sharing_strategy("file_system")

# requires additional dependencies!

from bilateral_filter_layer import BilateralFilter3d  # installed from pip


# Note requires custom, hardware specific build of trainable-bilateral-filter


class Noise2Contrast(torch.nn.Module):
    def __init__(self, model, bf):
        super(Noise2Contrast, self).__init__()
        self.model = model
        self.bf = bf

    def forward(self, x):
        smooth = self.bf(x)
        out = self.model(smooth)
        return out


def main(run_name, config, resume_ckpt=None):
    rank, world_size = setup_ddp()

    run_path, sample_path, ckpt_path, tb_path = create_run_dirs(run_name, config)
    train_loader, val_loader = create_loaders(**config["data"])
    target_sequence = config["data"]["target_sequence"]
    guidance_sequence = config["data"]["guidance_sequences"]

    from monai.transforms import SpatialPadd

    padder = SpatialPadd(
        spatial_size=config.data.img_size,
        keys=guidance_sequence + [target_sequence],
        value=-1,
    )
    mask_padder = SpatialPadd(spatial_size=config.data.img_size, keys=["mask"], value=0)
    train_loader.dataset.transform.transforms = tuple(
        list(train_loader.dataset.transform.transforms) + [padder, mask_padder]
    )

    # deep copy
    val_d = dict(config["data"])
    val_d["img_size"] = None
    val_batches = create_loaders(**val_d)[1].dataset

    if rank == 0:
        writer = SummaryWriter(log_dir=tb_path)

    device = torch.device(f"cuda:{rank}")
    dtype = parse_dtype(config["trainer"]["dtype"])
    backbone = UNet(**config["model"]["unet"])
    start_epoch = 0
    if resume_ckpt is not None:
        print0(f"Resuming training from {resume_ckpt}")
        backbone.load_state_dict(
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

    # init with default vals from script
    bf = BilateralFilter3d(1.0, 1.0, 1.0, 0.01, use_gpu=True)
    model = Noise2Contrast(backbone, bf).to(device)

    # print # of parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print0(f"UNet with {num_params/1e6:.2f}M trainable parameters.")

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

    # model = torch.compile(model)  # should be after DDP for efficient bucketing
    optimizer = torch.optim.Adam(model.parameters(), lr=config["trainer"]["lr"])

    loss_fn = (
        torch.nn.MSELoss(reduction="none")
        if config["model"]["loss"] == "l2"
        else torch.nn.L1Loss(reduction="none")
    )
    scaler = GradScaler()

    best_ssim = 0

    total_start = time.time()
    for epoch in range(start_epoch, config["trainer"]["n_epochs"]):
        model.train()
        epoch_loss = 0
        if rank == 0 and config["trainer"]["show_progress_bar"]:
            progress_bar = tqdm(
                enumerate(train_loader), total=len(train_loader), ncols=110
            )
            progress_bar.set_description(f"Epoch {epoch}")
        else:
            progress_bar = enumerate(train_loader)

        for step, batch in progress_bar:
            optimizer.zero_grad(set_to_none=True)

            images = batch[target_sequence]  # target
            guidance = torch.concat(
                [batch[seq] for seq in guidance_sequence], dim=1
            ).to(device)

            images = torch.Tensor(images).to(device)
            guidance = torch.Tensor(guidance).to(device)
            if config.trainer.get("weighting", "") == "brain":
                weight = torch.Tensor(batch["mask"] > 0) * 0.99 + 0.01
                weight = weight.to(dtype).to(device)
            else:
                weight = 1

            # with torch.autocast("cuda", enabled=True, dtype=dtype):

            guidance = guidance.to(torch.float32)
            model = model.to(torch.float32)
            images = images.to(torch.float32)

            pred_tar = model(guidance)
            loss = loss_fn(pred_tar, images) * weight
            loss = loss.mean()

            loss.backward()
            optimizer.step()
            # scaler.update()
            if ema_beta > 0:
                ema.update()

            epoch_loss += loss.item()

            if rank == 0 and config["trainer"]["show_progress_bar"]:
                progress_bar.set_postfix(
                    {
                        "loss": epoch_loss / (step + 1),
                    }
                )

        if rank == 0:
            writer.add_scalar("Loss/train", epoch_loss / len(train_loader), epoch)
            writer.add_scalar("Z_BilateralFilter/sigma_x", bf.sigma_x.item(), epoch)
            writer.add_scalar("Z_BilateralFilter/sigma_y", bf.sigma_y.item(), epoch)
            writer.add_scalar("Z_BilateralFilter/sigma_z", bf.sigma_z.item(), epoch)
            writer.add_scalar(
                "Z_BilateralFilter/sigma_color", bf.color_sigma.item(), epoch
            )

        if (epoch + 1) % config["trainer"]["val_interval"] == 0:
            eval_model = ema if ema_beta > 0 else model
            eval_model.eval()
            with torch.no_grad():
                val_loss = torch.zeros(1, device=device)  # Initialize validation loss

                for val_step, val_batch in enumerate(val_loader):
                    images = val_batch[target_sequence].to(device)  # target
                    guidance = torch.concat(
                        [val_batch[seq] for seq in guidance_sequence], dim=1
                    ).to(device)
                    images = torch.Tensor(images).to(device)
                    guidance = torch.Tensor(guidance).to(device)

                    if config.data.get("weighting", "") == "brain":
                        weight = torch.Tensor(batch["brain_mask"] > 0) * 0.99 + 0.01
                        weight = weight.to(dtype).to(device)
                    else:
                        weight = 1

                    with torch.autocast("cuda", enabled=True, dtype=dtype):
                        pred_tar = model(guidance)
                        loss = loss_fn(pred_tar, images) * weight
                        loss = loss.mean()
                    val_loss += loss.item()  # Accumulate the validation loss

            avg_val_loss = val_loss / len(val_loader)
            if world_size > 1:
                dist.all_reduce(avg_val_loss, op=dist.ReduceOp.AVG)

            if rank == 0:
                writer.add_scalar("Loss/val", avg_val_loss, epoch)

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
    if world_size > 1:
        dist.destroy_process_group()
    total_time = time.time() - total_start
    print0(f"train completed, total time: {total_time}.")


def shared_step(images, guidance, weight, model, loss_fn, inferer, config):
    device = images.device
    noise = torch.randn_like(images, device=device)
    timesteps = (
        torch.randint(
            0,
            inferer.scheduler.num_train_timesteps,
            (images.shape[0],),
        )
        .long()
        .to(device)
    )

    target = inferer.get_pred_target(images, noise, timesteps)

    # predict noise
    noise_pred = inferer(
        inputs=images.float(),  # don't use fp16 to avoid casting of scheduler
        diffusion_model=model,
        noise=noise,
        timesteps=timesteps,
        condition=guidance,
        mode="concat",
    )
    loss = loss_fn(noise_pred, target) * weight
    return loss.mean()


# launch with n GPUS
# $ m=$(nvidia-smi -L | wc -l)  # all GPUs visible
# $ torchrun --nproc_per_node=$n train/3d_sr3_ddp.py [args]

if __name__ == "__main__":
    default_config_path = "configs/reg/defaults_3d.yml"
    default_config = OmegaConf.load(default_config_path)

    parser = argparse.ArgumentParser(description="Merge multiple configuration files.")
    parser.add_argument(
        "-n", "--name", type=str, default="sdebug", help="Name of the run"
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

    if args.resume_ckpt is None and "resume_ckpt" in merged_config:
        args.resume_ckpt = merged_config.resume_ckpt

    main(args.name, merged_config, args.resume_ckpt)
