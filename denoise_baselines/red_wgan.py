import sys, os

sys.path.append(os.path.realpath(os.path.dirname(os.getcwd())))

import torch
import torch.nn as nn
import torch.autograd as autograd
from torch.autograd import Variable
import torch.optim as optim
from torchvision import models
import numpy as np
import nibabel as nib

from omegaconf import OmegaConf
from argparse import ArgumentParser
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from itertools import product


from lib.utils.run_utils import setup_ddp
from lib.utils.etc import remove_module_in_state_dict, running_in_ddp
from lib.inference import save_output_volume
from lib.datasets import create_loaders, get_datasets
from lib.utils.etc import add_rician_noise

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# slight performance boost for persistent caching
torch.multiprocessing.set_sharing_strategy("file_system")
import resource

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (12142, rlimit[1]))

import matplotlib.pyplot as plt

"""
Version: 0.0.1
Date: 2018-04-01
Structure:
    Generator: Residual connection
        input  -> 32 -> 64 -> 128 -> 256 
        output <- 32 <- 64 <- 128 <——

        encoder layer: Conv3d -> BatchNorm3d -> LeakyReLu
        decoder layer: Conv3D - > Add encoder -> BatchNorm3d -> LeakyReLU(expect last layer is ReLu)
    Disciminator:
        input -> 32 -> 64 -> 128 -> 1
        Except last layer:Conv3d -> BatchNorm3d -> LeakyReLu
        Last layer: Full Connection(no active function)
"""


class GeneratorNet(nn.Module):
    def __init__(self):
        super(GeneratorNet, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.LeakyReLU(),
        )
        # torch.nn.init.
        self.conv2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(),
        )

        self.deConv1_1 = nn.Conv3d(256, 128, kernel_size=3, padding=1)
        self.deConv1 = nn.Sequential(nn.BatchNorm3d(128), nn.LeakyReLU())

        self.deConv2_1 = nn.Conv3d(128, 64, kernel_size=3, padding=1)
        self.deConv2 = nn.Sequential(nn.BatchNorm3d(64), nn.LeakyReLU())

        self.deConv3_1 = nn.Conv3d(64, 32, kernel_size=3, padding=1)
        self.deConv3 = nn.Sequential(nn.BatchNorm3d(32), nn.LeakyReLU())

        self.deConv4_1 = nn.Conv3d(32, 1, kernel_size=3, padding=1)

        self.deConv4 = nn.ReLU()

    def forward(self, input):
        # note, this code assumes x >= 0 due to ReLU at the output
        # thus, internally shift from [-1,1] to [0,1]
        conv1 = self.conv1(input)

        conv2 = self.conv2(conv1)
        conv3 = self.conv3(conv2)
        conv4 = self.conv4(conv3)

        x = self.deConv1_1(conv4)
        x = x + conv3

        deConv1 = self.deConv1(x)

        x = self.deConv2_1(deConv1)
        x += conv2
        deConv2 = self.deConv2(x)

        x = self.deConv3_1(deConv2)
        x += conv1
        deConv3 = self.deConv3(x)

        x = self.deConv4_1(deConv3)
        x += input
        output = self.deConv4(x)
        output = output - 1  # make -1 reachable

        return output


class DiscriminatorNet(nn.Module):
    def __init__(self):
        super(DiscriminatorNet, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1),
            # nn.BatchNorm3d(32),
            nn.LeakyReLU(),
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            # nn.BatchNorm3d(64),
            nn.LeakyReLU(),
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            # nn.BatchNorm3d(128),
            nn.LeakyReLU(),
        )

        self.fc = nn.Linear(128 * 6 * 32 * 32, 1)
        # self.fc2 = nn.Linear(1024, 1)

    def forward(self, input):
        x = self.conv1(input)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(-1, self.num_flat_features(x))
        output = self.fc(x)
        # output = self.fc2(x)

        return output

    def num_flat_features(self, x):
        size = x.size()[1:]
        num_features = 1
        for i in size:
            num_features *= i

        return num_features


class VGG19(nn.Module):
    def __init__(self):
        super(VGG19, self).__init__()
        vgg19 = models.vgg19(pretrained=True)
        self.feature = vgg19.features

    """
    input: N*1*D(6)*H*W
    output: N*C*H*W
    """

    def forward(self, input):
        # VGG19: means:103.939, 116.779, 123.68
        input = (input + 1) * 127.5  # scale to [0,255]
        depth = input.size()[2]
        result = []
        for i in range(depth):
            x = torch.cat(
                (
                    input[:, :, i, :, :] - 103.939,
                    input[:, :, i, :, :] - 116.779,
                    input[:, :, i, :, :] - 123.68,
                ),
                1,
            )
            result.append(self.feature(x))

        output = torch.cat(result, dim=1)

        # output = self.feature(input)

        return output


def initialize_weights(*models):
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv3d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm3d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()


class WGAN:
    def __init__(self, level):
        # parameters
        self.epochs = 1000
        # self.batch_size = 120
        self.batch_size = 110
        self.lr = 5e-7
        #  self.lr = 0.0000125000

        self.d_iter = 3
        self.lambda_gp = 10
        # self.lambda_vgg = 1e-3
        # self.lambda_d = 1e-5

        self.lambda_vgg = 1e-1
        self.lambda_d = 1e-3
        self.lambda_mse = 1

        self.level = level

        self.loss_dir = "./loss/"
        # self.v = "0_0_1_15" # ter
        self.v = "0_0_7_%d" % self.level  # vs
        self.save_dir = "./model/" + self.v + "/"

        self.generator = GeneratorNet()
        self.discriminator = DiscriminatorNet()
        self.vgg19 = VGG19()

        self.G_optimizer = optim.Adam(
            self.generator.parameters(), lr=self.lr, betas=(0.5, 0.9)
        )
        self.D_optimizer = optim.Adam(
            self.discriminator.parameters(), lr=self.lr, betas=(0.5, 0.9)
        )

        # self.G_optimizer = optim.RMSprop(self.generator.parameters())
        # self.D_optimizer = optim.RMSprop(self.discriminator.parameters())

        self.G_loss = nn.MSELoss()

        self.gpu = "cuda"
        rank = 0
        if running_in_ddp():
            rank = dist.get_rank()
            self.gpu = f"cuda:{rank}"
        self.device = self.gpu

        self.generator.to(self.gpu)
        self.discriminator.to(self.gpu)
        self.vgg19.to(self.gpu)

        if running_in_ddp():
            self.generator = DDP(self.generator, device_ids=[rank], output_device=rank)
            self.discriminator = DDP(
                self.discriminator, device_ids=[rank], output_device=rank
            )
            self.vgg19 = DDP(self.vgg19, device_ids=[rank], output_device=rank)

        initialize_weights(self.generator)
        initialize_weights(self.discriminator)

    def _train_discriminator(self, free_img, noised_img, train=True):
        self.D_optimizer.zero_grad()

        z = Variable(noised_img)
        real_img = Variable(free_img)  # / 4096)
        if self.gpu:
            z = z.cuda()
            real_img = real_img.cuda()

        fake_img = self.generator(z)
        real_validity = self.discriminator(real_img)
        fake_validity = self.discriminator(fake_img.data)  # / 4096)
        gradient_penalty = self._calc_gradient_penalty(real_img.data, fake_img.data)

        d_loss = (
            torch.mean(-real_validity)
            + torch.mean(fake_validity)
            + self.lambda_gp * gradient_penalty
        )
        if train:
            d_loss.backward()
            # torch.mean(-real_validity).backward()
            # (torch.mean(-real_validity) + torch.mean(fake_validity)).backward()
            # torch.mean(-real_validity).backward()
            # torch.mean(fake_validity).backward()
            self.D_optimizer.step()

        return (
            d_loss.data.item(),
            torch.mean(-real_validity).cpu().item(),
            torch.mean(fake_validity).cpu().item(),
            self.lambda_gp * gradient_penalty.cpu().item(),
        )

    def _train_generator(self, free_img, noised_img, train=True, gan_loss=False):
        z = Variable(noised_img)
        real_img = Variable(free_img, requires_grad=False)

        if self.gpu:
            z = z.cuda()
            real_img = real_img.cuda()

        self.G_optimizer.zero_grad()
        self.D_optimizer.zero_grad()
        self.vgg19.zero_grad()

        criterion_mse = nn.MSELoss()
        criterion_vgg = nn.MSELoss()

        fake_img = self.generator(z)
        mse_loss = criterion_mse(fake_img, real_img)
        if train:
            (self.lambda_mse * mse_loss).backward(retain_graph=True)

        if gan_loss:
            feature_fake_vgg = self.vgg19(fake_img)
            feature_real_vgg = Variable(
                self.vgg19(real_img).data, requires_grad=False
            ).cuda()

            vgg_loss = criterion_vgg(feature_fake_vgg, feature_real_vgg)

            fake_validity = self.discriminator(fake_img)  # / 4096)
            g_loss = (
                self.lambda_mse * mse_loss
                + self.lambda_vgg * vgg_loss
                + self.lambda_d * torch.mean(-fake_validity)
            )
        else:
            g_loss = mse_loss

        if train:
            # (self.lambda_mse * mse_loss).backward()
            g_loss.backward()
            self.G_optimizer.step()
        return (
            g_loss.data.item(),
            mse_loss.data.item(),
            # torch.mean(-fake_validity).data.item(),
            # vgg_loss.data.item(),
        )

    def _calc_gradient_penalty(self, free_img, gen_img):
        batch_size = free_img.size()[0]
        alpha = Variable(torch.rand(batch_size, 1))
        alpha = (
            alpha.expand(batch_size, free_img.nelement() // batch_size)
            .contiguous()
            .view(free_img.size())
            .float()
        )
        if self.gpu:
            alpha = alpha.cuda()

        interpolates = (alpha * free_img + (1 - alpha) * gen_img).requires_grad_(True)
        disc_interpolates = self.discriminator(interpolates)
        fake = Variable(torch.Tensor(batch_size, 1).fill_(1.0), requires_grad=False)
        if self.gpu:
            fake = fake.cuda()

        gradients = autograd.grad(
            outputs=disc_interpolates,
            inputs=interpolates,
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        # gradients = gradients.view(gradients.size(0), -1)
        # print(gradients.size())
        # print(torch.norm(gradients, 2, dim=1).size())

        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        # print("gradient_penalty: ", gradient_penalty.cpu().item())
        return gradient_penalty


def train(args, cfg):
    rank, world_size = setup_ddp()

    train_loader, val_loader = create_loaders(**cfg)

    level = 1  # dummy
    wgan = WGAN(level)

    seq = cfg.target_sequence

    os.makedirs(f"output/{args.name}", exist_ok=True)
    os.makedirs(f"output/{args.name}/ckpt", exist_ok=True)
    ckpt_path = f"output/{args.name}/ckpt"
    os.makedirs(f"output/{args.name}/tb", exist_ok=True)
    if rank == 0:
        writer = SummaryWriter(log_dir=f"output/{args.name}/tb")
    # save config as
    OmegaConf.save({"data}": cfg}, f"output/{args.name}/config.yml")

    device = "cuda"

    for epoch in range(args.n_epochs):
        gloss = 0
        dloss = 0

        progress_bar = enumerate(train_loader)
        if rank == 0 and not os.getenv("SLURM_JOB_ID", None):
            progress_bar = tqdm(
                enumerate(train_loader), total=len(train_loader), ncols=110
            )
            progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in progress_bar:
            free_img = batch[seq].to(torch.float32).to(device)
            noised_img = add_rician_noise(free_img, args.noise_magn)

            if args.gan_loss:
                # discriminator
                for iter_i in range(wgan.d_iter):
                    dloss += wgan._train_discriminator(free_img, noised_img)[0]

            # genarator
            gloss += wgan._train_generator(
                free_img, noised_img, gan_loss=args.gan_loss
            )[0]

        gloss /= len(train_loader)
        dloss /= len(train_loader) * wgan.d_iter

        if (epoch + 1) % 10 == 0 and wgan.lr > 1e-8:
            wgan.G_optimizer.defaults["lr"] *= 0.5
            wgan.G_optimizer.defaults["lr"] *= 0.5
            wgan.lr *= 0.5

        if rank == 0:
            writer.add_scalar("Loss/G", gloss, epoch)
            writer.add_scalar("Loss/D", dloss, epoch)
            torch.save(wgan.generator.state_dict(), ckpt_path + f"/last.pth")

            if (epoch - 1) % 50 == 0:
                torch.save(
                    wgan.generator.state_dict(), ckpt_path + f"/epoch_{epoch}.pth"
                )


@torch.no_grad()
def test(args, config):
    print(
        f"Predicting {config.data.target_sequence} from {config.data.guidance_sequences}"
    )
    rev_seqs = set(
        list(config.data.guidance_sequences)
        + ([config.data.target_sequence] if config.data.target_sequence else [])
    )
    print(rev_seqs)
    _, val = get_datasets(
        dataset=config.data.dataset,
        data_dir=config.data.data_dir,
        relevant_sequences=list(rev_seqs),
        size=None,
        crop_to_brain_margin=config.data.crop_to_brain_margin,
        cache=None,  # if config.data.cache != "persistent" else "persistent",
        subset_train=0,
        normalize_to=(-1, 1),
        skull_strip=config.data.get("skull_strip", False),
        slicing_direction="axial",
    )
    os.makedirs(args.output, exist_ok=True)

    level = 1  # dummy
    gen = WGAN(level).generator.eval()
    gen.load_state_dict(
        state_dict=remove_module_in_state_dict(
            torch.load(f"output/{args.name}/ckpt/last.pth", map_location="cuda")
        )
    )

    tar = config.data.target_sequence

    for subject_index in tqdm(range(len(val))):
        if subject_index > args.end:
            break
        vol = val[subject_index]
        guid_org = vol[config.data.guidance_sequences[0]].float()

        _, d, h, w = guid_org.shape
        patch_size = [6, 32, 32]

        # pad to mulitple of patch size
        n_patches_d = int(np.ceil(d / patch_size[0]))
        n_patches_h = int(np.ceil(h / patch_size[1]))
        n_patches_w = int(np.ceil(w / patch_size[2]))

        guid_pad = -torch.ones(
            (
                1,
                n_patches_d * patch_size[0],
                n_patches_h * patch_size[1],
                n_patches_w * patch_size[2],
            ),
            device="cuda",
        )
        guid_pad[:, :d, :h, :w] = guid_org
        pred = -torch.ones_like(guid_pad, device="cpu")

        # patch-wise inference
        for pd, ph, pw in product(
            range(int(n_patches_d)),
            range(int(n_patches_h)),
            range(int(n_patches_w)),
        ):
            d_start = pd * patch_size[0]
            h_start = ph * patch_size[1]
            w_start = pw * patch_size[2]

            guid_patch = guid_pad[
                :,
                d_start : d_start + patch_size[0],
                h_start : h_start + patch_size[1],
                w_start : w_start + patch_size[2],
            ].unsqueeze(0)

            pred[
                :,
                d_start : d_start + patch_size[0],
                h_start : h_start + patch_size[1],
                w_start : w_start + patch_size[2],
            ] = (
                gen(guid_patch).squeeze(0).cpu()
            )

        pred_save = f"pred_{tar}" if tar else "pred"
        vol[pred_save] = pred[:, :d, :h, :w]

        save_output_volume(
            vol,
            args.output,
            save_keys=list(config.data.guidance_sequences) + ["mask", pred_save, tar],
            target_sequence=tar,
        )


if __name__ == "__main__":
    # torch.cuda.set_device(1)

    parser = ArgumentParser()
    parser.add_argument("config", type=str, help="Path to the dataset config")
    parser.add_argument(
        "--gan_loss", action="store_true", help="Whether to use GAN loss"
    )
    parser.add_argument(
        "--test", action="store_true", help="Whether to run in test mode"
    )
    parser.add_argument(
        "--noise_magn", "-sig", nargs="+", type=float, help="Rician noise params"
    )
    parser.add_argument(
        "--n_epochs", "-e", default=100, type=int, help="Number of epochs"
    )
    parser.add_argument(
        "--guidance_sequences",
        "-guid",
        nargs="+",
        type=str,
    )
    parser.add_argument(
        "--target_sequence",
        "-tar",
        type=str,
        nargs="+",
    )
    parser.add_argument("--output", "-o", default="inference")
    parser.add_argument("--name", "-n", default="debug")
    parser.add_argument("--run_name", "-r", default="")
    parser.add_argument("--end", type=int, default=100000)

    args = parser.parse_args()
    config = OmegaConf.load(args.config)

    if args.test:
        def_conf = OmegaConf.load(f"output/{args.run_name}/config.yml")
        # merge
        config = OmegaConf.merge(def_conf, config)

    if args.guidance_sequences is not None:
        config.data.guidance_sequences = args.guidance_sequences
    if args.target_sequence is not None:
        if isinstance(args.target_sequence, list) and len(args.target_sequence) == 1:
            args.target_sequence = args.target_sequence[0]
        config.data.target_sequence = args.target_sequence

    if not args.test:
        train(args, config["data"])
    else:
        # compatibility with other scripts
        if args.run_name:
            args.name = args.run_name
        args.output = f"output/{args.name}/{args.output}"
        test(args, config)
