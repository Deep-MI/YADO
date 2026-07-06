import os
import time
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import nibabel as nib
import matplotlib.pyplot as plt
from tqdm import tqdm

import sys

# clone https://github.com/DmitryUlyanov/deep-image-prior/tree/042e0d4c1e93f4b1eb0932781de55b8cff5e0f40 into parent directory and import from there
sys.path.append("../deep-image-prior/")
from models import get_net
from generative.metrics import SSIMMetric

sys.path.append(os.path.realpath(os.path.dirname(os.getcwd())))
from lib.utils.etc import add_rician_noise


# -------------------------------
parser = argparse.ArgumentParser("Deep Image prior")
parser.add_argument("img", type=str, help="Path to input image")
parser.add_argument(
    "--slice", "-s", default=None, type=int, help="Slice number for 3D images"
)
parser.add_argument(
    "--full_volume", "-v", action="store_true", help="Process fullvolume"
)
parser.add_argument(
    "--ref", default=None, type=str, help="Optional reference image for SSIM"
)
parser.add_argument(
    "--out_name",
    "-o",
    default="output/reg/denoise_baseline/oasis/oasis_t1_dip/inference",
    type=str,
    help="Directory to save pixel bank results",
)

parser.add_argument(
    "--n_iter",
    type=int,
    default=1800,
)
parser.add_argument(
    "-std",
    "--noise_std",
    nargs=2,
    type=float,
    default=[0.03, 0.03],
    help="Standard deviation of noise added to input (in % of max intens.)",
)


parser.add_argument("--img_size", type=int, default=256)  # 0.8mm : 320
args = parser.parse_args()

file_name = os.path.basename(args.img)
subj = os.path.basename(os.path.dirname(args.img))

args.out_name = os.path.join(args.out_name, subj)

torch.manual_seed(123)
torch.cuda.manual_seed(123)
np.random.seed(123)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = "cuda:0"
dtype = torch.cuda.FloatTensor

input_depth = 32  # whyever?
LR = 0.01
n_iter = args.n_iter

nii = nib.load(args.img)
vol = nii.get_fdata()


def slice_wise():
    if args.slice is not None and args.slice < 0:
        # random sample
        args.slice = np.random.randint(0, vol.shape[0])
    # Use 'is None' to correctly handle slice index 0
    slices = range(vol.shape[0]) if args.slice is None else [args.slice]

    outs = []
    ssims = {}

    for i in slices:
        img = vol[i]
        img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).type(dtype)

        img_1 = torch.zeros((1, 1, args.img_size, args.img_size))
        img_1[:, :, : img.shape[2], : img.shape[3]] = img
        img = img_1.to(device)
        img = img / 255 * 2 - 1

        img_noise = add_rician_noise(img, args.noise_std)
        img_in = torch.concat([img_noise] * input_depth, dim=1)

        net = get_net(  # github, see above
            input_depth,
            "skip",
            pad="zero",
            skip_n33d=128,
            skip_n33u=128,
            skip_n11=4,
            num_scales=5,
            upsample_mode="bilinear",
        )
        net = net.type(dtype).to(device)

        net[-1] = nn.Identity()

        optimizer = torch.optim.Adam(net.parameters(), lr=LR)

        if args.ref:
            ref_nii = nib.load(args.ref)
            ref_vol = ref_nii.get_fdata()
            ref_img = ref_vol[i]
            tar = torch.from_numpy(ref_img).unsqueeze(0).unsqueeze(0).type(dtype)
            tar_1 = torch.zeros((1, 1, args.img_size, args.img_size))
            tar_1[:, :, : tar.shape[2], : tar.shape[3]] = tar
            tar = tar_1.to(device)
            tar = tar / 255 * 2 - 1

            ssim = []
            metric = SSIMMetric(2)

        for j in tqdm(range(n_iter)):
            optimizer.zero_grad()
            img_in_noise = img_in + torch.randn_like(img_in) * (args.noise_std * 100)
            out = net(img_in_noise).mean(dim=1, keepdim=True)
            total_loss = F.mse_loss(out, img)

            if args.ref:
                ssim.append(SSIMMetric(2)(out.detach(), tar).cpu().item())

            total_loss.backward()
            optimizer.step()

        with torch.no_grad():
            out = net(img_in).mean(dim=1, keepdim=True).cpu()
        outs.append(out)

        if args.ref:
            ssims[i] = ssim

    outs = torch.cat(outs, dim=0).squeeze(1).cpu().numpy()
    outs = outs[: slices[-1] + 1, : vol.shape[1], : vol.shape[2]]
    outs = (outs + 1) / 2 * 255
    outs = np.clip(outs, 0, 255).astype(np.uint8)

    os.makedirs(args.out_name, exist_ok=True)
    out_nii = nib.Nifti1Image(outs, affine=nii.affine)
    nib.save(out_nii, os.path.join(args.out_name, "pred_" + os.path.basename(args.img)))
    # Fix incorrect os.path.join usage and ensure link target path
    os.system(
        f"ln -sf {os.path.abspath(args.img)} {os.path.join(args.out_name, os.path.basename(args.img))}"
    )
    if args.ref:
        import pandas as pd

        df = pd.DataFrame(ssims)
        df.to_csv(os.path.join(args.out_name, "ssim.csv"))
        os.system(
            f"ln -sf {os.path.abspath(args.ref)} {os.path.join(args.out_name, os.path.basename(args.ref))}"
        )


def volume_wise():
    if args.slice is not None and args.slice < 0:  # TODO
        # random sample
        args.slice = np.random.randint(0, vol.shape[0])
    # Use 'is None' to correctly handle slice index 0
    slices = range(vol.shape[0]) if args.slice is None else [args.slice]

    net = get_net(
        input_depth,
        "skip",
        pad="zero",
        skip_n33d=128,
        skip_n33u=128,
        skip_n11=4,
        num_scales=5,
        upsample_mode="bilinear",
    )
    net = net.type(dtype).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)

    net[-1] = nn.Identity()

    if args.ref:
        ssims = {i: [] for i in slices}
        psnrs = {i: [] for i in slices}
        ref_nii = nib.load(args.ref)
        ref_vol = ref_nii.get_fdata()
        metric = SSIMMetric(2)

    for j in tqdm(range(n_iter)):
        total_loss = 0
        for i in np.random.permutation(slices):
            img = vol[i]
            img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).type(dtype)

            img_1 = torch.zeros((1, 1, args.img_size, args.img_size))
            img_1[:, :, : img.shape[2], : img.shape[3]] = img
            img = img_1.to(device)
            img = img / 255 * 2 - 1

            img_noise = add_rician_noise(img, args.noise_std)
            img_in = torch.concat([img_noise] * input_depth, dim=1)

            optimizer.zero_grad()
            # img_in_noise = torch.clip(img_in_noise, 0, 1)
            out = net(img_in.detach()).mean(dim=1, keepdim=True)
            loss = F.mse_loss(out, img)

            loss.backward()
            optimizer.step()
            total_loss += loss

            if args.ref and j % 20 == 0:
                ref_img = ref_vol[i]
                tar = torch.from_numpy(ref_img).unsqueeze(0).unsqueeze(0).type(dtype)
                tar_1 = torch.zeros((1, 1, args.img_size, args.img_size))
                tar_1[:, :, : tar.shape[2], : tar.shape[3]] = tar
                tar = tar_1.to(device)
                tar = tar / 255 * 2 - 1

                ssims[i].append(metric(out.detach(), tar).cpu().item())
                psnr = 10 * torch.log10(4 / F.mse_loss(out, tar))
                psnrs[i].append(psnr.cpu().item())

        print(f"Iter {j}: total loss {total_loss.item() / len(slices)}")

    outs = []
    for i in slices:
        img = vol[i]
        img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).type(dtype)

        img_1 = torch.zeros((1, 1, args.img_size, args.img_size))
        img_1[:, :, : img.shape[2], : img.shape[3]] = img
        img = img_1.to(device)
        img = img / 255 * 2 - 1

        # IMPORTANT: use the same input distribution as training (noisy input),
        # otherwise outputs can be biased (e.g., too dark) at inference
        img_in = torch.concat([img] * input_depth, dim=1)
        with torch.no_grad():
            out = net(img_in).mean(dim=1, keepdim=True).cpu()
        outs.append(out)

    outs = torch.cat(outs, dim=0).squeeze(1).cpu().numpy()
    outs = outs[: slices[-1] + 1, : vol.shape[1], : vol.shape[2]]
    outs = (outs + 1) / 2 * 255
    outs = np.clip(outs, 0, 255).astype(np.uint8)

    os.makedirs(args.out_name, exist_ok=True)
    out_nii = nib.Nifti1Image(outs, affine=nii.affine)
    nib.save(out_nii, os.path.join(args.out_name, "pred_" + os.path.basename(args.img)))
    # Fix incorrect os.path.join usage and ensure link target path
    os.system(
        f"ln -sf {os.path.abspath(args.img)} {os.path.join(args.out_name, os.path.basename(args.img))}"
    )
    if args.ref:
        import pandas as pd

        pd.DataFrame(ssims).to_csv(os.path.join(args.out_name, "ssim.csv"))
        pd.DataFrame(psnrs).to_csv(os.path.join(args.out_name, "psnr.csv"))
        os.system(
            f"ln -sf {os.path.abspath(args.ref)} {os.path.join(args.out_name, os.path.basename(args.ref))}"
        )


if __name__ == "__main__":
    if args.full_volume:
        volume_wise()
    else:
        slice_wise()
