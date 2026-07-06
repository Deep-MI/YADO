import os
import time
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
import torch.nn.init as init

import torchvision.transforms as transforms
from torchvision.transforms.functional import to_pil_image

import einops

import nibabel as nib
import matplotlib.pyplot as plt
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# -------------------------------
parser = argparse.ArgumentParser("Pixel2Pixel")
parser.add_argument("img", type=str, help="Path to input image")
parser.add_argument(
    "--slice", "-s", default=None, type=int, help="Slice number for 3D images"
)
parser.add_argument(
    "--full_volume", "-v", action="store_true", help="Process fullvolume"
)
parser.add_argument(
    "--GT", default="GT", type=str, help="Folder name for ground truth images"
)
parser.add_argument(
    "--Noisy", default="Noisy", type=str, help="Folder name for noisy images"
)
parser.add_argument(
    "--out_name",
    "-o",
    default="output/reg/denoise_baseline/oasis/oasis_t1_pixel2pixel/inference",
    type=str,
    help="Directory to save pixel bank results",
)
parser.add_argument("--bank", default=None)

parser.add_argument("--ws", default=40, type=int, help="Window size")
parser.add_argument("--ps", default=7, type=int, help="Patch size")
parser.add_argument(
    "--nn", default=100, type=int, help="Number of nearest neighbors to search"
)
parser.add_argument(
    "--mm", default=20, type=int, help="Number of pixel banks to use for training"
)
parser.add_argument("--img_size", type=int, default=256)  # 0.8mm : 320
parser.add_argument("--loss", default="L2", type=str, help="Loss function type")
parser.add_argument(
    "--workers",
    "-w",
    default=max(1, (os.cpu_count() or 1) // 2),
    type=int,
    help="Number of parallel worker processes for pixel bank construction",
)
args = parser.parse_args()

file_name = os.path.basename(args.img)
subj = os.path.basename(os.path.dirname(args.img))

args.out_name = os.path.join(args.out_name, subj)
# os.makedirs(args.out_name, exist_ok=True)

if args.bank is None:
    args.bank = args.out_name.replace("inference", "bank")
args.bank = os.path.join(args.bank, subj)
# os.makedirs(args.bank)

torch.manual_seed(123)
torch.cuda.manual_seed(123)
np.random.seed(123)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = "cuda:0"

WINDOW_SIZE = args.ws
PATCH_SIZE = args.ps
NUM_NEIGHBORS = args.nn
loss_type = args.loss

nii = nib.load(args.img)
vol = nii.get_fdata()


def _construct_pixel_bank_for_slice(
    img_path: str,
    slice_idx: int,
    bank_dir: str,
    window_size: int,
    patch_size: int,
    num_neighbors: int,
    mm: int,
) -> str:
    """Worker: build pixel bank for a single slice and save to disk; returns output path."""
    pad_sz = window_size // 2 + patch_size // 2
    center_offset = window_size // 2
    blk_sz = 64

    nii_local = nib.load(img_path)
    # Lazy-load only the slice to limit memory
    vol_slice = np.asanyarray(nii_local.dataobj[slice_idx, :, :])
    img = torch.tensor(vol_slice).clone()[None, None, ...]  # (1,1,H,W)

    # pad to (1, 1, args.img_size, args.img_size)
    img_1 = torch.zeros((1, 1, args.img_size, args.img_size))
    img_1[:, :, : img.shape[2], : img.shape[3]] = img
    img = img_1.to(device)

    img_pad = F.pad(img, (pad_sz, pad_sz, pad_sz, pad_sz), mode="reflect")
    img_unfold = F.unfold(img_pad, kernel_size=patch_size, padding=0, stride=1)
    # For even window and odd patch, this equals H + window_size per original logic
    H_new = img.shape[-2] + window_size
    W_new = img.shape[-1] + window_size
    img_unfold = einops.rearrange(img_unfold, "b c (h w) -> b c h w", h=H_new, w=W_new)

    num_blk_w = img.shape[-1] // blk_sz
    num_blk_h = img.shape[-2] // blk_sz
    is_window_size_even = window_size % 2 == 0
    topk_list = []

    # Process each block
    for blk_i in range(num_blk_w):
        for blk_j in range(num_blk_h):
            start_h = blk_j * blk_sz
            end_h = (blk_j + 1) * blk_sz + window_size
            start_w = blk_i * blk_sz
            end_w = (blk_i + 1) * blk_sz + window_size

            sub_img_uf = img_unfold[..., start_h:end_h, start_w:end_w]
            sub_img_shape = sub_img_uf.shape

            if is_window_size_even:
                sub_img_uf_inp = sub_img_uf[..., :-1, :-1]
            else:
                sub_img_uf_inp = sub_img_uf

            patch_windows = F.unfold(
                sub_img_uf_inp, kernel_size=window_size, padding=0, stride=1
            )
            patch_windows = einops.rearrange(
                patch_windows,
                "b (c k1 k2 k3 k4) (h w) -> b (c k1 k2) (k3 k4) h w",
                k1=patch_size,
                k2=patch_size,
                k3=window_size,
                k4=window_size,
                h=blk_sz,
                w=blk_sz,
            )

            img_center = einops.rearrange(
                sub_img_uf,
                "b (c k1 k2) h w -> b (c k1 k2) 1 h w",
                k1=patch_size,
                k2=patch_size,
                h=sub_img_shape[-2],
                w=sub_img_shape[-1],
            )
            img_center = img_center[
                ...,
                center_offset : center_offset + blk_sz,
                center_offset : center_offset + blk_sz,
            ]

            # Compute L2 distances and select the most similar patches
            l2_dis = torch.sum((img_center - patch_windows) ** 2, dim=1)
            _, sort_indices = torch.topk(
                l2_dis, k=num_neighbors, largest=False, sorted=True, dim=-3
            )
            # subset to only mm neighbors
            sort_indices = sort_indices[:, :mm, :, :]

            patch_windows_reshape = einops.rearrange(
                patch_windows,
                "b (c k1 k2) (k3 k4) h w -> b c (k1 k2) (k3 k4) h w",
                k1=patch_size,
                k2=patch_size,
                k3=window_size,
                k4=window_size,
            )
            patch_center = patch_windows_reshape[
                :, :, patch_windows_reshape.shape[2] // 2, ...
            ]
            # Expand indices across channel dimension dynamically (no hard-coded 3)
            c = patch_center.shape[1]
            topk = torch.gather(
                patch_center,
                dim=-3,
                index=sort_indices.unsqueeze(1).expand(-1, c, -1, -1, -1),
            )
            topk_list.append(topk)

    # Merge results from all blocks to form the pixel bank
    topk = torch.cat(topk_list, dim=0)
    topk = einops.rearrange(
        topk, "(w1 w2) c k h w -> k c (w2 h) (w1 w)", w1=num_blk_w, w2=num_blk_h
    )
    topk = topk.permute(2, 3, 0, 1)

    out_path = os.path.join(bank_dir, f"{slice_idx:03}")
    np.save(out_path, topk.cpu().numpy())
    return out_path


def construct_pixel_bank(args):
    # The pixel banks will be saved in a directory constructed from dataset parameters
    os.makedirs(args.bank, exist_ok=True)

    start_all = time.time()
    if args.slice is not None:
        slice_indices = [args.slice]
    else:
        slice_indices = list(range(vol.shape[0]))

    print(
        f"Building pixel banks in parallel with {args.workers} workers for {len(slice_indices)} slice(s)..."
    )

    if args.workers == 1 or len(slice_indices) == 1:
        for s in tqdm(slice_indices):
            t0 = time.time()
            _construct_pixel_bank_for_slice(
                args.img, s, args.bank, WINDOW_SIZE, PATCH_SIZE, NUM_NEIGHBORS, args.mm
            )
            print(f"Slice {s} done in {time.time() - t0:.2f}s")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [
                ex.submit(
                    _construct_pixel_bank_for_slice,
                    args.img,
                    s,
                    args.bank,
                    WINDOW_SIZE,
                    PATCH_SIZE,
                    NUM_NEIGHBORS,
                    args.mm,
                )
                for s in slice_indices
            ]
            for fut in tqdm(as_completed(futures), total=len(futures)):
                try:
                    fut.result()
                except Exception as e:
                    print(f"Worker failed: {e}")
    print(f"Pixel bank construction completed in {time.time() - start_all:.2f}s.")


# -------------------------------
class DenoiseNet(nn.Module):
    def __init__(self, n_chan, chan_embed=64):
        super(DenoiseNet, self).__init__()
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.conv1 = nn.Conv2d(n_chan, chan_embed, 3, padding=1)
        self.conv2 = nn.Conv2d(chan_embed, chan_embed, 3, padding=1)
        self.conv4 = nn.Conv2d(chan_embed, chan_embed, 3, padding=1)
        self.conv5 = nn.Conv2d(chan_embed, chan_embed, 3, padding=1)
        self.conv6 = nn.Conv2d(chan_embed, chan_embed, 3, padding=1)
        self.conv3 = nn.Conv2d(chan_embed, n_chan, 1)
        self._initialize_weights()

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.act(self.conv4(x))
        x = self.act(self.conv5(x))
        x = self.act(self.conv6(x))
        x = self.conv3(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.orthogonal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)


def mse_loss(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    return nn.MSELoss()(gt, pred)


loss_f = nn.L1Loss() if args.loss == "L1" else nn.MSELoss()


# -------------------------------
def train(model, optimizer, img_bank):
    N, H, W, C = img_bank.shape

    index1 = torch.randint(0, N, size=(H, W), device=device)
    index1_exp = index1.unsqueeze(0).unsqueeze(-1).expand(1, H, W, C)
    img1 = torch.gather(img_bank, 0, index1_exp)  # Shape: (1, H, W, C)
    img1 = img1.permute(0, 3, 1, 2)  # (1, C, H, W)

    index2 = torch.randint(0, N, size=(H, W), device=device)
    eq_mask = index2 == index1
    if eq_mask.any():
        index2[eq_mask] = (index2[eq_mask] + 1) % N
    index2_exp = index2.unsqueeze(0).unsqueeze(-1).expand(1, H, W, C)
    img2 = torch.gather(img_bank, 0, index2_exp)
    img2 = img2.permute(0, 3, 1, 2)

    pred = model(img1)
    loss = loss_f(img2, pred)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def test(model, noisy_img):
    return torch.clamp(model(noisy_img), 0, 1)


# -------------------------------
# Denoising using the Constructed Pixel Bank
# -------------------------------
def denoise_full_vol():
    max_epoch = 3000
    lr = 0.001

    outs = []
    banks = []

    for i, bank in enumerate(sorted(os.listdir(args.bank))):
        if not bank.endswith(".npy"):
            continue
        img_bank_arr = np.load(os.path.join(args.bank, bank))
        if img_bank_arr.ndim == 3:
            img_bank_arr = np.expand_dims(img_bank_arr, axis=1)
        # Transpose to (k, H, W, c)
        img_bank = img_bank_arr.astype(np.float32).transpose((2, 0, 1, 3)) / 255.0
        # Use only the first mm banks for training
        img_bank = img_bank[: args.mm]
        img_bank = torch.from_numpy(img_bank)
        banks.append(img_bank)
    print(f"Loaded {len(banks)} pixel banks for denoising.")

    n_chan = img_bank.shape[-1]
    global model
    model = DenoiseNet(n_chan).to(device)
    print(
        f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = MultiStepLR(optimizer, milestones=[1500, 2000, 2500], gamma=0.5)

    it = range(max_epoch)
    if not os.getenv("SLURM_ARRAY_TASK_ID", 0):
        it = tqdm(it)
    for epoch in it:
        for img_bank in banks:
            train(model, optimizer, img_bank.to(device))
        scheduler.step()

    for img_bank in banks:
        # Use the first bank as the noisy input (reshaped to (1, C, H, W))
        noisy_img = img_bank[0].unsqueeze(0).permute(0, 3, 1, 2)
        out_img = test(model, noisy_img.to(device))
        outs.append(out_img.squeeze(0).permute(1, 2, 0).cpu().numpy())
    outs = np.stack(outs, axis=0) * 255

    outs = outs[:, : vol.shape[1], : vol.shape[2]].astype(np.uint8)

    # write output nifti file
    os.makedirs(args.out_name, exist_ok=True)
    out_nii = nib.Nifti1Image(outs, affine=nii.affine, header=nii.header)
    out_path = os.path.join(args.out_name, f"pred_{os.path.basename(args.img)}")
    nib.save(out_nii, out_path)

    os.system(
        f"ln -sf {os.path.realpath(args.img)} {os.path.join(args.out_name, os.path.basename(args.img))}"
    )


# -------------------------------
# Denoising using the Constructed Pixel Bank
# -------------------------------
def denoise_images():
    max_epoch = 3000
    lr = 0.001

    outs = []

    banks = os.listdir(args.bank)
    # sort by slice
    banks = sorted(banks)

    for i, bank in enumerate(banks):
        if not bank.endswith(".npy"):
            continue
        img_bank_arr = np.load(os.path.join(args.bank, bank))
        if img_bank_arr.ndim == 3:
            img_bank_arr = np.expand_dims(img_bank_arr, axis=1)
        # Transpose to (k, H, W, c)
        img_bank = img_bank_arr.astype(np.float32).transpose((2, 0, 1, 3)) / 255.0
        # Use only the first mm banks for training
        img_bank = img_bank[: args.mm]
        img_bank = torch.from_numpy(img_bank).to(device)

        # Use the first bank as the noisy input (reshaped to (1, C, H, W))
        noisy_img = img_bank[0].unsqueeze(0).permute(0, 3, 1, 2)

        n_chan = img_bank.shape[-1]
        global model
        model = DenoiseNet(n_chan).to(device)
        if i == 0:
            print(
                f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
            )

        if True:
            optimizer = optim.AdamW(model.parameters(), lr=lr)
            scheduler = MultiStepLR(optimizer, milestones=[1500, 2000, 2500], gamma=0.5)

            it = range(max_epoch)
            if not os.getenv("SLURM_ARRAY_TASK_ID", 0):
                it = tqdm(it)

            for epoch in it:
                train(model, optimizer, img_bank)
                scheduler.step()

            out_img = test(model, noisy_img)
        else:
            out_img = noisy_img  # No training, just output the noisy image
        outs.append(out_img.squeeze(0).permute(1, 2, 0).cpu().numpy())
    outs = np.stack(outs, axis=0) * 255

    outs = outs[:, : vol.shape[1], : vol.shape[2]].astype(np.uint8)

    # write output nifti file
    os.makedirs(args.out_name, exist_ok=True)
    out_nii = nib.Nifti1Image(outs, affine=nii.affine, header=nii.header)
    out_path = os.path.join(args.out_name, f"pred_{os.path.basename(args.img)}")
    nib.save(out_nii, out_path)

    os.system(
        f"ln -sf {os.path.realpath(args.img)} {os.path.join(args.out_name, os.path.basename(args.img))}"
    )


if __name__ == "__main__":
    print("Constructing pixel banks from noisy images ...")
    construct_pixel_bank(args)  # assume runs after bank is constructed
    print("Starting denoising using constructed pixel banks ...")
    if args.full_volume:
        denoise_full_vol()
    else:
        denoise_images()
