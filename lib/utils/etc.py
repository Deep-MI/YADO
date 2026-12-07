import hashlib
from collections import OrderedDict
import re
import os

import omegaconf
import torch.distributed as dist
import torch
import torch.nn.functional as F


def restore_from_checkpoint(ckpt_path, model, optimizer, scaler, lr_sched):
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    ckpt = torch.load(ckpt_path, map_location=f"cuda:{rank}", weights_only=True)
    if running_in_ddp():
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(remove_module_in_state_dict(ckpt["model"]))
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    try:
        lr_sched.load_state_dict(ckpt["lr_sched"])
    except Exception as e:
        print0(f"error while loading lr_sched: {e}")
    epoch = ckpt["epoch"] + 1
    print0(f"Restored checkpoint from epoch {epoch} ({ckpt_path})")
    return model, optimizer, scaler, lr_sched, epoch


def remove_module_in_state_dict(state_dict):
    # Either the whole is in DDP or None, no in-between
    model_dict = OrderedDict()
    pattern = re.compile("module.")
    for k, v in state_dict.items():
        if re.search("module", k):
            model_dict[re.sub(pattern, "", k)] = v
        else:
            model_dict = state_dict
    return model_dict


def get_ema_checkpoint(state_dict):
    # Note that EMA checkpoints contain both the model and the EMA model
    model_dict = OrderedDict()
    pattern = re.compile("ema_model.")
    for k, v in state_dict.items():
        if re.search("ema_model", k):
            model_dict[re.sub(pattern, "", k)] = v
    if len(model_dict):
        print("Using EMA checkpoint.")
        return model_dict
    return state_dict


def remove_unified_wrapper_in_state_dict(state_dict):
    # Either the whole is in DDP or None, no in-between
    model_dict = OrderedDict()
    pattern = re.compile("model.")
    for k, v in state_dict.items():
        if re.search("model", k):
            model_dict[re.sub(pattern, "", k)] = v
        else:
            model_dict = state_dict
    return model_dict


# TODO: cache? constantly called during training
def echo_sequences(sequences):
    """Return a list of echo sequences from a list of sequences."""
    echo_chans = [seq for seq in sequences if re.match(r".*_e\d{0,2}$", seq)]
    other_chans = [seq for seq in sequences if not seq in echo_chans]
    return echo_chans, other_chans


def rms(x):
    x = (x + 1) / 2  # to [0,1]
    x = torch.sqrt(torch.mean(x**2, dim=0))
    return x * 2 - 1


def print0(*args, **kwargs):
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if rank == 0:
        print(*args, **kwargs)


def running_in_ddp():
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size() > 1
    else:
        return False


def is_rank_0():
    return not running_in_ddp() or os.environ.get("LOCAL_RANK", 0) == "0"


def all_gather_var_len(x):
    """Gather xs with the same number of dimensions but different lengths."""
    if not running_in_ddp():
        return x

    world_size = dist.get_world_size()
    shape = torch.as_tensor(x.shape, device=x.device)
    shapes = [torch.empty_like(shape) for _ in range(world_size)]
    dist.all_gather(shapes, shape)
    # Gather data
    inputs = [x] * world_size
    outputs = [
        torch.empty(*_shape, dtype=x.dtype, device=x.device) for _shape in shapes
    ]
    dist.all_to_all(outputs, inputs)
    return torch.cat(outputs, dim=1)


def seed_from_subject_id(subject_id: str):
    hash = int(hashlib.sha256(subject_id.encode()).hexdigest(), 16) % (2**64)
    return hash


def image_gradient_2d(x, return_components=False):
    """
    Compute the gradient of an image using a Sobel operator.
    """
    # Define filters
    dx = (
        torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        .view(1, 1, 3, 3)
        .to(x.device)
    )
    dy = dx.permute(0, 1, 3, 2)

    # Filter
    x_dx = F.conv2d(x, dx, padding=1)
    x_dy = F.conv2d(x, dy, padding=1)

    magn = torch.sqrt(x_dx**2 + x_dy**2)
    if return_components:
        return magn, x_dx, x_dy
    else:
        return magn


def image_gradient_3d(x, return_components=False):
    """
    Compute the gradient of an image using a Sobel operator in 3D
    """
    # Define filters
    dx = (
        torch.tensor(
            [
                [
                    [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                    [[2, 0, -2], [4, 0, -4], [2, 0, -2]],
                    [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                ]
            ],
            dtype=torch.float32,
        )
        .view(1, 1, 3, 3, 3)
        .to(x.device)
    )
    dy = dx.permute(0, 1, 3, 2, 4)
    dz = dx.permute(0, 1, 4, 3, 2)

    # Filter
    x_dx = F.conv3d(x, dx, padding=1)
    x_dy = F.conv3d(x, dy, padding=1)
    x_dz = F.conv3d(x, dz, padding=1)
    magn = torch.sqrt(x_dx**2 + x_dy**2 + x_dz**2)
    if return_components:
        return magn, x_dx, x_dy, x_dz
    else:
        return magn


@torch.no_grad()
def close_mask(mask, dilate_size=7, erode_size=5):
    org_shape, org_dtype = mask.shape, mask.dtype
    mask = (mask > 0).float()

    # dilate
    filter = (
        torch.ones((dilate_size, dilate_size, dilate_size)).unsqueeze(0).unsqueeze(0)
    )
    conv_res = torch.nn.functional.conv3d(
        mask.unsqueeze(0), filter, padding=dilate_size // 2
    )
    dil = conv_res > 0

    # erode
    filter = torch.ones((erode_size, erode_size, erode_size)).unsqueeze(0).unsqueeze(0)
    conv_res = torch.nn.functional.conv3d(
        dil.float(), filter, padding=erode_size // 2
    ).squeeze(dim=0)
    erode = conv_res == filter.sum()

    assert erode.shape == org_shape

    return erode.to(org_dtype)


@torch.no_grad()
def erode(mask, erode_size=3):
    org_shape, org_dtype = mask.shape, mask.dtype
    mask = (mask > 0).float()

    # erode
    filter = torch.ones((erode_size, erode_size, erode_size)).unsqueeze(0).unsqueeze(0)
    conv_res = torch.nn.functional.conv3d(
        mask.unsqueeze(0), filter, padding=erode_size // 2
    ).squeeze(dim=0)
    erode = conv_res == filter.sum()

    assert erode.shape == org_shape

    return erode.to(org_dtype)


def cross_filter(erode_size=3):
    filter = torch.zeros((erode_size, erode_size, erode_size))
    filter[:, 1, 1] = 1
    filter[1, :, 1] = 1
    filter[1, 1, :] = 1
    return filter


@torch.no_grad()
def add_rician_noise(image, sigma_add):
    """add Rician noise to img with standard deviation sigma_add. Assume image in [-1,1]"""
    if (
        isinstance(sigma_add, tuple)
        or isinstance(sigma_add, list)
        or isinstance(sigma_add, omegaconf.ListConfig)
    ):
        if len(sigma_add) == 1:
            sigma_add = sigma_add[0]
        else:
            assert len(sigma_add) == 2, "sigma_add range should be a tuple of length 2"
            sigma_add = (
                torch.rand((1,), device=image.device) * (sigma_add[1] - sigma_add[0])
                + sigma_add[0]
            )

    noise_img = torch.randn_like(image) * sigma_add
    noise_real = torch.randn_like(image) * sigma_add
    image = (image + 1) / 2  # to [0,1]
    image = torch.sqrt((image + noise_img) ** 2 + noise_real**2)
    return (image * 2) - 1


@torch.no_grad()
def src_tar_mask(channels: int, batch_size: int, device, repeat: int = 1):
    """
    create one-hot encoded random channel masks.
    Optionally, the mask is repeated when channels co-occur multiple times (e.g. multi-slice input)
    """
    c = torch.randint(1, (2**channels - 1), (batch_size,), device=device)  # B, 1
    bin_mask = 2 ** torch.arange(channels - 1, -1, -1, device=device)
    chan_mask = c.unsqueeze(-1).bitwise_and(bin_mask).ne(0).float()  # (B, channels)
    expanded_mask = chan_mask.repeat_interleave(repeat, dim=1)
    # (B, slice_thickness * channels)
    return expanded_mask[..., None, None]


def merge_fs_labels(mask):
    # Define pairs of labels to merge: (left label, right label)
    label_pairs = [
        (1, 40),
        (2, 41),
        (3, 42),
        (4, 43),
        (5, 44),
        (6, 45),
        (7, 46),
        (8, 47),
        (9, 48),
        (10, 49),
        (11, 50),
        (12, 51),
        (13, 52),
        (17, 53),
        (18, 54),
        (19, 55),
        (20, 56),
        (25, 57),
        (26, 58),
        (27, 59),
        (28, 60),
        (29, 61),
        (30, 62),
        (31, 63),
        (32, 64),
        (33, 65),
        (34, 66),
        (35, 67),
        (36, 68),
        (37, 69),
        (38, 70),
        (39, 71),
        (73, 74),
        (78, 79),
        (81, 82),
        (83, 84),
    ]

    # Replace left labels with right labels
    for left_label, right_label in label_pairs:
        mask[mask == left_label] = right_label

    return mask
