from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from typing import Tuple

import torch
from monai.utils import optional_import
from itertools import product

from flairsyn.lib.custom_nets.concat_inferer import DiffusionInferer
import matplotlib.pyplot as plt

tqdm, has_tqdm = optional_import("tqdm", name="tqdm")


class DiffusionInferer3D(DiffusionInferer):
    def sample(
        self,
        input_noise: torch.Tensor,
        diffusion_model: Callable[..., torch.Tensor],
        scheduler: Callable[..., torch.Tensor] | None = None,
        save_intermediates: bool | None = False,
        intermediate_steps: int | None = 100,
        conditioning: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
        mode: str = "crossattn",
        verbose: bool = True,
        patch_size=128,
        crop: int = 8,
        lazy=20,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if mode not in ["crossattn", "concat"]:
            raise NotImplementedError(f"{mode} condition is not supported")

        if not scheduler:
            scheduler = self.scheduler
        image = input_noise
        conditioning = conditioning.to(image.device)

        timesteps = scheduler.timesteps
        if lazy == 0:
            timesteps = torch.tensor([scheduler.timesteps[0]])
        elif lazy < scheduler.timesteps[0]:
            timesteps = torch.tensor(
                [scheduler.timesteps[0]] + list(scheduler.timesteps[-lazy:])
            )

        if verbose and has_tqdm:
            progress_bar = tqdm(timesteps)
        else:
            progress_bar = iter(timesteps)
        intermediates = []

        _, C, D, H, W = conditioning.shape
        C += image.shape[1]  # add channels of image to be generated

        # number of patches along each dim
        n_patch_d = math.ceil(D / (patch_size - 2 * crop))
        n_patch_h = math.ceil(H / (patch_size - 2 * crop))
        n_patch_w = math.ceil(W / (patch_size - 2 * crop))

        # offset i.e. overhead due to full-numbered patch padding
        o_d = n_patch_d * (patch_size - 2 * crop) - D
        o_h = n_patch_h * (patch_size - 2 * crop) - H
        o_w = n_patch_w * (patch_size - 2 * crop) - W

        assert (
            crop + n_patch_d * (patch_size - 2 * crop) + crop == crop + D + crop + o_d
        )
        assert (
            crop + n_patch_h * (patch_size - 2 * crop) + crop == crop + H + crop + o_h
        )
        assert (
            crop + n_patch_w * (patch_size - 2 * crop) + crop == crop + W + crop + o_w
        )

        for t in progress_bar:
            # basically:
            # | crop | n * (patch - 2 * crop) | o | crop |
            pad = -torch.ones(
                (
                    1,
                    C,
                    crop + D + crop + o_d,
                    crop + H + crop + o_h,
                    crop + W + crop + o_w,
                ),
                device=image.device,
            )
            pad[:, 0] = scheduler.add_noise(
                pad[:, 0],
                torch.randn_like(pad[:, 0]),
                torch.tensor((t,), device=image.device),
            )  # noise for image channel

            # randomize offset
            if t < scheduler.timesteps[0]:
                o_d_r = torch.randint(0, o_d, (1,)).item()
                o_w_r = torch.randint(0, o_w, (1,)).item()
                o_h_r = torch.randint(0, o_h, (1,)).item()
            # put in the middle at high SNR
            else:
                o_d_r = o_d // 2
                o_h_r = o_h // 2
                o_w_r = o_w // 2

            # place at random location to randomize patch boundary
            pad[
                :,
                :,
                o_d_r + crop : o_d_r + crop + D,
                o_h_r + crop : o_h_r + crop + H,
                o_w_r + crop : o_w_r + crop + W,
            ] = torch.cat([image, conditioning], dim=1)

            model_output = torch.zeros_like(image)
            for d, h, w in product(
                range(n_patch_h), range(n_patch_w), range(n_patch_d)
            ):
                # fmt: off
                in_crop = pad[
                        :,
                        :,
                        (patch_size - 2 * crop) * d :
                        (patch_size - 2 * crop) * (d + 1) + 2 * crop,
                        (patch_size - 2 * crop) * h :
                        (patch_size - 2 * crop) * (h + 1) + 2 * crop,
                        (patch_size - 2 * crop) * w :
                        (patch_size - 2 * crop) * (w + 1) + 2 * crop,
                ]
                with torch.no_grad():
                    out = diffusion_model(
                        in_crop.contiguous(),
                        timesteps=torch.tensor((t,), device=image.device),
                        context=None,
                        class_labels=class_labels,
                    )
                out = out[...,
                    crop + (o_d_r if d == 0 else 0) : -crop - ((o_d - o_d_r) if d == n_patch_d - 1 else 0),
                    crop + (o_h_r if h == 0 else 0) : -crop - ((o_h - o_h_r) if h == n_patch_h - 1 else 0),
                    crop + (o_w_r if w == 0 else 0) : -crop - ((o_w - o_w_r) if w == n_patch_w - 1 else 0),
                ]  # remove padding at volume boundary
                model_output[
                    ...,
                    max(d * (patch_size - 2 * crop) - o_d_r, 0) :
                    max(d * (patch_size - 2 * crop) - o_d_r, 0) + out.shape[2],
                    max(h * (patch_size - 2 * crop) - o_h_r, 0) :
                    max(h * (patch_size - 2 * crop) - o_h_r, 0) + out.shape[3],
                    max(w * (patch_size - 2 * crop) - o_w_r, 0) :
                    max(w * (patch_size - 2 * crop) - o_w_r, 0) + out.shape[4],
                ] = out
                # fmt: on

            # 2. compute previous image: x_t -> x_t-1
            image, noise_free_image = scheduler.step(model_output, t, image)

            # skip to high SNR
            if t > lazy:
                image = scheduler.add_noise(
                    noise_free_image,
                    torch.randn_like(noise_free_image),
                    torch.tensor((lazy,), device=image.device),
                )

            if save_intermediates and t % intermediate_steps == 0:
                intermediates.append(image)
        if save_intermediates:
            return image, intermediates
        else:
            return image
