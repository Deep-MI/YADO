"""Noise schedulers of the diffusion (ReN) models, from monai-generative (`train` extra).

Separate from monai_helper, so that the prediction path of wrapper.py does not import
monai-generative: registering the "cosine_poly" schedule needs it at import.
"""

import numpy as np
import torch
from generative.networks.schedulers import (
    DDPMScheduler,
    DDIMScheduler,
    PNDMScheduler,
)
from generative.networks.schedulers import NoiseSchedules

from lib.utils.etc import print0


def set_timesteps(self, num_inference_steps, device=None) -> None:
    """
    Sets the discrete timesteps used for the diffusion chain. Supporting function to be run before inference.

    Args:
        num_inference_steps: number of diffusion steps used when generating samples with a pre-trained model.
        device: target device to put the data.
    """
    if num_inference_steps > self.num_train_timesteps:
        raise ValueError(
            f"`num_inference_steps`: {num_inference_steps} cannot be larger than `self.num_train_timesteps`:"
            f" {self.num_train_timesteps} as the unet model trained with this scheduler can only handle"
            f" maximal {self.num_train_timesteps} timesteps."
        )

    self.num_inference_steps = num_inference_steps
    if num_inference_steps > 1:
        timesteps = (
            np.linspace(0, self.num_train_timesteps - 1, num_inference_steps)
            .round()[::-1]
            .copy()
            .astype(np.int64)
        )
    else:
        timesteps = np.array([self.num_train_timesteps - 1], dtype=np.int64).copy()
    self.timesteps = torch.from_numpy(timesteps).to(device)
    self.timesteps += self.steps_offset


def betas_for_alpha_bar(
    num_diffusion_timesteps, alpha_bar, max_beta=0.999
):  # https://github.com/openai/improved-diffusion/blob/783b6740edb79fdb7d063250db2c51cc9545dcd1/improved_diffusion/gaussian_diffusion.py#L45C1-L62C27
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return torch.tensor(betas)


@NoiseSchedules.add_def("cosine_poly", "Cosine schedule")
def _cosine_beta(num_train_timesteps: int, s: float = 8e-3, order: float = 2, *args):
    return betas_for_alpha_bar(
        num_train_timesteps,
        lambda t: np.cos((t + s) / (1 + s) * np.pi / 2) ** order,
    )


def scheduler_factory(scheduler_config):
    """helper function to create scheduler from omegaconf"""
    # default: DDPM
    if "type" not in scheduler_config:
        return DDPMScheduler(**scheduler_config)

    sched_type = scheduler_config.pop("type")  # remove type from dict

    if sched_type == "DDPM":
        sched = DDPMScheduler(**scheduler_config)
        if scheduler_config.num_train_timesteps == 1:
            print0(
                "Training with single timestep, scheduler is modified to simulate direct non-diffusive regression"
            )
            sched.alphas[0] = 0
            sched.alphas_cumprod[0] = 0
            sched.betas[0] = 1
        return sched
    elif sched_type == "DDIM":
        time_spacing_method = None
        if scheduler_config.get("timestep_spacing"):
            time_spacing_method = scheduler_config.pop("timestep_spacing")
        sched = DDIMScheduler(**scheduler_config)

        if time_spacing_method == "linspace":
            # replace set_timesteps method with custom one
            sched.set_timesteps = set_timesteps.__get__(sched)
        return sched
    elif sched_type == "PNDM":
        return PNDMScheduler(**scheduler_config)
    else:
        raise ValueError(f"Unknown scheduler type {scheduler_config.type}")
