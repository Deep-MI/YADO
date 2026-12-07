"""Check that the installed torch build has kernels for the GPU."""

from __future__ import annotations

import re

import torch

# torch.cuda.get_arch_list() entries: sm_<major><minor> (binary), compute_<major><minor> (PTX),
# with an optional suffix for arch-specific (a) or family-specific (f) builds, e.g. sm_90a
_ARCH = re.compile(r"(sm|compute)_(\d+)(\d)[af]?")


def check_gpu_supported(device: torch.device | int | None = None) -> None:
    """Raise RuntimeError if the installed torch has no kernels for the CUDA device `device`.

    A binary (sm) build runs on GPUs with the same major and an equal or higher minor compute
    capability; PTX (compute) is compiled by the driver for any GPU of equal or higher capability.
    Without a matching kernel, the first GPU operation fails or, in some extensions, aborts the
    process, so check before running a model.
    """
    if torch.version.hip is not None:
        # ROCm builds (AMD GPUs, untested) list gfx architectures, not compute capabilities
        return
    capability = torch.cuda.get_device_capability(device)
    arch_list = torch.cuda.get_arch_list()
    for arch in arch_list:
        match = _ARCH.fullmatch(arch)
        if match is None:
            continue
        kind, arch_capability = match[1], (int(match[2]), int(match[3]))
        if kind == "sm" and arch_capability[0] == capability[0] and arch_capability[1] <= capability[1]:
            return
        if kind == "compute" and arch_capability <= capability:
            return
    raise RuntimeError(
        f"The GPU {torch.cuda.get_device_name(device)} (compute capability {capability[0]}.{capability[1]}) "
        f"is not supported by the installed torch {torch.__version__}, which has kernels for "
        f"{', '.join(arch_list) or 'no GPU'}. The published images (torch 2.2) do not support Blackwell GPUs; "
        "use the local install or a self-built image instead, see docs/installation.md."
    )
