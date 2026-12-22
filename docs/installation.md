# Installation

## Supported systems

- **OS:** Linux x86_64, and macOS on Apple Silicon (local install only; untested). `uv.lock` covers only these platforms; Windows and Linux ARM are untested.
- **GPU:** NVIDIA, compute capability 7.0 (V100) to 12.0 (Blackwell). Tested on V100, A100 and RTX 5070 Ti (Blackwell). Untested: Apple GPUs (MPS) and AMD GPUs (ROCm), see [Other devices](#other-devices).
- **Without a GPU:** `wrapper.py` predicts on the CPU, much slower; see [Other devices](#other-devices).
- **NVIDIA driver:** 570 or newer (Blackwell needs 570; torch's CUDA 12.8 build). The 580 branch is the last that supports V100, so V100 systems need a 570 or 580 driver. Tested with 580 (V100), 595 (RTX 5070 Ti) and 610 (A100).
- **Python:** 3.10 to 3.13. `.python-version` selects 3.12; uv downloads it if it is missing.

The published images (see below) use an older stack and do not run on Blackwell GPUs.

## Local install with uv

```bash
uv sync                                        # inference
uv run python wrapper.py --help
```

Extras add optional package groups:

| Extra | Contents | Install |
|---|---|---|
| `lowmem` | [xformers](https://github.com/facebookresearch/xformers) and its attention backend `mslk`: memory-efficient attention, mainly for 0.8 mm models and training, see [xformers.md](xformers.md) | `uv sync --extra lowmem` |
| `registration` | [`neuroreg`](https://github.com/Deep-MI/neuroreg) (`coreg`, `vol2vol`) to register guidance images to the target | `uv sync --extra registration` |
| `train` | training, baseline and metric packages (`monai-generative`, `scipy`, `tensorboard`, `ema-pytorch`, `einops`, `SimpleITK`, `pandas`, `lpips`, `torchmetrics`, `torchvision`, `matplotlib`, `opencv-python-headless`), and xformers; also needed for the diffusion (ReN) models | `uv sync --extra train` |

`uv sync` installs exactly what it is asked for and removes everything else, so name all extras you need in one command, e.g. `uv sync --extra train --extra registration`.

### Not included: the noise2contrast baseline filter

`denoise_baselines/train_noise2contrast.py` and `predict_noise2contrast.py` import `bilateral_filter_layer`, from the PyPI package `bilateralfilter_torch` (1.1.0). It is published as source only and compiles C++/CUDA code at install time, so it needs the CUDA toolkit (`nvcc`) matching torch; upstream tested it with torch 1.7.1 and 1.9.0. It is untested with this repo's environments, so no extra contains it. Manual install, after `uv sync --extra train`:

```bash
uv pip install --no-build-isolation bilateralfilter_torch
```

`uv run` keeps it; the next `uv sync` removes it again. Everything else in `train/` and `denoise_baselines/` works without it.

## Pinned versions

The PyTorch index is marked `explicit`, so only the four packages from it (torch, torchvision, xformers, mslk) are taken from there, on Linux; everything else comes from PyPI, and on macOS also torch and torchvision.

| Package | Pin | Why |
|---|---|---|
| torch | `==2.10.*`, CUDA 12.8 build (Linux) | The CUDA 12.8 builds of torch 2.8 to 2.10 have kernels for compute capability 7.0 to 12.0. torch 2.7 has none for V100, torch 2.11 and newer drop V100 again. On macOS, the PyPI build with MPS. |
| xformers | `==0.0.36` (`lowmem`, `train`; Linux) | Ships no GPU code of its own and calls torch's attention kernels: FlashAttention-2 from compute capability 8.0, the memory-efficient kernel below. Earlier releases lacked kernels for either V100 or Blackwell. Needs CUDA, so the extras skip it on macOS. |
| mslk | `==1.0.0` (`lowmem`, `train`; Linux) | Attention backend required by xformers 0.0.36, built for torch 2.10. On PyPI, `mslk` is only an empty placeholder. |
| monai | `>=1.5,<1.6.1` | 1.5 is the first release that works with NumPy 2; 1.6.1 removed `IgniteInfo`, which `monai-generative` imports. One lock file covers all extras, so the cap applies to the core install too. |
| monai-generative | `==0.2.3` (`train`) | Same code as the git version used by the published images. MONAI 1.4 took this code over, but with differences that change results or break old checkpoints: [monai-compat.md](monai-compat.md). Used by training, evaluation and the diffusion (ReN) models, not by `wrapper.py`. |
| scipy | any (`train`) | Imported by `generative.metrics`, but not declared by `monai-generative`. |
| numpy | `>=2` | |
| torchvision | `==0.25.*` (`train`) | Matches torch 2.10. |
| neuroreg | `==0.13.0` (`registration`) | Needs nibabel 5.1 or newer, so it does not work in the published images. |

## Containers

The repo is mounted into the container, so inputs, run directories and outputs must lie inside the repo (e.g. `data/` and `output/`).

The Docker commands use `--shm-size=8g`. Docker limits the shared memory (`/dev/shm`) to 64 MB; predictions do not use it, but training's data loader workers pass every batch through it (up to about 5 GB with the default training config on one GPU). `--ipc=host` (the host's shared memory, no fixed size) is the alternative for setups that need more, e.g. multi-GPU training. Apptainer uses the host's `/dev/shm` and needs no option.

If a training run is killed together with all its processes (e.g. `docker stop` with `--ipc=host`, or a batch scheduler ending a job of the local install or of Apptainer), files of its data loader (`/dev/shm/torch_*`) can stay behind in the host's `/dev/shm` and hold memory until they are deleted (`rm /dev/shm/torch_*` while none of your trainings runs) or the next reboot. With `--shm-size`, they vanish with the container.

### Published images

A [Docker image](https://hub.docker.com/r/srassmann/dif) and an [Apptainer/Singularity image](https://zenodo.org/records/19088324/files/dagobah.sif), used for the paper. They contain the older stack (Python 3.10, torch 2.2 with CUDA 11.8, NumPy 1) and run on V100 to H100, not on Blackwell GPUs. Contents, commands (they need `-u` and `-e HOME=/tmp` with Docker) and how to rebuild them: [legacy.md](legacy.md).

### Self-built image

The `Dockerfile` installs the locked environment, including the `lowmem` and `registration` extras, into `/opt/venv`; it is meant for prediction, so it lacks the `train` extra. The image contains no code and no user. Any uid works with `-u`: a startup hook in the venv (`docker/yado_startup.py`, taken from FastSurfer) names a uid without passwd entry `UNKNOWN`, so `getpass.getuser()` does not fail.

```bash
docker build -t yado .
docker run --rm --gpus all --shm-size=8g -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -w "$PWD" yado python wrapper.py --help
```

Apptainer 1.5 or newer builds the same image from the `Dockerfile`; this needs BuildKit or a Docker daemon (see the [Apptainer 1.5 documentation](https://apptainer.org/docs/user/1.5/build_a_container.html#building-containers-from-dockerfile-with-buildkit)):

```bash
apptainer build yado.sif dockerfile:.
apptainer exec --nv -B "$PWD" --pwd "$PWD" yado.sif python wrapper.py --help
```

## Other devices

`wrapper.py --device` selects the device: `cuda` (NVIDIA, or AMD with ROCm), `mps` (Apple) or `cpu`. The default `auto` takes the first one available in this order and prints a note when it falls back to the CPU. Off CUDA, the models predict in float32 with plain attention (on CUDA in float16).

### CPU

The outputs differ from the GPU's by at most 1 gray level of 255. Wall time of a whole `wrapper.py` run on the Quickstart sample (1.0 mm model) on a Xeon w5-2465X with 16 cores: about 10 min, 3.5 min with `--axial_only` (on a GPU: under a minute). The 0.8 mm models take about twice as long, 4 cores about 2.5 times as long. Peak memory: about 6 GB of RAM (1.0 mm model).

- On Linux, the local install still downloads torch's CUDA packages (several GB).
- In a container, leave out `--gpus all` (Docker) or `--nv` (Apptainer).
- The published images (torch 2.2) also run on the CPU, e.g. on a Blackwell GPU's system; there, torch prints a harmless warning that the GPU is not compatible.

### Apple GPU (MPS; untested)

On macOS with Apple Silicon, `uv sync` installs torch from PyPI, which supports the Apple GPU; `--device auto` uses it. The `lowmem` extra installs nothing there (xformers needs CUDA). Containers have no access to the Apple GPU. If an operation is missing on MPS, `PYTORCH_ENABLE_MPS_FALLBACK=1` runs it on the CPU.

### AMD GPU (ROCm; untested)

torch's ROCm builds run AMD GPUs through the `cuda` device, so only torch changes: replace the locked CUDA build with the ROCm build (torch 2.10 is built for ROCm 7.0 and 7.1), and keep `uv run` from syncing it back:

```bash
uv sync
uv pip install --reinstall-package torch "torch==2.10.*" --index-url https://download.pytorch.org/whl/rocm7.1
uv run --no-sync python wrapper.py --help
```

Leave out the `lowmem` extra: its xformers build is for CUDA. The next `uv sync` installs the CUDA build again.

## Troubleshooting

### `RuntimeError: The GPU ... is not supported by the installed torch`

The installed torch has no kernels for this GPU's compute capability, typically the published images (torch 2.2) on a Blackwell GPU. Use the local install or a self-built image, or predict on the CPU (`--device cpu`, slow; see [Other devices](#other-devices)). The plain attention path does not help, since all of torch lacks the kernels: the prediction then fails later with `CUDA error: no kernel image is available for execution on the device`.

## Known warnings

Predictions with `wrapper.py` print no warnings of their own; without xformers, one note says that plain attention is used (see [xformers.md](xformers.md)).

The training scripts and the renoising diffusion models import `monai-generative`, which prints harmless `FutureWarning`s from its own code: ``torch.cuda.amp.autocast(args...)` is deprecated``.

Container runs can leave `cufile.log` in the working directory, with notices of NVIDIA's cuFile library (`running in compatible mode`). It is harmless and ignored by git.
