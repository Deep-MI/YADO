# Published images (legacy stack)

The images published with the paper:

- Docker: [`srassmann/dif:latest`](https://hub.docker.com/r/srassmann/dif) (Docker Hub, built 2024-02-19)
- Apptainer/Singularity: [`dagobah.sif`](https://zenodo.org/records/19088324/files/dagobah.sif) (Zenodo)

They contain the Python environment only; the code comes from the mounted repo. For new installations, prefer the local install or a self-built image ([installation.md](installation.md)): they also run on Blackwell GPUs.

## Contents

Both images contain the same 371 Python packages, listed in [legacy-images-freeze.txt](legacy-images-freeze.txt) (read from the package metadata inside the images). The main ones:

| Component | Version |
|---|---|
| Base image | `projectmonai/monai:1.3.0` on NVIDIA PyTorch container 23.08 (Ubuntu 22.04) |
| Python | 3.10.12 |
| torch, torchvision | 2.2.0+cu118, 0.17.0+cu118 |
| xformers | 0.0.24+cu118 (brings its own attention kernels; no mslk) |
| monai, monai-generative | 1.3.0, 0.2.3 |
| numpy, scipy | 1.22.2, 1.11.1 |
| nibabel, omegaconf | 3.2.1, 2.3.0 |
| opencv (`cv2`), matplotlib | 4.7.0, 3.7.2 |

This matches the `Dockerfile` and `requirements.txt` at the tag `publication-version`, except that the images lack `SimpleITK` (only used by training scripts and baselines).

## Supported GPUs

torch 2.2.0+cu118 has kernels for compute capability up to 9.0 and no PTX code for newer GPUs: the images run on V100 (7.0) to H100 (9.0), but not on Blackwell GPUs (10.0 and newer). Tested on V100 and A100. On a Blackwell GPU, `wrapper.py` stops with `The GPU ... is not supported by the installed torch` (see [Troubleshooting](installation.md#troubleshooting)).

## Running them

The repo is mounted into the container, so inputs, run directories and outputs must lie inside the repo.

```bash
docker run --rm --gpus all --shm-size=8g -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:$PWD" -w "$PWD" \
    srassmann/dif:latest python wrapper.py --help
apptainer exec --nv -B "$PWD" --pwd "$PWD" dagobah.sif python wrapper.py --help
```

- **`-u "$(id -u):$(id -g)"`:** runs the container as you, so it can write where you can, and its files in the mounted repo belong to you.
- **`-e HOME=/tmp`:** with `-u`, your UID has no home directory in the image, so `HOME` is `/`. Predictions still work, but matplotlib warns at every start that `/.config/matplotlib` is not writable. `HOME=/tmp` avoids that.
- **`--shm-size=8g`:** see [installation.md](installation.md#containers).
- Apptainer runs as you and binds your home directory; it needs none of these.
- The Docker image prints the NVIDIA PyTorch container banner at every start. Runs of either image can leave `cufile.log` (NVIDIA cuFile notices, `running in compatible mode`) in the working directory; it is harmless and ignored by git.

## Keeping them working

As long as the published images are in use, the code in this repo must keep running in them: Python 3.10, torch 2.2, NumPy 1, xformers 0.0.24, and no packages beyond the list above (new code on the inference path uses the standard library, e.g. `lib/model_zoo.py`). Test changes in this stack as well as in the locked environment.

## Rebuilding them

The tag `publication-version` contains the `Dockerfile` and `requirements.txt` of the images. The `Dockerfile` creates a user from build arguments:

```bash
git worktree add ../yado-publication publication-version
cd ../yado-publication
docker build --build-arg UID="$(id -u)" --build-arg GID="$(id -g)" --build-arg USER="$(id -un)" -t yado-legacy .
apptainer build yado-legacy.sif docker-daemon:yado-legacy:latest
```

A rebuild is not identical to the published images: the `Dockerfile` clones the current `main` of MONAI GenerativeModels, `xformers` and `jsonargparse` are unpinned, and `requirements.txt` at the tag also pins `SimpleITK`. Compare the result with [legacy-images-freeze.txt](legacy-images-freeze.txt).
