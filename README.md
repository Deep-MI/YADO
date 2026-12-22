# YADO denoiser

[![Paper](https://img.shields.io/badge/Paper-ECCV%202026-blue)](https://srassmann.github.io/assets/files/2026_ECCV_YADO.pdf)
[![Video](https://img.shields.io/badge/Video-YouTube-red?logo=youtube)](https://www.youtube.com/watch?v=GEksuFJf2qw)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://srassmann.github.io/papers/yado/)


This is the official implementation of YADO (*You Accurately Denoise real Observations*), a denoiser for **real-world** brain MR images, as described in the paper:
[Rethinking Real-World MRI Denoising: Learning from Physical Noise](https://srassmann.github.io/assets/files/2026_ECCV_YADO.pdf) (ECCV 2026).

## Contributions

Our main contributions are:
 1. We introduce *physical* Noise2Noise (*pN2N*) training, leveraging real pairs of acquisitions for denoiser training.
 2. We generalize pN2N to single-noisy datasets by generating pairs with a *re-noising* (ReN) diffusion model, introducing *Renoise2Noise* (*ReN2N*) training.
 3. We introduce *guidance* (g) from co-acquired contrasts to improve denoising performance.

YADO shows SOTA performance over 17 baselines in a comprehensive (14 test conditions, T1w/T2w/FLAIR, >650 participants) evaluation on real-world brain MR images.

![Paper main figure](resources/main_figure.png)

This code heavily builds on [YODA](https://github.com/Deep-MI/YODA) and uses the [MONAI](https://monai.io/) framework.

## Inference

### Quickstart

Assuming [uv](https://docs.astral.sh/uv/) to be installed, clone of the repository and run:

```bash
uv sync
mkdir -p data
# download an example T1w image from OpenNeuro (ds005752, subject ON00400, session 01)
curl -L -o data/sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz \
  "https://openneuro.org/crn/datasets/ds005752/snapshots/2.1.0/files/sub-ON00400:ses-01:anat:sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz"
# replace the input with your own T1w image if you have one
uv run python wrapper.py -r oasis_t1w_1p0_u-ReN2N -o output/quickstart/ data/sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz
```

The first run downloads the model (about 1.5 GB) to `output/oasis_t1w_1p0_u-ReN2N/`; the prediction itself took about 40 s on an RTX 5070 Ti. The result, `output/quickstart/pred.nii.gz`, is the denoised T1w, cropped to coarse outline of the brain (here 224 × 224 × 208 voxels).
Its shape therefore differs from the input, but the header accounts for this, i.e. decent viewers (e.g. Freeview) will place it correctly.

With a container instead of `uv`, the last step becomes:

```bash
docker run --rm --gpus all --shm-size=8g -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -w "$PWD" yado \
  python wrapper.py -r oasis_t1w_1p0_u-ReN2N -o output/quickstart/ data/sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz
apptainer exec --nv -B "$PWD" --pwd "$PWD" yado.sif \
  python wrapper.py -r oasis_t1w_1p0_u-ReN2N -o output/quickstart/ data/sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz
```
Note that inputs and outputs must lie inside the repo, see [Installation](#installation).

For the published images, use `srassmann/dif:latest` with `-e HOME=/tmp`, or `dagobah.sif` ([docs/legacy.md](docs/legacy.md)).

The sample is subject ON00400 of the NIMH Healthy Research Volunteer Dataset ([OpenNeuro ds005752](https://openneuro.org/datasets/ds005752/versions/2.1.0), CC0): [Nugent et al. (2022), *Scientific Data* 9:518](https://doi.org/10.1038/s41597-022-01623-9).

### Guided Denoising

Guided models (`g-*`) also take co-acquired contrasts, which must be registered to the image to denoise. Here, the T2w of the same session guides the T1w denoising with `oasis_t1w_1p0_g-ReN2N`:

```bash
curl -L -o data/sub-ON00400_ses-01_acq-CUBE_T2w.nii.gz \
  "https://openneuro.org/crn/datasets/ds005752/snapshots/2.1.0/files/sub-ON00400:ses-01:anat:sub-ON00400_ses-01_acq-CUBE_T2w.nii.gz"
uv sync --extra registration
uv run coreg --mov data/sub-ON00400_ses-01_acq-CUBE_T2w.nii.gz --ref data/sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz \
  --out data/T2w_to_T1w.lta
uv run vol2vol --mov data/sub-ON00400_ses-01_acq-CUBE_T2w.nii.gz --lta data/T2w_to_T1w.lta \
  --ref data/sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz --out data/sub-ON00400_ses-01_space-T1w_T2w.nii.gz --cubic
uv run python wrapper.py -r oasis_t1w_1p0_g-ReN2N -o output/guided/ \
  data/sub-ON00400_ses-01_acq-MPRAGE_T1w.nii.gz data/sub-ON00400_ses-01_space-T1w_T2w.nii.gz
```

- Input order: the image to denoise first, then the guidance images in the order of the model's `config.data.guidance_sequences` (here `t1_src`, `t2`), as listed in the *Guidance Contrast(s)* column of the [model zoo](#model-zoo) (or `--list-models`).
- `coreg` (rigid registration, about 20 s on the CPU) and `vol2vol` (reslicing with cubic interpolation) come from [`neuroreg`](https://github.com/Deep-MI/neuroreg), in the `registration` extra. The self-built image contains them; with a published image, run the registration with the local install.

Note: to unleash the full accuracy under guidance, use FreeSurfer's [`bbregister`](https://surfer.nmr.mgh.harvard.edu/fswiki/bbregister).
Yet, as a boundary-based registration, it needs the white-matter surfaces of a full FreeSurfer/FastSurfer run.
`coreg` is intensity-based (NMI, like FreeSurfer's `mri_coreg`), thus works directly on the raw images and is therefore much faster.

### 7T Denoising

Although trained on 3T, YADO works well on 7T out-of-the-box.
To process 7T images, use the 0.8 mm HCP u-ReN2N model with the provided [config](configs/7T_352.yml), which allows for larger matrix sizes:

```bash
uv run python wrapper.py -r hcp_t1w_0p8_u-ReN2N --config configs/7T_352.yml -o output/7T/ <T1w image>
```

For MP2RAGE images, also skull-strip the input with `--skull_strip --mask <brain mask>`.

### Installation
YADO runs on Linux x86_64 with an NVIDIA GPU (V100 or newer), or much slower on the CPU; untested: Apple GPUs on macOS and AMD GPUs (ROCm). See [docs/installation.md](docs/installation.md) for supported GPUs, other devices, pinned versions and details.

**Local install** with [uv](https://docs.astral.sh/uv/) (Python 3.10–3.13):
```bash
uv sync                          # inference
uv run python wrapper.py --help
```
Optional extras (combine them in one command, e.g. `uv sync --extra lowmem --extra registration`):
- `lowmem` adds xformers, which lowers the GPU memory (about 6 instead of 9 GiB for 0.8 mm models; [docs/xformers.md](docs/xformers.md)).
- `registration` adds [`neuroreg`](https://github.com/Deep-MI/neuroreg) (`coreg`, `vol2vol`) for registering guidance images.
- `train` adds the training packages (including xformers).

**Containers:** The [published Docker](https://hub.docker.com/r/srassmann/dif) and [Apptainer/Singularity](https://zenodo.org/records/19088324/files/dagobah.sif) images contain the older stack used for the paper and run on V100 to H100 GPUs, not on Blackwell; see [docs/legacy.md](docs/legacy.md) for their contents and commands.
The local install and a self-built image run on V100 to Blackwell. To build your own image (includes the `registration` extra): `docker build -t yado .` or `apptainer build yado.sif dockerfile:.` (Apptainer ≥ 1.5).
The repo is mounted into the container, so inputs and outputs must lie inside it:
```bash
docker run --rm --gpus all --shm-size=8g -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -w "$PWD" yado python wrapper.py --help
apptainer exec --nv -B "$PWD" --pwd "$PWD" yado.sif python wrapper.py --help
```

### Usage

`wrapper.py` denoises one subject: it scales the input intensities to 0–255 (robust range), predicts on the image's own voxel grid (no resampling), and writes the result. 
It works from any directory; relative paths are relative to the current directory.

```bash
python wrapper.py -r <MODEL_NAME or RUN_FOLDER> -o <OUTPUT_FOLDER or FILE.nii.gz> \
  <image to denoise> [<guidance image> ...] [options]
```

| Option | Meaning |
|---|---|
| `-r` | A model name from the [model zoo](#model-zoo), e.g. `oasis_t1w_1p0_u-ReN2N`, or a run folder with `config.yml` and `ckpt/last.pth`. A model is downloaded to `output/<name>/` of the repo on first use (about 1.5 GB; the download needs about 3 GB free space there) and reused afterwards. `--list-models` lists the names; without `-r`, the wrapper asks in a terminal. |
| `-o` | A folder (the result is `pred.nii.gz` in it) or a file name ending in `.nii.gz`. |
| inputs | The image to denoise first, then the guidance images in the order of the model's `config.data.guidance_sequences`. Guidance images must be registered to the image to denoise (see [Guided Denoising](#guided-denoising)). |
| `--mask` | A brain mask on the grid of the image to denoise. The prediction covers the mask's bounding box plus a margin (10 voxels). Without a mask, it covers a region of the model's input size (`config.data.img_size`, e.g. 224³), centered in-plane and placed at the top of the volume to keep the head and drop the neck. |
| `--skull_strip` | Also set the image outside the mask to background before denoising. |
| `--crop` | Cut the region down to the model's input size (`img_size`³) when the mask region is larger; the crop position is chosen at random. |
| `--axial_only` | Predict along axial slices only (on the Quickstart sample 25 instead of 40 s); by default, the predictions along axial, coronal and sagittal slices are averaged. |
| `--device` | `cuda` (NVIDIA GPU), `mps` (Apple GPU) or `cpu`; the default `auto` takes the first one available (the CPU is much slower; [other devices](docs/installation.md#other-devices)). |
| `--checkpoint` | A different checkpoint, relative to the run folder (default `ckpt/last.pth`) or absolute. |
| `--config` | A YAML file that overrides values of the run's `config.yml`; e.g. `model: {unet: {use_flash_attention: false}}` uses the plain attention path even with xformers installed ([docs/xformers.md](docs/xformers.md)). |

YADO can denoise any (**cubic** interpolated) image in arbitrary spaces, so input the images in the final space of interest (e.g. LIA conform for FreeSurfer/FastSurfer) to avoid additional interpolation steps after denoising.

### Batch inference

[`predict/predict_yado.py`](predict/predict_yado.py) denoises all subjects listed under `"validation"` in a dataset JSON (see [`configs/example_ds.json`](configs/example_ds.json)) while loading the model only once.
Unlike `wrapper.py`, it neither downloads models nor scales the input intensities, and it needs a mask for each subject:

```bash
# scale the intensities to 0-255: <RAW_DIR>/<subject>/T1.nii.gz -> <DATA_DIR>/<subject>/T1.nii.gz
uv run python scripts/preprocessing/conform.py -i <RAW_DIR> -o <DATA_DIR> --seqs T1.nii.gz
# run from the repo root; the model must exist in output/<MODEL_NAME>/ (or output/reg/<MODEL_NAME>/ if you trained it)
uv run python predict/predict_yado.py configs/null_target.yml --view_agg \
  -r <MODEL_NAME> -dj <DATASET.json> -dd <DATA_DIR>
```

The predictions are saved to `output/<MODEL_NAME>/inference/<subject_ID>/pred.nii.gz`. Use `--start` and `--end` to split the subjects over several jobs.

## Model zoo

The weights are available at [Zenodo](https://zenodo.org/record/21065203). `wrapper.py` downloads the denoisers by name (`-r <name>`, see [Usage](#usage)).

> **Model recommendation:** Choose by **contrast** first, then use the (best-)**matching resolution** available. Always use guided (`g-*`) models when the corresponding co-acquired contrast is available at a high resolution.
> At test time prefer **ReN2N** over **pN2N** as we have consistently seen better generalization, unless your data matches the protocol of the respective training dataset.
>
> **Note:** Just try it out! We were ourselves surprised to see how well YADO generalizes, e.g. on [tumor data (incl. contrast-enhanced T1w)](https://srassmann.github.io/papers/yado/#ood)
> or when applying the [HCP-A model (u-ReN2N; 3T ME-MPRAGE @ 0.8 mm) to 7T MP2RAGE](https://srassmann.github.io/papers/yado/#ood).

<details>
  <summary> YADO denoiser model zoo </summary>
    <a name="model_zoo"></a>

<!-- wrapper.py reads this table as its model list (-r <name>, --list-models). Rules for editing it: docs/model-zoo.md -->
<!-- model-zoo:begin -->
| Checkpoint | Denoised <br/> Contrast | Resolution | Training <br/> Dataset | Guidance <br/> Contrast(s) | Comment | MD5 |
|---|---|---|---|---|---|---|
| [oasis_t1w_1p0_g-pN2N](https://zenodo.org/records/21065203/files/oasis_t1w_1p0_g-pN2N.zip) | T1w | 1.0 mm | OASIS-3 | T2w | - | e590a69786ec3dcdd4eaf9b4fcce33cc |
| [oasis_t1w_1p0_u-pN2N](https://zenodo.org/records/21065203/files/oasis_t1w_1p0_u-pN2N.zip) | T1w | 1.0 mm | OASIS-3 | - | - | 19e01aff864a5ed5286e7c438ce759f7 |
| [oasis_t1w_1p0_g-ReN2N](https://zenodo.org/records/21065203/files/oasis_t1w_1p0_g-ReN2N.zip) | T1w | 1.0 mm | OASIS-3 (ReN) | T2w | - | e66a3c44a979a26d8cda6b76edff6241 |
| [oasis_t1w_1p0_u-ReN2N](https://zenodo.org/records/21065203/files/oasis_t1w_1p0_u-ReN2N.zip) | T1w | 1.0 mm | OASIS-3 (ReN) | - | - | 2cff99d1cf3623506a0f4997e8d68ce2 |
| [hcp_t1w_0p8_g-pN2N](https://zenodo.org/records/21065203/files/hcp_t1w_0p8_g-pN2N.zip) | T1w | 0.8 mm | HCP-A | T2w | - | bda4e845ba1a80d7e30b4fa56af43618 |
| [hcp_t1w_0p8_u-pN2N](https://zenodo.org/records/21065203/files/hcp_t1w_0p8_u-pN2N.zip) | T1w | 0.8 mm | HCP-A | - | - | d54b234dcd46c8c1e743da4d950a502a |
| [hcp_t1w_0p8_g-ReN2N](https://zenodo.org/records/21065203/files/hcp_t1w_0p8_g-ReN2N.zip) | T1w | 0.8 mm | HCP-A (ReN) | T2w | - | 0adff3fa83d729502d343f52532b6262 |
| [hcp_t1w_0p8_u-ReN2N](https://zenodo.org/records/21065203/files/hcp_t1w_0p8_u-ReN2N.zip) | T1w | 0.8 mm | HCP-A (ReN) | - | - | c28f0b33375df1aab4c7af726aa03d75 |
| [rs_t2w_0p8_g-pN2N](https://zenodo.org/records/21065203/files/rs_t2w_0p8_g-pN2N.zip) | T2w | 0.8 mm | RS | T1w | - | d653f2a6634b3edce2816a04f032f6ac |
| [rs_t2w_0p8_u-pN2N](https://zenodo.org/records/21065203/files/rs_t2w_0p8_u-pN2N.zip) | T2w | 0.8 mm | RS | - | - | 60068fbfc3fb36250afc1879373e2777 |
| [rs_t2w_0p8_g-ReN2N](https://zenodo.org/records/21065203/files/rs_t2w_0p8_g-ReN2N.zip) | T2w | 0.8 mm | RS (ReN) | T1w | - | 330a672ff7ad1f013949dbb0c89b244b |
| [rs_t2w_0p8_g-ReN2N+unpaired](https://zenodo.org/records/21065203/files/rs_t2w_0p8_g-ReN2N%2Bunpaired.zip) | T2w | 0.8 mm | RS (ReN) | T1w | 300 additional <br/> ReN images | f202ec3ade9e1115fee497a9d091e94f |
| [rs_t2w_0p8_u-ReN2N](https://zenodo.org/records/21065203/files/rs_t2w_0p8_u-ReN2N.zip) | T2w | 0.8 mm | RS (ReN) | - | - | 667a1ed882f9cd16710003af1aa10a6b |
| [rs_flair_0p8_g-pN2N](https://zenodo.org/records/21065203/files/rs_flair_0p8_g-pN2N.zip) | FLAIR | 0.8 mm | RS | T1w,T2w | - | fd301bdcafd0c531df3aba3b7964aacf |
| [rs_flair_0p8_u-pN2N](https://zenodo.org/records/21065203/files/rs_flair_0p8_u-pN2N.zip) | FLAIR | 0.8 mm | RS | - | - | 567fa2979ff8d2793e98581daf5c59fe |
| [rs_flair_0p8_g-ReN2N](https://zenodo.org/records/21065203/files/rs_flair_0p8_g-ReN2N.zip) | FLAIR | 0.8 mm | RS (ReN) | T1w,T2w | - | 06b0128d676127d2246e4aa9c60c6da9 |
| [rs_flair_0p8_u-ReN2N](https://zenodo.org/records/21065203/files/rs_flair_0p8_u-ReN2N.zip) | FLAIR | 0.8 mm | RS (ReN) | - | - | 9f33b1de60a9f6bf2faa0cde87363817 |
<!-- model-zoo:end -->

</details>

<details>
  <summary> YODA Renoiser (ReN) model zoo </summary>

These models are not available in `wrapper.py`. Unpack them to `output/` and use [`predict/predict_DM_25d.py`](predict/predict_DM_25d.py), see [Renoiser](#renoiser-ren).

| Checkpoint | Denoised <br/> Contrast | Resolution | Training <br/> Dataset | Guidance <br/> Contrast(s) |
|---|---|---|---|---|
| [rs_t1w_0p8_ReN](https://zenodo.org/records/21065203/files/rs_t1w_0p8_ReN.zip) | T1w | 0.8 mm | RS | T2w |
| [rs_t1w_1p0_ReN](https://zenodo.org/records/21065203/files/rs_t1w_1p0_ReN.zip) | T1w | 1.0 mm | RS | T2w |
| [rs_t1w_1p0_uReN](https://zenodo.org/records/21065203/files/rs_t1w_1p0_uReN.zip) | T1w | 1.0 mm | RS | - |
| [rs_t2w_0p8_ReN](https://zenodo.org/records/21065203/files/rs_t2w_0p8_ReN.zip) | T2w | 0.8 mm | RS | T1w |
| [rs_flair_0p8_ReN](https://zenodo.org/records/21065203/files/rs_flair_0p8_ReN.zip) | FLAIR | 0.8 mm | RS | T1w,T2w |

</details>

## Training

Install the training packages with `uv sync --extra train` and run the commands from the repo root.

### Denoiser (YADO)

```bash
uv run torchrun --nproc_per_node 8 train/train_yado.py -n <RUN_NAME> \
  <CONFIG.yml> --data.batch_size 6 --trainer.gradient_accumulation_steps 2  # more --args
```

- **Config:** all options and their defaults are in [`configs/regression/defaults.yml`](configs/regression/defaults.yml).
- **Dataset JSON:** [`configs/example_ds.json`](configs/example_ds.json) shows the format. The keys must match the config, e.g. `target_sequence: "t1_tar"` and `guidance_sequences: ["t1_src", "t2"]`.
- **Example scripts:** [`bash/oasis_t1_gYADO.sh`](bash/oasis_t1_gYADO.sh) (guided) and [`bash/hcp_t1_uYADO_ME-mprage.sh`](bash/hcp_t1_uYADO_ME-mprage.sh) (unguided, multi-echo MPRAGE).

### Renoiser (ReN)

Renoiser training is similar to the above, but with a different entrypoint and [default config](configs/dm/defaults.yml):

```bash
uv run torchrun --nproc_per_node 8 train/train_dm.py -n <RUN_NAME> \
  <CONFIG.yml> --data.batch_size 6 --trainer.gradient_accumulation_steps 2
```

See [`bash/rs_t1_renoising_dm.sh`](bash/rs_t1_renoising_dm.sh) for an example training script.
Inference can be parallelized via e.g. SLURM as demonstrated in [`bash/ReN_inference_oasis.sh`](bash/ReN_inference_oasis.sh).

## Citation

Main YADO paper:
```bibtex
@inproceedings{rassmann2026rethinking,
  title={{R}ethinking {R}eal-{W}orld {MRI} {D}enoising: {L}earning from {P}hysical {N}oise},
  author={Rassmann, Sebastian and K{\"u}gler, David and Brunheim, Sascha and Ehses, Philipp and Reuter, Martin},
  booktitle={ECCV},
  year={2026}
}
```


YODA paper:
```bibtex
@article{rassmann2026regression,
  title={Regression is all you need for {M}edical {I}mage {T}ranslation},
  author={Rassmann, Sebastian and K{\"u}gler, David and Ewert, Christian and Reuter, Martin},
  journal={IEEE Transactions on Medical Imaging},
  year={2026},
  publisher={IEEE}
}
```
