# YADO denoiser

[![Paper](https://img.shields.io/badge/Paper-ECCV%202026-blue)](https://srassmann.github.io/assets/files/2026_ECCV_YADO.pdf)
[![Video](https://img.shields.io/badge/Video-YouTube-red?logo=youtube)](https://www.youtube.com/watch?v=GEksuFJf2qw)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://srassmann.github.io/papers/yado/)


This is the official implementation of YADO, a denoiser for **real-world** brain MR images,
as described in the paper:
[Rethinking Real-World MRI Denoising: Learning from Physical Noise](https://srassmann.github.io/assets/files/2026_ECCV_YADO.pdf) (preprint, to be presented at ECCV 2026).

## Contributions

Our main contributions are: 
 1. We introduce, *physical* Noise2Noise (*pN2N*) training leveraing real pairs of acquisition for denoiser training. 
 2. We genenerlize pN2N to single-noisy datasets via generating pairs from a *re-noising* (ReN) diffusion model, introducing as *ReN2N*.
 3. We introduce guidance (g) from co-acquired contrasts to improve denoising performance.

YADO shows SOTA performance over 17 baselines in a comprehensive (14 test conditions, T1w/T2w/FLAIR, >650 participants) evaluation on real-world brain MR images.

![Paper main figure](resources/main_figure.png)

This code heavily builds on [YODA](github.com/Deep-MI/YODA) and uses the [MONAI](https://monai.io/) framework.

## Inference

### Installation
YADO runs on Linux x86_64 with an NVIDIA GPU (V100 or newer). See [docs/installation.md](docs/installation.md) for supported GPUs, pinned versions and details.

**Local install** with [uv](https://docs.astral.sh/uv/) (Python 3.10–3.13):
```bash
uv sync                          # inference
uv run python wrapper.py --help
```
Optional extras: `uv sync --extra registration` adds [`neuroreg`](https://github.com/Deep-MI/neuroreg) (`coreg`, `vol2vol`) for registering guidance images, `uv sync --extra train` adds the training packages; combine them in one command, e.g. `uv sync --extra train --extra registration`.

**Containers:** The [published Docker](https://hub.docker.com/r/srassmann/dif) and [Apptainer/Singularity](https://zenodo.org/records/19088324/files/dagobah.sif) images contain the older stack used for the paper and run on V100 to H100 GPUs, not on Blackwell; see [docs/legacy.md](docs/legacy.md) for their contents and commands.
The local install and a self-built image run on V100 to Blackwell. To build your own image (includes the `registration` extra): `docker build -t yado .` or `apptainer build yado.sif dockerfile:.` (Apptainer ≥ 1.5).
The repo is mounted into the container, so inputs and outputs must lie inside it:
```bash
docker run --rm --gpus all --shm-size=8g -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -w "$PWD" yado python wrapper.py --help
apptainer exec --nv -B "$PWD" --pwd "$PWD" yado.sif python wrapper.py --help
```

### Usage
Run single-subject denoising with the `wrapper.py` entrypoint (it will scale the input intensities and run prediction). It works from any directory; relative paths are relative to the current directory:

```bash
python wrapper.py \
  -r <MODEL_NAME or RUN_FOLDER> \
  --checkpoint ckpt/last.pth \
  -o /path/to/save/pred.nii.gz \
  /path/to/noisy.nii.gz /path/to/guidance_1.nii.gz /path/to/guidance_2.nii.gz \
  --mask /path/to/mask.nii.gz
```

Notes:
- `-r` takes a model name from the [model zoo](#model-zoo), e.g. `-r oasis_t1w_1p0_u-ReN2N`, or a run folder that contains `config.yml` and `ckpt/last.pth`. A model is downloaded to `output/<name>/` of the repo on first use (about 1.5 GB; the download needs about 3 GB free space there) and reused afterwards; `python wrapper.py --list-models` lists the names. Without `-r`, the wrapper asks for a model in a terminal.
- `--checkpoint` selects a different checkpoint, as a path relative to the run folder (default `ckpt/last.pth`) or an absolute path.
- Input order matters: for **YADO** it’s **(denoised sequence)** first, then guidance sequences **alphabetically** (must match `config.data.guidance_sequences`).
  - (if used), the `guidance` must be registered to the noisy target image (preferably with FreeSurfer's [`bbregister`](https://surfer.nmr.mgh.harvard.edu/fswiki/bbregister), 
  faster but experimental: [`neuroreg`](https://github.com/Deep-MI/neuroreg))
- `--mask` is optional; if omitted, the wrapper builds a dummy center mask based on `config.data.img_size`.
- `--fallback-flash-attention` runs the model without xformers, on the plain attention path with the same weights: for systems where xformers is missing or fails (see [troubleshooting](docs/installation.md#troubleshooting)). It needs about 3 GB more GPU memory (about 9 instead of 6 GB in our tests) and gives the same output up to rounding (at most 1 gray level of 255).
- `--config` takes a YAML file that overrides values of the run's `config.yml`; e.g. `model: {unet: {use_flash_attention: false}}` does the same as `--fallback-flash-attention`.

See also YODA for an exemplary, [easy-to-run single-command setup script](https://github.com/Deep-MI/YODA/blob/main/rs_example_end2end.sh) on the RS (using docker or apptainer/singularity). 

Note that YADO, per default, crops to the center/brain mask of the images and only outputs the predicted region.
Thus, the output might have a different shape than in the input, which is accounted for the nifti header (i.e. in reasonable viewers like Freeview the prediction will be at the right location).

Also, YADO is trained to run on any (**cubic** interpolated) image in arbitrary spaces. 
Thus, it makes sense to YADO denoise the images in the final space of interest (e.g. LIA conform for FreeSurfer/FastSurfer) to avoid additional interpolation steps after denoising.

## Model zoo

The weights are available at [zenodo](https://zenodo.org/record/21065203). `wrapper.py` downloads them by name (`-r <name>`, see [Usage](#usage)).

> **Model recommendation:** Choose by **contrast** first, then use the (best-)**matching resolution** available. Always use guided (`g-*`) models when corresponding co-acquired contrast is available and a high resolution.
> At test time prefer **ReN2N** over **pN2N** as we have consistently seen better generalization, unless your data matches the protocol of the respective training dataset.
>
> **Note:** Just try out it out! We were ourselves surprised to see how well YADO generalizes, e.g. on [Tumor data (incl contrast-enhances T1w)](https://srassmann.github.io/papers/yado/#ood).
> or when applying the [HCP-A (u-ReN2N; 3T ME-MPRAGE @ 0.8 mm) to 7T MP2RAGE @ 7T](https://srassmann.github.io/papers/yado/#ood).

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
    <a name="model_zoo"></a>

| Checkpoint       | Denoised  <br/>  Contrast | Resolution   | Training  <br/>  Dataset | Guidance <br/>  Contrast(s) | Comment   |
|------------------|--------------------|--------------|-------------------|---------------------|-----------|
| rs_t1w_0p8_ReN   | T1w                | 0.8 mm       | RS                | T2w                 | -         |
| rs_t1w_1p0_ReN   | T1w                | 1.0 mm       | RS                | T2w                 | -         |
| rs_t1w_1p0_uReN  | T1w                | 1.0 mm       | RS                | -                   | -         |
| rs_t2w_0p8_ReN   | T2w                | 0.8 mm       | RS                | T1w                 | -         |
| rs_flair_0p8_ReN | FLAIR              | 0.8 mm       | RS                | T1w,T2w             | -         |

</details>



## Training

### Denoiser (YADO)
Training uses the same general dataset-json + config-driven training setup as inference.
Install the training packages with `uv sync --extra train`.
```bash
uv run torchrun --nproc_per_node 8 train/train_yado.py -n <RUN_NAME> \
  <CONFIG.yml> --data.batch_size 6 --trainer.gradient_accumulation_steps 2  # more --args
```
The default config defining all options is provided in [`configs/regression/defaults.yml`](configs/regression/defaults.yml).

A conceptual dataset JSON (both training and batch inference) is provided in `[example_ds.json](configs/example_ds.json)`.
See [YODA](`github.com/deep-mi/yoda`) for details on (regular) batch inference. 


See [`bash/oasis_t1_gYADO.sh`](bash/oasis_t1_gYADO.sh), [`bash/hcp_t1_uYADO_ME-mprage.sh`](bash/hcp_t1_uYADO_ME-mprage.sh), ... for example training scripts.

Expected dataset JSON / keys (as in the script):
- `target_sequence: "t1_tar"`
- `guidance_sequences: ["t1_src", "t2"]`


### Renoiser (ReN)
Renoiser training is similar to the above, but with a different entrypoint and config:
```bash
uv run torchrun --nproc_per_node 8 train/train_dm.py -n <RUN_NAME> \
 <CONFIG.yml> --data.batch_size 6 --trainer.gradient_accumulation_steps 2
```
The default config defining all options is provided in [`configs/dm/defaults.yml`](configs/dm/defaults.yml).

See [`bash/rs_t1_renoising_dm.sh`](bash/rs_t1_renoising_dm.sh) for an example training script.

Inference can be parallelized via e.g. SLURM as demonstrated in [`bash/ReN_inference_oasis.sh`](bash/ReN_inference_oasis.sh).




## Citation

Main YADO paper:
```bibtex
@inproceedings{rassmann2026rethinking,
  title={{R}ethinking {R}eal-{W}orld {MRI} {D}enoising: {L}earning from {P}hysical {N}oise},
  author={Rassmann, Sebastian and K{\"u}gler, David and Brunheim, Sascha and Ehses Philipp and Reuter, Martin},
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
