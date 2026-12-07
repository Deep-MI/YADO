# xformers (optional)

All models of the model zoo set `use_flash_attention: true` in their `config.yml`. With [xformers](https://github.com/facebookresearch/xformers) installed, their attention layers use xformers' memory-efficient attention. Without it, they use their plain attention path with the same weights, and `wrapper.py` says so in one line:

```
Note: xformers is not installed, defaulting to plain attention (more GPU memory for large inputs; `uv sync --extra lowmem`), see docs/xformers.md
```

## Install

```bash
uv sync --extra lowmem    # also part of --extra train
```

The self-built image contains it, as do the published images (xformers 0.0.24, see [legacy.md](legacy.md)).

## What it changes

xformers 0.0.36 and its attention backend mslk 1.0.0 ship no GPU kernels of their own: xformers calls torch's attention kernels, FlashAttention-2 from compute capability 8.0 and the memory-efficient (cutlass) kernel on V100. Its result is bitwise identical to torch's `scaled_dot_product_attention`, and it is as fast (5.5 against 5.4 ms per attention call of a 0.8 mm model on an RTX 5070 Ti). On import, mslk logs `Need to compile C++ extensions to use all fmha features ... Memory-efficient attention won't be available`; that refers to its missing own kernels, not to the torch kernels it uses, and YADO hides the message.

Compared with the plain path, xformers saves GPU memory, the more the larger the model's input. The outputs agree up to rounding (at most 1 gray level of 255), and the run time hardly changes, because attention is a small part of a prediction. Peak GPU memory of a prediction with `--axial_only` (the same within 0.4 GiB on V100, A100 and RTX 5070 Ti):

| Model | Input size | xformers | plain attention |
|---|---|---|---|
| `oasis_t1w_1p0_u-ReN2N` (1.0 mm, Quickstart) | 224² | 4.1 GiB | 4.2 GiB |
| `hcp_t1w_0p8_u-ReN2N` (0.8 mm) | 288² | 6.0 GiB | 8.8 GiB |

## When to install it

- For the 0.8 mm models on GPUs with less than about 10 GiB.
- For training, where attention memory adds up over the batch (the `train` extra includes it).
- The 1.0 mm models and the diffusion (ReN) models work well either way.

To use the plain path although xformers is installed, override the config: `python wrapper.py --config plain.yml ...` with `plain.yml` containing `model: {unet: {use_flash_attention: false}}`.
