# MONAI and monai-generative

YADO's diffusion code (the renoising models, their schedulers, training and metric scripts) was written against [monai-generative](https://github.com/Project-MONAI/GenerativeModels) 0.2.3. MONAI 1.4 took that code over (`monai.networks.nets.DiffusionModelUNet`, `monai.networks.schedulers`, `monai.metrics`), and monai-generative is no longer developed. This repo still imports everything from monai-generative, because MONAI's versions differ in ways that change results or break old checkpoints, and because the published images (MONAI 1.3) do not have MONAI's versions at all.

The comparisons below are between monai-generative 0.2.3 and MONAI 1.6.0 in the locked environment (torch 2.10, NumPy 2.5, SciPy 1.18), using this repo's configurations.

## Where the repo uses monai-generative

| Name | Used in |
|---|---|
| `DiffusionModelUNet` | `lib/inference.py` (`Sr3InferenceModel`, `Sr3MultiViewInferenceModel`), `train/train_dm.py`, `denoise_baselines/bme_x.py` |
| `DDPMScheduler`, `DDIMScheduler`, `PNDMScheduler`, `NoiseSchedules` | `lib/utils/schedulers.py` (`scheduler_factory`, the `cosine_poly` schedule), `lib/inference.py` |
| `SSIMMetric` | `lib/inference.py`, training scripts, baselines, `metrics_2d.py`, `metrics_3d.py` |
| `MultiScaleSSIMMetric`, `FIDMetric`, `MMDMetric` | `metrics_2d.py`, `metrics_3d.py` |
| `compute_ssim_and_cs`, `_gaussian_kernel` | `metrics_3d.py`, `lib/custom_nets/gssim.py` |

The YADO denoiser itself (`lib/custom_nets/regression.py`, `wrapper.py`) uses none of these and runs without monai-generative, which is therefore part of the `train` extra ([installation.md](installation.md#local-install-with-uv)).

## Differences

| Component | MONAI 1.6 compared with monai-generative 0.2.3 | Consequence |
|---|---|---|
| `DiffusionModelUNet` | The parameter `num_channels` is called `channels`; new parameters `include_fc` and `use_combined_linear`. 88 of 320 weight names differ (the attention blocks: `attentions.*.to_k` becomes `attentions.*.attn.to_k`, `proj_attn` becomes `attn.out_proj`), so `load_state_dict` fails on old checkpoints. `load_old_state_dict()` converts them: with the DM default config, outputs are then identical (difference 0 in float32 on the CPU). `use_flash_attention` means torch's `scaled_dot_product_attention` instead of xformers. Attention needs `einops`, which only the `train` extra installs. | Configs need `channels`; checkpoints need `load_old_state_dict()`. |
| `DDPMScheduler`, `DDIMScheduler` | `set_timesteps(n)` spaces the steps differently when `n` is smaller than `num_train_timesteps`: for `n = 50` of 1000, MONAI uses 999, 979, 958, …, 20, 0, monai-generative 980, 960, 940, …, 20, 0. With `n = num_train_timesteps` (the DM default, 1000 steps) they agree. The `__init__` signatures differ. | DDIM/DDPM sampling with fewer inference steps gives different results. Our `DDIM` option `timestep_spacing: linspace` replaces `set_timesteps` and gives the same steps with both. |
| Built-in `cosine` schedule | MONAI computes the betas from the clipped ratio of the cosine curve and recomputes `alphas_cumprod` from them; monai-generative clips the alphas to 0.0001–0.9999. The first betas are 4.1e-5 (MONAI) against 1.0e-4; `alphas_cumprod` differs by up to 0.0016. `linear_beta`, `scaled_linear_beta`, `sigmoid_beta` and our `cosine_poly` (`lib/utils/monai_helper.py`) agree. | Models trained with `schedule: cosine` would sample differently; this repo's DM configs use `cosine_poly`. |
| `PNDMScheduler` | Same signature and timesteps; betas as above. | None beyond the `cosine` schedule. |
| `NoiseSchedules` | Each package has its own registry. | The `cosine_poly` schedule of `lib/utils/monai_helper.py` exists only on the registry it is registered on; schedulers and registry must come from the same package. |
| `SSIMMetric`, `MultiScaleSSIMMetric` | Identical values (difference 0 on random 3D volumes). | None. |
| `compute_ssim_and_cs` | `kernel_size` and `kernel_sigma` have no defaults and come before `data_range`. | Calls that rely on the defaults or on positional order break. |
| `_gaussian_kernel` | Same signature (private function). | None found. |
| `MMDMetric` | Different estimator: monai-generative uses means over all pairs (biased), MONAI the unbiased estimator that leaves out the diagonal; the argument `y_transform`/`y_pred_transform` is now `y_mapping`. On the same input, 0.0075 against −240.5. | MMD values are not comparable between the two. |
| `FIDMetric` | Fails in the locked environment in both packages: monai-generative uses `np.float_` (removed in NumPy 2), MONAI 1.6.0 passes `disp=` to `scipy.linalg.sqrtm`, which SciPy 1.18 no longer accepts. | FID in `metrics_2d.py`/`metrics_3d.py` only works with the published stack (NumPy 1, SciPy 1.11). |

## Packaging

- monai-generative 0.2.3 imports `monai.config.IgniteInfo`, which MONAI 1.6.1 removed; the locked environment therefore pins `monai<1.6.1` ([installation.md](installation.md#pinned-versions)).
- monai-generative imports SciPy (`generative.metrics`) without declaring it; the locked environment adds it.
- Importing `generative.networks.nets` prints `FutureWarning`s about `torch.cuda.amp.autocast` from monai-generative's own code with current torch; its schedulers and metrics import without warnings. It also imports xformers if installed.
- The published images contain MONAI 1.3, which has none of the modules above; code that must run there keeps importing them from monai-generative.

## Moving to MONAI later

Replacing monai-generative would mean: `channels` in the DM configs (or a mapping), `load_old_state_dict()` for all diffusion checkpoints, checking that sampling with fewer inference steps matches (or accepting MONAI's spacing), keeping the old betas for models trained with `schedule: cosine`, registering `cosine_poly` on MONAI's `NoiseSchedules`, adapting `compute_ssim_and_cs` calls, deciding on the MMD estimator, a working FID, and `einops` in the core dependencies. The published images would still need monai-generative.
