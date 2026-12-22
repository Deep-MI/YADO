import argparse
import os
import json
import shutil
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

from omegaconf import OmegaConf
import tempfile

import numpy as np

# resolve the repo's packages relative to this file, not the working directory (also with python -P)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.preprocessing.conform import conform
from lib.model_zoo import OUTPUT, ensure_model, format_models, is_model_name, load_models

# usage:
# python wrapper.py -r </path/to/run> --checkpoint </path/to/specific/ckpt.pth> \
#     -o </path/to/save/predictions or .../prediction/filename.nii.gz> \
#     <input nii files>  --config </path/to/config.json (optional)> \
#     --mask </path/to/mask.nii.gz (optional)>

# NOTE: channel order matters, per convention target sequence is first, then guidance sequences (matching the respective config)

# assumption:
# run directory structure is as follows:
# ├── path/to/run       # set via -r/--run
# │   ├── config.yml    # has to exists here
# │   └── ckpt/last.pth # configurable via --checkpoint

parser = argparse.ArgumentParser(
    description="Wrapper for YODA (translation) / YADO (denoising) prediction"
)

parser.add_argument(
    "-r",
    "--run",
    type=str,
    help="Run directory (with config.yml and the checkpoint), or the name of a model from the model "
    "zoo (see --list-models), downloaded to output/<name>/ on first use. Without -r, a terminal "
    "asks for a model.",
)
parser.add_argument(
    "--list-models",
    action="store_true",
    help="List the models of the model zoo (README.md) and exit.",
)
parser.add_argument(
    "--checkpoint",
    type=str,
    default="ckpt/last.pth",
    help="Checkpoint file, relative to the run directory (default: ckpt/last.pth) or an absolute path.",
)
parser.add_argument(
    "-o",
    "--output",
    type=str,
    help="Path to save the predictions (either a directory or a specific file). Required.",
)
parser.add_argument(
    "input_files",
    nargs="*",
    help="Input NIfTI files for prediction (at least one). Note that the order matters (YODA: alphabetical (e.g. T1w,T2w), YADO: denoised sequence, then guidance alphabetically (e.g. T1w denoising could be input T1w,FLAIR,T2w)).",
)
parser.add_argument(
    "--mask",
    "-m",
    type=str,
    default=None,
    help="Path to a brain mask NIfTI file to apply to the predictions (optional). If no mask is provided, a dummy center mask is created to restrict the ROI to the model's img_size.",
)
parser.add_argument(
    "--config",
    type=str,
    default=None,
    help="Additional YAML to overwrite model defaults.",
)
parser.add_argument(
    "--axial_only",
    action="store_true",
    help="If set, only the axial slices will be predicted to speed prediction up.",
)
parser.add_argument(
    "--skull_strip",
    "-s",
    action="store_true",
    help="Apply brain mask to the denoiser input.",
)
parser.add_argument(
    "--device",
    choices=["auto", "cuda", "mps", "cpu"],
    default="auto",
    help="Predict on the NVIDIA GPU (cuda), the Apple GPU (mps, untested) or the CPU (cpu; minutes "
    "per volume, see docs/installation.md). Default auto: the first one available.",
)
parser.add_argument(
    "--crop", "-c", action="store_true", help="Crop to max input size of the model"
)
args = parser.parse_args()


def fail(message: str):
    """Exit with an error message, without a traceback (for problems of the system, not of the arguments)."""
    sys.exit(f"{parser.prog}: error: {message}")


@lru_cache
def models():
    """The model zoo list from README.md, loaded on first use: a broken table only matters if it is used."""
    try:
        return load_models()
    except ValueError as error:
        fail(str(error))


def choose_model() -> str:
    """Ask in the terminal which model of the zoo to use."""
    names = list(models())
    print("No -r given. Models of the model zoo (downloaded to output/<name>/ on first use):", file=sys.stderr)
    header, *rows = format_models(models()).splitlines()
    print("\n".join([f"   {header}", *(f"{i:3}{row}" for i, row in enumerate(rows, 1))]), file=sys.stderr)
    while True:
        try:
            answer = input("Model (number or name): ").strip()
        except EOFError:
            fail("no model chosen")
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        if answer in names:
            return answer
        print(f"{answer!r} is neither a number from 1 to {len(names)} nor a model name.", file=sys.stderr)


if args.list_models:
    print(format_models(models()))
    sys.exit(0)
missing = [what for what, given in [("-o/--output", args.output), ("input_files", args.input_files)] if not given]
if missing:
    parser.error(f"the following arguments are required: {', '.join(missing)}")
if args.run is None:
    if not sys.stdin.isatty():
        parser.error("-r is required: a run directory or a model name:\n" + format_models(models()))
    args.run = choose_model()


def check_run():
    """config.yml and the checkpoint must exist in the run directory; returns the checkpoint path."""
    if not os.path.isfile(os.path.join(args.run, "config.yml")):
        parser.error(f"-r {args.run}: no config.yml in this run directory")
    # relative to the run directory; an absolute path is used as is
    path = os.path.abspath(os.path.join(args.run, args.checkpoint))
    if not os.path.isfile(path):
        parser.error(f"--checkpoint {args.checkpoint}: {path} not found")
    return path


# check everything that can be checked before the slow steps (download, conforming, loading the model)
# -r: an existing directory, else output/<name> of the repo, else a model of the zoo (download below)
download = None
if not os.path.isdir(args.run):
    parent, name = os.path.split(os.path.normpath(args.run))
    if parent in ("", "output") and (OUTPUT / name).is_dir():
        args.run = str(OUTPUT / name)
    elif (download := is_model_name(args.run, models())) is None:
        parser.error(
            f"-r {args.run}: neither a run directory nor a model name (see --list-models)"
        )
ckpt_path = None if download else check_run()
for path in [*args.input_files, *([args.mask] if args.mask else []), *([args.config] if args.config else [])]:
    if not os.path.isfile(path):
        parser.error(f"{path} not found")

import torch  # only now: the argument errors above come without torch's import time

from lib.utils.gpu import check_gpu_supported

if args.device == "auto":
    if torch.cuda.is_available():
        args.device = "cuda"
    elif torch.backends.mps.is_available():
        args.device = "mps"
    else:
        args.device = "cpu"
        print(
            "Note: no GPU available (CUDA or Apple MPS), predicting on the CPU; this takes minutes per "
            "volume (--axial_only is about 3 times faster), see docs/installation.md.",
            file=sys.stderr,
        )
elif args.device == "cuda" and not torch.cuda.is_available():
    fail(
        "no CUDA GPU available (torch.cuda.is_available() is False); see docs/installation.md. "
        "--device cpu predicts on the CPU (slow)."
    )
elif args.device == "mps" and not torch.backends.mps.is_available():
    fail("no Apple GPU available (torch.backends.mps.is_available() is False); see docs/installation.md.")
if args.device == "cuda":
    try:
        check_gpu_supported()
    except RuntimeError as error:
        fail(f"{error} Or predict on the CPU with --device cpu (slow).")

if download:
    try:
        args.run = str(ensure_model(download, models()))
    except KeyboardInterrupt:
        fail(f"download of {download} aborted; nothing was kept")
    except (OSError, RuntimeError, zipfile.BadZipFile) as error:  # URLError is an OSError
        fail(f"download of {download} failed: {error}")
    ckpt_path = check_run()

config = OmegaConf.load(os.path.join(args.run, "config.yml"))
if args.config:
    config = OmegaConf.merge(config, OmegaConf.load(args.config))

input_seqs = config.data.guidance_sequences
if not (
    len(args.input_files) == len(input_seqs)
    or config.trainer.alternate_target == "aggregate_echos"
):
    parser.error(
        f"{len(args.input_files)} input file(s) given, but the model expects {len(input_seqs)}: "
        f"{', '.join(input_seqs)} (in this order)."
    )

if not args.output.endswith(".nii.gz"):
    args.output = os.path.join(args.output, "pred.nii.gz")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

# conform
tmp = tempfile.mkdtemp()


def _copy_outputs(subject_dir: str, output_path: str) -> str:
    """Copy prediction NIfTI(s) from a subject folder to `output_path`.

    If output_path ends with .nii.gz: copy one best-effort file there.
    Otherwise: treat it as a directory and copy all pred*.nii.gz to it.
    """

    if not os.path.isdir(subject_dir):
        raise FileNotFoundError(f"Expected subject output dir not found: {subject_dir}")

    preds = sorted(
        f
        for f in os.listdir(subject_dir)
        if f.endswith(".nii.gz") and (f == "pred.nii.gz" or f.startswith("pred_"))
    )
    if not preds:
        # fall back to any pred*.nii.gz
        preds = sorted(
            f
            for f in os.listdir(subject_dir)
            if f.endswith(".nii.gz") and f.startswith("pred")
        )

    if not preds:
        raise FileNotFoundError(
            f"No prediction NIfTI found in {subject_dir}. Found: {sorted(os.listdir(subject_dir))}"
        )

    if output_path.endswith(".nii.gz"):
        preferred = "pred.nii.gz" if "pred.nii.gz" in preds else preds[0]
        shutil.copy2(os.path.join(subject_dir, preferred), output_path)
        return output_path

    os.makedirs(output_path, exist_ok=True)
    primary = ""
    for f in preds:
        dst = os.path.join(output_path, f)
        shutil.copy2(os.path.join(subject_dir, f), dst)
        if not primary:
            primary = dst
    return primary


def _create_dummy_center_mask(
    reference_nii: str, out_path: str, spatial_size_dhw
) -> str:
    """Create a dummy mask with ones in the central region, else zeros.

    spatial_size_dhw is (D, H, W) foreground extent (WITHOUT margin).

    Behavior:
      - H/W are centered.
      - D (superior/inferior) is placed at the *uppermost/superior* end of the volume.
        Depending on orientation, this may correspond to either the start (0) or end (-1)
        of the depth axis. We place it at the high-index end to match common datasets where
        the head is at the max index.
    """

    import nibabel as nib

    ref = nib.load(reference_nii)
    data_shape = ref.shape
    if len(data_shape) != 3:
        if len(data_shape) == 4 and data_shape[-1] == 1:
            data_shape = data_shape[:3]
        else:
            raise ValueError(
                f"Expected 3D NIfTI reference for dummy mask, got shape {ref.shape}"
            )

    x, y, z = data_shape
    d_t, h_t, w_t = (
        int(spatial_size_dhw[0]),
        int(spatial_size_dhw[1]),
        int(spatial_size_dhw[2]),
    )

    # H/W centered
    start_h = max((x - h_t) // 2, 0)
    start_w = max((y - w_t) // 2, 0)

    # D placed at high-index end (keep head, drop neck)
    d_t = min(d_t, z)
    start_d = max(z - d_t - 10, 0)

    end_h = min(start_h + h_t, x)
    end_w = min(start_w + w_t, y)
    end_d = z - 10

    mask = np.zeros((x, y, z), dtype=np.uint8)
    mask[start_h:end_h, start_w:end_w, start_d:end_d] = 1

    out = nib.Nifti1Image(mask, ref.affine, ref.header)
    out.set_data_dtype(np.uint8)
    nib.save(out, out_path)
    return out_path


try:
    conformed_paths = []
    for i, input_file in enumerate(args.input_files):
        conformed_path = os.path.join(tmp, os.path.basename(input_file))
        conform(input_file, conformed_path, dry_run=False)
        conformed_paths.append(conformed_path)

    # create dummy MONAI Dataset JSON
    ds = {"subject_ID": "Dummy"}
    for seq, input_file in zip(input_seqs, args.input_files):
        ds[seq] = os.path.join(tmp, os.path.basename(input_file))

    if args.mask:
        ds["mask"] = args.mask
    else:
        img_size = getattr(config.data, "img_size", None)
        if img_size is None or len(img_size) < 2:
            raise ValueError(
                "No --mask provided and config.data.img_size is missing/invalid; can't build dummy mask."
            )

        # crop_to_brain_margin is 3D (D, H, W) in the SPL-oriented space.
        # For the dummy center mask, we assume/require an isotropic margin (same across axes),
        # and construct a *cube* ROI of side (cube_side - 2*margin) so that after CropForegroundd
        # adds +/- margin, the effective crop fits the model's expected img_size.
        margin = getattr(config.data, "crop_to_brain_margin", None)
        if margin is None:
            m = 0
        else:
            try:
                m_d, m_h, m_w = int(margin[0]), int(margin[1]), int(margin[2])
                if not (m_d == m_h == m_w):
                    raise ValueError(
                        f"Dummy mask requires isotropic crop_to_brain_margin, got {tuple(margin)}"
                    )
                m = m_d
            except Exception as e:
                raise ValueError(
                    f"Invalid crop_to_brain_margin={margin!r} for dummy mask creation"
                ) from e

        cube_side = int(min(img_size[0], img_size[1]))
        fg_cube = max(cube_side - 2 * m, 1)

        dummy_mask_path = os.path.join(tmp, "dummy_center_mask.nii.gz")
        ds["mask"] = _create_dummy_center_mask(
            reference_nii=conformed_paths[0],
            out_path=dummy_mask_path,
            spatial_size_dhw=(fg_cube, fg_cube, fg_cube),
        )

    jason = {"training": [], "validation": [ds]}
    with open(os.path.join(tmp, "dataset.json"), "w") as f:
        json.dump(jason, f)

    config.data.dataset = os.path.join(tmp, "dataset.json")
    config.data.data_dir = ""
    # For inference, we don't require ground-truth targets.
    config.data.target_sequence = ""
    config.data.skull_strip = args.skull_strip

    # Keep mask-based ROI cropping enabled (dummy mask is provided if real mask is absent).

    # run prediction
    out_root = os.path.join(tmp, "out")
    os.makedirs(out_root, exist_ok=True)

    # user-facing output
    output_is_file = args.output.endswith(".nii.gz")
    output_dir = os.path.dirname(args.output) if output_is_file else args.output
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    from predict.predict_yado import main as reg_main

    reg_main(
        args.run,
        out_root,
        ckpt_path,
        config.copy(),
        subject_indices=[0],
        check_if_exists=False,
        view_agg=(not args.axial_only),
        crop=args.crop,
        verbose=False,
        device=args.device,
    )

    # reg_predict saves: <out_root>/<subject_ID>/*.nii.gz
    _copy_outputs(os.path.join(out_root, "Dummy"), args.output)

finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"Prediction complete! Saved to {args.output}")
# citation
print(
    f"""\n
    If you use YADO in your research, please cite:
    Rassmann, S., Kügler, D., Brunheim S., Ehses P. & Reuter, M. (2026). 
    Rethinking Real-World MRI Denoising: Learning from Physical Noise.
    ECCV 2026
    """
)
