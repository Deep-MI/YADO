"""Compare predictions with reference predictions inside a brain mask.

Predictions are cropped, so prediction, reference and mask can differ in shape, offset and axis order.
Both images are therefore looked up at the world positions of the mask voxels, without interpolation.
"""

import argparse

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

MAX_OFFSET = 0.1  # voxels; above this, the image is not on the grid of the mask


def mask_points(path):
    """World coordinates of the mask voxels (> 0)."""
    mask = nib.load(path)
    points = apply_affine(mask.affine, np.argwhere(np.asarray(mask.dataobj) > 0))
    if not len(points):
        raise ValueError(f"{path} is empty")
    return points


def values_at(path, points):
    """Values of the image at the world coordinates `points`, and which of the points it covers."""
    img = nib.load(path)
    exact = apply_affine(np.linalg.inv(img.affine), points)
    index = np.rint(exact).astype(int)
    offset = np.abs(exact - index).max()
    if offset > MAX_OFFSET:
        raise ValueError(f"{path} is not on the voxel grid of the mask (off by up to {offset:.2f} voxels)")
    covered = ((index >= 0) & (index < img.shape)).all(axis=1)
    values = np.zeros(len(points))
    values[covered] = np.asarray(img.dataobj)[tuple(index[covered].T)]
    return values, covered


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pair",
        nargs=4,
        action="append",
        required=True,
        metavar=("LABEL", "PRED", "REF", "MASK"),
        help="Prediction, its reference and the brain mask (voxels > 0); repeat for more pairs.",
    )
    args = parser.parse_args()

    print("Absolute error in gray levels (0-255) inside the brain mask")
    width = max(len(label) for label, *_ in args.pair)
    print(f"{'':{width}}  {'mean':>8}  {'max':>5}  {'changed':>8}  {'mask covered':>12}")
    for label, pred_path, ref_path, mask_path in args.pair:
        points = mask_points(mask_path)
        pred, in_pred = values_at(pred_path, points)
        ref, in_ref = values_at(ref_path, points)
        both = in_pred & in_ref
        if not both.any():
            raise ValueError(f"{label}: prediction and reference do not overlap inside the mask")
        error = np.abs(pred - ref)[both]
        print(
            f"{label:{width}}  {error.mean():8.4f}  {error.max():5.0f}  {(error > 0).mean():8.2%}  {both.mean():12.2%}"
        )


if __name__ == "__main__":
    main()
