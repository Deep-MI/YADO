import nibabel as nib
import numpy as np
import os

from argparse import ArgumentParser

arg_parser = ArgumentParser()
arg_parser.add_argument("input")
arg_parser.add_argument("reference")
arg_parser.add_argument("output")
args = arg_parser.parse_args()

img_nib = nib.load(args.input)
img = img_nib.get_fdata()

ref_nib = nib.load(args.reference)
ref = ref_nib.get_fdata()

# Rescale img to [0, 1]
img_res = (img - img.min()) / (img.max() - img.min())

# Rescale to reference min and max
mask = img > 0
img_res = img_res * (ref[mask].max() - ref[mask].min()) + ref[mask].min()
img_res[~mask] = 0

# write
out_nib = nib.Nifti1Image(img_res, img_nib.affine, img_nib.header)
nib.save(out_nib, args.output)
