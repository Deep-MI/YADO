#!/bin/bash
# quick check to sanity check the wrapper script against the predictions from the paper
#
# usage: tests/test.sh [--cleanup]
#   --cleanup  remove tests/pred and the links in tests/raw and tests/ref at the end (kept if a step fails)
#
# The data is not public. It is expected in tests/raw and tests/ref (file names below), either put
# there by hand or linked by tests/link_private_data.sh (git-ignored), which runs first if it exists.

set -euo pipefail

cleanup=0
case "${1:-}" in
  "") ;;
  --cleanup) cleanup=1 ;;
  *) echo "usage: $0 [--cleanup]" >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."

raw=tests/raw
ref=tests/ref
pred=tests/pred

## data
if [ -f tests/link_private_data.sh ]; then
  bash tests/link_private_data.sh
fi
for f in $raw/rs_nex8_{raw_0p8,t2w,mask}.nii.gz $raw/monkey_{raw,mask}.nii.gz \
  $ref/rs_nex8_hcp_{guid,unguid}_ReN2N_pred.nii.gz $ref/monkey_oasis_t1_unguid_pred.nii.gz; do
  [ -e "$f" ] || { echo "$f not found (or a broken link)" >&2; exit 1; }
done
mkdir -p $pred

## predict
uv run wrapper.py -r hcp_t1w_0p8_u-ReN2N $raw/rs_nex8_raw_0p8.nii.gz -o $pred/rs_nex8_hcp_t1w_0p8_u-ReN2N.nii.gz -m $raw/rs_nex8_mask.nii.gz
uv run wrapper.py -r hcp_t1w_0p8_g-ReN2N $raw/rs_nex8_raw_0p8.nii.gz $raw/rs_nex8_t2w.nii.gz -o $pred/rs_nex8_hcp_t1w_0p8_g-ReN2N.nii.gz -m $raw/rs_nex8_mask.nii.gz
uv run wrapper.py -r hcp_t1w_0p8_u-ReN2N $raw/rs_nex8_raw_0p8.nii.gz -o $pred/rs_nex8_hcp_t1w_0p8_u-ReN2N_unmasked.nii.gz
uv run wrapper.py -r oasis_t1w_1p0_u-pN2N $raw/monkey_raw.nii.gz -o $pred/monkey_oasis_t1_unguid_pred.nii.gz -m $raw/monkey_mask.nii.gz

## compare with the reference predictions (g vs g, u vs u): label, prediction, reference, mask
uv run tests/compare.py \
  --pair "hcp g-ReN2N" $pred/rs_nex8_hcp_t1w_0p8_g-ReN2N.nii.gz $ref/rs_nex8_hcp_guid_ReN2N_pred.nii.gz $raw/rs_nex8_mask.nii.gz \
  --pair "hcp u-ReN2N" $pred/rs_nex8_hcp_t1w_0p8_u-ReN2N.nii.gz $ref/rs_nex8_hcp_unguid_ReN2N_pred.nii.gz $raw/rs_nex8_mask.nii.gz \
  --pair "hcp u-ReN2N (no mask)" $pred/rs_nex8_hcp_t1w_0p8_u-ReN2N_unmasked.nii.gz $ref/rs_nex8_hcp_unguid_ReN2N_pred.nii.gz $raw/rs_nex8_mask.nii.gz \
  --pair "oasis u-pN2N (monkey)" $pred/monkey_oasis_t1_unguid_pred.nii.gz $ref/monkey_oasis_t1_unguid_pred.nii.gz $raw/monkey_mask.nii.gz

if [ "$cleanup" = 1 ]; then
  rm -rf $pred
  find $raw $ref -type l -delete  # only links: data put there by hand stays
fi
