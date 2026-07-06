#! /bin/bash
#SBATCH --job-name="bmex"
#SBATCH --partition="HPC-4GPUs"
#SBATCH --mem="20G"
#SBATCH --cpus-per-task="8"
#SBATCH --nodes 1
#SBATCH --gres gpu:1
#SBATCH --time="1:00:00"
#SBATCH --nodes=1
#SBATCH --array=0-99

# inference with FIXED, pre-trained BME-X model (as provided from dockerhub)

# csv as
# subject_ID,/path/to/conformed/subj/img.nii.gz,/path/to/reference/subj/img.nii.gz,/path/to/output/subj/img.nii.gz
CSV="output/reg/denoise_baseline/oasis/acquired/scripts/bmex_list.csv"

module load singularity
cd /home/$USER/diffusion/flairsyn
export FREESURFER_HOME=/path/to/fs741;source /path/to/SetUpFreeSurfer.sh  # source fs74, could use docker/singularity image with fs74 as well
HPCWORK=${HPCWORK:-/$HOME}

# extract line for this array task
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $CSV)
SUBJ=$(echo $line | cut -d',' -f1)
IN=$(echo $line | cut -d',' -f2)
REF=$(echo $line | cut -d',' -f3)
OUT=$(echo $line | cut -d',' -f4)

SIF="$HPCWORK/singularity/adult_bmex.sif"  # hard-coded adult BME-X model to not require parsing age from BIDS, else same as official docker
TMP=$(mktemp -d /tmp/bmex.XXXXXX)

t1=$IN

if [[ ! -f "$t1" ]]; then
    echo "No t1w.nii.gz for $SUBJ ($t1) — skipping"
    exit 1
fi
if [[ -f "$OUT" ]]; then
    echo "[!] Output $OUT for $SUBJ exists — skipping"
    exit 0
fi

echo "[*] Processing subject $SUBJ"

# ---------- build minimal BIDS ----------
bids_in="$TMP/bids_in/${SUBJ}/ses-0/anat"
mkdir -p "$bids_in"

# copy input file (or ln -s for speed)
cp "$t1" "${bids_in}/${SUBJ}_ses-0_T1w.nii.gz"

# minimal dataset metadata
cat > "$TMP/bids_in/dataset_description.json" <<EOF
{
"Name": "TMP-BMEX",
"BIDSVersion": "1.5.0"
}
EOF

# ---------- prepare output dir ----------
bids_out="$TMP/bids_out"
mkdir -p "$bids_out"

# ---------- run container ----------
singularity exec --nv -B "$TMP/bids_in:/data" -B "$bids_out:/results" \
    $SIF python /BME-X.py --bids_root /data --output_dir /results


# intensity scale to reference image (considering BME-X mask)
singularity exec -B $TMP -B /groups/ag-reuter/projects:/groups/ag-reuter/projects:ro \
  $HPCWORK/singularity/image.sif python denoise_baselines/bmex_rescale.py \
  $bids_out/*/*/anat/*enhanced*.nii.gz $t1 $TMP/pred_orig.nii.gz

# crop to reference FOV
mri_convert -rl $REF $TMP/pred_orig.nii.gz $OUT

rm -r $TMP
echo "[+] Wrote $OUT, Done!"
