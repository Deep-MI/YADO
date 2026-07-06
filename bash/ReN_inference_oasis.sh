#! /bin/bash
#SBATCH --job-name="ReN_OASIS"
#SBATCH --partition="HPC-4GPUs"
#SBATCH --mem="12G"
#SBATCH --cpus-per-task="4"
#SBATCH --gres=gpu:1
#SBATCH --time="02:30:00"
#SBATCH --array=0-959%12


module load singularity
cd $workdir

RUN=output/path/of/prev/run  # pretrained DM (RS)
OUT=inference_oasis

HPCWORK=${HPCWORK:-$HOME}

singularity exec --nv -B /groups/ag-reuter/projects/flair_synthesis \
    "$HPCWORK/$USER"_dif.sif python predict/predict_DM_25d.py --start $SLURM_ARRAY_TASK_ID --end $((SLURM_ARRAY_TASK_ID + 1))   \
    --run_name $RUN -o $OUT -nex 4 -mexds 250 -dj <DATASET JSON> -dd <path_to_dataset> \
     configs/datasets/null_target.yml -guid t1_tar t2 -tar t1_src # Note: predict from tar, we assume we don't have src!

