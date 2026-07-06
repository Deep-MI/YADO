#! /bin/bash
#SBATCH --job-name="N2V_OASIS"
#SBATCH --partition="HPC-8GPUs"
#SBATCH --mem="400G"
#SBATCH --cpus-per-task="64"
#SBATCH --nodes 1
#SBATCH --gres gpu:8
#SBATCH --time="3-00:00:00"
#SBATCH --nodes=1

# Noise2Void

module load singularity
cd $workdir
NUM_GPUS=$(nvidia-smi -L | wc -l)

tmp_config=$(mktemp)
echo '''
data:
  dataset: path/to/dataset.json
  data_dir: path/to/data_root   # make sure to bind this path in singularity/docker
  img_size:
  - 224
  - 224
  crop_to_brain_margin:
  - 10
  - 10
  - 10
  num_workers: 8
  target_sequence: "t1_tar"  # actually also serves as guidance during training
  guidance_sequences:        # only used in validation
    - "t1_src"
  slice_thickness: 5
  random_slicing_direction: true
model:
  unet:
    num_channels:
    - 256
    - 256
    - 512
    - 512
    - 1024
trainer:
  noise2void_patch_size: 5
  noise2void_dilate_mask: 1    # do not dilate mask -> set >1 for S-N2Void
  val_interval: 1000
  n_epochs: 10000
  num_val_samples: 64
  val_cache_path: ../data/cache/denoise/oasis_64
  checkpoint_interval: 2000
  ema_beta: 0.999
  weighting: "brain"
  alternate_target: 0
  optimizer:
    which: "AdamW"
    init_args:
      lr: 1e-4
      betas: [ 0.9, 0.999 ]
      weight_decay: 0.001
      eps: 1e-4
''' > $tmp_config

# --env N2N_Use_Repeats="1" # set to use physical repeats (ablative setup)
# set data.guidance_sequences to ["t1_src", "t2"] to train guided version (ablative setup)
singularity exec --nv -B path/to/data_root  $HOME/container.sif torchrun --nproc_per_node 8 denoise_baselines/n2n_derivatives.py \
   -n $RUN_NAME $tmp_config --data.batch_size 6 --trainer.gradient_accumulation_steps 2

