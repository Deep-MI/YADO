#! /bin/bash
#SBATCH --job-name="gYADO_OASIS"
#SBATCH --partition="HPC-8GPUs"
#SBATCH --mem="400G"
#SBATCH --cpus-per-task="64"
#SBATCH --nodes 1
#SBATCH --gres gpu:8
#SBATCH --time="3-00:00:00"
#SBATCH --nodes=1

# pN2N gYADO
# denoise the T1 using the T2 as a guidance

module load singularity
cd $workdir
NUM_GPUS=$(nvidia-smi -L | wc -l)

tmp_config=$(mktemp)
echo '''
data:
  dataset: path/to/dataset.json # use dataset and data dir from ReN inference for ReN2N training
  data_dir: path/to/data_root   # make sure to bind this path in singularity/docker
  img_size:
  - 224
  - 224
  crop_to_brain_margin:
  - 10
  - 10
  - 10
  num_workers: 8
  target_sequence: "t1_tar"
  guidance_sequences:
    - "t1_src"
    - "t2"   # comment to train unguided version (uYADO)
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
      eps: 1e-4   # Note: 1e-8 possible for ReN2N
''' > $tmp_config

# launch 8 DDP processes with batchsize 6 (* 2 grad. acc. steps) = effective batchsize 96
singularity exec --nv -B path/to/data_root  $HOME/container.sif torchrun --nproc_per_node 8 train/train_yado.py \
  -n $RUN_NAME $tmp_config --data.batch_size 6 --trainer.gradient_accumulation_steps 2
