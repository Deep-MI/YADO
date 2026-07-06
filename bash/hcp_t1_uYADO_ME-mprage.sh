#! /bin/bash
#SBATCH --job-name="uYADO_HCPA"
#SBATCH --partition="HPC-8GPUs"
#SBATCH --mem="400G"
#SBATCH --cpus-per-task="64"
#SBATCH --nodes 1
#SBATCH --gres gpu:8
#SBATCH --time="3-00:00:00"
#SBATCH --nodes=1

# denoise the T1 without guidance (multi-echo MPRAGE: predict e1 from e2/e3/e4)

module load singularity
cd $workdir

tmp_config=$(mktemp)
echo '''
data:
  dataset: path/to/dataset.json
  data_dir: path/to/data_root   # make sure to bind this path in singularity/docker
  img_size:
  - 288
  - 288
  crop_to_brain_margin:
  - 10
  - 10
  - 10
  num_workers: 8  # 8*8 = 64 < 72
  target_sequence: "t1_e1"  # arbitrary echo; we predict ~E[avg(e1,e2,e3,e4)]
  guidance_sequences:
    - "t1_e2"
    - "t1_e3"
    - "t1_e4"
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
  val_interval: 200
  num_val_samples: 64
  val_cache_path: "../data/cache/denoise/highRes_HCP_all_echos"
  checkpoint_interval: 2000
  ema_beta: 0.999
  weighting: "brain"
  alternate_target: "aggregate_echos"
  optimizer:
    which: "AdamW"
    init_args:
      lr: 1e-4
      betas: [ 0.9, 0.999 ]
      weight_decay: 0.001
      eps: 1e-4
''' > $tmp_config

singularity exec --nv -B path/to/data_root  $HOME/container.sif torchrun --nproc_per_node 8 train/train_yado.py \
  -n $RUN_NAME $tmp_config --data.batch_size 6 --trainer.gradient_accumulation_steps 2
