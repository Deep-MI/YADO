#! /bin/bash
#SBATCH --job-name="rs_t1_renoise"
#SBATCH --partition="HPC-8GPUs"
#SBATCH --mem="400G"
#SBATCH --cpus-per-task="64"
#SBATCH --nodes 1
#SBATCH --gres gpu:8
#SBATCH --time="1-00:00:00"
#SBATCH --nodes=1

# Re-noising diffusion model training (dummy template)

module load singularity
cd $workdir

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
  num_workers: 8  # 8*8 = 64 < 72
  target_sequence: t1_tar
  guidance_sequences:
  - t1_src
  - t2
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
  train_noise_sched:
    prediction_type: "v_prediction"
    num_train_timesteps: 1000
    schedule: "cosine_poly"
    order: 0.5  # sqrt(cos) = stronger focus on early timesteps than default cos^2
trainer:
  val_interval: 2000
  n_epochs: 10000
  num_val_samples: 64
  val_cache_path: "../data/cache/denoise/1mm_RS_t1_repeat"
  checkpoint_interval: 2000
  ema_beta: 0.999
  weighting: "brain"
  show_progress_bar: 1
''' > $tmp_config

# Dummy run name and launch (match style used in other scripts)
# Expects that $RUN_NAME is set from the environment.
# Placeholders:
# - bind the dataset root (data_dir)
# - use a container that contains all deps
singularity exec --nv -B path/to/data_root  $HOME/container.sif torchrun --nproc_per_node 8 train/train_dm.py \
  -n $RUN_NAME $tmp_config --data.batch_size 6 --trainer.gradient_accumulation_steps 2
