#!/usr/bin/env bash
#SBATCH --job-name=vrw-video-audit-all
#SBATCH --account=zhuangxy
#SBATCH --partition=test
#SBATCH --qos=qos_test
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --array=0-3%4
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/video-audit-all-%A_%a.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/video-audit-all-%A_%a.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export ROBOTWIN_FFMPEG=$(find "$ROOT/robotwin_training/envs/sim/lib/python3.10/site-packages/imageio_ffmpeg/binaries" -maxdepth 1 -type f -name 'ffmpeg-linux-*' | head -n 1)
TASKS=()
INDEX=0
while IFS= read -r TASK; do
  if (( INDEX % 4 == SLURM_ARRAY_TASK_ID )); then TASKS+=("$TASK"); fi
  INDEX=$((INDEX+1))
done < "$ROOT/robotwin_training/20261115/train_tasks.txt"
cd "$ROOT/robotwin_training/20261115/code"
"$ROOT/eval/envs/model/bin/python" -m robotwin_adapt.video_integrity --source "$ROOT/data/HumanGen/robotwin_data" --tasks "${TASKS[@]}" --output "$ROOT/robotwin_training/20261115/video_integrity_all_$SLURM_ARRAY_TASK_ID.json"
