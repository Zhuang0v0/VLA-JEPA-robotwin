#!/usr/bin/env bash
#SBATCH --job-name=vrw-convert
#SBATCH --account=zhuangxy
#SBATCH --partition=CPU-64C256GB
#SBATCH --qos=qos_cpu_64c256gb
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%4
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/convert-%A_%a.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/convert-%A_%a.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$ROOT/robotwin_training/data-tools:${PYTHONPATH:-}"
export ROBOTWIN_FFMPEG=$(find "$ROOT/robotwin_training/envs/sim/lib/python3.10/site-packages/imageio_ffmpeg/binaries" -maxdepth 1 -type f -name 'ffmpeg-linux-*' | head -n 1)
cd "$ROOT/robotwin_training/20261115/code"
INDEX=0
while IFS= read -r TASK; do
  if (( INDEX % 4 == SLURM_ARRAY_TASK_ID )); then
    "$ROOT/eval/envs/model/bin/python" -m robotwin_adapt.convert_humangen --source "$ROOT/data/HumanGen/robotwin_data" --output "$ROOT/data/robotwin_eef/shards/$TASK" --task "$TASK" --reject-invalid-video --rejection-allowlist "$ROOT/robotwin_training/20261115/video_integrity_review.json"
  fi
  INDEX=$((INDEX+1))
done < "$ROOT/robotwin_training/20261115/train_tasks.txt"
