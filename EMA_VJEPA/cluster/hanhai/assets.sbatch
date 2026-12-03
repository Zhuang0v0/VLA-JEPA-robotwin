#!/usr/bin/env bash
#SBATCH --job-name=vrw-assets
#SBATCH --account=zhuangxy
#SBATCH --partition=CPU-64C256GB
#SBATCH --qos=qos_cpu_64c256gb
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/assets-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/assets-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
export OMP_NUM_THREADS=2
cd "$ROOT/robotwin_training/20261115/code"
"$ROOT/eval/envs/model/bin/python" -m robotwin_adapt.bootstrap_robotwin assets --robotwin-root "$ROOT/code/RoboTwin"
