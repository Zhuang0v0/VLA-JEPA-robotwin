#!/usr/bin/env bash
#SBATCH --job-name=vrw-render-probe
#SBATCH --account=zhuangxy
#SBATCH --partition=GPU-8A100
#SBATCH --qos=gpu_8a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/render-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/render-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
export LD_LIBRARY_PATH="$ROOT/robotwin_training/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
nvidia-smi
ls /usr/share/vulkan/icd.d || true
"$ROOT/robotwin_training/envs/sim/bin/python" "$ROOT/robotwin_training/20261115/robotwin_render_probe.py"
