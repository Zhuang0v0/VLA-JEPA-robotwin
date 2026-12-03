#!/usr/bin/env bash
#SBATCH --job-name=vrw-control-replay
#SBATCH --account=zhuangxy
#SBATCH --partition=GPU-8A100
#SBATCH --qos=gpu_8a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/control-replay-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/control-replay-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
SIM="$ROOT/robotwin_training/envs/sim"
export CUDA_HOME=/opt/cuda/12.4
export PATH="$SIM/bin:/opt/cuda/12.4/bin:$PATH"
export LD_LIBRARY_PATH="$ROOT/robotwin_training/sysroot/usr/lib/x86_64-linux-gnu:/opt/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
nvidia-smi
ls /usr/share/vulkan/icd.d || true
"$SIM/bin/python" -c 'import torch; assert torch.cuda.is_available(); from curobo.wrap.reacher.motion_gen import MotionGen; print("CUROBO_GPU_IMPORT_PASS")'
touch "$ROOT/robotwin_training/20261115/CUROBO_READY"
cd "$ROOT/robotwin_training/20261115/code"
"$SIM/bin/python" -m robotwin_adapt.verify_control --robotwin-root "$ROOT/code/RoboTwin" --output "${CONTROL_OUTPUT:-$ROOT/robotwin_training/20261115/control-replay}"
