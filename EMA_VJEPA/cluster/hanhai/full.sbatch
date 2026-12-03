#!/usr/bin/env bash
#SBATCH --job-name=vrw-full
#SBATCH --account=zhuangxy
#SBATCH --partition=GPU-8A100
#SBATCH --qos=gpu_8a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=240:00:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/full-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/full-%j.err
#SBATCH --gres=gpu:a100:1
set -Eeuo pipefail
cd /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/code
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trap 'rc=$?; printf "{\"exit_code\":%s,\"job_id\":\"%s\"}\n" "$rc" "$SLURM_JOB_ID" > /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/full-"$SLURM_JOB_ID".json' EXIT
trap 'exit 124' TERM INT
test -f /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/gpu-check/PASS.json
test -f /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/data-preflight/preflight.json
test -f /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/real-data-smoke/step-2.pt
/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/eval/envs/model/bin/python -m robotwin_adapt.train --config cluster/hanhai/full.yaml
