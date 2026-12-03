#!/usr/bin/env bash
#SBATCH --job-name=vrw-sim-stack
#SBATCH --account=zhuangxy
#SBATCH --partition=test
#SBATCH --qos=qos_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/sim-stack-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/sim-stack-%j.err
set -Eeuo pipefail
cd /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/code
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trap 'rc=$?; printf "{\"exit_code\":%s,\"job_id\":\"%s\"}\n" "$rc" "$SLURM_JOB_ID" > /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/unit-"$SLURM_JOB_ID".json' EXIT
trap 'exit 124' TERM INT
/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/envs/sim/bin/python -m unittest discover -s tests -v
/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/envs/sim/bin/python -m compileall -q robotwin_adapt starVLA tests

/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/envs/sim/bin/python -m pip check
