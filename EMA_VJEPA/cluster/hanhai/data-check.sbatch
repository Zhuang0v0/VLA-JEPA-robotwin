#!/usr/bin/env bash
#SBATCH --job-name=vrw-data-check
#SBATCH --account=zhuangxy
#SBATCH --partition=CPU-64C256GB
#SBATCH --qos=qos_cpu_64c256gb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/data-check-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/data-check-%j.err
set -Eeuo pipefail
cd /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/code
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trap 'rc=$?; printf "{\"exit_code\":%s,\"job_id\":\"%s\"}\n" "$rc" "$SLURM_JOB_ID" > /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/data-check-"$SLURM_JOB_ID".json' EXIT
trap 'exit 124' TERM INT
if ! test -f /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/data/robotwin_eef/train_manifest.json; then
  echo 'RAW_DATA_DOWNLOAD_IS_NOT_CONTROL_VALIDATION: missing converted 43-task EEF manifest.' >&2
  echo 'Inspect released parquet/meta, verify EEF columns, quaternion order and expert replay, then run prepare_data.' >&2
  exit 78
fi
/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/eval/envs/model/bin/python -m robotwin_adapt.train --config cluster/hanhai/preflight.yaml --preflight-only
