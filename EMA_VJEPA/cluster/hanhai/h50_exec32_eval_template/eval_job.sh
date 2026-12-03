#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
TRAIN="$ROOT/robotwin_training"
SIM="$TRAIN/envs/sim"
RUN="$TRAIN/20261123_4a100_recover15000"
OUT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME=/opt/cuda/12.4 PATH="$SIM/bin:/opt/cuda/12.4/bin:$PATH"
export LD_LIBRARY_PATH="$TRAIN/sysroot/usr/lib/x86_64-linux-gnu:/opt/cuda/12.4/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$OUT/code:$OUT" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
# This run permits only original RT. Do not inherit a previous raster diagnostic's environment.
unset SAPIEN_DISABLE_RAY_TRACING
exec "$SIM/bin/python" -u "$OUT/eval_worker.py" "$@"
