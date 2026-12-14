#!/usr/bin/env bash
# Run once per node inside an existing allocation. No job submission.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${VLA_ROOT:-$HOME/vlajepa_context_scaling}"
python_bin=${PYTHON_BIN:-"$root/eval/envs/model/bin/python"}
cfg=${CONFIG:-configs/legacy.yaml}
nodes=${NNODES:-1}
rank=${NODE_RANK:-${SLURM_NODEID:-0}}
if (( nodes < 1 || 8 % nodes != 0 || rank < 0 || rank >= nodes )); then
    echo "Expected a valid node rank and an even split of 8 GPUs" >&2
    exit 2
fi
if (( nodes > 1 )); then
    : "${MASTER_ADDR:?Set MASTER_ADDR to the hostname of node rank 0}"
fi
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUDA_HOME=${CUDA_HOME:-/opt/cuda/12.4}
export PATH="$(dirname "$python_bin"):$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CAUSAL_FAST_INPUTS=${CAUSAL_FAST_INPUTS:-1}
opts=()
if [[ -n "${PREFLIGHT_REPORT:-}" ]]; then
    opts+=(--preflight-report "$PREFLIGHT_REPORT")
fi
exec "$python_bin" -m torch.distributed.run --nnodes="$nodes" --node-rank="$rank" \
    --nproc-per-node="$((8 / nodes))" --master-addr="${MASTER_ADDR:-127.0.0.1}" \
    --master-port="${MASTER_PORT:-29678}" --max-restarts=0 \
    -m robotwin_adapt.train --config "$cfg" "${opts[@]}" "$@"
