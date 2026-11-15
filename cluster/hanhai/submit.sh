#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/code
unit=$(sbatch --parsable cluster/hanhai/unit.sbatch)
gpu=$(sbatch --parsable --dependency=afterok:$unit cluster/hanhai/gpu-check.sbatch)
download=$(sbatch --parsable cluster/hanhai/download.sbatch)
data=$(sbatch --parsable --hold --dependency=afterok:$unit:$download cluster/hanhai/data-check.sbatch)
smoke=$(sbatch --parsable --hold --dependency=afterok:$data:$gpu cluster/hanhai/real-smoke.sbatch)
full=$(sbatch --parsable --hold --dependency=afterok:$smoke cluster/hanhai/full.sbatch)
printf '{"unit":"%s","gpu_check":"%s","download":"%s","data_check_held":"%s","real_smoke_held":"%s","full_training_held":"%s"}\n' "$unit" "$gpu" "$download" "$data" "$smoke" "$full" | tee /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/submitted_jobs.json
