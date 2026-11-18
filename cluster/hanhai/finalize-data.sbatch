#!/usr/bin/env bash
#SBATCH --job-name=vrw-accept-data
#SBATCH --account=zhuangxy
#SBATCH --partition=test
#SBATCH --qos=qos_test
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/accept-data-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/accept-data-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
cd "$ROOT/robotwin_training/20261115/code"
"$ROOT/eval/envs/model/bin/python" -m robotwin_adapt.finalize_staged --root "$ROOT/data/robotwin_eef" --control-receipt "${CONTROL_RECEIPT:-$ROOT/robotwin_training/20261115/control-replay/PASS.json}"
if [[ -z "${PREFLIGHT_JOB:-}" || -z "${SMOKE_JOB:-}" || -z "${FULL_JOB:-}" ]]; then
  echo 'Data accepted. Training job IDs were not supplied; no training holds changed.'
  exit 0
fi
for job in "$PREFLIGHT_JOB" "$SMOKE_JOB" "$FULL_JOB"; do
  [[ "$job" =~ ^[0-9]+$ ]] || { echo 'Job IDs must be numeric' >&2; exit 1; }
done
# Preserve this existing user-held job and its downstream dependencies. The
# short test partition has room for its original eight CPUs.
scontrol update JobId="$PREFLIGHT_JOB" Partition=test QOS=qos_test MinMemoryNode=8192 TimeLimit=00:20:00
release_if_user_held() {
  local job=$1 record
  record=$(scontrol show job -o "$job")
  if [[ "$record" == *"Reason=JobHeldAdmin"* ]]; then
    echo "Job $job remains administrator-held; ask the cluster administrator to release it." >&2
    return 1
  elif [[ "$record" == *"Reason=JobHeldUser"* ]]; then
    scontrol release "$job"
  fi
}
release_if_user_held "$PREFLIGHT_JOB"
# Dependencies keep smoke/full blocked until predecessor success. A real admin
# hold cannot be bypassed: on denial stop and leave training held.
if ! release_if_user_held "$SMOKE_JOB"; then
  printf '{"job_id":%s,"reason":"JobHeldAdmin","action":"Cluster administrator must release the existing job; full training remains held."}\n' "$SMOKE_JOB" > "$ROOT/robotwin_training/20261115/TRAINING_RELEASE_BLOCKED.json"
  exit 0
fi
release_if_user_held "$FULL_JOB"
