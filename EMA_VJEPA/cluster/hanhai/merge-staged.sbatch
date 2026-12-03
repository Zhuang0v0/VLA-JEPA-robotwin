#!/usr/bin/env bash
#SBATCH --job-name=vrw-merge-data
#SBATCH --account=zhuangxy
#SBATCH --partition=test
#SBATCH --qos=qos_test
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/merge-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/merge-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
cd "$ROOT/robotwin_training/20261115/code"
"$ROOT/eval/envs/model/bin/python" -m robotwin_adapt.merge_staged --root "$ROOT/data/robotwin_eef"
