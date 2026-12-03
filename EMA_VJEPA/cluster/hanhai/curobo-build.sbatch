#!/usr/bin/env bash
#SBATCH --job-name=vrw-curobo
#SBATCH --account=zhuangxy
#SBATCH --partition=CPU-64C256GB
#SBATCH --qos=qos_cpu_64c256gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/curobo-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/curobo-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
SIM="$ROOT/robotwin_training/envs/sim"
export PIP_INDEX_URL=https://mirrors.ustc.edu.cn/pypi/simple
export PATH="$SIM/bin:/opt/cuda/12.4/bin:$PATH"
export CUDA_HOME=/opt/cuda/12.4 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2
export SETUPTOOLS_SCM_PRETEND_VERSION=0.7.6 OMP_NUM_THREADS=2
"$SIM/bin/python" -m pip install pybind11 networkx 'numpy-quaternion==2023.0.4' importlib_resources 'scikit-image<0.23' 'warp-lang==1.5.1'
"$SIM/bin/python" -m pip install --no-build-isolation --no-deps "$ROOT/robotwin_training/vendor/curobo"
# MotionGen creates CUDA tensors during module import. CPU build nodes can
# validate installation artifacts; the control job validates CUDA imports.
"$SIM/bin/python" -c 'import importlib.metadata as m; d=m.distribution("nvidia_curobo"); extensions=[p for p in d.files if str(p).endswith(".so")]; assert d.version=="0.7.6" and len(extensions)>=5, (d.version, extensions); print("CUROBO_BUILD_PASS", d.version, len(extensions))'
touch "$ROOT/robotwin_training/20261115/CUROBO_BUILT"
