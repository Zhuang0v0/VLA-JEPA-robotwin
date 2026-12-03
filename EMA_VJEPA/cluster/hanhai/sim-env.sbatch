#!/usr/bin/env bash
#SBATCH --job-name=vrw-sim-env
#SBATCH --account=zhuangxy
#SBATCH --partition=CPU-64C256GB
#SBATCH --qos=qos_cpu_64c256gb
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/sim-env-%j.out
#SBATCH --error=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/logs/sim-env-%j.err
set -Eeuo pipefail
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
SIM="$ROOT/robotwin_training/envs/sim"
MODEL="$ROOT/eval/envs/model"
export PIP_INDEX_URL=https://mirrors.ustc.edu.cn/pypi/simple
export OMP_NUM_THREADS=2 MAX_JOBS=4 OPENBLAS_NUM_THREADS=2
test -x "$SIM/bin/python" || /opt/python/3.10.14/bin/python3.10 -m venv --copies "$SIM"
export PATH="$SIM/bin:/opt/cuda/12.4/bin:$PATH"
export CUDA_HOME=/opt/cuda/12.4 TORCH_CUDA_ARCH_LIST=8.0
# Inherit only by search path; pip writes to the new simulator environment.
SITE=$($SIM/bin/python -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$MODEL/lib/python3.10/site-packages" > "$SITE/model_runtime.pth"
"$SIM/bin/python" -m pip install pip setuptools==80.9.0 wheel ninja setuptools_scm
"$SIM/bin/python" -m pip install 'numpy==1.26.4' 'scipy==1.10.1' 'sapien==3.0.0b1' 'mplib==0.2.1' 'gymnasium==0.29.1' 'trimesh==4.4.3' 'open3d==0.18.0' 'transforms3d==0.4.2' toppra h5py pyyaml imageio imageio-ffmpeg termcolor 'pyglet<2' 'zarr<3' 'pyarrow==14.0.1' 'yourdfpy' 'warp-lang' 'usd-core' 'pycollada' 'lxml' 'omegaconf'
cd "$ROOT/robotwin_training/20261115/code"
"$SIM/bin/python" -m robotwin_adapt.bootstrap_robotwin patch-dependencies
"$SIM/bin/python" -c 'import sapien,mplib,open3d,transforms3d,pyarrow,toppra; print("SIM_BASIC_IMPORT_PASS")'
"$SIM/bin/python" -m pip freeze > "$ROOT/robotwin_training/20261115/sim-freeze.txt"
touch "$ROOT/robotwin_training/20261115/SIM_BASIC_READY"
