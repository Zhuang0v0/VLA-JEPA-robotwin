# Legacy VLA-only · RoboTwin H50/K32

**代训入口**　[从空白服务器训练并交付权重](#从空白服务器训练并交付权重) · [训练配置](configs/vla_only.yaml) · [打包检查](scripts/pack_training.py)

**本分支的模型和训练配方以 [Legacy H50/K32 加速版 `codex/legacy-h50-configurable`](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/tree/codex/legacy-h50-configurable) 所收录的实现为基础修改。** 前者为带 JEPA 监督的对照组。VLA-only 移除了视频编码器、latent world predictor 及其对齐损失，保留动作策略、两类 query、预训练迁移规则和机器人数据划分。

这个实验测量 **机器人微调阶段增加 JEPA 监督** 对闭环成功率的影响。两组都从同一份 VLA-JEPA Pretrain 开始，均保留人类视频预训练带来的先验。

| 项目 | Legacy 首轮 60k | 本仓库 |
| --- | --- | --- |
| 机器人微调损失 | 动作损失 + 0.1 × 世界模型对齐损失 | 只有动作损失 |
| 额外视频分支 | V-JEPA 2 和 latent world predictor | 都不构建，不需要 V-JEPA 模型目录 |
| VLA 输入 | 三路当前 RGB、指令、当前 16 维状态 | 相同 |
| 策略 | Qwen3-VL-2B-Instruct、DiT-B、预测 50 步、执行 32 步 | 相同 |
| 训练 | 43 个任务、seed 42、8 卡 × 16、60,000 次更新 | 相同 |

**保留 latent action query 的原因**　它在因果语言模型的动作 query 之前，后面的 token 可以读取它。原样注册 28 种 token，按顺序使用前三种各 8 次，再放 32 个 embodied action query。只有后者送进动作头。没有从 latent query 取特征做预测或对齐。删除这些 token 会额外改变 prompt、位置和注意力上下文。

## 从空白服务器训练并交付权重

接手训练只需完成第 1–6 步。目标是从原始 Pretrain 训练 **VLA-only 60,000 步**，seed 42，8 卡 × 16，全局 batch 128。不要拿 Legacy 60k 续训。训练者无需安装仿真器、准备人类视频或运行评测。接收者负责闭环评测。

### 1. 确认机器

建议 Linux x86_64、单机 8 张 A100 80 GB 或双机各 4 张、64 个 CPU 核、至少 256 GiB 主存，留出约 600 GiB 可用 SSD 空间。资源为规划建议，未测定最低配置。仅转换后的三路 RGB 约 246 GiB，另有源文件、环境、权重、训练快照和交付包。使用同一用户可写的持久目录。双机要把代码、环境、数据和输出挂到相同路径，保证节点互通。首次准备需要访问 GitHub、PyPI、PyTorch 和 Hugging Face。

下面以 Ubuntu 22.04、Python 3.10、CUDA 12.4 开发环境为例。裸机需先由管理员安装兼容驱动，确认 `nvidia-smi` 正常。如果已有 CUDA 12.4 Toolkit、Python 3.10、Git 和编译工具，可跳过容器和 apt 安装。只有驱动、已支持 GPU Docker 时，也可在宿主机执行以下命令，后续在容器内操作。仅在已获分配的独占八卡机器上用此容器示例。

```bash
mkdir -p "$HOME/vla-job"
docker run -it --gpus all --shm-size=32g -v "$HOME/vla-job:/work" -w /work \
  --name vla-train nvidia/cuda:12.4.1-devel-ubuntu22.04 bash
```

进入容器后以 root 安装。普通 Ubuntu 主机缺依赖时请管理员安装这些包。

```bash
apt-get update
apt-get install -y git python3.10 python3.10-venv python3.10-dev build-essential ca-certificates
```

### 2. 取代码并建环境

以下命令在 Bash 中按顺序执行，每个代码块成功后再继续。建议在 tmux、集群批作业或持久终端里运行。容器使用 /work，裸机默认使用家目录，可先设置 `export JOB=/你的大容量目录`。

```bash
export JOB="${JOB:-$HOME/vla-job}"
# 使用上面的容器时，执行下一行
if [ "$PWD" = /work ]; then export JOB=/work; fi
mkdir -p "$JOB"
cd "$JOB"
df -h .
nvidia-smi
nvcc --version
python3.10 -m venv env
source env/bin/activate
git clone --branch codex/legacy-vla-only --single-branch \
  https://github.com/Zhuang0v0/VLA-JEPA-robotwin.git code
cd code
git rev-parse HEAD
export VLA_ROOT="$JOB/assets" PYTHON_BIN="$JOB/env/bin/python"
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install --upgrade pip 'setuptools<81' wheel packaging ninja psutil
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -r requirements-data.txt
MAX_JOBS=4 python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip check
python -c "import torch, torchvision, flash_attn, av, pyarrow; from transformers import Qwen3VLForConditionalGeneration; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
python -m unittest discover -s tests -v
```

[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)和 [FlashAttention 编译说明](https://github.com/Dao-AILab/flash-attention#installation-and-features)可用于排查依赖。FlashAttention 编译内存不足时改用 `MAX_JOBS=1`。训练强制使用 FlashAttention 2。若报 undefined symbol，请确认环境中的 Python、Torch、CUDA 和扩展版本匹配。预处理可以在无 GPU 的机器上单独做，训练前需在计算节点检查 GPU。

原训练环境使用 Transformers 4.57.0。由于 [PyPI 已标记该版本存在安装问题](https://pypi.org/project/transformers/4.57.0/)，新环境固定为 4.57.1，已做本地离线测试。请保留实际版本清单，尚未验证两版在八卡训练中逐步等价。复用已验证的历史环境时无需升级。

**首次和重连都要执行下一段。** 重开终端时回到已有环境，恢复以下变量。容器重新进入可用 `docker start -ai vla-train`（已停止）或 `docker exec -it vla-train bash`（运行中）。

```bash
# 重连时将 JOB 设为第 2 步实际路径，容器是 /work
export JOB="${JOB:-$HOME/vla-job}"
if [ "$PWD" = /work ]; then export JOB=/work; fi
source "$JOB/env/bin/activate"
cd "$JOB/code"
export VLA_ROOT="$JOB/assets" PYTHON_BIN="$JOB/env/bin/python"
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export RUN="$VLA_ROOT/robotwin_training/h50_k32_vla_only_60k/seed42"
export MANIFEST="$VLA_ROOT/robotwin_validation/h50_k32_stage_a_20261125_8gpu/split/train_manifest.json"
export PREFLIGHT_REPORT="$RUN-preflight/preflight.json"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset CONFIG NODE_RANK NNODES MASTER_ADDR MASTER_PORT
```

### 3. 下载并转换数据

首次也要执行上面的变量设置。下载使用固定版本的 [VLA-JEPA Pretrain](https://huggingface.co/ginwind/VLA-JEPA/tree/db32b4a4457c39921869f667ac76cf8a8fc39da8/Pretrain)、[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) 和 [HumanGen 机器人示范](https://huggingface.co/datasets/Robbyant-Research/HumanGen/tree/971d12e942bf101c0d47716f928b1c044d02ac71/robotwin_data)。无需本项目作者的账号或私有文件。请遵守各来源的使用条款。

```bash
export HF_HUB_DOWNLOAD_TIMEOUT=120
python -m robotwin_adapt.prepare_humangen models
python -m robotwin_adapt.prepare_humangen download --workers 4
python -m robotwin_adapt.prepare_humangen convert --workers 4
```

[准备脚本](robotwin_adapt/prepare_humangen.py)核对两份权重的 SHA-256，按[固定划分](configs/humangen_split.json)只下载 43 个任务的 2,100 条训练轨迹和元数据。每条轨迹包含一个 Parquet 和三个 MP4。原始 2,150 条中排除 7 条视频损坏轨迹，每任务再留出一条验证轨迹。另有 7 个未见任务完全不进入训练。请保留清单顺序。

转换将相机按时间戳匹配到 50 Hz 控制序列，保存三路 256×256 RGB 和双臂 16 维状态、动作、时间戳。检查下一状态与动作标签的对应关系，将四元数由 wxyz 改为 xyzw。沿用原划分的专家控制回放审查结论，此处不重跑仿真。重跑下载可复用缓存，重跑转换会复用已完整发布的轨迹。并发内存不足可降到 `--workers 1`。解码错误时检查提示的文件并重新下载，不能跳过轨迹凑数。

成功标志为 `READY 2100 448611`。新清单采用相对路径，SHA-256 应为 `2f6d174d02da57ebdf43ea1e74d432f02acfa630e4889a8bf0b92f6849b34292`。历史绝对路径清单的哈希不同，不能混用预检文件，也不能直接通过要求哈希相同的旧版 audit_runs 检查。

### 4. 预检

```bash
python -m robotwin_adapt.train --config configs/vla_only.yaml --preflight-only
python - <<'PY'
import json, os
from robotwin_adapt.data import read_preflight
r, lengths = read_preflight(os.environ['PREFLIGHT_REPORT'], os.environ['MANIFEST'],
                            frames=8, horizon=50, expected_tasks=43, tail_padding='repeat_last')
assert len(lengths) == 2100 and r['windows'] == 448611
print('Preflight OK', len(lengths), r['windows'])
PY
```

已有正确预检时只运行检查代码。程序拒绝覆盖旧输出。若中断，保留失败目录并改名，再重做该阶段。切换数据版本或训练划分应使用全新目录。

### 5. 八卡短测和正式训练

先选下方 **一种** 启动方式定义 `launch`，然后执行共用命令。脚本使用已有 GPU，不申请资源。短测做 5 次真实更新，输出到 `seed42-benchmark`，不保存模型。正式训练重新从 Pretrain 开始。先根据短测耗时乘以 60,000 估算训练时间，另留启动、写盘和排队余量。

**单机八卡**，在分配到 GPU 的机器上运行。

```bash
python -c 'import torch; assert torch.cuda.device_count()==8 and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'
launch() { bash scripts/train.sh "$@"; }
```

**双机各四卡**，在已有两节点 Slurm 分配中执行。按集群规则调整 srun 的 GPU 资源写法。不要与正在运行的训练或已有自动启动程序重复启动。

```bash
export NNODES=2
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=29679
launch() {
  srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=32 \
    --cpu-bind=none --gres=gpu:4 --kill-on-bad-exit=1 bash scripts/train.sh "$@"
}
```

**共用命令**。短测必须以 0 退出且报告 PASS。若显存不足、NCCL 超时或损失非有限值，保留日志，先核对 GPU 占用、网络、批大小和依赖。不要自行修改实验配置。

```bash
set -o pipefail
launch --benchmark-updates 5 2>&1 | tee "$JOB/benchmark.log"
python - <<'PY'
import os, json, math
b = json.load(open(os.environ['RUN'] + '-benchmark/benchmark.json'))
assert b['status'] == 'PASS' and b['updates'] == 5 and b['effective_batch_size'] == 128
assert all(math.isfinite(m['action_loss']) for m in b['metrics'])
print('PASS', b['metrics'][-1])
PY
```

确认短测通过且正式输出目录尚不存在后，再单独执行。保持当前环境和 launch 函数。

```bash
set -o pipefail
git rev-parse HEAD > "$JOB/git-commit.txt"
python -m pip list --format=freeze > "$JOB/pip-freeze.txt"
launch 2>&1 | tee "$JOB/train.log"
```

另开终端查看 `tail -f "$JOB/train.log"`。每个进程应为 `world_size=8`，`action_loss` 有限，步数持续增加。每 1,000 步写一次权重，保留最近两份和每 5,000 步的里程碑。模型快照不含优化器、采样器和随机状态，无法原样断点续训。中断后请保留日志和已有快照，与接收者确认重跑或另开续训实验。不能将中途重启的步数当作完整 60k。

### 6. 验收并交付

训练命令成功退出后运行以下命令。打包程序检查八个进程各自的连续步数、动作损失、初始化来源、数据清单、批大小及最终文件大小。只打包最终权重与必要记录，不上传任何文件。

```bash
cp "$JOB/git-commit.txt" "$JOB/pip-freeze.txt" "$MANIFEST" "$RUN/"
python scripts/pack_training.py "$RUN"
(cd "$(dirname "$RUN")" && sha256sum -c vla-only-60k.tar.sha256)
```

将 `$RUN` 上一级目录中的 **vla-only-60k.tar** 和 **vla-only-60k.tar.sha256** 私下交给接收者。配置和日志可能包含本机路径及主机名，请先确认分享范围。对方确认下载、校验和模型加载成功前保留原始目录。若还需要 30k 等中间权重，另行约定。

接收者在空目录放入这两个文件，执行以下命令。

```bash
sha256sum -c vla-only-60k.tar.sha256 && tar -xf vla-only-60k.tar
ls -lh seed42/{step-60000.pt,model_config.json,statistics.json}
```

评测至少需要上面三个文件和同版本 Qwen。跨机器设置 `VLA_QWEN_PATH` 指向本地 Qwen 目录。下文属于实验设计与评测参考，训练者到此即可交付。

## 代码来源与对照条件

可复核的对照版本为 [Legacy 58994f4](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/tree/58994f4752592ce9790cb5c6bf69db6f8991aadb)，参见[原训练配置](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/58994f4752592ce9790cb5c6bf69db6f8991aadb/configs/legacy.yaml)和[带 JEPA 的前向实现](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/58994f4752592ce9790cb5c6bf69db6f8991aadb/starVLA/model/framework/VLA_JEPA.py)。两条 Git 分支共同起点为 `4c9aa20`。

- [模型](starVLA/model/framework/vla_only.py) 保留原 Qwen 包装和 [GR00T flow matching 动作头](starVLA/model/modules/action_model/GR00T_ActionHeader.py)。训练读取 `trainer.repeated_diffusion_steps=4`，对应原代码的默认值。旧动作头配置中的 8 不参与该计算。
- [数据](robotwin_adapt/data.py) 每个样本仅取头部、左右腕的当前图像。50 步标签采用原相对末端位姿编码，尾部复制最后一个绝对目标并监督。配置中的 `video_frames: 8` 仅保留旧预检报告和窗口统计的兼容性。
- [初始化](robotwin_adapt/checkpoint.py) 使用 Pretrain 的 partial 迁移。跳过 `vj_encoder.*` 和 `vj_predictor.*`，重置 action encoder、action decoder、state encoder。其余键名和形状必须匹配。新快照只含 VLA 权重。切勿将已在机器人数据上训练的 legacy 60k 当作新组初始权重。
- [训练](robotwin_adapt/train.py) 保留 FP32 可训练参数、BF16 前向、FP32 动作头、AdamW、原学习率和裁剪。加载组峰值 1e-5，新组 1e-4，位置嵌入使用新组学习率。前 500 步加载组学习率为 0，整体预热 1000 步，余弦衰减。日志只记录 `action_loss`。
- **本次修改可能带来的影响**：同一 seed 无法保证与历史训练逐步使用相同的样本顺序和噪声。删掉模块会改变随机数消耗，共同梯度裁剪的范数也会改变。若差距很小，应用多个训练种子复核。

### 自定义步数时如何对齐

两组默认都从 Pretrain 训练 60,000 步。Legacy 分支支持命令行自定义步数的功能 `bash scripts/train.sh --max-steps 90000`。本分支需要修改 YAML 配置文件，**不可以直接把 Legacy 的新命令行参数传给 VLA-only**。
修改 YAML 的示例：训练 90,000 步时，在本分支根目录执行以下命令生成独立配置。示例按单节点 8 卡编写。

```bash
python - <<'PY'
from omegaconf import OmegaConf
cfg = OmegaConf.load('configs/vla_only.yaml')
cfg.max_steps = cfg.schedule_total_steps = 90000
cfg.output = cfg.output + '-90000'
OmegaConf.save(cfg, 'configs/vla_only_90000.yaml')
PY
CONFIG=configs/vla_only_90000.yaml bash scripts/train.sh
```

若比较原 60k 曲线的前 30k，Legacy 使用 `--max-steps 30000 --schedule-total-steps 60000`，VLA-only 则设置 `max_steps: 30000` 和 `schedule_total_steps: 60000` 并更换输出目录。两组均取 `step-30000.pt`，在下文同一套配对评测入口运行。

## 公平性检查

在仓库根目录执行以下命令，不需要下载模型。

```bash
python -m unittest discover -s tests -v
```

[公平性测试](tests/test_fairness.py) 用[首轮配置](tests/legacy_60k.yaml)和[历史代码节选](tests/legacy_reference.py)分别构建两组，比较当前三视图、状态、动作标签和末尾补齐，核对共享参数初始化和迁移结果。固定随机数后，单独对旧模型的动作损失反传，检查其与新模型的动作损失、共享梯度、一次 AdamW 更新及推理结果是否逐元素相等。另测模拟世界模型的对齐损失确实对共享骨干产生非零梯度。历史代码仅用于测试，不进入训练。

若两组真实训练目录都保留 settings、provenance、statistics、model_config 和各 rank 的 initialization、runtime 文件，可继续核对数据清单与 Pretrain 哈希、归一化、迁移分组、调度及所有 rank 的实际 batch。

```bash
python -m robotwin_adapt.audit_runs "$LEGACY" "$ONLY"
```

该检查验证训练启动记录，不证明训练完成。评测对比还会检查原始 `step-N.pt` 文件名中的步数。续训可能从 1 重新计步，因此必须使用首轮目录并核实初始化来源。不要只根据同名文件判断累计步数。

**解释限制**　两组按相同更新次数和样本预算比较，计算量不同。完整 legacy 将预测器梯度纳入全局裁剪，所以差值包含这项间接作用。即使单次测试完全一致，也不能推出历史训练的每一步随机噪声完全相同。推荐多组配对训练种子，并在同一批场景分别报告训练内和留出任务的结果。

## 配对闭环评测

在可同时导入仿真与模型依赖的环境中使用。要求 RoboTwin 版本前缀 `2eeec322`，并检查 Zero-WAM 对两个任务的成功条件。将 `ROBOTWIN`、`ZERO_WAM` 设为对应仓库目录，`LEGACY` 和 `ONLY` 设为各自含 `model_config.json`、`statistics.json` 和权重的目录。跨机器时可用 `VLA_QWEN_PATH` 覆盖 Qwen 本地路径。

```bash
common=(--robotwin-root "$ROBOTWIN" --zero-wam-root "$ZERO_WAM" --bank bank.json)
python -m robotwin_adapt.eval_robotwin prepare-seeds "${common[@]}" --seeds 0 --trials 50
python -m robotwin_adapt.eval_robotwin rollout "${common[@]}" --legacy-reference \
  --run "$LEGACY" --checkpoint "$LEGACY/step-60000.pt" --records legacy.jsonl
python -m robotwin_adapt.eval_robotwin rollout "${common[@]}" \
  --run "$ONLY" --checkpoint "$ONLY/step-60000.pt" --records only.jsonl
python -m robotwin_adapt.compare bank.json legacy.jsonl only.jsonl
```

示例默认 7 个留出任务。评全部 50 个任务时，在 `common` 数组中加入 `--tasks` 和相同的 50 个任务名。已有本驱动兼容的场景库时跳过建库。历史 MCC 使用独立仿真和策略进程，其场景文件格式与这里的 bank 不同。不能直接把新场景上的结果和历史汇总分相减。

`--legacy-reference` 只在评测生效。它检查旧配置，去掉两个世界模型子树后严格加载所有 VLA 权重，**不重置动作接口**。两组按同一场景种子运行，使用同一动作解码器。比较工具核对场景、指令、统计量、执行步数及协议是否匹配。`jepa_gain_pp` 为 legacy 成功率减去 action-only 成功率，单位为百分点。正值表示 JEPA 组更好。

## 验证范围

离线测试覆盖合成数据预检、动作尾部补齐、预训练迁移、权重保存、优化器精度、模型前反向、推理和配对计分。模型数值测试使用替代骨干与缩小的真实 DiT 实现。完整 H50 动作头另做空权重结构检查。已比对首轮清单的全部 2,100 个轨迹编号与顺序，并用公开 adjust_bottle 第 42 号轨迹核对转换结果。该样本的状态、动作、时间戳和三路图像与原训练数据逐数组哈希一致。尚未在全新机器上完整重下并转换全部数据，真实 Pretrain 加载、八卡完整训练和闭环仍需实测。
