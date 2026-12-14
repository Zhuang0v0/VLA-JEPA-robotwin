# Legacy VLA-only · RoboTwin H50/K32

**本分支的模型和训练配方以 [Legacy H50/K32 加速版 `codex/legacy-h50-configurable`](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/tree/codex/legacy-h50-configurable) 所收录的 12 月 7 日 Legacy 实现为基础修改。** 这是带 JEPA 监督的对照组。VLA-only 移除了视频编码器、latent world predictor 及其对齐损失，保留动作策略、两类 query、预训练迁移规则和机器人数据划分。

这个实验测量 **机器人微调阶段增加 JEPA 监督** 对闭环成功率的影响。两组都从同一份 VLA-JEPA Pretrain 开始，保留人类视频预训练带来的先验。不能据此判断人类视频预训练本身的贡献。

| 项目 | Legacy 首轮 60k | 本仓库 |
| --- | --- | --- |
| 机器人微调损失 | 动作损失 + 0.1 × 世界模型对齐损失 | 只有动作损失 |
| 额外视频分支 | V-JEPA 2 和 latent world predictor | 都不构建，不需要 V-JEPA 模型目录 |
| VLA 输入 | 三路当前 RGB、指令、当前 16 维状态 | 相同 |
| 策略 | Qwen3-VL-2B-Instruct、DiT-B、预测 50 步、执行 32 步 | 相同 |
| 训练 | 43 个任务、seed 42、8 卡 × 16、60,000 次更新 | 相同 |

**为什么保留 latent action query**　它在因果语言模型的动作 query 之前，后面的 token 可以读取它。原样注册 28 种 token，按顺序使用前三种各 8 次，再放 32 个 embodied action query。只有后者送进动作头。没有从 latent query 取特征做预测或对齐。删除这些 token 会额外改变 prompt、位置和注意力上下文。

## 代码来源与对照条件

可复核的对照版本为 [Legacy 58994f4](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/tree/58994f4752592ce9790cb5c6bf69db6f8991aadb)，参见[原训练配置](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/58994f4752592ce9790cb5c6bf69db6f8991aadb/configs/legacy.yaml)和[带 JEPA 的前向实现](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/58994f4752592ce9790cb5c6bf69db6f8991aadb/starVLA/model/framework/VLA_JEPA.py)。该版本整理自本地 `b46d6d8`、12 月 5 日加速补丁和 12 月 7 日首轮运行记录。两条 Git 分支共同起点为 `4c9aa20`，可配置版在 VLA-only 首次发布后整理上线。本分支可以独立运行。

- [模型](starVLA/model/framework/vla_only.py) 保留原 Qwen 包装和 [GR00T flow matching 动作头](starVLA/model/modules/action_model/GR00T_ActionHeader.py)。训练读取 `trainer.repeated_diffusion_steps=4`，对应原代码的默认值。旧动作头配置中的 8 不参与该计算。
- [数据](robotwin_adapt/data.py) 每个样本仅取头部、左右腕的当前图像。50 步标签采用原相对末端位姿编码，尾部复制最后一个绝对目标并监督。配置中的 `video_frames: 8` 仅保留旧预检报告和窗口统计的兼容性。
- [初始化](robotwin_adapt/checkpoint.py) 使用 Pretrain 的 partial 迁移。跳过 `vj_encoder.*` 和 `vj_predictor.*`，重置 action encoder、action decoder、state encoder。其余键名和形状必须匹配。新快照只含 VLA 权重。切勿将已在机器人数据上训练的 legacy 60k 当作新组初始权重。
- [训练](robotwin_adapt/train.py) 保留 FP32 可训练参数、BF16 前向、FP32 动作头、AdamW、原学习率和裁剪。加载组峰值 1e-5，新组 1e-4，位置嵌入使用新组学习率。前 500 步加载组学习率为 0，整体预热 1000 步，余弦衰减。日志只记录 `action_loss`。
- 同一 seed 无法保证与历史训练逐步使用相同的样本顺序和噪声。删掉模块会改变随机数消耗，共同梯度裁剪的范数也会改变。若差距很小，应用多个训练种子复核。

### 自定义步数时如何对齐

两组默认都从 Pretrain 训练 60,000 步。Legacy 分支支持 `bash scripts/train.sh --max-steps 90000`。本分支沿用 YAML 配置方式，**不要直接把 Legacy 的新命令行参数传给 VLA-only**。例如，两组都训练 90,000 步时，在本分支根目录执行以下命令生成独立配置。示例按单节点 8 卡编写。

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

## 训练

优先复用瀚海已有 model 环境。新环境先安装匹配 CUDA 的 PyTorch 2.6.0、torchvision 0.21.0 和兼容的 FlashAttention 2，再安装 `requirements.txt`。RoboTwin 仿真环境单独准备。默认文件路径见 [configs/vla_only.yaml](configs/vla_only.yaml)。模型和数据均未打包。

在仓库根目录执行。默认数据根目录为 `$HOME/vlajepa_context_scaling`，可提前设置环境变量 `VLA_ROOT`。以下命令使用已有资源，脚本不会申请卡。启动前核对分配、剩余时长与可见 GPU。训练默认输出到新目录 `robotwin_training/h50_k32_vla_only_60k/seed42`，目录已存在时退出。

```bash
root="${VLA_ROOT:-$HOME/vlajepa_context_scaling}"
export PYTHON_BIN="$root/eval/envs/model/bin/python"
export PREFLIGHT_REPORT="$root/robotwin_validation/h50_k32_stage_a_20261125_8gpu/preflight_train/preflight.json"
"$PYTHON_BIN" -m unittest discover -s tests -v
```

可复用原报告，训练时会核对 manifest 哈希和统计口径。原组为 448,611 个窗口。没有旧报告时可直接取消设置 `PREFLIGHT_REPORT`，也可先运行下面的独立预检。

```bash
"$PYTHON_BIN" -m robotwin_adapt.train --config configs/vla_only.yaml --preflight-only
export PREFLIGHT_REPORT="$root/robotwin_training/h50_k32_vla_only_60k/seed42-preflight/preflight.json"
```

单节点已分配 8 卡时，在该节点执行。短测做 5 次真实更新，写入独立的 `seed42-benchmark`，不保存模型。正式训练从 Pretrain 重新开始。

```bash
bash scripts/train.sh --benchmark-updates 5
bash scripts/train.sh
```

两节点各 4 卡时，在已分配的两节点作业中用下面的方式启动，每节点一个启动进程。

```bash
export NNODES=2
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=32 \
  --cpu-bind=none --gres=gpu:a100:4 --kill-on-bad-exit=1 bash scripts/train.sh
```

可用 `CONFIG` 指定另一份训练配置。每 1000 步原子发布一次 `step-N.pt`，保留最近两份和每 5000 步的里程碑。快照没有优化器状态。查看 `initialization-rank0.json`、`runtime-rank0.json`、`statistics.json` 和 `metrics.jsonl` 核对初始化、批大小和损失。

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

离线测试覆盖合成数据预检、动作尾部补齐、预训练迁移、权重保存、优化器精度、模型前反向、推理和配对计分。模型数值测试使用替代骨干与缩小的真实 DiT 实现。完整 H50 动作头另做空权重结构检查。真实 Pretrain 加载、分布式 GPU 训练和 RoboTwin 闭环仍需在目标环境验证。
