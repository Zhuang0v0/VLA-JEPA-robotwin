# VLA-JEPA Legacy · RoboTwin H50/K32

这里发布 2026 年 12 月 7 日首轮 Legacy 训练的可配置版本。保留完整的 VLA、冻结的 V-JEPA 2 和可训练的 latent world predictor。默认从原始 Pretrain 权重开始，训练 **60,000 次优化器更新**。改训练长度只需改一个数。

[训练配置](configs/legacy.yaml) · [训练入口](robotwin_adapt/train.py) · [加速实现](robotwin_adapt/fast_inputs.py) · [VLA-only 消融分支](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/tree/codex/legacy-vla-only)

## 1. 选择训练长度

在仓库根目录执行。以下命令假设已经有可用的训练环境和单节点 8 卡分配。任选一条训练命令。

```bash
# 沿用 12 月 7 日的 60k 配方
bash scripts/train.sh

# 从 Pretrain 开始训练 90,000 步，余弦周期也设为 90,000
bash scripts/train.sh --max-steps 90000

# 只跑原 60k 训练计划的前 30,000 步，保持原来的学习率曲线
bash scripts/train.sh --max-steps 30000 --schedule-total-steps 60000
```

也可以直接改 [configs/legacy.yaml](configs/legacy.yaml) 的 `max_steps`。`schedule_total_steps` 默认引用它。命令行的 `--max-steps` 优先，并自动设置完整周期；若想使用更长周期，同一次命令显式传 `--schedule-total-steps`。步数必须是正整数，不要求是保存间隔的倍数。

**两种 30k 实验的区别**　只给 `--max-steps 30000` 会把余弦衰减压缩到 30k。若要对比过去 60k 训练的中间快照，使用上面的第三条命令。改变调度长度会改变中间更新时的学习率。默认热身仍是 1,000 步，前 500 步已加载参数组的学习率为 0。极短训练仅适合检查流程。

`--max-steps 120000` 会从原始预训练权重重新训练 120k。历史 60k 后重置优化器再续训 60k 是另一组实验。此分支的模型快照不包含优化器和随机数状态。

## 2. 环境与数据

推荐复用原训练环境。新环境先安装匹配 CUDA 的 PyTorch 2.6.0、torchvision 0.21.0，再安装 [Python 依赖](requirements-robotwin.txt) 和匹配 PyTorch、CUDA、Python、C++ ABI 的 FlashAttention 2。仓库不包含模型权重、数据、仿真资产或服务器凭据。

```bash
export VLA_ROOT="$HOME/vlajepa_context_scaling"
export PYTHON_BIN="$VLA_ROOT/eval/envs/model/bin/python"
# 在其他环境也可以使用 export PYTHON_BIN="$(command -v python)"
export PREFLIGHT_REPORT="$VLA_ROOT/robotwin_validation/h50_k32_stage_a_20261125_8gpu/preflight_train/preflight.json"
```

训练启动脚本开启离线加载。默认需要下列文件和目录，均相对 `VLA_ROOT`。路径不同可复制 YAML 并设置 `export CONFIG=/path/to/my.yaml`。

| 路径 | 用途 |
| --- | --- |
| `models/VLA-JEPA/Pretrain/checkpoints/VLA-JEPA-pretrain.pt` | 原始预训练权重 |
| `models/Qwen3-VL-2B-Instruct` | 视觉语言骨干与 tokenizer |
| `models/vjepa2-vitl-fpc64-256` | 冻结视频编码器与处理器 |
| `robotwin_validation/h50_k32_stage_a_20261125_8gpu/split/train_manifest.json` | 训练清单，含任务、指令、轨迹路径及数据契约 |

使用 HumanGen Simulation ICL 的 RoboTwin 2.0 机器人示范。原始划分共 43 个训练任务、2,100 条轨迹和 448,611 个训练窗口，另留 7 个未见任务。加载器接受每条轨迹的 NPY 目录或 NPZ 包，字段为 `state`、`action`、`timestamp`、`cam_high`、`cam_left_wrist`、`cam_right_wrist`。RGB 为 uint8，状态和动作为双臂 16 维绝对末端位姿与夹爪，四元数顺序 xyzw。详见 [数据检查](robotwin_adapt/data.py)。

### 启动前检查

```bash
# 只打印解析后的计划和最终快照位置，不加载模型、数据，不创建输出目录
"$PYTHON_BIN" -m robotwin_adapt.train --config "${CONFIG:-configs/legacy.yaml}" --max-steps 90000 --print-plan

# 可选。没有原预检报告时，重新生成数据统计
unset PREFLIGHT_REPORT
"$PYTHON_BIN" -m robotwin_adapt.train --config "${CONFIG:-configs/legacy.yaml}" --preflight-only
```

复用已有报告时会校验清单 SHA-256、数据契约、任务、窗口和补齐统计。若创建了新报告，可把 `PREFLIGHT_REPORT` 指向打印目录下的 `preflight.json`。也可不设置此变量，在训练开始时计算统计。预检目录带 `-preflight` 后缀。

### 多节点训练

启动脚本只在已有分配中运行，不申请或取消作业。先检查节点、可见 GPU 和剩余时间。每节点启动一个 torchrun 进程，总计 8 个训练进程。12 月 7 日使用两节点、每节点 4 张 A100。

```bash
export NNODES=2
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT=29678
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=32 \
  --cpu-bind=none --gres=gpu:a100:4 --kill-on-bad-exit=1 \
  bash scripts/train.sh --max-steps 90000
```

回到单节点时取消设置 `NNODES`、`MASTER_ADDR` 和 `NODE_RANK`。短测可加 `--benchmark-updates 5`，真实执行 5 次更新，前 2 次不计时，写入独立的 `-benchmark` 目录，不保存权重。短测使用独立采样生成器，不应用它替代正式训练。

## 3. 12 月 7 日实验配置

| 项目 | 默认值 |
| --- | --- |
| 初始化 | seed 42，Pretrain partial 迁移，动作与状态接口、世界模型输入输出投影重置 |
| 动作策略 | Qwen3-VL-2B-Instruct、DiT-B、当前三路 224×224 RGB、语言指令、16 维状态 |
| 查询与预测 | 保留 28 种 latent token，实际用 3 组 × 8 个，另有 32 个动作 query。预测 50 步，闭环执行最多 32 步 |
| 动作监督 | 相对当前状态的末端目标。轨迹末尾重复最后一个绝对目标并继续监督。flow matching 每条样本重复 4 次，推理 4 步 |
| 世界模型 | 三视角，8 帧，tubelet 大小 2。Legacy 一次编码整段，用前 3 个状态预测后 3 个状态。含补齐视频帧的样本不贡献世界模型损失 |
| 目标函数 | `action_loss + 0.1 × world_L1`。日志的 `wm_loss` 已乘权重 |
| 批大小 | 8 卡 × 每卡 16 × 梯度累积 1，全局 128。每进程 2 个常驻数据 worker，预取因子 1 |
| 优化器 | AdamW，β=(0.9, 0.95)，weight decay 0.01，全局梯度裁剪 1.0 |
| 学习率 | 已加载组峰值 1e-5，新组峰值 1e-4，动作位置嵌入使用新组学习率。线性热身乘余弦系数，余弦下限为峰值的 10% |
| 精度 | 可训练参数 FP32，骨干 BF16 自动混合精度，动作头 FP32，开启梯度检查点，禁用训练 KV cache |

[模型模板](scripts/configs/vlajepa_libero_ft.yaml) 继承上游字段，RoboTwin 由 [runtime.py](robotwin_adapt/runtime.py) 覆盖为 H50。训练实际使用 `configs/legacy.yaml` 的步数和优化器参数。动作头中的 `repeated_diffusion_steps: 8` 是历史字段，前向读取 `trainer` 下的值，缺省为 4。

## 4. 加速优化

默认 `CAUSAL_FAST_INPUTS=1`。这是历史环境变量名，实际世界模型模式由 `world_context: legacy` 决定。

- [后台预处理](robotwin_adapt/fast_inputs.py) 并行准备下一批 Qwen 输入和视频像素，在 CPU 提前定位 query，使用锁页内存与非阻塞传输。
- [CUDA Graph](branch_snapshot/frozen_world_graph.py) 在 DDP 包装前预热并捕获冻结、处于 eval 模式的 V-JEPA 编码器。固定批大小、输入形状和精度，重放后克隆结果，避免覆盖反向传播依赖的张量。
- [RoPE 缓存](branch_snapshot/vj2_modules.py) 在预测器中复用相同几何网格的旋转因子。缓存不进入模型权重。未对动作损失或预测目标做近似。

单节点可用 `CAUSAL_FAST_INPUTS=0 bash scripts/train.sh --output "$VLA_ROOT/robotwin_training/legacy-eager-test" --benchmark-updates 5` 检查普通路径。比较速度时保持硬件、批大小和预热一致。历史 8 卡 Legacy 训练曾观察到约 2.98 秒/步，含快照写盘。该数字来自历史运行，未在本次发布中重新测量。

## 5. 保存、评测与消融

默认输出为 `$VLA_ROOT/robotwin_training/legacy_h50_k32/steps-N-schedule-S-seed-42`，其中 N 是更新数，S 是调度长度。可用 `--output /path/to/new-run` 指定新目录。已有目录会报错退出。每 1,000 步及最后一步原子发布 `step-N.pt`，保留最近两份和每 5,000 步的里程碑。即使 N 不是 1,000 的整数倍也会保存。权重保持完整的原始 state_dict 格式。

- `settings.yaml`、`runtime-rank*.json`、`initialization-rank*.json` 记录实际训练参数、加载与重置清单及来源哈希。
- `statistics.json`、`model_config.json` 与对应权重一起用于评测。换机器时可设置 `VLA_QWEN_PATH` 和 `VLA_VJEPA_PATH` 指向同版模型。
- `metrics.jsonl` 记录损失和学习率，`checkpoints.jsonl` 记录已发布的快照。训练不会自动发起闭环评测。

沿用历史 H50 的 [FP32 评测加载器](h50_policy_runtime.py)。完整权重按保存精度严格加载，推理只把 Qwen 和动作头放到 GPU。原通用评测入口仍可用。以下示例需要同时具备模型依赖、RoboTwin 版本前缀 `2eeec322`、仿真资产和 Zero-WAM 对应的成功条件文件。把 `ROBOTWIN`、`ZERO_WAM` 设为实际目录。

```bash
RUN="$VLA_ROOT/robotwin_training/legacy_h50_k32/steps-90000-schedule-90000-seed-42"
common=(--robotwin-root "$ROBOTWIN" --zero-wam-root "$ZERO_WAM" --bank bank.json)
# 首次生成。已具备相同协议的场景库时跳过
python -m robotwin_adapt.eval_robotwin prepare-seeds "${common[@]}" --seeds 0 --trials 50
python -m robotwin_adapt.eval_robotwin rollout "${common[@]}" --h50-fp32 \
  --run "$RUN" --checkpoint "$RUN/step-90000.pt" --execute-steps 32 --records legacy-90000.jsonl
```

示例默认 7 个未见任务。对比 JEPA 监督收益时，统一使用 [VLA-only 分支的配对评测入口](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/tree/codex/legacy-vla-only#配对闭环评测) 分别评两组。它会记录额外的配对校验字段，不要混用两套驱动生成的结果文件。两组应取相同训练步数、学习率周期、训练集、初始预训练权重、场景和指令。此实验只能衡量机器人微调阶段的 JEPA 监督。

## 6. 来源与回归验证

以 [H50 基线 4c9aa20](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/commit/4c9aa20d197188f4acfcd2b0681150f56f7ae944) 为共同历史，依据本地 `b46d6d8` 训练源码归档、12 月 5 日加速补丁和 12 月 7 日 Legacy 切换记录还原。发布范围为 H50 训练、评测和测试。去除了历史作业号、切换控制器及机器专属路径。

```bash
python -m unittest discover -s tests -v
```

[步数测试](tests/test_step_plan.py) 覆盖默认值、CLI 与 YAML、超出 60k 的计划、非法值、提前停止和最终快照。合成数据与小模型运行真实优化循环，对比同一调度前缀的权重，并通过 H50 加载器严格读回。[加速测试](tests/test_acceleration.py) 检查缓存前后注意力输出与梯度、预取顺序及最后一批。CPU 测试不覆盖多机通信、真实 GPU 图捕获和仿真成功率。
