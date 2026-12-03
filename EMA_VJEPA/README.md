# EMA_VJEPA

默认采用原版 VLA-JEPA 的时间错位预测。把机器人三视图的 8 帧按相邻两帧分成 A、B、C、D 四组。在线 V-JEPA2 和 EMA 教师各自编码完整 ABCD，使用两份独立权重。预测器接收在线输出的前三组以及 Qwen 的条件 token，目标取教师输出的后三组。对齐关系为 A 位置预测 B、B 位置预测 C、C 位置预测 D，按位置计算特征 L1。在线编码器参与反向传播，每次成功执行优化器更新后，教师以动量 0.999 跟随在线编码器。[默认训练配置](configs/human_native_12fps_joint_ema_30k.json) · [启动命令与工作记录](docs/VJEPA2_EMA_修改记录_20261203.md)

| EMA 训练模式 | 在线编码器实际收到的机器人画面 | 教师的目标 |
| --- | --- | --- |
| 默认 `full_clip` | 一次收到 ABCD，取输出的 A、B、C 位置 | 一次收到 ABCD，取输出的 B、C、D 位置 |
| 备用 `causal_prefix` | 分别收到 A、AB、ABC；每次只取最后一个位置 | 同上 |

**默认模式的时间信息。** V-JEPA 视频特征保留双向时间上下文。因此，原版预测器即使带有因果掩码，也无法从 `zA` 里移除编码阶段已经混入的信息。这里的 `zA` 是整段 ABCD 编码后 A 位置的输出，它可能包含来自 B、C、D 的信息。原版使用冻结的视频编码器，一次前向产生输入和目标；这里沿用其切片方式，使用可训练的在线编码器和单独的 EMA 教师。[原版切片与损失](https://github.com/ginwind/VLA-JEPA/blob/ec907778b4af46a45742baf5ebfb2e055560346e/starVLA/model/framework/VLA_JEPA.py#L165-L196)

**作者的解释。** 作者说明，避免未来信息进入的是 VLM 产生的潜在动作条件。视觉分支沿用预训练视频编码器的双向注意力，以保留连续运动信息。作者报告，把各帧拆开独立编码后，下游表现变差。这项比较考察的是逐帧编码，不能据此判定整段编码优于保留过去信息的前缀编码。[作者在 issue #29 中的两次回应](https://github.com/ginwind/VLA-JEPA/issues/29)

**备用方案。** 第一道题中，在线编码器只看 A 算出特征，这次前向根本没收到 B、C、D 的像素；目标使用 EMA 教师看完整段后给出的 `zB`。后两道题依次由 AB、ABC 提供输入。复用同一训练命令，把 `--config` 指向下方备用配置即可。两种配置使用不同的输出目录，使用相同的训练起点、种子和 EMA 动量。[备用训练配置](configs/human_native_12fps_joint_ema_prefix_30k.json)

## GitHub 已发布版本核验（2026-12-03）

核对本仓库全部 6 个远端分支的提交、正式配置及其编码入口。下表列出各分支自己的训练配方，所有这些配方都以完整片段的后续位置作为监督目标。

| 分支 / 正式配方 | 送入预测器的视觉特征 | V-JEPA2 的更新方式 |
| --- | --- | --- |
| [main / RoboTwin](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/a2be043bc85ff6eb4cd11b5c8b48eb7d3c7c4c1b/cluster/hanhai/full.yaml#L8) | A、AB、ABC 前缀 | 冻结 |
| [K50/H32 机器人基线](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/4c9aa20d197188f4acfcd2b0681150f56f7ae944/configs/robotwin_h50_exec32.yaml#L10) | 前缀 | 冻结 |
| [K50/H32 人类示范](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/d883186a3800c4917f8b52f8701bede502b1e888/configs/human_native_12fps_formal.yaml#L20) | 前缀 | 冻结 |
| [LeRobot EEF16](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/4b99c0dceba4e6480a31c6d6035f2dd3b296bfd8/lerobot_robotwin_finetune/policy_setup.py#L136-L164) | 适配器显式设置 `causal_world_model_context=True`，双腕视频按前缀编码 | 冻结 |
| [机器人与人类示范联合 30k](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/9fca6d650f68ee69dbaea07177445040e43c6392/configs/human_native_12fps_joint_30k.json#L21-L57) | 前缀 | 在线编码器可训练，目标分支停止梯度，两侧共享权重 |
| [EMA 首次发布](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/31cac0fd008b80352ee0960d12d96f70335abd11/EMA_VJEPA/configs/human_native_12fps_joint_ema_30k.json#L21-L58) → 当前 EMA 目录 | 首版为前缀；本版默认整段，可切换前缀 | 在线编码器可训练，目标编码器独立做 EMA |

仓库还保留了 `legacy` 路径：冻结编码器整段编码一次，再将同一输出错位切片。绕开 RoboTwin 配置、直接使用缺少 `context_mode` 的旧框架入口会回退到该路径。表格描述的是已提交的训练配置；具体历史作业可用运行目录的 `model_config.json` 再核对。[框架回退值](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/a2be043bc85ff6eb4cd11b5c8b48eb7d3c7c4c1b/starVLA/model/framework/VLA_JEPA.py#L190) · [两条编码路径](https://github.com/Zhuang0v0/VLA-JEPA-robotwin/blob/a2be043bc85ff6eb4cd11b5c8b48eb7d3c7c4c1b/robotwin_adapt/world_model.py#L15-L36)

## 原联合训练基线

本分支从机器人数据训练的 **60,000 步权重**初始化，加入 12 FPS 人类示范视频作为策略输入，在 43 个训练任务上继续优化动作预测与世界模型。联合阶段计划训练 **30,000 个优化器步**，单独计步。另有 7 个任务用于未见任务评测。

## 联合训练的数据集

机器人轨迹和人类示范视频均来自 **Robbyant-Research/HumanGen** 的 **Simulation ICL（RoboTwin 2.0）** 子集。[HumanGen 数据集（训练所用版本）](https://huggingface.co/datasets/Robbyant-Research/HumanGen/tree/971d12e942bf101c0d47716f928b1c044d02ac71)

- **机器人示范**沿用 60k 基线的训练清单：43 个任务、2,100 条轨迹。`robotwin_data/` 提供任务文字指令、头部与双腕三路 RGB 视频，以及用于动作预测的 16 维双臂末端状态和动作。
- **人类示范**取自 `human_data/robotwin/`。根据官方配对清单，为每条训练轨迹匹配一段生成的人类 RGB 示范视频，按 12 FPS 采样后作为策略的上下文输入。2,100 条训练轨迹共匹配 **852 段不同的视频**，多条机器人轨迹可以共用同一段示范。[官方配对清单](https://huggingface.co/datasets/Robbyant-Research/HumanGen/blob/971d12e942bf101c0d47716f928b1c044d02ac71/icl_configs/ICL_config_robotwin.json)

## 联合训练设置

| 联合训练设置 | 取值 |
| --- | --- |
| 批量 | 8 张 GPU × 每卡 8 个样本，梯度累积 1 次，全局 batch 64 |
| 世界模型 | 解冻 V-JEPA 因果上下文编码路径，目标特征停止梯度 |
| 损失 | 总 loss = action loss + 0.1 × 原始 WM loss |
| 学习率 | 峰值 2 × 10⁻⁶，预热 1,000 步 |
| 动作 | 预测 50 步，执行 32 步 |
| 采样 | 每次以 1/43 的概率选任务，再从该任务的有效窗口中均匀有放回抽取，窗口可重复 |

[联合训练实际配置](configs/human_native_12fps_joint_30k.json)记录了本次运行的模型、数据和输出路径。迁移到其他机器时，先替换相应路径，并准备匹配的 H50 训练预检报告。训练入口如下。

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc_per_node=8 \
  -m robotwin_adapt.human_train --config configs/human_native_12fps_joint_30k.json \
  --preflight-report /path/to/preflight.json
```

## 早期机器人数据训练与适配记录

目标：**VLA-JEPA Pretrain 权重 → 三视角 RoboTwin 43任务微调 → 7个未见任务评测**。首阶段只用文字指令，不加入人类演示，不重复Zero-WAM大规模预训练。

**2026-11-22，已从双卡 `step-8000.pt` 在两节点、四张 A100 80GB 上启动训练。** 每卡 batch 20、全局 batch 80，学习率从原双卡第 8000 步位置继续，新优化器执行剩余 22000 次更新，每 1000 步保存一次模型。真实样本梯度和 checkpoint 对比确认世界模型预测器正在更新。RoboTwin 策略评测待完成。[世界模型核查与四卡配方](docs/WORLD_MODEL_AUDIT_20261122.md) · [双卡配方与测速](docs/DUAL_GPU_WARMSTART_20261121.md) · [单卡配方](docs/TRAINING_RECIPE_BATCH80_20261119.md)

上游固定为 [ginwind/VLA-JEPA](https://github.com/ginwind/VLA-JEPA) `ec907778b4af46a45742baf5ebfb2e055560346e`。保留原许可证及第三方声明；[原文件哈希](docs/upstream_manifest.json)、[原README](docs/UPSTREAM_README.md)。保留的原examples/scripts不代表RoboTwin入口，以下命令为准。

已准备独立基线，使用新增四卡和当前四卡中先就绪的一套资源，从 VLA-JEPA Pretrain 起点训练 30000 步，每 1000 步保存一次。新增四卡获批后可直接启动，原四卡需完成当前训练后接续。学习率和更新计数从 0 开始。[基线配方、资源选择与验收](docs/PRETRAIN_BASELINE_30000_20261122.md)

## 审核与初始化

检查点已有Qwen-VL、V-JEPA2、世界模型预测器及动作模块；**加载张量是初始化，不保证原功能仍然适配**。[代码审核](docs/CODE_REVIEW.md)、[实施方案](docs/ADAPTATION_PLAN.md)。

| 模块 | partial默认实验 | reset_heads对照 |
|---|---|---|
| Qwen-VL | 加载预训练，低LR微调 | 同左 |
| V-JEPA2 | 加载，冻结并eval | 同左 |
| 世界模型内部Transformer | 加载兼容权重 | 整个预测器重置 |
| 世界模型两端投影 | 重置；2048维改为3072维 | 随预测器重置 |
| 动作内部DiT | 加载兼容权重 | 整个动作模块重置 |
| 动作encoder/decoder/state encoder | 按新语义整模块重置，即使部分张量同形状 | 随动作模块重置 |

三视角固定为high、left wrist、right wrist。单路V-JEPA2输出1024维，拼接后3072维。双臂动作/状态内部各16维，每臂xyz+xyzw四元数+gripper。固定 RoboTwin 版本的原生顺序是 **wxyz**，在数据导入、环境观测、执行命令三个边界显式转换。位置差保留世界坐标轴，旋转差为R_anchor^-1 R_target；训练和部署都以每次重规划当前状态作参考，非Zero-WAM的episode初始参考。

默认WM上下文`causal_prefix`逐tubelet编码原始帧前缀，完整视频只供target；`legacy`可对照。因果性按tubelet边界定义，不是逐原始帧。三视角、动作改造和因果目标都需要重新适配。

## 安装与训练

建议Linux/Python3.10，先按CUDA安装torch2.6.0、torchvision0.21.0，再安装与Python/Torch/CUDA/CXX11 ABI匹配的FlashAttention2。

```bash
python -m pip install -r requirements-robotwin.txt
python -m pip install -e . --no-deps
```

模型和RoboTwin/SAPIEN依赖须单独验证；本版rollout是进程内接口，需要同一环境满足两者。瀚海使用独立 simulator venv，通过搜索路径复用模型环境的 PyTorch；安装 SAPIEN3.0.0b1、mplib0.2.1、CuRobo0.7.6及用户态 Vulkan 加载器。基础导入、34项代码测试和 pip check 已通过；CuRobo 的五个 CUDA 扩展已编译，实际 GPU 导入、RT 渲染及控制仍待分配 GPU 后验证。

准备VLA-JEPA Pretrain、Qwen3-VL-2B-Instruct、vjepa2-vitl-fpc64-256。使用RoboTwin原始RGB/状态/动作，不使用Wan latent。先完成[数据契约](docs/DATA_CONTRACT.md)，再填写`configs/robotwin.yaml`的本地路径。

```bash
# source显式映射parquet列、相机视频与时间关系；不猜测控制语义。
python -m robotwin_adapt.prepare_data --source /data/source.json --output /data/robotwin_eef
python -m robotwin_adapt.train --config configs/robotwin.yaml --preflight-only
# 为正式训练修改为另一个尚不存在的output目录。
accelerate launch --num_processes 1 -m robotwin_adapt.train --config configs/robotwin.yaml
```

预检强制43任务、7任务隔离、完整时间窗口，重算训练统计量。公开 HumanGen 数据使用 `convert_humangen` 分片转换为每 episode 的内存映射 `.npy`，保留 NPZ 小样本接口。视频 PTS、next-state 标签关系和动作往返逐轨迹检查；源视频损坏须核对官方 SHA、第二解码器及明确清单，整条轨迹过滤并记录。流程见[数据契约](docs/DATA_CONTRACT.md)。

配置中的30K更新、LR、batch与warmup是待验证起点，不是论文复现配方。每次运行保存模型配置、统计量、源权重哈希与加载/重置清单。当前`.pt`只保存模型快照，不含优化器续训状态，不提供精确resume。

## 评测

参考 [Zero-WAM协议](https://github.com/robbyant-research/Zero-WAM)，模型仍为VLA-JEPA。安装RoboTwin `2eeec322`和资产，按Zero-WAM INSTALL安装stamp_seal、move_stapler_pad两个成功判据文件。driver核对版本和文件hash，不自行覆盖模拟器。

```bash
python -m robotwin_adapt.eval_robotwin prepare-seeds \
  --robotwin-root /opt/RoboTwin --zero-wam-root /opt/Zero-WAM \
  --bank /results/seed_bank.json --seeds 0 1 2 --trials 100

python -m robotwin_adapt.eval_robotwin rollout \
  --robotwin-root /opt/RoboTwin --zero-wam-root /opt/Zero-WAM \
  --bank /results/seed_bank.json --run /runs/robotwin_partial_causal \
  --checkpoint /runs/robotwin_partial_causal/step-30000.pt \
  --records /results/partial_causal.jsonl --execute-steps 1

python -m robotwin_adapt.summarize --records /results/partial_causal.jsonl \
  --accepted-seeds /results/seed_bank.json --output /results/summary.json
```

共享expert有效初态与固定文字指令bank。0/1/2是本项目选定seed，不声称论文列明了该值。正式每模型7×3×100=2100回合；重复任务、缺失回合、初态不同均报错。先算每seed任务宏平均，再报告跨seed均值与总体标准差(ddof=0)。

固定文字清单、执行步长1与文字条件均须声明，不与Zero-WAM人类演示主结果混称同条件。模型运行错误不可静默换seed，修复后完整重跑。

## 验证

```bash
python -m unittest discover -s tests -v
python -m compileall -q robotwin_adapt starVLA tests
```

动作往返、任务隔离、时间窗口、拼接、初始化与未来扰动测试通过，只证明对应机制，不代表已训练或已完成模拟器闭环。
