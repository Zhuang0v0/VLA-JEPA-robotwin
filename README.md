# VLA-JEPA → RoboTwin：预训练初始化与重新适配

目标：**VLA-JEPA Pretrain 权重 → 三视角 RoboTwin 43任务微调 → 7个未见任务评测**。首阶段只用文字指令，不加入人类演示，不重复Zero-WAM大规模预训练。

**状态：研究实现与验证工具。尚未完成真实数据专家回放、完整模型GPU训练或模拟器rollout，不能据此报告成功率或宣称严格复现。** 具体证据见 [VALIDATION](docs/VALIDATION.md)。

上游固定为 [ginwind/VLA-JEPA](https://github.com/ginwind/VLA-JEPA) `ec907778b4af46a45742baf5ebfb2e055560346e`。保留原许可证及第三方声明；[原文件哈希](docs/upstream_manifest.json)、[原README](docs/UPSTREAM_README.md)。保留的原examples/scripts不代表RoboTwin入口，以下命令为准。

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

三视角固定为high、left wrist、right wrist。单路V-JEPA2输出1024维，拼接后3072维。双臂动作/状态各16维，每臂xyz+xyzw四元数+gripper。位置差保留世界坐标轴，旋转差为R_anchor^-1 R_target；训练和部署都以每次重规划当前状态作参考，非Zero-WAM的episode初始参考。

默认WM上下文`causal_prefix`逐tubelet编码原始帧前缀，完整视频只供target；`legacy`可对照。因果性按tubelet边界定义，不是逐原始帧。三视角、动作改造和因果目标都需要重新适配。

## 安装与训练

建议Linux/Python3.10，先按CUDA安装torch2.6.0、torchvision0.21.0，再安装与Python/Torch/CUDA/CXX11 ABI匹配的FlashAttention2。

```bash
python -m pip install -r requirements-robotwin.txt
python -m pip install -e . --no-deps
```

模型和RoboTwin/SAPIEN依赖须单独验证；本版rollout是进程内接口，需要同一环境满足两者。不能默认LIBERO环境可直接运行RoboTwin。保留的transformers4.57.0与上游接口一致，完整GPU冒烟仍待完成。

准备VLA-JEPA Pretrain、Qwen3-VL-2B-Instruct、vjepa2-vitl-fpc64-256。使用RoboTwin原始RGB/状态/动作，不使用Wan latent。先完成[数据契约](docs/DATA_CONTRACT.md)，再填写`configs/robotwin.yaml`的本地路径。

```bash
# source显式映射parquet列、相机视频与时间关系；不猜测控制语义。
python -m robotwin_adapt.prepare_data --source /data/source.json --output /data/robotwin_eef
python -m robotwin_adapt.train --config configs/robotwin.yaml --preflight-only
# 为正式训练修改为另一个尚不存在的output目录。
accelerate launch --num_processes 1 -m robotwin_adapt.train --config configs/robotwin.yaml
```

预检强制43任务、7任务隔离、完整时间窗口，重算训练统计量。NPZ按episode加载并缓存最后一个episode，适合先核查；大规模随机采样前应测I/O并实现等价分片缓存。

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
