# RoboTwin 单卡 batch80 训练配方

用户明确要求直接训练、不加入完整resume、每1000步保存中间checkpoint。本次在现有分配1345825的gnode16、一张A100-SXM4-80GB上运行；没有另行申请GPU，也没有使用追加申请的两张卡。训练使用冻结源码fd1f051，从VLA-JEPA Pretrain重新初始化，不接续此前停止在632步且没有长训快照的运行。

本配方是当前RoboTwin适配实验的起点，不是Zero-WAM的完整预训练流程，也未声明复现论文最终成功率。

启动检查51项通过，耗时34.892秒。已确认连续3次真实优化器更新，loss和梯度均有限；后两步分别41.34秒和41.71秒。该记录是启动时点观测，不是后续全部训练的完成保证。

## 实际配置

| 项目 | 本次设置 |
|---|---|
| 数据 | 已验收的43任务、2143条真实轨迹、442679个完整窗口 |
| 任务隔离 | 7个未见任务不进入训练 |
| 条件 | 当前三视角RGB、16维状态与文字任务指令；视频供WM训练，不使用人类演示 |
| 视角 | high、left wrist、right wrist |
| 视频/动作窗口 | 8帧、未来7个动作；双臂16维相对动作与16维状态 |
| 初始化 | VLA-JEPA Pretrain，partial加载兼容骨干；动作语义接口和WM两端投影重置 |
| V-JEPA2 | 冻结并保持eval；三个视角输出拼接为3072维 |
| WM上下文 | causal_prefix：上下文只编码对应帧前缀，完整未来视频用于目标 |
| 损失 | action flow-matching loss + 0.1 × WM L1 loss |
| 动作噪声重复 | 实际forward每个样本重复4次；读取trainer.repeated_diffusion_steps的默认值 |
| GPU/精度 | 1张A100 80GB、BF16混合精度、梯度检查点开启、KV cache关闭；动作分支显式FP32 |
| batch | 每卡80，梯度累积1，有效batch80 |
| 优化器 | AdamW，betas=(0.9,0.95)，weight_decay=0.01 |
| 基础学习率 | 预训练兼容参数1e-5；新初始化参数1e-4 |
| 预训练参数延迟 | 前500个优化器更新LR=0；仍计算梯度及优化器状态，不称为冻结 |
| LR调度 | 1000步线性warmup，乘以余弦衰减因子，余弦最低为基础LR的0.1 |
| 梯度裁剪 | max_grad_norm=1.0 |
| 总更新上限 | 30000步；约240万窗口样本，约5.42轮数据遍历 |
| 数据加载 | shuffle=True、drop_last=True、num_workers=0 |
| 随机种子 | 42 |
| checkpoint | 每1000步一次，保留所有这些快照；没有首步或高频额外保存 |

学习率、500步延迟、1000步warmup及30000步上限沿用原配置，没有按batch8到80的变化自动缩放。实际LR在更新计数为s（从0起）时为：

```text
base_lr × min((s+1)/1000, 1)
        × [0.1 + 0.9 × 0.5 × (1 + cos(pi × min(s/30000, 1)))]
```

预训练参数组在s<500时覆盖为0。以上是优化器更新数，不是microbatch数。当前每更新消耗80个窗口样本。

上游model_config中的framework.action_model.repeated_diffusion_steps=8并不是本forward读取的键；实际读取trainer.repeated_diffusion_steps，缺省为4。本次保持已做过显存测试的实际行为，不在运行中改动该值。上游trainer中的其他LR/步数默认字段也不替代本入口实际full.yaml的优化器配方。

## checkpoint 与 resume

输出目录：

```text
/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261119_batch80_1000ckpt_1345825/full
```

模型快照为step-1000.pt、step-2000.pt，依此类推；30000步正常完成时保存最后一个快照。写入先落临时文件并fsync，再原子替换为目标文件；完成后记录checkpoints.jsonl。此轮save_first_checkpoint=false、save_every=1000、keep_recent_checkpoints=null。

**当前不支持完整resume。** 快照是供现有eval使用的原始模型state_dict，不保存AdamW状态、随机状态或数据读取位置；文件名带步数不代表可以精确续训。没有添加--resume，也不把重新初始化称为resume。

## 运行及证据

使用现有allocation内的srun step，脱离本地SSH会话持续运行。启动时验证可见设备恰为GPU-35ad479a-07b7-39b3-82b4-5e9850829e20，且GPU没有已有模型进程占用。核对manifest、真实控制验收收据关联和预检SHA，再运行回归检查与正式训练。

- [实际YAML](TRAINING_RECIPE_BATCH80_20261119.yaml)
- [启动状态快照](TRAINING_BATCH80_START_20261119.json)
- [初始真实更新指标](TRAINING_BATCH80_INITIAL_METRICS_20261119.jsonl)
- [本轮回归检查日志](CPU_TEST_RESULTS_BATCH80_20261119.txt)
- [实际GPU与Slurm步骤](TRAINING_BATCH80_GPU_START_20261119.txt)

根目录的status.json、full.log及full/metrics.jsonl才是持续更新的远端状态。以上Git文件为启动时点快照。当前分配时限到北京时间2026-11-29 07:42:40，不自动续期；30000步是训练目标，是否能在剩余时限内完成取决于实际吞吐。
