# 使用现有瀚海 GPU 分配执行训练

用户于2026-11-19明确要求取消旧预检、短训、完整训练作业，改用已有作业1345825的资源。旧预检1340933已TIMEOUT，1340934、1340935已由所有者取消。1345825本身保留。

该分配位于gnode16，包含一张A100-SXM4-80GB、8个CPU和64GB主机内存，原计划于2026-11-29 07:42结束。直接SSH认证被计算节点拒绝；通过当前用户的Slurm分配创建step可正常进入同一节点，并由Slurm设置CUDA_VISIBLE_DEVICES。

执行方式为现有分配内的step，不是重新sbatch申请GPU：

```bash
srun --jobid=1345825 --overlap --exact --nodes=1 --ntasks=1 \
  --cpus-per-task=8 --gres=gpu:a100:1 bash /absolute/run/launch.sh
```

`--overlap`允许step共享该分配中batch占卡脚本持有的资源。它只在现有分配内运行，不能扩大其CPU、内存或GPU配额。

## 当前运行目录

`/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261119_allocation1345825_v2`

- `code/`是固定Git源码归档，`DEPLOYED_REVISION.json`记录commit及archive SHA256。
- `execution_provenance.json`记录分配、节点、源码及验收清单/收据哈希。
- `status.json`记录当前阶段及各子进程退出状态。
- `checks.log`、`preflight.log`、`smoke.log`、`full.log`分别记录四阶段日志。
- `preflight/`、`smoke/`、`full/`是互不覆盖的输出目录。

`cluster/hanhai/allocation_pipeline.py`顺序执行完整回归、真实数据预检、两次真实数据优化器更新、30K更新训练。任一步失败均停止；不会继续长训。正式训练前核对真实控制收据与训练manifest保存的SHA一致。

短训使用batch1、梯度累积8，共16个microbatch；短训的预训练参数LR只在第一步保持0，第二步开始更新，以覆盖两类参数组。完整训练仍采用既定500步接口warmup、batch1/累积8和30K更新，重新从预训练初始化。

## 统计加速与进度

原统计实现逐窗口调用SciPy旋转和更新矩。现在每批最多512个窗口，仍纳入相同完整窗口、相同anchor及相同重叠权重。随机非平凡旋转的回归覆盖跨批次边界、不同horizon及单窗口，结果与原实现一致。

统计过程每100个episode记录进度。训练记录loss、裁剪前gradient norm、每次优化器更新耗时及累计训练时间；非有限梯度会停止运行。当前仍只保存模型快照，不提供精确优化器resume。

本次完整训练的运行和结束时间以实际step日志及分配剩余时限为准。

## 2026-11-19 12:24实测

- 旧1340934、1340935已确认CANCELLED，1340933此前已TIMEOUT。
- 首次现有分配执行完成真实数据预检，442679个完整窗口、3098753个动作目标；单卡训练入口随后因Accelerate给出无编号的cuda设备而失败。现在显式选择当前可见CUDA设备，保留旧目录和失败日志。
- 当前源码d221028通过48项回归，36.229秒，包含单卡设备、清单缓存拒绝路径与Linux符号链接语义。
- 已验证的预检报告作为派生缓存复用，记录原报告SHA及原源码commit；读取2143条轨迹的state.npy形状补充长度表，窗口总数与真实预检完全一致。缓存只用于同一manifest SHA、同一窗口配置、同一43任务和同一数据契约。实际取样仍验证数组、长度和时间戳。
- 两次真实数据更新成功，gradient norm、action loss、WM loss均有限，保存了6835456254字节的step-2.pt模型快照。
- 正式30K更新训练已在1345825.10启动。12:24:58已完成10步，最近5步平均9.01秒/更新。该记录是启动证据，不是收敛或策略成功率结果。

实测收据见[TRAINING_START_20261119.json](TRAINING_START_20261119.json)，测试日志见[CPU_TEST_RESULTS_20261119.txt](CPU_TEST_RESULTS_20261119.txt)。

## 用户停止训练与单卡测试

同日用户要求停止训练，测试单卡高显存配置。仅终止训练step 1345825.10，保留1345825分配；正式训练停在632步。保存间隔为1000步，未产生完整训练快照；两步短训的step-2.pt及原日志保留。原status.json已备份并更新为STOPPED_BY_USER，不提供从632步精确续训。

后续短测试逐配置启用独立子进程，测真实数据前向、反向和AdamW更新；使用现有分配，不新申请GPU，不自动恢复完整训练。完整记录见[单卡实测](SINGLE_GPU_BENCHMARK.md)。

## batch80 训练重新启动

用户随后明确要求直接训练、不加完整resume、每1000步保存模型。本轮使用源码fd1f051和现有1345825分配，从预训练partial初始化，batch80、累积1、BF16、gradient checkpointing；保持原学习率和warmup，30000更新上限。save_first_checkpoint=false，save_every=1000，保留所有千步快照。模型权重先写临时文件后原子发布，仍没有优化器、RNG和数据位置续训能力。

新目录为`/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261119_batch80_1000ckpt_1345825`。旧运行和测试记录不覆盖，追加的两张GPU申请不变动。完整配置和启动证据见[本轮训练配方](TRAINING_RECIPE_BATCH80_20261119.md)。
