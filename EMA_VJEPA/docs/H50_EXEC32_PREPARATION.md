# RoboTwin H50/K32 独立训练与评测准备

本方案从VLA-JEPA Pretrain重新进行三视角、43任务RoboTwin微调，预测50个动作目标，评测时每次最多执行前32个，再重新取观测。当前H7/K7训练和评测目录不修改、不暂停；这些脚本本身不提交新Slurm任务，也不自动开始GPU工作。

## 训练配方

使用`configs/robotwin_h50_exec32.yaml`。30000次optimizer更新，每1000步保存模型权重。初始学习率为适配组1e-4、其余预训练组1e-5；预训练组前500更新保持LR=0，整体1000步warmup，沿用当前余弦衰减。AdamW、bf16、梯度裁剪1.0、gradient checkpointing、causal_prefix世界模型和0.1世界模型loss权重沿用现有适配方案。

动作输出H50与世界模型视频长度独立。世界模型仍使用8个连续视频帧作为短时辅助监督，不能声称它覆盖全部50步动作的未来。`world_action_token_count=28`保留原特殊token词表及ID；模型配置中的`action_token_bank_size`由runtime据此填写。三视角和16维双臂EEF接口保持不变。

动作位置embedding整张表从Pretrain载入。0–6位置可复用，7–49位置此前未经过H7动作监督，需要在这次训练中学习；`learning_rate_new_prefixes: [action_model.position_embedding.]`让整张动作位置表按适配组1e-4更新，不表示全部50个位置都已有预训练能力。H50实验不使用H7模型warmstart，优化器、数据顺序、计数和LR都从新的实验起点开始。

暂定同节点4张A100，每卡batch4、累积5，有效batch=4×5×4=80。该H50显存和速度尚未实测，不能沿用H7单卡batch20的显存结论。先单卡8次更新测显存，再四卡8次更新测吞吐及DDP，随后10次更新短训。`num_workers=2`、spawn、persistent workers、prefetch1，pin_memory关闭。需要换batch时重新准备独立目录，仍保持每卡batch×累积×4=80，例如batch2/累积10。

每1000步保存一次，保留最近2个以及5000整数倍里程碑。因此长期保留5000、10000、15000、20000、25000、30000步及最近检查点；最多约8个完整模型，按当前模型约6.8GB估算约55GB，另加短训权重、日志与缓存。它不是30份检查点永久保留方案。下载和已有训练也使用同一配额，正式启动前仍需核查实际剩余空间。

## 数据、时间和统计量

H50使用`tail_padding: repeat_last`，保留每条轨迹的每个真实起点。动作不足50步时，重复本轨迹最后一个绝对16维EEF目标；视频不足8帧时，分别重复三路相机的最后一帧。填充始终局限于当前轨迹，不读取下一条轨迹，不使用零向量代替夹爪或四元数。整段绝对目标只相对当前窗口的首状态编码一次。

`action_padding_mask`与`video_padding_mask`中True表示人工补齐。`padding_supervision: repeat_last_hold_target`明确将重复的末端目标定义为停止后的保持目标，参与动作loss；它们不是新增观测到的专家动作。mean/std统计使用与实际训练相同的全部50步目标，包含这些保持目标。只要8帧视频包含任何补帧，该样本的世界模型辅助loss为0；完整真实视频仍按原L1监督，避免双向target encoder受到人工补帧后产生不可靠的世界模型目标。

H50预检必须重新拟合统计量，不能复用H7或此前H50丢尾窗口的`statistics.json`或`preflight.json`。预检核验43/7任务隔离、manifest SHA、填充策略、每任务窗口数量、各类填充数量及有限统计量。旧的352673个完整窗口预检保留作历史记录，不供当前尾帧填充配方使用。公开训练清单实际为2143条、43任务；不要将每任务50条的理论2150条当作实际数量。

发布序列的名义FPS为50；H50与K32在数据索引上分别对应名义1秒和0.64秒。这不证明原物理控制周期，也不等同于RoboTwin中固定的执行时长。模拟器EEF控制可使用不同数量的4ms子步，必须区分数据时间索引与`take_action`调用耗时。

## 准备与执行阶段

默认工作目录为`/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/h50_exec32_pretrain30000_tailpad`。工作目录必须不存在，且在源代码仓库之外。`prepare`生成独立代码快照、每阶段配置和哈希清单，不加载模型。原H50丢尾准备目录和已运行H7作业保持独立。

```bash
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
REPO=/path/to/reviewed/VLA-JEPA-robotwin
MODEL_PY="$ROOT/eval/envs/model/bin/python"
WORK="$ROOT/robotwin_training/h50_exec32_pretrain30000_tailpad"

"$MODEL_PY" "$REPO/cluster/hanhai/h50_exec32_training.py" prepare --work "$WORK"
# 以下省略--execute时只打印命令，不执行该阶段。
"$MODEL_PY" "$REPO/cluster/hanhai/h50_exec32_training.py" preflight --work "$WORK" --execute
"$MODEL_PY" "$REPO/cluster/hanhai/h50_exec32_training.py" benchmark-single --work "$WORK"
"$MODEL_PY" "$REPO/cluster/hanhai/h50_exec32_training.py" benchmark --work "$WORK"
"$MODEL_PY" "$REPO/cluster/hanhai/h50_exec32_training.py" smoke --work "$WORK"
"$MODEL_PY" "$REPO/cluster/hanhai/h50_exec32_training.py" train --work "$WORK"
```

CPU预检可以在已授权计算节点的`--gres=none`、1CPU步骤中以nice运行；不需要占GPU。GPU阶段要求显式`--allocation-record`，记录`job`、`node`及该同节点allocation的4个`gpu_uuids`。执行时必须在这个allocation的数字`srun`步骤内；脚本核验Slurm作业、主机、CUDA可见UUID、NVML UUID和该卡是否已有其他计算进程。当前训练占用的卡不能作为默认目标。单卡benchmark在同一allocation选一张UUID运行，四卡benchmark/短训/完整训练则要同时可见全部4张。

GPU阶段使用`torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4`。它不适用于旧的两节点各两卡布局。可以等现有同节点四卡allocation释放后重新核查并显式选择；不会自动等待、抢占或取消现有进程。四卡benchmark和短训通过后，`train --execute`才允许开始；所有阶段日志使用独占创建，失败日志保留，重新试验须使用新目录。

## H50/K32评测准备

原生`robotwin_adapt.eval_robotwin --execute-steps 32`只代表动作执行前缀；裸调用缺少当前集群已验证的GPU/SAPIEN PCI绑定、相机采集与cuRobo运行时修复。因此不能仅给裸命令并宣称正式评测已就绪。

`cluster/hanhai/prepare_h50_exec32_eval.py`复用随仓库冻结的已验收H7/K7运行源码模板，核验其SHA后生成全新的H50/K32评测目录。生成器核验训练运行记录、H50配置、新H50统计量和30000步检查点发布记录；仅复用场景库和指令，不复制评分。GPU按明确UUID和任务分别加锁，使用四卡动态队列，已见43×10及未见7×10分别计分。

训练完成后，提供4张空闲卡的`slots.json`，每行对象包含`job`、`node`、`uuid`。可以是一节点4卡或两节点各2卡；这与上述训练launcher的单节点限制不同。

```bash
EVAL="$ROOT/robotwin_eval/h50_exec32_pretrain30000_tailpad"
"$MODEL_PY" "$REPO/cluster/hanhai/prepare_h50_exec32_eval.py" \
  --run "$WORK" --output "$EVAL" --slots /path/to/explicit_slots.json

# 两条只做独立代码副本/哈希绑定及完整性检查，不启动GPU评测。
/opt/python/3.10.14/bin/python3.10 "$EVAL/prepare_code.py"
/opt/python/3.10.14/bin/python3.10 "$EVAL/controller.py"
# 确认选定卡空闲后才运行实际入口：
/opt/python/3.10.14/bin/python3.10 "$EVAL/controller.py" --launch
```

正常chunk只在开始时读取一次三视角、双臂状态和文字，预测50步并以同一个anchor解码前32个绝对EEF目标，然后依次执行；成功或达到任务步数上限立即停止。记录包含H50、K32、策略调用次数及每chunk实际执行步数。渲染或控制基础设施故障不计策略失败；已有H7/K7和H7/K1结果均保持独立。

冻结模板文件本身是生成器的只读输入，不应直接运行其中的旧scope入口。生成器输出不包含checkpoint复制或任务提交，实际GPU闭环仍要在未来权重和空闲allocation上验收。
