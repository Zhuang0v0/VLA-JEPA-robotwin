# 人类示范条件：训练、推理与评测

本实验把完整人类 RGB 示范作为 **Qwen 原生视频条件**，与当前机器人三视图一起输入。原有 action/embodied token、动作头和机器人世界模型继续使用。模型预测 50 个动作目标，正常执行前 32 个后重新规划；机器人世界模型仍使用原来的 8 帧、冻结 VJEPA2、`causal_prefix` 与权重 0.1 的 L1 目标。没有新增人类未来 latent 损失或 IFP，也没有在本次改动中重新定义机器人未来预测的时间跨度。

## 固定来源与配置

当前独立代码目录：

```bash
ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling
EXPERIMENT="$ROOT/experiments/20261128_k50h32_human_condition/optimized_20261128"
CODE="$EXPERIMENT/code"
MODEL_PY="$ROOT/eval/envs/model/bin/python"
CONFIG="$CODE/configs/human_native_12fps_formal.yaml"
ROBOT_PREFLIGHT="$ROOT/robotwin_validation/h50_k32_stage_a_20261125_8gpu/preflight_train/preflight.json"
cd "$CODE"
```

`configs/human_native_12fps_formal.yaml` 是当前八卡正式配置；`human_native_12fps.yaml` 是早期单卡验证配置，通用模板为 `robotwin_h50_exec32_human.yaml.example`。模板中的 `REPLACE_...` 不能直接运行。本次绑定来源为：

- `source_run`：`ROOT/robotwin_training/20261127_h50_k32_warmstart45000_to60000/run`。
- `source_checkpoint`：上述目录的 `checkpoints/step-60000/model.pt`。
- SHA256：`c8834fe334101fa93e0522392628fdd92e9be85abd9f0efef244bf3cb6b64835`。

入口会核验 SHA、基线架构、正式 train 预检、归一化统计量和逐轨迹配对覆盖。全部模型 key、shape 和 dtype 必须匹配，并以 `strict=True` 载入；包括动作头、预测器和冻结编码器。优化器、学习率计划、RNG 和数据位置从新实验的第 0 步开始。新检查点中的 `step-100.pt` 表示 **100 次新更新**，不表示源训练的第 60100 步。

`output` 必须是新 `experiment_root` 的子目录，且不存在；实验根不能与 `source_run` 重叠。这里保存的检查点是模型权重文件，不含完整优化器等续训状态，不能称为原 run 的恢复。

## 人类视频采样与预算

`HumanDemoStore` 根据精确的 `(task, episode_id)` 连接正式机器人 train manifest 与配对表，不把完整配对表中的其它机器人轨迹自动加入训练。人类视频全片解码，按真实 PTS 在 12 Hz 网格附近选择最近帧，保留末帧并去掉重复索引。采样版本为 `human_rgb_nearest_pts_12hz_terminal_v1`。

视频完整长度不同，帧数和 token 数也不同。`human_max_frames: null`；超出 `human_max_input_tokens` 时直接报错，不能悄悄截掉视频尾部。32768 是配置中的显式上限，不能由此推断整集训练一定能放入显存。当前原生 Qwen 时间接口要求源帧索引/FPS 与真实时间吻合；不满足这一条件的 VFR 视频会被拒绝。

奇数个输入帧可以由 Qwen 的时间 patch 补最后一帧。日志分别记录真实采样帧与 processor 帧数，这一技术填充不代表新增观测。

## CPU 检查

以下命令不启动模型训练。预检需要读取并哈希大检查点，但不构建模型，也不解码全部视频；PASS 只说明数据连接、文件存在性与固定来源通过，不代表视频/token/显存或闭环成功已通过。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
"$MODEL_PY" -m robotwin_adapt.human_train \
  --config "$CONFIG" --preflight-report "$ROBOT_PREFLIGHT" \
  --preflight-only \
  --preflight-output "$EXPERIMENT/human-preflight-$(date +%Y%m%d-%H%M%S).json"

"$MODEL_PY" -m unittest discover -s tests -p test_human_training.py -v
"$MODEL_PY" -m unittest discover -s tests -p test_human_eval.py -v

VLAJEPA_QWEN_PROCESSOR_PATH="$ROOT/models/Qwen3-VL-2B-Instruct" \
"$MODEL_PY" -m unittest discover -s tests -p test_human_inputs.py -v
```

最后一条在本地已有 Qwen processor 文件上检查原生视频处理，不下载模型权重。单元测试和 processor 检查不代替完整模型的真实前向、反向、显存与吞吐检查。

早期单样本验证已通过1617个key严格载入、真实前向和反向：人类61帧对应processor62帧、12671个输入token、动作输出 `[1,50,16]`；该次测试未执行优化器更新。当前八卡性能测试和正式重训结果另记于 `MODIFICATION_LOG.md` 与实验 `audit/`，不能把这条早期27.93GiB反向结果当作含Adam/DDP的正式训练容量。

## 训练命令与日志

当前正式八卡使用固定启动器及已核验的配置/代码SHA绑定，复用现有allocation；启动后会执行优化器更新。运行中的新输出不允许重复启动，claim存在时也不自动重启。

```bash
ulimit -S -u 4096
"$MODEL_PY" "$CODE/cluster/hanhai/start_human_after_eval.py" --check-only
"$MODEL_PY" "$CODE/cluster/hanhai/start_human_after_eval.py" --poll-seconds 15
```

本次节点给出的NPROC硬上限为4126106，初始软上限1024曾被多worker/库线程触及；正式step3421已在线调整到4096。未来启动前在现有硬上限允许范围内设置相同软上限，并确认Slurm子进程实际继承；该设置不增加GPU额度、不改系统硬限制。采样监控使用NVML，不需要额外fork ps/nvidia-smi。

先用独立的短测配置验证容量时，显式把 `max_steps` 设为短测更新数、`save_every` 设为对应间隔，并使用新的 `output`。入口没有自动降 batch、降 FPS 或续训的行为。模板的保守 batch 设置不构成与原八卡有效 batch 80 的公平性能对照；正式对照还需统一初始化、数据、有效 batch、优化预算等设置。

| 文件 | 内容 |
|---|---|
| `statistics.json`、`model_config.json` | 推理直接读取的归一化统计和模型配置，含人类输入模式、预算、配对表 hash 和采样版本 |
| `lineage.json`、`human_preflight.json` | 严格初始化、新状态来源、数据/配对/预检/检查点绑定 |
| `metrics.jsonl`、`metrics-rankN.jsonl` | 每次成功更新的平均 loss、梯度、耗时与显存；`wm_loss` 已乘 0.1 |
| `human-inputs-rankN.jsonl` | 每个完成前向的 microbatch 一行精简的人类输入审计 |
| `step-N.pt`、`checkpoints.jsonl` | 可供 policy 载入的模型权重与发布记录 |

microbatch 是一次送入模型的小批次；梯度累积可能让多个 microbatch 合成一次优化器更新。审计包含 `human_id`、采样版本/FPS、源/采样/processor 帧数、有效输入 token 数、视频及机器人图片视觉 token 数。它不写 RGB 帧、整段时间戳或位置 token 数组，因此日志量随 batch 大小变化。`target_update_step` 是该批拟参与的新更新号，`microbatch_index` 在该进程内递增，`microbatch_in_update` 表示累积中的位置。

训练从解包后的 Qwen wrapper 读取 `last_human_input_audit`，核验它属于当前数据样本后，在反向前落盘。身份、帧数或预算不符、审计缺失时停止；不会写一条看起来成功的替代记录。未完成前向的异常批次不产生完整消费审计。

## 推理接入

`RUN` 应指向新训练 `output`，其中直接包含 `model_config.json` 和 `statistics.json`；`CHECKPOINT` 是该目录已发布的 `step-N.pt`。训练使用示范，部署时也必须提供示范。下面代码接入已创建的 RoboTwin `TASK_ENV`；`env`、视频路径和指令由当前 episode 提供：

```python
from robotwin_adapt.policy import RobotwinPolicy, execute_prediction

policy = RobotwinPolicy(run=RUN, checkpoint=CHECKPOINT, device="cuda:0")
policy.clear_demo()
policy.set_demo(video_path=HUMAN_VIDEO, human_id=HUMAN_ID)
# 每次调用预测 H50，正常执行 K32；函数在成功或动作步数上限处停止。
success = execute_prediction(env, policy, instruction=INSTRUCTION, execute_steps=32)
```

同一 episode 内复用当前示范。换任务或换目标时清理并重新绑定；不要把上一目标的示范留给下一集。`predict_action` 的直接调用接口是 `human_demos=[decoded_demo]`，其中 `decoded_demo` 必须使用与训练相同的 `read_video(..., fps=12)` 结果。只向训练期世界模型传示范，无法替代这条部署动作输入路径。

## 通用评测入口

通用入口增加 `--human-demo-map`。JSON 为 task 到参考示范的显式映射，例如：

```json
{
  "stamp_seal": {
    "video_path": "/absolute/path/to/the/selected/human.mp4",
    "human_id": "selected-stamp-seal-reference"
  }
}
```

相对路径以映射文件所在目录为基准。映射必须覆盖实际选择的全部任务；上例只说明格式，不是完整七任务配置。这里允许给未见任务提供人类参考视频，不通过训练用 `HumanDemoStore` 读取未见任务机器人标签。

下面的变量必须指向已存在的检查点、共享专家有效初态库、完整示范映射，以及同时具备模型与模拟器依赖的评测 Python 环境。命令使用当前通用 driver 的真实参数；它不是已验收的集群正式 benchmark 启动器。

```bash
EVAL_PY="${VLAJEPA_EVAL_PY:?set the verified model-and-simulator Python}"
RUN="${VLAJEPA_HUMAN_RUN:?set the new training output}"
CHECKPOINT="${VLAJEPA_HUMAN_CHECKPOINT:?set its published step-N.pt}"
BANK="${VLAJEPA_SEED_BANK:?set the fixed expert-valid seed bank}"
DEMO_MAP="${VLAJEPA_HUMAN_DEMO_MAP:?set the complete task-to-video JSON}"

CUDA_VISIBLE_DEVICES="${VLAJEPA_GPU_UUID:?set the currently verified GPU UUID}" \
"$EVAL_PY" -m robotwin_adapt.eval_robotwin rollout \
  --robotwin-root "$ROOT/code/RoboTwin" \
  --zero-wam-root "$ROOT/code/Zero-WAM" \
  --bank "$BANK" --run "$RUN" --checkpoint "$CHECKPOINT" \
  --records "$EXPERIMENT/human-eval-$(date +%Y%m%d-%H%M%S).jsonl" \
  --human-demo-map "$DEMO_MAP" --execute-steps 32
```

默认选择七个未见任务。评测其它组时显式加 `--tasks task_a task_b ...`，其任务集合必须与固定 seed bank 对应。native H50 模型若未指定 K32，或缺少所选任务示范，会在模型载入前报错。逐 episode 清旧示范并绑定当前参考；records/provenance 记录 `condition=human_video`、human ID、视频 SHA、映射 SHA 和采样信息。纯机器人 baseline 不传 `--human-demo-map`，保留原输入路径和 `language_only` 条件。

当前集群正式闭环评测还涉及 GPU/SAPIEN PCI 绑定、相机采集、规划器运行时与渲染协议。`cluster/hanhai/h50_exec32_eval_template` 及其 H50 生成路径仍属于原固定协议，现已明确拒绝 native checkpoint 或 human map；不能仅换检查点就声称支持本实验。历史评测控制器也不会因改了 `RobotwinPolicy` 自动得到正确的人类示范映射。

`stage_metrics.offline_action_probe` 会从验证 dataset 的 `human_demo` 透传示范，缺失时直接报错；这只是一条离线动作预测 probe，不是闭环成功率。示范交换导致数值变化也只证明输入接通；检验目标语义仍需固定初始场景、不同合法目标示范和对应目标的成功评分。

## 正式训练配置与评测结束门控

正式配置为 `configs/human_native_12fps_formal.yaml`：八卡、每卡 batch=1、固定累积10次、有效 batch=80，从60000步机器人模型严格初始化后新增15000次更新，LR=2e-6，warmup=1000。`fixed_gradient_accumulation_steps: 10` 与启动器双重校验，覆盖成5会报错。跨 epoch 保持完整累积；所有参数已加载，因此没有旧阶段 position_embedding 的特殊新参数学习率。每1000步原子保存新权重后清理旧权重，仅保留最新一份，仍为 model-only。

性能版设 `human_preprocess_in_workers: true`，在spawn worker内完成完整Qwen CPU预处理，主进程验证输入与audit绑定后直接送GPU；人类原始RGB不经过IPC，processor不在主进程重复执行。原预算历史短训workers2/4分别约35.65/35.74秒/更新；本轮四分之一预算、固定accum10的六步对照中，每rank4/8worker分别约14.06/14.71秒/更新，供数等待均值0.047/0.050秒。因此正式选每rank4个、共32个worker。persistent worker、prefetch_factor=1保持；后台 `worker_preprocess_seconds` 可与GPU重叠，实际前台等待看 `input_wait_seconds`。

`task_sampling: balanced` 表示先等概率选43个训练任务，再在任务中均匀抽有效窗口、有放回；每任务概率1/43，有限batch不强制同数。固定seed/epoch生成全局流，仅由Accelerate分片一次；规则和概率保存于task_sampling.json。Zero-WAM公开RoboTwin单源路径实际使用拼接后的普通DistributedSampler，本版本是用户明确要求的任务平衡适配，不声称原样复用其公开单源sampler。

native human hidden-only路径设置 `logits_to_keep=1`，保留动作使用的隐藏特征；有文本labels的CE及无human基线路径保留原输出语义。真实tiny-Qwen测试核对了最后隐藏特征与hidden-loss梯度的一致性。

2026-11-28第二轮性能修复将FFmpeg解码限制为单线程，并在结束或异常时立即关闭解码迭代器、codec与容器，保留原12Hz/实际PTS/终帧采样。16个实际worker合计线程由约3876降到96，原NPROC软上限1024即可容纳。

上一轮batch2/累积5在默认显存分配器下第三步出现碎片OOM；仅增加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后完成独立八卡四步短训，越过同一失败输入。固定Slurm启动器在torchrun启动前设置该环境变量，配置的 `cuda_allocator_conf` 记录此运行要求；直接手动启动训练也需要先设置同一环境变量。保留梯度检查点，不采用全关闭方案。该轮短测后3步约32.81秒/更新，原预算batch1/累积10约35.75秒；这是历史吞吐结果，不是当前四分之一预算实测或动作效果验证。

当前显式使用 `human_video_max_pixels: 6291456`、`human_video_min_pixels: 4096`，即原视频总像素预算的四分之一，完整12Hz与末帧保留。设置保存为模型 `human_condition.video_max_pixels/video_min_pixels`，worker和模型推理通过同一CPU builder生效。预算仅传入视频processor，机器人图像像素不变。Transformers4.57显式预算路径必须把视频size、metadata、禁二次抽帧一起放入videos_kwargs，并将text/common参数分别结构化，避免混用flat参数使metadata和采样设置丢失。

每microbatch审计并保存实际预算、video_grid_thw、视觉token和像素体积；prebuilt binding也包含预算，模型拒绝旧12k输入冒充四分之一预算。时间patch补齐可能使实际像素体积略高于名义cap，代码核对保守resize参考体积而不误判合法odd帧；真实61/85帧视频验证分别约2728/2709个人类视觉token。机器人50步监督与JEPA未来目标保持原协议。

分阶段诊断可用 `robotwin_adapt.profile_human_training`，必须使用独立的diagnostics/profiling/benchmarks输出，保留正式max_steps/LR日程；诊断提前结束且不保存模型/优化器、不评测。`profile-update=0` 用于吞吐对照，非零仅用于分阶段分析。计时span包含子阶段，不能互相相加。人类视频采样与预算说明见 `docs/HUMAN_VIDEO_TOKEN_BUDGET.md`。

按用户最新指令，`validation_manifest: null`、`validation_every: 0` 完全关闭训练期验证，包括第0步、周期和末步。代码中的固定验证能力仍可供未来独立实验启用，当前正式训练不调用它。训练 loss 仍正常记录，它是训练批次的优化指标。正式阶段不是与原60000步模型等训练预算的消融结果。

固定启动器 `cluster/hanhai/start_human_after_eval.py` 仅复用 `1355803/gnode05`，只运行上述正式配置；没有任意命令入口或新 GPU 申请。`audit/formal_launch_binding.json` 必须绑定配置SHA与必须代码文件SHA，双锁和一次性claim防重复启动。当前默认要求60000步评测supervisor COMPLETE、500条原始场景记录完整、50个任务视频覆盖；并检查Slurm步骤和GPU UUID/空闲状态。

检查命令不会创建训练输出或启动claim：

```bash
"$MODEL_PY" "$CODE/cluster/hanhai/start_human_after_eval.py" --check-only
```

返回0表示具备启动条件，2表示等待中，1及结构化BLOCKED/FAILED表示仍有明确阻塞。只有真实 `metrics.jsonl` 出现首次更新后，状态才从TRAINING_LAUNCHING改为TRAINING_RUNNING。

2026-11-28评测以498/500 INCOMPLETE结束后，用户明确授权“直接开始训练，每1000步保存最新的权重，不要在训练时评测”。部署绑定使用 `completion_policy: finished_with_infrastructure_gaps`、显式授权标记和两个固定缺口 `seen/place_fan/900007`、`unseen/move_stapler_pad/100008`。该路径验证现有498条记录，要求评测已退出及GPU空闲，不修改评测记录、不伪造500条完整结果。默认full_500路径仍保留。
