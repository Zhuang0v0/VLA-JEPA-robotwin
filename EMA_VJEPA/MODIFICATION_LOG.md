# K50H32 人类示范条件修改日志

## 2026-11-28：完成第一版输入适配

完整人类 RGB 示范作为 Qwen 原生视频条件，训练和推理共用入口；动作预测和机器人未来 JEPA 预测都可以读取该条件。本轮没有增加人类未来 latent 损失、VJEPA 人类编码分支或 IFP。

### 修改位置和来源

- 仓库：`https://github.com/Zhuang0v0/VLA-JEPA-robotwin`。
- 基线分支 `codex/k50h32-baseline-20261128`，提交 `fcfd1678ad94dab334f09d875437f5100443edb9`。
- 实施分支 `codex/k50h32-human-condition-20261128`。
- 原代码：`/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261127_h50_k32_warmstart45000_to60000/code`。
- 修改副本：`/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/experiments/20261128_k50h32_human_condition/code`。
- 审计文件：同一实验目录下 `audit/`。原始 254 个代码文件逐文件 SHA256 核验未变。
- 初始化来源：原 run 的 `checkpoints/step-60000/model.pt`，SHA256 `c8834fe334101fa93e0522392628fdd92e9be85abd9f0efef244bf3cb6b64835`。

### 保持的实验条件

预测 50 个动作目标、每次执行前 32 个后重新规划；机器人视频 8 帧、三视角、16 维 EEF；原 28 类 world-action token bank；冻结 VJEPA2、原 `causal_prefix` 目标和 WM 损失系数 0.1；动作尾部 `repeat_last`/保持目标；含填充的机器人视频样本不贡献 WM 监督。没有增加或重置 Qwen、动作头、世界预测器的参数结构。

0.1 是沿用基线的系数，本轮未调参，不能解释为最优值。机器人未来预测的时间跨度未在本轮重新定义。

### 改动清单与原因

| 文件 | 改动与目的 |
| --- | --- |
| `robotwin_adapt/human_demo.py` | 按精确 `(task, episode_id)` 配对；检查重复/缺失/路径和任务覆盖；PyAV 全片解码、真实 PTS 采样、末帧与完整性校验；有界 LRU、只读 RGB 缓存。 |
| `robotwin_adapt/data.py` | 可选挂载 HumanDemoStore、附加示范字段；机器人视频/状态/动作/尾部标签保持原语义。 |
| `robotwin_adapt/human_inputs.py` | 标注人类示范与当前机器人图像；显式源 FPS/帧索引 metadata；禁用二次采样与文本截断，核验实际网格/token/末帧填充。 |
| `starVLA/model/modules/vlm/QWen3.py` | 条件路径接原生视频 processor，基线路径保留；输入审计不混入模型 kwargs。 |
| `starVLA/model/framework/VLA_JEPA.py` | forward/predict_action 共用显式 human_demos；缺示范或误传条件报错。 |
| `robotwin_adapt/runtime.py` | 保存 native_video、12 fps 和输入预算，供部署恢复输入模式。 |
| `robotwin_adapt/policy.py` | set_demo/clear_demo；native 模型必须绑定示范，任务切换不能默用旧示范。 |
| `robotwin_adapt/human_train.py` | 独立严格全模型初始化、新优化器/RNG/学习率计划/输出目录；保存来源及逐 microbatch 输入审计。 |
| `configs/human_native_12fps.yaml` | 绑定已核验的 60000 步权重、正式 train manifest、配对表与独立输出目录；batch=1 是验证起点。 |
| `configs/robotwin_h50_exec32_human.yaml.example` | 通用模板，来源占位符须替换核验。 |
| `robotwin_adapt/human_eval.py`、`eval_robotwin.py` | 显式 task→human-video 映射、逐 episode 清空绑定、视频/map 哈希记录；native H50 评估要求执行 32 步。 |
| `robotwin_adapt/stage_metrics.py` | 条件模型的离线指标路径显式传递示范，缺失即报错。 |
| `cluster/hanhai/h50_exec32_eval_template/common.py`、`prepare_h50_exec32_eval.py` | 旧冻结模板明确拒绝 native_video，更新模板哈希，防止混用评测协议。 |
| `tests/test_human*.py` | 配对、解码、时间、processor、策略接线、严格初始化、日志、评测契约。 |
| `tests/test_horizon50_model_flow.py`、`test_world_padding_loss.py` | 旧 AST 夹具绑定真实新增方法并兼容包导入，保留 50 步动作/梯度/padding 断言。 |
| `docs/HUMAN_CONDITIONING.md` | 已核实的训练、推理、评测命令与边界。 |

### 采样与时间接口

采样版本 `human_rgb_nearest_pts_12hz_terminal_v1`：完整解码，在 12 Hz 时间网格选择最近真实帧、重复索引去重，并保留末帧。准确含义是“12 Hz 采样＋末帧”，末段间隔可能更短，没有固定帧数截尾。

实测环境 Transformers 4.57.0、PyTorch 2.6.0、PyAV 12.3.0。原生 processor 默认会以 2 fps 重采样，现显式 `do_sample_frames=False`。VideoMetadata 使用源 FPS 和源索引，不能把源 FPS 替换为采样后的 12。奇数帧仅补一次末帧，真实帧数和 processor 帧数分开审计。Qwen 文本时间显示到 0.1 秒，审计保留未舍入时间。

当前原生时间接口要求 CFR；检测到 VFR 则明确拒绝。`human_max_input_tokens=32768` 是超限报错阈值，不代表已验证容量；超限不会悄悄丢帧。

### 实际验证结果

1. **配对覆盖**：正式 train 的 43 个任务、2100 条机器人轨迹全部有唯一映射，涉及 852 个不同人类 RGB 视频；不会自动把其它机器人轨迹加入训练。
2. **真实视频/processor**：扫描 852 个视频头；选最短/中间/最长三条完整解码并过真实 processor。时长约 5.04/5.04/7.04 秒，真实采样 61/61/85 帧、processor 62/62/86 帧、输入约 12k tokens，当前机器人三视图保留。这不是 852 条全量解码验证。
3. **CPU 测试**：瀚海实际模型环境运行 59 项人类条件测试和 42 项 K50H32 回归，全部通过、无跳过，包含真实 PyAV/真实 Qwen processor；原动作监督、WM padding、数值精度回归通过。
4. **训练入口预检**：`--preflight-only` 核验权重完整 SHA、源统计量、正式机器人预检及 2100 条配对。新配置的 framework 除 human_condition 外与原保存配置完全一致。未创建训练输出。
5. **GPU**：复用 allocation `1355803`、`gnode05` 的空闲 A100，核验 UUID 和空闲显存后执行一次限时验证，未申请新卡。

| GPU 检查项 | 结果 |
| --- | --- |
| 严格初始化 | 1617 个 state-dict key 全匹配，未跳过/重置 |
| 单样本输入 | 人类 61 帧→processor 62 帧，共 12671 tokens |
| 推理动作 | `(1, 50, 16)`，数值有限 |
| 同机器人输入、同随机种子，替换人类示范 | embodied token 平均绝对差 1.74534；动作平均绝对差 0.30767 |
| 反向损失 | action 5.36852；已乘 0.1 的 WM 为 0.130741 |
| 有梯度的参数张量（各模块梯度有限且至少一项非零） | Qwen 624、动作头 248、世界预测器 152 |
| 冻结 VJEPA2 | 无梯度 |
| 显存峰值 | 推理 23.84 GiB；反向 27.93 GiB |
| 更新/保存 | 0 次优化器更新，未写新模型权重，没有正式训练 |

示范替换只验证条件进入计算，不证明语义模仿、任务成功或收益。单样本显存不含优化器状态，不能代表整集、多卡或更大 batch 的容量。

### 排错与实施记录

- 远端测试发现 pytest 未安装，改为标准库 unittest，未改共享环境。
- PyAV InvalidDataError 是 ValueError 子类；现保留异常原因并统一补充视频路径和解码上下文。
- 旧 AST fixture 漏绑 `_human_inputs`，已修复夹具并重跑真实 CPU PyTorch 回归。
- GPU 脚本先在 UUID 字符串前缀、模型设备迁移处退出；修复验证脚本后通过。未降低采样率、缩短视频或放宽严格加载。
- 常驻通用 SSH 队列方案被自动审核拒绝；实际使用一次一个固定请求、执行后退出的连接，保留严格主机校验与加密凭据读取。
- 只读缓存交给 processor 前显式复制，消除不可写数组转换警告。
- 每个完成 forward 的 microbatch 写 `human-inputs-rankN.jsonl`，校验并记录示范 ID/采样版本/FPS/帧数/token 数；不记录 RGB 或全长时间数组。

### 后续实验与边界

- 本轮没有启动正式训练、优化器 step 或闭环评测，没有修改旧训练目录。
- 正式对比需确定与基线一致的有效 batch、更新数、学习率预算和种子。绑定 YAML 的 batch=1、1000 steps 是保守试验配置，不能直接当成公平对比结果。
- 未实测完整训练的优化器显存、吞吐与 loader 瓶颈；随机窗口可能重复解码全片，2 项 LRU 命中率需实测。token 限额在 CPU 预处理后检查，不能限制前面的解码内存峰值。
- 通用 `robotwin_adapt.eval_robotwin` 支持新条件；旧冻结全套评测控制器尚未扩展，明确拒绝 native_video。
- VJEPA 人类 latent 输入、IFP、人类未来 JEPA 目标及反事实 benchmark 均未在本轮实现。

### 复查证据

实验 `audit/` 保留 `real_data_probe.json`、`bound_config_preflight.json`、`cpu_regression.json`、`gpu_smoke.json`、`gpu_smoke_process.json` 和失败尝试 `history/`。最终同步另存 `implementation_sync.json` 及逐文件 SHA256。完整用法见 `docs/HUMAN_CONDITIONING.md`。

## 2026-11-28 后续：按新授权准备正式训练

- 用户授权在代码修改完成、正在运行的 60000 步模型评测结束之后，启动人类示范正式训练。
- 新正式配置为 `configs/human_native_12fps_formal.yaml`，输出到 `runs/native_video_12fps_formal_15000updates`，不复用验证配置的 trial01 输出。
- 从已核验的 60000 步机器人模型严格初始化，新增 15000 次更新；八张 A100、每卡 batch=1、累积 10 次，有效 batch=80。采用跨 epoch 累积，避免 epoch 尾部出现不足 80 的更新。
- 全部参数均为加载参数，统一采用原基线 loaded-parameter 学习率 `2e-6`、warmup 1000；没有沿用旧阶段仅针对 position_embedding 的 `2e-5` 例外。这是新适配阶段，不是与 60000 步基线等计算预算的因果对比。
- 正式训练增加第 0 步及每 500 步固定验证；沿用原 43 条留出轨迹的 129 个固定锚点、训练归一化统计量及配对人类视频，记录固定噪声 action loss 和原物理动作误差探针，不使用七个未见任务调参。
- 每 1000 步保存 model-only 权重，保留最近两份及每 5000 步里程碑，最终约 4–5 份权重，保存时额外需要临时文件空间。不具备优化器/RNG/数据位置的精确续训。
- 现场配额约使用 607 GiB/1024 GiB，足以覆盖此保存方案；不据共享文件系统的整体空闲量推断个人配额。
- 启动器固定复用 allocation `1355803`/`gnode05`；核验评测终态、记录与来源 SHA、代码/配置哈希、GPU UUID/空闲状态及互斥锁，避免重复启动或与评测重叠，不申请新卡。
- 16:10 的现场评测终态为 498/500、`INCOMPLETE`，两条基础设施缺失仍被保留；已请用户明确“进程结束”还是“500 条齐全”作为启动条件。未据此伪造完整评测或提前启动。
- 正式配置预检通过：2100 条训练配对、43 条验证配对、129 个原固定锚点全部核验；训练输出尚不存在。
- 正式阶段回归：瀚海实际模型环境 80 项人类条件/门控测试＋42 项原 K50H32 回归，合计 122 项全部通过、无跳过；包含真实 Accelerate 的跨 epoch 累积数值测试。
- 最终缺失场景为 `seen/place_fan/900007` 和 `unseen/move_stapler_pad/100008`；Slurm 中只剩 batch/extern，没有评测步骤运行。门控默认要求完整500条，当前只能记录阻塞，不会把498当作完整基准。

## 2026-11-28：用户明确授权直接开训，关闭训练内评测

- 新指令原文：“直接开始训练，每1000步保存最新的权重，不要在训练时评测”。该指令取代上一节等待用户选择启动条件的状态。
- 接受现有评测已结束的 498/500 事实，保留全部原记录及两个基础设施缺口；启动器仅对这两个固定缺口提供显式授权路径，不将其改成策略失败或完整500条结果。
- 正式配置设 `validation_manifest: null`、`validation_every: 0`，完全跳过第0步、周期和末步的模型验证，不创建验证数据集或验证指标。
- `save_every: 1000`、`keep_recent_checkpoints: 1`、`checkpoint_milestone_every: 15000`；每1000次新更新原子发布权重后清理上一份，仅保留最新权重。终点15000步没有更早的永久里程碑，保存瞬间会短暂同时占用新旧两份空间。
- 其它正式设置保持八卡、batch1/累积10/有效80、源60000步、15k次新更新、LR2e-6、warmup1000；不启动任何训练内评测或额外评测进程。
- 启动前远端36项相关测试全部通过，2100条训练配对及25个部署代码文件SHA通过；GPU探测确认八张A100无计算进程。GitHub分支已推送到 `568faa1a46c00475b78810931e75b831a74b666f`。
- 16:41启动，复用Slurm步骤 `1355803.3413`、节点 `gnode05`，启动监督PID `3552659`；运行目录 `runs/native_video_12fps_formal_15000updates`，输出日志 `logs/formal_training.log`，启动监督日志 `logs/formal_training_gate.log`。
- 已实际完成首次优化器更新，八个rank全部严格初始化成功；step1 total loss=3.6973534，action loss=3.5601942，已加权WM loss=0.1371592，warmup LR=2e-9，rank0峰值已分配显存55.90GiB。首步58.58秒包含首次运行开销，不能据此断言稳定吞吐。
- 保存的运行设置已核验 `validation_manifest=null`、`validation_every=0`、`save_every=1000`、`keep_recent_checkpoints=1`；训练目录未产生validation文件。首次权重将在新更新step1000发布，此时尚未到达保存点。

## 2026-11-28：停止旧训练，优化预取与输出并加入任务平衡

- 按用户授权，旧训练于19:11在164次新更新后停止，Slurm步骤 `1355803.3413` 已退出，八卡allocation `1355803` 保留。旧日志、设置、代码保留；旧run尚未到1000步，未产生权重快照。
- 用户进一步明确从原机器人60000步权重重新训练；新run仍严格绑定 `c8834fe334101fa93e0522392628fdd92e9be85abd9f0efef244bf3cb6b64835`，不使用旧164步的未保存参数，不继承优化器或RNG。
- 新代码与运行根目录为原实验下 `optimized_20261128/`；新分支 `codex/human-prefetch-balanced-20261128`。原停止训练使用的代码目录未覆盖。
- 新增 `robotwin_adapt/qwen_inputs.py`：训练、推理与worker共用CPU输入构建，严格保持prompt、特殊token注册顺序、时间metadata、完整12Hz＋末帧、机器人观测及标签的含义。
- 新增 `robotwin_adapt/human_prefetch.py`：spawn worker内惰性创建原生processor，完成整套CPU预处理；跨进程仅发送处理好的CPU tensor、机器人标签和精简示范元数据，原始人类RGB/时间数组不进入主训练进程。worker仅使用CPU。
- `human_train.py` 接收预构建输入，记录主进程 `input_wait_seconds` 与后台 `worker_preprocess_seconds`；后者可以与GPU重叠，不能直接从更新耗时相减。使用persistent worker、prefetch_factor=1，现场确认/dev/shm约504GiB可用。
- native human、无文本labels且只读取隐藏特征的Qwen前向设置 `logits_to_keep=1`，去掉无用的全序列词表输出；基线与有labels的CE路径保留原语义。
- 新增 `task_sampling.py`：先等概率选择43个训练任务，再在该任务中均匀抽取有效窗口，有放回。任务概率均为1/43；有限batch不强制每任务次数相同。固定seed/epoch的全局流仅由Accelerate分片一次，epoch长度向完整有效batch80取整；写入task_sampling.json与lineage。
- Zero-WAM核查来源固定commit `08e2c4ae41e2b63573a299825cebe6753481407c`。公开RoboTwin单源路径实际为任务窗口拼接后普通DistributedSampler，多源采样器平衡的是source。本实现是用户要求的显式任务平衡适配，不声称原样复用该公开RoboTwin sampler。来源：[train.py](https://github.com/robbyant-research/Zero-WAM/blob/08e2c4ae41e2b63573a299825cebe6753481407c/wan_va/train.py#L341-L364)、[dataset_mixture.py](https://github.com/robbyant-research/Zero-WAM/blob/08e2c4ae41e2b63573a299825cebe6753481407c/wan_va/dataset/dataset_mixture.py#L57-L139)。
- 远端模型环境147项测试全部通过，无跳过；包含真实双spawn worker、Accelerate八rank分片重构、tiny-Qwen keep0/keep1隐藏特征和梯度完全一致，以及原50步监督/padding回归。
- 接下来在同一八卡allocation分别用workers2和4短训练4次更新，使用隔离benchmark输出；每次仍从60000步初始化、不做评测。正式训练会再次从60000步开始，而不是从benchmark权重继续。
- 八卡短训均已通过。剔除首步启动开销，workers2的后3步均值35.652秒、前台取数等待0.148秒/更新；workers4为35.741秒、等待0.152秒。两者峰值allocated约61.0GiB，4个worker没有带来可辨认收益，正式选每卡2个worker。
- 与旧run最近30步53.63秒观测相比，新短训约35.65秒，更新时间缩短约33.5%、吞吐约1.50倍；采样规则也按用户要求改变，这不是算法效果的严格A/B评测。后台processor仍有约12.5秒/更新的CPU工作，但已经与GPU计算重叠，不能把该数值当成前台等待。
- 最终配置：`human_preprocess_in_workers=true`、`num_workers=2`、spawn/persistent/prefetch1、`human_worker_threads=1`、pin_memory=true、task_sampling=balanced；15000次新更新、有效batch80、LR2e-6/warmup1000、每1000步仅保留最新正式权重，训练内评测关闭。
- 优化版正式步骤 `1355803.3421` 于19:37启动，八rank全部从原60000步严格载入1617个state-dict key。正式run为 `optimized_20261128/runs/native_video_balanced_workers2_15000updates`，不是benchmark权重续训。
- 正式运行已产生多次实际更新，剔除首步后均值约35.61秒，前台取数等待约0.145秒/更新；70秒NVML只读采样的八卡平均GPU利用率87.24%，旧run采样为59.59%。GPU空隙明显减少，但未宣称100%利用率或算法效果提升。
- 原监控工具fork ps时暴露继承的NPROC软上限1024已触及；改用NVML直接读取后确认同UID线程计数1024，训练rank软上限1024、硬上限4126106。已对本训练step3421的33个自有进程在线将软上限提高到4096，硬上限保持原值，未停止或改变模型计算；收据为 `audit/process_budget_applied.json`。这不等于修改系统全局进程限制，也没有申请额外GPU。
- 正式运行证据为 `audit/OPTIMIZED_TRAINING_STARTED.json`，原始GPU采样在 `audit/speed_diagnosis/`。首次权重仍将在新更新1000步发布；当前新run没有validation目录或训练内评测。

## 2026-11-28：修复解码资源并按阶段测量 GPU 耗时

- 用户授权按“解码线程修复、GPU分阶段计时、batch/累积或checkpoint对照”的顺序实施。本轮不改变12Hz完整人类示范、机器人目标、任务平衡、60000步初始化、有效batch80或训练内不评测的要求。
- 原步骤 `1355803.3421` 于20:16停止在61次新更新。尚未到1000步保存点，原训练器没有中途保存接口，未保存参数/优化器状态没有被继承。原日志和代码保留；allocation `1355803` 的八张A100继续保留。
- 新代码/日志/测试输出位于 `optimized_20261128/phase2_decoder_profile/`，与上一轮隔离。
- `human_demo.py` 在第一次解码前设置FFmpeg `codec_context.thread_count=1`；退出或异常时依次关闭解码迭代器、PyAV12的codec context、容器。避免解码线程等待Python循环垃圾回收；不在每片热路径执行全局 `gc.collect()`。
- `tests/test_video_decoder_resources.py` 覆盖正常/异常清理、关闭顺序、主错误保留、自动线程与单线程输出一致，以及禁用GC并持有codec引用时的重复解码。瀚海实际PyAV12.3环境35项解码相关测试通过，另对三段真实生产示范重复验证像素/PTS/帧索引一致与及时关闭，全部通过。
- 相关worker、Qwen预构建输入、训练契约及门控回归通过；实际原生processor测试在设置真实模型目录后再次通过。新增profiler的8项CPU契约测试通过。测试不属于模型效果评测。
- 新增 `robotwin_adapt/profile_human_training.py`，复用正式 `human_train.train`，不复制训练循环或改变DDP通信。完整选定更新以CUDA events测量各阶段，区分正常forward与backward期间checkpoint重算；可选trace仅采最后一个同步microbatch。所有span为inclusive，存在包含及通信重叠，不能直接相加。
- 诊断driver保留正式15000步LR日程、60000步初始化及原优化器设置，仅在已有更新末尾同步边界提前退出。禁止保存诊断模型/优化器权重和运行验证，隔离在benchmarks/diagnostics子目录。`profile-update=0` 不安装GPU模块hooks、不创建计时events，用于吞吐对照。
- 采样核查发现约12k人类token主要来自Qwen视频处理器25,165,824总像素的名义预算，换算约12,288视觉token。减帧可能被动态提高空间分辨率抵消。新增 `docs/HUMAN_VIDEO_TOKEN_BUDGET.md` 解释真实网格、Zero-WAM公开入口、像素预算和后续消融；本轮未改变采样或预算。
- 八卡实际诊断完成4次更新，全部rank为 `skipped_updates=0`。所选第3次更新的均值：前向11.900秒、反向24.078秒、优化器0.131秒；Qwen前向7.768秒（decoder3.863、visual3.676），反向中已观察到decoder重算3.438秒、visual重算2.831秒。重算包含在反向中，不另行相加；24.078秒包含所有可训练模块的梯度和通信等待，不能全部归给Qwen。
- 冻结VJEPA四次编码合计2.240秒/更新，world predictor前向1.198秒；已缩减词表头仅0.0143秒，实测输出为 `[1,1,151936]`，不是全长序列输出。
- trace默认只采rank0最后一个同步micro。初始NCCL汇总混计 `nccl:all_reduce` annotation和真实kernel；已修复过滤、保留未过滤原报告，并用纯CPU工具离线重算，无需重跑GPU：201个真实kernel合计399.02毫秒，另列201条annotation。持续时间总和可能与计算重叠，不等于可直接节省的通信wall time。
- 诊断第3次更新受instrumentation影响，trace导出/flush还会污染第4次更新的wall和input_wait，因此两者不用于吞吐结论。吞吐另用 `profile-update=0` 的独立短训对照。
- 16个实际worker合计96线程（每个6线程），10秒只读观测的同UID总线程304–306，原NPROC软上限1024即可容纳；没有继续提高限制。
- batch1/累积10的无profiler四步短训完成；八rank后3次更新均值35.747秒、最慢rank均值35.749秒，八卡最高allocated61.041GiB、reserved71.504GiB。
- batch2/累积5默认分配器下第二步约32.684秒，但第三步rank3出现OOM：申请380MiB时只剩341MiB，allocated62.50GiB、reserved未分配14.95GiB。记录失败并保留输出，没有把两步成功当成可用正式配方。
- 针对此实际碎片问题，仅增加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，以相同seed/数据/有效batch80从60000步重新做四步隔离短训；八rank全部完成、损失有限、无跳步、无权重/验证输出。与失败试验各rank已完成的11–13个microbatch示范ID/帧数/token数前缀逐项匹配，越过原第三步失败输入。
- 最终对照八rank均值32.816秒/更新，最慢rank32.824秒，最高allocated70.726GiB、reserved72.053GiB。相对基线最慢rank，吞吐约1.089倍，更新时间缩短约8.18%。这是四步短测，不能声称已经证明15000步全程稳定或动作效果不变。
- 正式选择batch2/累积5、有效batch80、原梯度检查点全开；固定启动器在torchrun进程启动前设置可扩展显存分配环境变量，YAML记录 `cuda_allocator_conf`。没有通过降低人类FPS、减少token或改变机器人/JEPA目标来取得本轮吞吐收益。
- 另做纯CPU真实视频预算对照：同一61帧/12Hz示范在原/半/四分之一像素预算下实际视觉token为12121/5952/2728；85帧示范为11438/5590/2709。模型目录配置未修改，未运行模型效果评测，正式预算保持原值。结果支持后续独立空间预算消融，详见采样说明。
- 最终正式训练于20:49重新启动，Slurm步骤 `1355803.3436`、gate PID `866486`，源代码绑定提交 `8419b3d854da6d6a9b6a9ad8c1453996f3c9a23e`。新run位于 `optimized_20261128/phase2_decoder_profile/runs/native_video_balanced_workers2_15000updates`；八rank全部严格载入1617个key，无跳过/重置，仍从原60000步初始化，不使用任何诊断权重或旧61步未保存状态。
- 北京时间20:54:38已确认实际完成4次新更新，step4 total loss=2.683911、action loss=2.551633、已加权WM=0.132278；剔除首步后3步均值32.569秒。八rank实际环境均为可扩展分配，16个worker合计96线程、同UID总线程305，20秒只读NVML观测平均GPU利用率89.25%。这些短时数据不代表完整训练平均或算法收益。
- 实际保存的设置再次核验：batch2/累积5/有效80、workers2、task_sampling=balanced、完整12Hz、原token预算、梯度检查点开启；`validation_manifest=null`、`validation_every=0`、`save_every=1000`、`keep_recent_checkpoints=1`。尚未到1000步，没有发布新权重，也没有validation输出。
- 正式运行收据为新实验 `audit/PHASE2_TRAINING_STARTED.json`，逐文件配置/代码绑定、CPU回归、GPU事件、NCCL原始与去重记录、失败及成功吞吐对照、输入前缀匹配与视频预算计数均保留在对应 `audit/` 和 `benchmarks/`。

## 2026-11-28：按用户指令切换四分之一预算，固定累积10次

- 用户明确要求停止当前训练，使用四分之一人类视频预算、worker不能太少，且每次参数更新必须保持10个梯度累积microbatch。本轮固定八卡×batch1×accum10=有效80，不再采用上一轮batch2/accum5。
- 原步骤 `1355803.3436` 于21:26停止在63次新更新，未到1000保存点，无新快照。原代码、日志和输出保留，八卡allocation `1355803` 保留。新实验根为 `experiments/20261128_k50h32_human_condition/quarter_budget_acc10_20261128`；仍从原机器人60000步权重严格初始化，不继承这63步未保存状态。
- 新分支 `codex/human-quarter-budget-acc10-20261128`。配置显式视频max_pixels=6291456、min_pixels=4096；完整12Hz、源索引/时间戳、末帧、机器人图像、50步监督和JEPA目标保持原协议。梯度检查点与expandable allocator保留。
- `human_inputs/qwen_inputs` 在共享CPU builder只应用视频size，worker与模型端推理一致；有效预算写入审计、输入binding和saved model config。prebuilt路径核对预算、真实grid/patchrows/token数与resize参考体积，拒绝旧12k输入冒充新预算。odd帧补齐的实际像素体积与名义resize预算分开核对。
- 原生CPU预检发现Transformers4.57混用structured videos_kwargs与flat视频参数会丢失metadata/禁采样标志，导致默认二次抽帧。该错误在GPU训练前被帧数校验拦下；已将显式预算路径的videos/text/common参数完整结构化，旧无预算路径保持原调用。首次失败记录与修复后记录均保留。
- 瀚海实际环境107项相关测试全部通过、无跳过；另三段真实MP4分别验证12121→2728、12121→2728、11438→2709人类视觉token，机器人图像逐tensor相同，完整帧数、源索引和时间戳相同。
- 新增 `fixed_gradient_accumulation_steps:10` 的训练配置合同和固定启动器10次累积检查；把累积覆盖为5会报错。worker对照计划为每rank4/8个（总32/64），各6次真实更新、无profiler/评测/快照，剔除前2步后比较第3–6步各step最慢rank耗时；同步记录前台等待、CPU线程/内存、共享内存和GPU状态。结果随后追加。
- 两档六步短训均已通过：八rank各完成60次microbatch，逐update日志的microbatch_in_update严格为1～10；无跳步、无诊断权重或validation输出。实测人类视觉token均值2718.94，范围2590～2728，机器人图像192 token及完整12Hz保持。
- 每rank4worker：稳定关键路径中位数14.061秒/更新（四个稳态点13.928/14.066/14.084/14.057），全局5.689样本/秒；八rank前台等待均值0.04735秒、最大0.05047秒/更新，平均约占0.337%。八卡最高allocated55.918GiB、reserved56.412GiB。
- 每rank8worker：稳定关键路径中位数14.709秒/更新，前台等待均值0.04966秒、最大0.05795秒，未改善供数。两档都不是DataLoader读取瓶颈；本轮选择每rank4个、八卡共32个worker，保持prefetch1/persistent/spawn及单线程FFmpeg解码。没有仅为增加worker数而继续扩大资源。
- 32worker观测合计192线程、同UID最多417线程，worker RSS求和约33.93GiB（共享页会重复计数），cgroup memory.current约60.06GB、memory.events中OOM计数0，/dev/shm约503.58GiB可用。原NPROC1024保持，无再次提高限制。GPU短时利用率约56.73%，不能把供数等待很小解释为GPU已满载；更小模型输入下其它计算/主进程调度仍存在。
- 上述速度按相同accum10/有效batch80计量；此前原预算batch1/accum10约35.75秒，本轮约14.06秒，观测吞吐约2.54倍。比较含预算与worker流水线变化，不是动作效果评测。正式开训会再次从60000步源权重开始，不继承短测六步。
- 四分之一预算正式训练已重新启动为Slurm步骤 `1355803.3444`（human-quarter-acc10），gate PID `1289971`，代码绑定提交 `370df37cd28e01f05ea8dff93df3cd6111fd530a`。正式run为新实验 `runs/native_video_quarter_acc10_15000updates`，八rank严格载入原60000步模型1617个key，无跳过/重置。
- 北京时间22:06:42完成正式启动核验：八rank均完成9次参数更新，各自90个microbatch，逐update索引严格1～10。最近5次各step最慢rank耗时中位数14.081秒（13.883～14.119秒），全局5.682样本/秒，八rank供数等待均值0.04727秒、最大0.05018秒，约占0.336%。实际人类视觉token均值2718.65、范围2590～2728。
- 新正式设置确认batch1/accum10/fixed10/有效80、每rank4worker（共32）、视频预算6291456/4096、完整12Hz、任务平衡、梯度检查点及expandable allocator。32worker合计192线程、同UID最多417线程，短时GPU利用率63.25%、最高NVML占用58.62GiB；不将取数等待很小误称为GPU已经满载。
- 训练内评测关闭，每1000次新更新仅留最新model-only权重；当前尚未到保存点。运行收据 `audit/QUARTER_TRAINING_STARTED.json` 保存实际速度、逐rank微批计数、预算、配置/代码绑定和资源记录，W4/W8相同输入序列核对结果在 `audit/selected_recipe.json`。
