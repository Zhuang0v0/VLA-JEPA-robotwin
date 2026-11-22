# VLA-JEPA 公开多源机器人后训练方案

状态：设计草案。当前 RoboTwin-only 训练及已准备的独立 30000 步 RoboTwin-only 训练继续使用原配置、源码快照和数据清单。本方案只准备下载审计与后续代码接口，不启动混合训练，也不替换现有训练控制器。

## 数据范围与可复用部分

数据来源是 `Robbyant-Research/HumanGen` 发布的 External ICL **机器人侧公开子集**：`agibot_data`、`interna1_data`、`oxe_data`（Bridge）、`robocoin_data`、`robomind_data`。下载与审计应固定 Hugging Face revision，保留远端清单、归档大小、完成记录与校验信息。

本轮使用机器人 RGB、语言、状态和动作，不下载或接入 `human_data`、`human_latents`。若机器人归档内附有 Wan robot-video latent，可作为原始发布内容保留或在解压时跳过，但不将其直接输入 VLA-JEPA；VLA-JEPA 使用自己的 Qwen 和冻结 V-JEPA2 编码原始 RGB。

这些公开子集不等于论文完整 Task-diverse VA 或完整 HumanGen。将六个来源按权重混合，是我们的公开数据后训练实验；不能仅因使用某个比例就称为复现 Zero-WAM 论文的 `2:10:3` 完整混合。

官方依据：[公开数据说明](https://github.com/robbyant-research/Zero-WAM#icl-pre-training-data)、[训练与发布范围](https://github.com/robbyant-research/Zero-WAM#training)。本地实现依据为 `sources/Zero-WAM/wan_va/dataset/lerobot_action.py` 与 `dataset_mixture.py`；实际数据可用性以下载后的审计报告为准。

## 现有代码边界

| 当前实现 | 对混合训练的影响 |
|---|---|
| `robotwin_adapt/data.py` 固定三相机、16 维双臂 EEF、43 任务、单一 fps | 不直接放宽此校验；新入口独立读取多源清单 |
| `runtime.py` 固定三视角和 8 帧/7 动作 | 保留形状时仍需确认物理时间跨度、缺视角及动作语义 |
| `train.py` 使用一个 `EpisodeDataset` 和 shuffle DataLoader | 新增独立多源入口和可复现加权 batch sampler |
| `VLA_JEPA.forward` 依据 `examples[0]` 是否有 action 选择整批分支 | 一个 microbatch 必须使用同一种监督模式和动作接口 |
| `world_model.py` 将三视角特征拼接于通道维，WM loss 为全量 mean | 增加真实 view mask；不能把复制图像当新增视角 |
| 无 action 分支只返回 `wm_loss`，当前返回值未乘 `wm_loss_weight` | 新入口统一显式 loss 权重，防止 video-only 样本权重意外增加十倍 |
| 现有 `actions.py` 为明确的双臂 EEF 合同 | 关节角、未知坐标系、缺失 state 不得冒充该合同 |

## 阶段一：先审计，后决定训练样本

新增只读审计入口 `robotwin_adapt.multisource_audit`。审计报告与训练放行清单分开保存；下载完成、parquet 可读或数组维数正确，均不能单独视为动作接口已经验证。

每个 task/embodiment 至少记录以下信息：

- 源 revision、归档/成员路径、原 task 名、episode ID 与文件哈希；元数据声明数与实际文件数分别报告。
- `meta/info.json`、任务或集合级 `action_transform.yaml`、引用的 action stats 的实际解析路径。
- 每个 state/action 字段的原键、列选择、单位、绝对/相对含义、坐标系、旋转表示及顺序、夹爪标度、左右臂映射；缺少证据时保留 `unknown`。
- 真实 camera keys、分辨率、视频帧数、PTS、是否包含头部/腕部以及这些身份是否由元数据明确声明。不能仅按数据源默认相机配置推断全部任务。
- parquet 时间戳单调性、间隔分布、视频 PTS 与观测时间的对应、多相机偏移、缺帧和命令/观测的先后次序。
- `action[t] == state[t+1]` 仅对明确使用下一观测标签的同语义字段检查；外部真实命令与观测不要求逐值相等，也不通过简单寻找一个数值最接近的 shift 自动认定对齐。

审计分两层：先遍历全部 task 元数据及实际 episode 清单；再分 schema/embodiment 抽样解码与数值核查。放行转换之前补齐每条拟用轨迹的结构、时间与视频完整性检查。采样通过只能称抽样通过。损坏文件保留明确拒绝清单；不自动补帧或静默丢弃。

每条轨迹分类为：`va_ready`（可验证的视频动作监督）、`video_only_candidate`（视频/语言可用但动作暂不能统一）、`quarantined`（时间/视频/语义未解决）。首次混合 VA 实验只启用 `va_ready` 的受支持合同；五个数据源可以先全部下载，而不要求每源立即有训练样本。

## 阶段二：建立独立数据合同与转换层

建议新增 `multisource_manifest.py`、`multisource_adapters.py`、`multisource_convert.py`，不修改原始数据或覆盖 `robotwin_eef/train_manifest.json`。

新 manifest 的一个样本至少携带 `source_id`、`embodiment_id`、`action_schema_id`、`task_id`、`episode_id`、`supervision_kind`、语言、原始路径、相机身份/掩码、state/action 掩码、时间映射以及审计记录哈希。合同按 `(source, embodiment, schema)` 分组；数组维数相同不代表合同相同。

**可验证 EEF 路径。** 当字段、单位、坐标系和 state/action 时间语义均可确认时，显式转换旋转至内部 xyzw，按窗口首个已观测状态构造相对末端目标，并做编码/解码往返核验。对于命令目标，往返只证明代数编码正确，不证明物理执行已经正确。

**单臂路径。** 可以复用固定 16 维槽位，但另一只手只是未观测槽位，必须有 action/state mask。归一化与损失只覆盖有效维度。内部为张量占位使用的身份四元数或零值不得作为监督标签；state 接口需要明确缺臂标识，不能让模型把占位值理解为真实机器人状态。

**关节路径。** 不直接放入 16 维 EEF 头。后续选择经过机器人模型与标定验证的 FK 转换，或增加 `embodiment/schema` 专用 state projector 和 action 输入/输出层。共享 Qwen、世界模型和可兼容的动作主干，保留原 RoboTwin 头；新增参数单独初始化、单独记入迁移报告。缺少机器人模型或映射证据时先保留在 video-only 候选或隔离区。

外部 task 名不统一套用 RoboTwin 的 `split('-')[0]`，避免不同真实任务发生名称碰撞。源 task 和原始 episode ID 始终保留。

## 视角与时间的具体适配

**视角。** 为保持 RoboTwin 检查点的三槽位预测器形状，第一版可保留三槽位布局，但每个槽位携带 `view_id`、`present` 和身份来源。Qwen 只接收真实有效图像；V-JEPA2 只编码有效视角，再将特征散回相应槽位，未观测槽位置零并加入缺失标识。WM 输入和目标均应用相同 view mask，损失按有效特征数归一化。缺少相机身份的外部视频可使用单独的 `external_unknown_view` 映射，不能伪称腕部。把单相机复制三份不算三视角适配。

**时间。** 当前 RoboTwin 样本为 8 个视频帧、7 个动作标签、发布序列 50 Hz。这里的 50 Hz 是导出序列的时间索引，不代表已经证明原控制器按此频率执行命令；外部 `source.timestamp`、`source.frame_index` 与导出时间的对应也需单独取证，不能只检查规范化 `timestamp` 后就认定真实控制时间对齐。外部源具有不同视频/动作频率和元数据 shift，不能只改 fps 字段后复用索引。先通过审计冻结一个公共物理时间网格，记录每帧的源索引、PTS 误差与重采样方法；观测匹配仅选择时间上可用的帧，不能用未来帧充当当前输入。姿态插值采用适当旋转插值，动作是命令还是观测标签决定能否插值或采用零阶保持；超过容差的缺口拒绝。

draft 中公共频率保持 `null`，审计后才能设定。若要保持当前 RoboTwin 50 Hz 网格，只有不依赖造帧且能可靠对齐的外部样本可直接加入；不能将低帧率视频插成 50 Hz 后声称获得独立的未来观测。若选择较低公共频率或改变 8/7 窗口的物理跨度，另外建立同网格的 RoboTwin-only 对照，现有运行继续保留为原设置结果。

## 阶段三：加权采样、归一化和损失

新增 `multisource_sampler.py` 与 `train_multisource.py`，入口必须显式验证 `enabled: true`、全部数据门槛以及独立输出目录。此次交付的 draft 为 `enabled: false`，不由现有 `robotwin_adapt.train` 读取。

- 先按配置权重选择来源，再按明确策略选择任务/轨迹/窗口。初版建议 `source -> task -> episode -> valid window`，避免长轨迹单纯因窗口多而垄断采样。若改为源内均匀窗口，作为另一个明确策略记录，不声称复现任务均衡。
- 一个全局 microbatch 只使用一个 `(source, action_schema, supervision_kind, view_layout)`；所有 DDP rank 用相同的源/头/监督模式，再取得该 batch 各自的样本切片。种子由 run seed、epoch/update 和 microstep 决定，可重放抽样序列；记录各 rank 的样本来源计数。
- 选用自带 distributed 分片的 sampler 时，只分片一次。不能再让 Accelerate 二次分片；使用 Accelerate 管理分片时则提供全局 sampler。用小规模真实 DDP 检验总 batch 和实际抽样计数后再选择实现。
- stats 按已放行的 `(source, embodiment, schema)` 和有效通道拟合，且只使用训练轨迹。RoboTwin-only 原 stats 保留，混合实验另存哈希；不同单位或不同动作表示不共享一个均值/方差。首次方案沿用 mean/std，是否采用源发布 quantile 另列消融。
- 新 framework adapter 显式接收 `action_mask`、`state_mask`、`view_mask`、`source_id/schema_id`。动作头需返回逐元素 flow-matching 误差，在最终 reduction 前应用 mask；仅在已归约标量上乘 mask 无效。无效维度不进入状态/动作归一化与 loss 分母。
- 每个 rank 有效数量不等时，使用全局有效数量归一化。可令本地可导 numerator 乘 `world_size/global_valid_count`，由 DDP 的梯度平均得到全局平均；日志另行归约 detached numerator/count。动作与 WM 分别处理，防止缺视角或缺臂样本隐式减小权重。
- 统一在新入口计算配置化的 action/WM 权重；覆盖无 action 分支未加权的现状。video-only 辅助是后续独立实验，不能称为完整多源 VA 联合后训练。

示例权重只用于说明配置：RoboTwin 总概率 1/2，五个外部源合计 1/2，外部各等权。数据未验收前不激活，最终比例待数据分布与预算确定。它不是论文 2:10:3，因为这里没有人类视频 ICL 混合项。

## RoboTwin 隔离与可比性

原 `read_manifest` 继续要求 RoboTwin 43 个训练任务、排除七个留出任务；多源 manifest 单独验证每个 source，不能通过把 `expected_train_tasks` 改成总任务数绕过隔离。七个任务是 `place_object_scale`、`stamp_seal`、`open_microwave`、`move_stapler_pad`、`place_bread_basket`、`place_empty_cup`、`stack_blocks_three`。

对公开五源检查原始 lineage、重复文件和 exact trajectory ID，排除任何被重新包装进来的 RoboTwin 测试轨迹。外部真实任务与测试任务语义相似本身不等于同一机器人轨迹泄漏，需分别报告语义覆盖和实际谱系。开发集从训练任务内部划分，划分完成后再拟合 stats；七个未见任务不用于选混合比例和 checkpoint。

混合实验使用独立训练目录、独立 source snapshot、配置和数据版本；初始化策略预先固定，并对基础版和 context scaling 版保持一致。比较同时记录 optimizer 更新数、总样本数、RoboTwin 实际曝光次数、有效动作/视频监督量。总更新数不变而混入外部样本时，RoboTwin 曝光会下降，应明确报告。

## 最小验证与放行顺序

1. **CPU 元数据审计**：五源清单/格式分布、真实文件数量、动作/相机/时间证据，输出 unresolved 与隔离原因；抽样报告不得冒充全量。
2. **转换与往返**：受支持的每种 schema 覆盖旋转顺序、单位、单臂掩码、命令时间 shift、视频 PTS 匹配和完整窗口。低帧率、不明动作格式、未来帧泄漏、无效归一化分母必须失败。
3. **掩码语义**：改变无效动作槽/无效视角的值，不改变有效监督损失；检查有效监督梯度有限、无效目标梯度为零；全掩码样本拒绝。
4. **RoboTwin 回归**：对全 mask=1、相同样本和模型参数，新增包装路径与原路径的输入/目标、归一化及损失一致；原三视角部署路径保持可加载。
5. **DDP CPU/GPU 小测**：采样源比例、每 rank 相同步数、无重复分片、全局 batch 正确，checkpoint 记录新参数和各源 stats；关节专用头与 video-only 路径各做分支梯度核查。
6. **已分配 GPU 上短测**：数据通过后另行执行 20–50 次真实混合更新，记录 I/O、显存、有效源计数及各源 loss；先确认不影响现有训练资源，再决定正式任务。此次不提交该短测或完整混合训练。

所有将来执行命令、有效 source 权重和最终 action/view/time 映射应在代码完成、数据门槛通过后生成。当前可交付物为下载/审计证据、此代码方案以及不可执行的配置草案。

## 2026-11-22 实际准备记录

公开 HumanGen 固定为 `971d12e942bf101c0d47716f928b1c044d02ac71`。五源共 36 个机器人压缩包，205,020,515,280 字节；另下载五份分片清单与五份 ICL 配对元数据。首轮仅下载机器人部分；随后按用户新授权，独立缓存 human_data 的原始人类演示视频，仍不下载 human_latents，也不在当前训练中使用人类视频。压缩包中附带的 Wan 机器人 latent 在解压时跳过。

独立原始数据目录为 `/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/data/HumanGen_multisource`，控制、校验回执和审计报告在相邻 `multisource_preparation` 目录。当前 RoboTwin-only 运行与已准备的 30000 步后继训练均不修改。下载为后台任务，完整校验/审计结束以前不将这些数据标为可训练。

已对五源首个压缩包各 2 MiB 前缀中的首条 parquet 做有界预检。以下均为单条样本证据，前缀已核验传输范围，但整包 SHA256 尚待下载完成后验证；不代表该来源的全部任务、动作语义或时间对齐已经通过。

| 来源 | 首条样本观察到的字段形状 | 时间戳中位间隔 | 待核查重点 |
|---|---|---:|---|
| AgiBot | 双臂 position `[N,2,3]`、orientation `[N,2,4]`，并有14维关节等字段 | 约 1/30 s | 旋转顺序、单位、坐标系及命令时间含义 |
| RoboCOIN | state/action 各36维，另有12维 eef_sim_pose 等字段 | 约 1/30 s | 36维排列及各 EEF 派生字段的来源/控制语义 |
| RoboMIND | 左右 end_effector 各7维，并有左右关节字段 | 约 1/30 s | 7维具体组成、夹爪字段、旋转与控制约定 |
| InternData-A1 | 左右关节各6维及各自夹爪字段 | 约 1/30 s | 关节路径或经过验证的 FK；不当作已有16维EEF |
| OXE/Bridge | state 8维、action 7维 | 约 0.2 s | state/action表示不同、单臂及低帧率适配 |

视角与视频 PTS 尚未从这些 parquet 前缀得到验证。整包完成 SHA256 校验后，自动解压机器人文件并运行全量元数据统计、每任务有界结构检查，以及按动作元数据、源列特征形状/类型、明确 embodiment、相机和 FPS 分组后的代表轨迹视频 PTS 抽样；抽样不替代每条拟用轨迹的完整转换预检。

独立审计器新增 12 项 CPU 测试通过；下载/解压辅助程序另通过 3 项断点传输测试和 6 项配额、校验及安全解压测试。这些测试不证明外部数据已满足训练合同。

审计器可以独立运行，输出路径必须是新文件：

```bash
python -m robotwin_adapt.multisource_audit \
  --root /home/dengjjgroup/zhuangxy/vlajepa_context_scaling/data/HumanGen_multisource \
  --output /path/to/new-audit.json \
  --max-tasks-per-source 2 --episodes-per-task 2 \
  --video-mode pts --max-video-frames 256
```

所有已发现 task 均列入 metadata inventory；上述限制仅约束深度抽样。`--max-tasks-per-source 0` 检查所有已发现任务的指定数量轨迹；`--max-video-frames 0` 对选定视频完整解码，仍不是全数据所有视频的自动放行。

## 人类视频的独立缓存

按用户后续授权，固定相同 HumanGen 发布版本，另行下载公开 `human_data/` 的7个原始生成视频压缩包，共69,242,276,600字节，供后续 context scaling 研究使用。仅缓存、校验压缩包，不解压或加入本次训练。六份 ICL 配对清单按固定版本校验后保留，以便后续按来源、任务和轨迹构建上下文。

压缩包目录为 `/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/data/human_video_preparation/archives/human_data`，独立 manifest、下载回执和配对清单保存在其上级控制目录。该目录包含 `NOT_FOR_TRAINING.json`，下载状态的 `human_video_download: true` 与训练配置的 `human_video: false` 分别记录。RoboTwin-only 清单和当前/后继训练配方不变，混合配置草案继续禁用。

下载与机器人数据使用相同的 checkpoint 配额保护，并有独立的断点、进度和认证避让；缓存使用本机联网中继，需要本机保持开机联网。未来启用人类视频训练或评测上下文时，再按实验任务划分、配对关系和模型输入格式准备新清单。
