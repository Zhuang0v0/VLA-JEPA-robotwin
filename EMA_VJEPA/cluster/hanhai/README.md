# 瀚海提交记录：2026-11-15

## 2026-11-19现有分配执行

用户已要求取消旧训练链，使用1345825已有的一张A100。执行目录、Slurm step、分阶段门槛及日志见[现有分配说明](../../docs/EXISTING_ALLOCATION.md)。运行源码独立归档，旧失败输出保留。

## 2026-11-18补齐

当前状态及实际收据见 [SETUP_PROGRESS_20261118](../../docs/SETUP_PROGRESS_20261118.md)。旧作业失败、取消记录保留，不代表后来修复的验证仍然失败。

新增准备脚本：

- `sim-env.sbatch`：独立模拟器环境；以 `.pth` 搜索路径复用模型 PyTorch，不向已有 LIBERO 环境安装依赖。
- `curobo-build.sbatch`：固定 NVlabs/CuRobo v0.7.6 源码的五个 CUDA 扩展；源码应先放到 `robotwin_training/vendor/curobo`。CPU 只检查构建，MotionGen 的 CUDA 导入由 GPU 回放验证。
- `assets.sbatch`、`vulkan-user.sbatch`：官方资产 revision/SHA 收据、用户目录 Vulkan 加载器；不使用 sudo。
- `sim-stack-check.sbatch`：在 simulator Python 中执行相同代码回归及 `pip check`。
- `render-probe.sbatch`、`render_probe.py`：真实 GPU 的 SAPIEN RT 渲染检查。部署时将 probe 复制到运行目录的 `robotwin_render_probe.py`。
- `video-audit-all.sbatch`：按冻结的 `train_tasks.txt` 将43任务分为四个 CPU 分片，双解码器核查异常视频。合并并复核报告后放到运行目录 `video_integrity_review.json`。
- `convert-all.sbatch`：四工作进程转换43任务；`convert-missing.sbatch` 可按冻结的 missing_train_tasks.txt 恢复独立任务，不能与仍在转换同一任务的进程重叠。`merge-staged.sbatch` 仅在43个分片齐全后合并，仍不放行训练。
- `control-replay.sbatch`：两个训练任务的新专家轨迹，在同 seed 上验证原生及相对动作往返控制和三路 RGB。
- 回放重试可用 `--export=ALL,CONTROL_OUTPUT=/absolute/new-output` 保留旧证据；数据验收可用 `CONTROL_RECEIPT=/absolute/new-output/PASS.json` 指定对应的新收据。
- `finalize-data.sbatch`：全量离线检查及真实控制成功后才生成已验收 manifest。可选通过 `sbatch --export=ALL,PREFLIGHT_JOB=...,SMOKE_JOB=...,FULL_JOB=...` 指定既有训练链；未提供则不修改任何训练挂起状态。遇到管理员挂起会记录 `TRAINING_RELEASE_BLOCKED.json`，完整训练保留挂起。

这些脚本固定当前瀚海目录。重新部署时须修改根目录、日志路径和环境路径；先建立运行目录及 logs，再提交。不要直接重复执行历史 submit.sh。训练只申请一张 A100；RT 渲染及控制也只各申请一张。依赖已失败的普通准备作业应修复后重新提交并重连下游；管理员挂起须由集群管理员处理。

## 2026-11-17更新

- CPU 1340930完成，25项测试通过。
- 数据下载1340932完成，10249个文件、2499个parquet，目录约4.2GiB；转换与控制回放未完成。
- GPU验证1340931在推理resize阶段失败：配置image_size=224传入PIL.resize，而PIL要求(width,height)。已让resize_images支持整数方形尺寸并增加嵌套三视角回归用例。失败输出已归档。
- 修复后重提交CPU回归1344551、依赖它的GPU验证1344552。登录节点的直接回归查询超过50秒窗口，不能宣称新测试已通过；以新CPU作业日志为准。
- 真实数据短训1340934的GPU依赖已更新至1344552，但仍显示JobHeldAdmin；数据预检1340933与完整训练1340935仍显示JobHeldUser。
- 完整训练尚未开始，当前主要阻碍包括真实数据适配/回放验收与GPU验证失败重试，不能概括为仍在等待GPU资源。

已提交作业，具体状态以Slurm为准：

| 作业 | ID | 初始安排 |
|---|---|---|
| CPU单元测试与编译 | 1340930 | 排队运行 |
| 完整预训练模型GPU前向/反向/推理 | 1340931 | CPU测试成功后运行；输入为合成数据，不能替代控制回放 |
| HumanGen RoboTwin公开数据下载 | 1340932 | 仅机器人数据与配对manifest，不下载人类演示latent，排除机器人latent |
| 43任务真实数据预检 | 1340933 | 主动挂起，依赖CPU测试与下载完成 |
| 真实数据2次更新冒烟 | 1340934 | 主动挂起，依赖数据预检与GPU检查 |
| 完整30K步训练 | 1340935 | 主动挂起，依赖真实数据冒烟 |

完整训练：1张A100，batch1、梯度累积8、partial初始化、causal_prefix、最多240小时，配置full.yaml。当前不保存优化器精确resume状态；超时只能从模型快照重新制定后续训练方案，不应称为精确续训。

挂起是因为目前缺少已转换并经控制回放核验的EEF训练数据，**不是等待用户再次授权**。用户已授权公开HumanGen RoboTwin下载和训练。原始数据下载成功不等于数据验收成功。

下一步必须检查发布数据meta/parquet：末端或关节状态、绝对或增量动作、四元数顺序、夹爪标度与obs/action先后关系；完成专家原动作和编码/解码回放后，生成经核验的43任务manifest。若发布数据缺少必要末端状态，应实现相应FK或重新导出，不能伪造alignment_verified。

生成清单并验证后释放数据预检：

```bash
scontrol release 1340933
```

数据预检及完整模型GPU检查均通过后，释放真实数据冒烟；成功后释放完整训练：

```bash
scontrol release 1340934
# 必须核实真实数据2步成功、loss与梯度正常、控制回放正确。
scontrol release 1340935
```

不得只为解除队列挂起创建假的PASS文件。若失败需先修复、重提失败作业，并更新下游依赖；本提交脚本非幂等，重复执行会创建新作业。

服务器根目录：`/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115`。日志在logs/，submitted_jobs.json记录ID，code/为提交时源码快照。所有作业都有退出码记录；下载作业使用hf-mirror并关闭offline/Xet，若网络失败需检查日志后改用已验证的传输渠道。

历史LIBERO评测与这些RoboTwin作业分开，不把LIBERO成功视为RoboTwin验证通过。
