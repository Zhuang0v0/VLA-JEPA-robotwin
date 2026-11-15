# 瀚海提交记录：2026-11-15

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
