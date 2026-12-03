# 验证记录与限制

更新：2026-11-18。以下区分实际执行结果与待执行验收，不以unit test替代策略训练。

## 2026-11-19真实数据训练启动

用户要求取消旧任务并使用已有1345825分配。48项回归、全量真实数据预检及两次真实数据优化器更新已通过；正式30K更新训练已在gnode16的一张A100 80GB上开始。单卡无编号cuda选择已修复，预检统计和窗口元数据按清单哈希校验后复用，避免每次启动重复扫描共享存储。数值、原预检来源和源码SHA见[启动收据](TRAINING_START_20261119.json)及[执行说明](EXISTING_ALLOCATION.md)。当前尚未完成30K更新或RoboTwin策略评测。

## 2026-11-18 实测更新

- 21:33完成订书机规划诊断1345829：seed0的10个候选全部返回Failure；seed1/2/3/4均成功完成专家轨迹。见[诊断收据](STAPLER_PLANNING_DIAGNOSTIC_20261118.json)。此前回放1345140在seed0的空目标断言退出，click_bell的原生/相对两种回放已成功；订书机控制回放仍待重跑。
- 新增严格专家初态筛选：只有规划器明确给出非空候选且全部Failure时，才拒绝该专家初态并记录证据。缺失资产、空候选、未知状态和运行异常均中止；成功姿态保持原值。模拟器环境1346146通过40项回归，46.838秒，pip check通过，见[回归收据](EXPERT_FILTER_REGRESSION_20261118.txt)。该测试不等于实际控制已通过。
- 最终补充 seed 错误处理规则后，模型环境1345189通过34项测试，30.658秒；模拟器共存环境1345190通过34项，36.739秒，pip check 无冲突。完整[最终日志](CPU_FINAL_TEST_RESULTS_20261118.txt)。已知 UnStableError 可以拒绝初态；缺失资产、依赖或运行错误会立即停止，不能通过不断换 seed 掩盖。
- 完整预训练模型 GPU 检查作业1344552通过：三视角合成输入前向、反向及 `[1,7,16]` 推理；Qwen、预测器及动作模块有有限非零梯度，编码器冻结。峰值 allocated 显存13.8589GiB。见 [GPU 收据](SYNTHETIC_GPU_CHECK_20261118.json)。这是合成输入，不是机器人控制或训练后成功率。
- 模型环境作业1345144通过32项测试，34.049秒；见[日志](CPU_TEST_RESULTS_20261118.txt)。包含原生 wxyz 边界、mmap 数据布局及数据验收拒绝路径。
- 独立模拟器环境作业1345156通过同32项测试，18.189秒；`pip check` 无依赖冲突。SAPIEN、mplib、Open3D 等基础导入通过。CuRobo 的五个 CUDA 扩展构建完成；CPU 节点没有 GPU 驱动，不能在其上执行会分配 CUDA 张量的 MotionGen 导入。该检查已移到 GPU 回放任务。
- 官方机器人、物体和背景资产已下载、解压并更新本机路径；[固定 revision 与 SHA256 收据](ROBOTWIN_ASSETS_RECEIPT.json)。
- 发布数据实际为50任务2499条轨迹，43训练任务原始2149条。原生四元数 wxyz 已通过固定源码核查，抽样发现 `action[t] == state[t+1]`，全量转换逐轨迹复查。该 action 是下一观测末端位姿标签，不能声称恢复了原始电机命令。
- 全部43训练任务6447个视频审计完成，六个官方源视频损坏，明确过滤对应六条完整轨迹；预期43任务2143条。见[源视频审计](ROBOTWIN_SOURCE_VIDEO_AUDIT.json)。真实数据43/43任务、2143条转换完成；尚未完成控制回放和数据放行。
- 对2149条轨迹458447个源状态做[四元数符号交叉检查](SOURCE_QUATERNION_AUDIT.json)：两臂首四元数分量均无负值，第四分量有大量负值，与固定 RoboTwin mat2quat 的 canonical wxyz 输出一致。这是数据约定的交叉证据，不代替原始场景验证。

## 2026-11-14历史执行记录

- Windows本机：动作转换、任务隔离、时间窗口及评分测试13项通过；完整Python源码compileall通过。初次本机临时目录受沙箱权限限制，换为授权测试进程后通过，不属于数据逻辑失败。
- Linux服务器已有Python3.10 / PyTorch2.6 / Transformers4.57环境：CPU执行23项测试全部通过，耗时12.117秒。包括小型真实随机初始化V-JEPA2的原始未来帧扰动测试：causal-prefix context不变，legacy context改变。不是使用完整预训练模型的性能测试。
- 两份官方Pretrain/LIBERO `.pt`实际张量元数据已检查，均含qwen_vl_interface/action_model/vj_encoder/vj_predictor，见CHECKPOINT_INVENTORY.json。

首次服务器测试因CPU线程数量过多在55秒查询窗口超时；将OMP/MKL/OpenBLAS线程限制为2后完成。测试命令：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -m unittest discover -s tests -v
```

最终适配版本重新执行 **25项全部通过，耗时15.321秒**，新增task-variant隔离和实际适配模型模块导入检查。结果见 [CPU_TEST_RESULTS.txt](CPU_TEST_RESULTS.txt)。该最终运行覆盖本次发布的模型、数据和初始化代码；之后仅补充说明与审查文件。

## 待执行，不作通过声明

- 真实发布parquet完整转换及数据验收；列语义/四元数和抽样时间关系已核查。
- 专家EEF原动作及relative编码→解码控制回放。
- 完整模型真实数据短训与吞吐。上述合成输入 GPU 检查已经通过。
- 单GPU真实数据训练与优化器累积行为。
- RoboTwin/SAPIEN与模型依赖共存的实际 GPU 控制/推理。共存环境 CPU 测试已通过。
- seed生成driver、实际模拟器闭环与2100回合结果。
- partial初始化相对reset_heads的收益，以及causal相对legacy的下游效果。

参考实现会显式失败于未知数据契约、未计划权重差异、seed不一致和缺失评测回合。并不保证所有环境或控制差异都可由代码自动检测。
