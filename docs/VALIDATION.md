# 验证记录与限制

日期：2026-11-14。以下区分实际执行结果与待执行验收，不以unit test替代策略训练。

## 已执行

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

- 真实发布parquet的列语义/四元数/时间关系核查与完整转换。
- 专家EEF原动作及relative编码→解码控制回放。
- 完整Qwen+V-JEPA2+预测器+动作模块在GPU上的真实三视角前反向、梯度、显存和吞吐。
- Accelerate多GPU训练与优化器累积行为。
- RoboTwin/SAPIEN与模型依赖共存的进程内推理环境。
- seed生成driver、实际模拟器闭环与2100回合结果。
- partial初始化相对reset_heads的收益，以及causal相对legacy的下游效果。

参考实现会显式失败于未知数据契约、未计划权重差异、seed不一致和缺失评测回合。并不保证所有环境或控制差异都可由代码自动检测。
