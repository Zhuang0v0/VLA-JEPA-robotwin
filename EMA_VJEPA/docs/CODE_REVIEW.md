# 源码审核

日期2026-11-14；基准`ec907778b4af46a45742baf5ebfb2e055560346e`。风险均针对本次RoboTwin迁移，不全部属于原LIBERO场景的bug。

| 严重度 | 证据与问题 | 已落实处理 |
|---|---|---|
| P1 | trainer_tools.py::load_pretrained_backbones严格加载整模型/子模块，无法直接扩维；仅按shape又会误载语义变化的接口 | checkpoint.py按策略排除接口，其余键/shape严格校验，记录加载和重置清单 |
| P1 | VLA_JEPA构造器hidden_size*2；gr00t读取器超过两路仅选0、2，image却保留全部 | 配置num_views；新数据集显式三视角，legacy读取器保留全部 |
| P1 | forward先整段双向编码再切过去/未来，no_grad无法阻断未来信息 | causal_prefix逐tubelet位置编码前缀，完整视频供target，legacy仅显式对照 |
| P1 | LIBERO为7维动作/8维状态；RoboTwin列名不保证是EEF而非关节 | 16维双臂EEF契约；显式坐标、旋转、夹爪和时间语义，外部专家回放作为门槛 |
| P1 | 通用mixture无43/7隔离；原读取器复制边缘帧，动作loss无padding mask | 强制任务隔离，只取完整窗口，统计量只拟合训练窗口 |
| P1 | 原动作分支autocast目标float32不受CUDA支持，输入又随VLM取bf16，可能出现输入/权重dtype不一致 | 显式关闭动作autocast，动作/状态/条件转fp32；2026-11-18完整模型合成输入GPU检查通过，真实数据短训待执行 |
| P2 | train_jevla_cotrain无条件video loader，外层一次迭代多次optimizer.step | 独立RoboTwin-only入口，每次更新一个action+WM目标 |
| P2 | 工厂遍历导入全部framework，无关依赖失败且错误处理调用不存在的logger.log | 显式工厂只支持VLA_JEPA，原其他框架保留作追溯 |

初始化必须在全新模型上进行，被排除参数保留固定seed构造值；不替换Parameter对象，初始化完成后创建优化器。strict=False不会容忍同名shape错误，本实现不依赖它来自动筛选。

上游[#28](https://github.com/ginwind/VLA-JEPA/issues/28)样本/视角拼接错配在固定commit已修复，不能重复列为当前bug。[#29](https://github.com/ginwind/VLA-JEPA/issues/29)未来上下文讨论与[LeRobot PR#4381](https://github.com/huggingface/lerobot/pull/4381)为本方案causal-prefix依据；这不消除源检查点历史预训练的影响，也不证明一定提高成功率。

两份实际检查点都有action_model与vj_predictor。模块存在、加载比例、有限loss均不是有效迁移证据。三视角改变内部输入分布，保留预测器/DiT只是待验证初始化。

当前mean/std统计、当前chunk参考、固定文字、每次执行1步是本项目明确选择，不宣称完全复制Zero-WAM。完整模型合成输入GPU前反向已通过，真实数据训练与闭环仍待验收。

## 2026-11-18实际数据与控制边界补审

- **P1，已修正代码，待真实控制验收**：固定 RoboTwin `_trans_endpose` 通过 `transforms3d.mat2quat` 返回 wxyz，原适配器将环境数组直接当 xyzw，会让旋转观测和控制目标错误。现在 importer/observation 转为内部 xyzw，take_action 前转回 wxyz；单元测试覆盖双臂往返。控制成功仍须由实际模拟器回放证明。
- **P2，已落实**：随机采样压缩 episode 会反复解压全部三路视频。新增每 episode `.npy` mmap 布局并保留原 NPZ 接口。
- **P1，已落实门槛**：源码/资产下载及文件 shape 检查不能证明控制语义。转换输出始终未验收；只有43任务离线检查完整覆盖、两个指定训练任务的 native/relative 两种实际控制均成功，才生成正式 manifest。空 replay、失败 replay、离线覆盖缺失均被测试拒绝。
- **P2，已修正并测试**：seed bank 原先将所有异常都当作无效场景换 seed，可能掩盖缺失资产或运行环境故障。现在只捕获固定模拟器的 UnStableError，以及有完整候选规划Failure证据的 ExpertPlanningFailure；其他异常立即停止。新规则覆盖专家初态筛选，策略 rollout 失败不换 seed。
- **数据事实，需在实验报告披露**：公开 action 为下一观测末端状态标签，缺少原场景 seed/物体位姿，且部分官方源视频无法正常解码。离线转换与新专家回放的验证范围分别记录，过滤须有官方 SHA、第二解码器及明确清单，不补帧、不声称重建了发布场景。
