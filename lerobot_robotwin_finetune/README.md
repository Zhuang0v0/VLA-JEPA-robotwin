# LeRobot VLA-JEPA 的 RoboTwin 双臂微调

这里的策略接收当前的两腕和头部 RGB、双臂末端状态及任务指令。动作块包含 7 个控制步，每步 16 维。左右臂各占 8 维，顺序均为 xyz、四元数 xyzw、夹爪开合度。训练目标为世界坐标下的绝对末端姿态，频率为 50 Hz。

## 安装

从本仓库根目录运行以下命令。建议为这个入口创建单独的 Python 3.12 环境。模型实现来自固定的 LeRobot 提交，迁移与数据代码在本目录。

```bash
python -m pip install "lerobot[vla_jepa] @ git+https://github.com/huggingface/lerobot.git@b07adcc5e3ce42c26a248236dbb3571f84c28c43"
python -m unittest discover -s lerobot_robotwin_finetune -v
python -m unittest discover -s lerobot_robotwin_finetune/pair_index -v
```

## 数据与训练

准备本地模型目录和已转换的数据。预训练策略使用 [lerobot/VLA-JEPA-Pretrain](https://huggingface.co/lerobot/VLA-JEPA-Pretrain/tree/e946c3e5b538d760f4b4ff239d1b1c12090c041d)，另外需要 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 和 [vjepa2-vitl-fpc64-256](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) 的本地目录。数据转换代码见 [convert_humangen.py](../robotwin_adapt/convert_humangen.py)。训练清单须记录已核实的时间对齐。每条轨迹包含 state、action、timestamp、cam_high、cam_left_wrist 和 cam_right_wrist 六个 NPY 数组。可从 HumanGen 发布的 ICL 元数据和已转换的轨迹清单构造配对索引。

```bash
export ROBOTWIN_ROOT=/path/to/project-assets
python lerobot_robotwin_finetune/pair_index/build_pair_manifest.py \
  --input /path/to/ICL_config_robotwin.json \
  --train-manifest "$ROBOTWIN_ROOT/data/robotwin_eef/train_manifest.json" \
  --output-dir "$ROBOTWIN_ROOT/data/icl_pair_rgb_20261125" --require-complete-task-set
python -m lerobot_robotwin_finetune.train smoke --output runs/eef16-smoke
python -m lerobot_robotwin_finetune.train pilot --output runs/eef16-pilot
```

默认在 `$ROBOTWIN_ROOT/models` 下读取 `lerobot-VLA-JEPA-Pretrain/e946c3e5b538d760f4b4ff239d1b1c12090c041d`、`Qwen3-VL-2B-Instruct` 和 `vjepa2-vitl-fpc64-256`。可用 `--manifest`、`--pairs`、`--checkpoint`、`--qwen` 和 `--jepa` 分别指定实际路径。`smoke --device cpu` 支持高内存 CPU 主机的单步验证。每次运行使用新的输出目录。

从 7 维迁移至 16 维时，动作编码器第一层权重由 `[768,7]` 变为 `[768,16]`，动作解码器末层权重和偏置分别由 `[7,1024]`、`[7]` 变为 `[16,1024]`、`[16]`，状态编码器第一层权重由 `[1024,8]` 变为 `[1024,16]`。迁移代码对这四个张量重新初始化，检查其余权重的名称、尺寸和绑定关系。[权重加载逻辑](policy_setup.py)

首轮基线从 43 个已见任务的 2,143 条机器人轨迹中留出每任务 5 条验证轨迹。1,928 条轨迹参与训练和统计量拟合。切分按人类视频来源分组；此阶段不输入人类视频像素。Qwen 看当前三视角，世界模型使用双腕视角的 8 帧辅助训练，V-JEPA2 目标编码器固定。默认短跑 500 次优化器更新，有效 batch 为 8，新投影峰值学习率为 1e-4，其余可训练参数为 1e-5，预热 50 步。固定验证从 43 个任务各取一个窗口。

## 检查模型和控制接口

CPU 完整单步使用真实权重、原始配方和真实数据完成了前向、反向和 AdamW 更新。四个新张量的梯度均有限且非零。更新后只提供当前观测，输出形状为 `[1,7,16]`。这次记录对应首轮适配；四元数符号修正另有回归测试。[单步原始记录](verification/cpu_smoke_metrics.jsonl)

闭环评测时从原生 RoboTwin 提取当前末端状态和三路 RGB，将反归一化的绝对目标转换为原生 wxyz，再调用 `task_env.take_action(row, action_type="ee")`。策略接口见 [rollout.py](rollout.py)。常规 LeRobot RoboTwin wrapper 的默认关节观测及以重置位姿为基准的相对动作，与此训练契约不同。

跨主机加载导出的策略时，`config.json` 中的 Qwen 和 V-JEPA2 目录需要指向目标主机已有模型。可先用 `PreTrainedConfig.from_pretrained` 读取配置，覆盖 `qwen_model_name` 和 `jepa_encoder_name`，再以该配置加载 `VLAJEPAPolicy.from_pretrained`，并从同一导出目录恢复训练时的预处理器和后处理器。评测前应在新进程中复查一个真实观测的预测。
