# 人类示范采样、空间分辨率与 token 预算

## 当前输入已经经过采样

当前正式配方将完整人类示范按 12 Hz 的时间网格选帧，保留终帧及实际源帧时间戳，再交给 Qwen3-VL。`do_sample_frames=False` 防止 Qwen 再次按另一套默认 FPS 采样。当前没有截取示范前半段，也没有将人类视频送入 V-JEPA。

视觉 token 可以理解成模型阅读画面的“小块”。Qwen 不会把一整帧当成一个 token。当前 Qwen 视频处理器每两帧形成一个时间格，再把画面分成空间格，并按 `merge_size=2` 合并空间格。审计中得到的数量为：

`人类视觉 token = video_grid_thw[0] × video_grid_thw[1] × video_grid_thw[2] / 4`

下面是已保存的真实输入审计，不是估算：

| 示范 | 12 Hz 采样后帧数 | Qwen 视频网格 T×H×W | 人类视觉 token |
| --- | ---: | --- | ---: |
| 约 5 秒，原始 121 帧 | 61 | 31×34×46 | 12,121 |
| 约 7 秒，原始 169 帧 | 85 | 43×28×38 | 11,438 |

更长的视频反而可能产生更少的 token，因为 Qwen 会按 **T×H×W 的总像素预算**调整 H/W。反过来，只减少采样帧数，处理器可能提高每帧空间分辨率，最终 token 数仍然接近原值。因此“抽帧减半，token 必然减半”不适用于当前动态处理器。

实际模型的 `video_preprocessor_config.json` 中，`size.longest_edge=25165824` 在这条视频处理路径被传为整段视频的 `max_pixels`，不是画面最长边的长度。`size.shortest_edge=4096` 同理被传为总像素量下限。一个最终视觉 token 的名义像素体积是 `2 × 16² × 2² = 2048`，所以当前名义预算为 `25,165,824 / 2048 = 12,288` 个视觉 token。

| 整段视频总像素预算 | 名义视觉 token 预算 |
| ---: | ---: |
| 25,165,824 | 12,288 |
| 12,582,912 | 6,144 |
| 6,291,456 | 3,072 |

由于空间尺寸按 32 对齐、时间格取整和奇数帧补齐，名义预算不是严格 token 上限。实际数量必须继续从 `video_grid_thw` 审计；正式输入总长度还包含文字、机器人图像和动作/世界模型标记。

## 与 Zero-WAM 的关系

核查官方固定版本 `08e2c4ae41e2b63573a299825cebe6753481407c`：

- 发布训练路径读取离线生成的人类 `.pth` latent。没有找到足以复原全部发布 latent 原始采样率的离线生成代码，不能直接声称它们全都是 12 fps。
- 公开推理入口只有 MP4 时，RoboTwin 配置按 12 fps、320×480 处理，再经过 Wan VAE，形成完整人类前缀条件。
- 训练时随机 1～4 个机器人 latent chunk，涉及机器人预测目标；它不是在人类视频中随机抽取 16/32/48/64 帧的规则。

来源：[训练数据读取](https://github.com/robbyant-research/Zero-WAM/blob/08e2c4ae41e2b63573a299825cebe6753481407c/wan_va/dataset/icl_lerobot_latent_dataset.py#L254)、[RoboTwin 配置](https://github.com/robbyant-research/Zero-WAM/blob/08e2c4ae41e2b63573a299825cebe6753481407c/wan_va/configs/va_robotwin_cfg.py#L57)、[MP4 与 latent 分流](https://github.com/robbyant-research/Zero-WAM/blob/08e2c4ae41e2b63573a299825cebe6753481407c/wan_va/wan_va_server.py#L423)、[Qwen 动态尺寸处理](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py#L30)。

两者都可以先采样再编码，但 Wan VAE 和 Qwen 视觉编码器的时空压缩规则不同。相同 FPS 不能推导出相同 token 成本或相同信息表达。

## 建议的独立消融

1. 先保持 12 fps 和完整示范，限制 Qwen 的视频空间/总像素预算，对比约 12k、6k、3k 人类 token。这样主要改变空间细节，保留原时间密度。
2. 在同一 token 预算下，再比较 12/6/3 fps，研究减少时间密度、增加每帧细节是否更合适。
3. 若使用固定 32/64 帧，从整段时间轴均匀采样并保留首尾，不截取前 32/64 帧。不同示范的有效 FPS 会不同，必须把真实时间信息送入模型。

只有在空间网格固定为 34×46 的条件下，上述 5 秒示范从 61 帧降到 31/16 帧，才可按公式估算 12,121→6,256→3,128 token。这不是当前动态处理器的实测结果，也不是训练速度承诺。

采样消融需要同步修改数据采样、输入校验、审计、Qwen 时间元数据和推理入口。当前输入契约明确要求 12 fps，仅修改 YAML 不足以完成适配。机器人 50 步动作目标、32 步执行窗口和 JEPA 未来目标不随人类示范 FPS 自动变化。

本轮性能修复保留正式训练的采样与 token 预算，未擅自切换这些研究变量。性能短测也不能替代动作效果的独立评估。
