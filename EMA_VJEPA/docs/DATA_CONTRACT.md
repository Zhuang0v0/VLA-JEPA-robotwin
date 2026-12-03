# 数据契约

不能根据`observation.state`列名推断其为末端状态。若原数据只有关节角，须用对应机器人FK或采集endpose得到末端状态，不能重命名关节列。

每episode NPZ 或包含同名 `.npy` 的目录：state/action均为float [N,16]；timestamp为严格递增的等间隔[N]；cam_high/cam_left_wrist/cam_right_wrist均为uint8 RGB [N,H,W,3]。目录格式通过 `mmap_mode='r'` 读取，避免每次随机采样解压完整视频。

16维依次为left xyz、left quaternion xyzw、left gripper、right xyz、right quaternion xyzw、right gripper。位置米、单位四元数、RoboTwin EEF接口统一夹爪标度，训练/部署一致。时间契约为obs[t] → action[t] → obs[t+1]。

训练manifest示例仅一任务；实际默认要求43任务：

```json
{
  "contract": {
    "state": "eef_absolute_xyzw_16", "action": "eef_absolute_xyzw_16",
    "alignment": "obs_t_before_action_t", "alignment_verified": true,
    "fps": 20, "color": "RGB"
  },
  "episodes": [
    {"task": "training_task", "episode_id": 0,
     "instruction": "Move the object.", "path": "episode-000000.npz"}
  ]
}
```

fps20仅示例，必须填实际控制频率。alignment_verified=true表示已完成外部专家回放核验，不是程序可自动证明的事实。

`prepare_data`的source JSON使用同一contract/episode结构，额外加：

```json
{
  "quaternion_order": "xyzw",
  "state_columns": ["observation.eef_state"],
  "action_columns": ["action"],
  "timestamp_column": "timestamp"
}
```

每个episode.path改为原parquet，同时加：

```json
{
  "videos": {
    "cam_high": "videos/head/episode_000000.mp4",
    "cam_left_wrist": "videos/left/episode_000000.mp4",
    "cam_right_wrist": "videos/right/episode_000000.mp4"
  },
  "video_time_offsets": {"cam_high": 0, "cam_left_wrist": 0, "cam_right_wrist": 0}
}
```

列名/路径只是示意。多列按显式顺序拼为16维，支持wxyz→xyzw转换。视频PTS对控制timestamp最近邻配对；超过半个控制周期或重复取同帧报错。不同原始采样率须先定义并验证明确重采样，不静默重复图像。

完整训练窗口是8个观测时刻、当前起7个动作目标。策略image仅各视角第一帧；未来视频只进JEPA监督。tubelet2得到4个latent时间位置、3个转移，并非与7个执行器动作逐项等价。

动作相对窗口首状态编码，部署相对重规划当前状态解码。一个chunk执行多步时沿用原anchor，不能每步更换anchor再重复解码。默认重规划每次执行1步。

旧H7配方默认只使用完整窗口，统计量为这些窗口的流式mean/std；零方差std置1。它不同于Zero-WAM quantile规范，不能直接复用旧统计量。

H50/K32配方按用户要求显式启用`tail_padding: repeat_last`：每个真实起点均保留，视频和绝对EEF目标在当前轨迹内重复尾帧/末目标至指定长度，再以窗口首状态统一编码动作。人工保持目标参与动作loss及对应mean/std拟合，padding mask和`terminal_absolute_hold`统计元数据明确区分人工目标与真实未来。含任何视频补帧的样本不参与世界模型辅助loss。丢尾与重复尾帧的统计、预检不能混用，详见[H50/K32说明](H50_EXEC32_PREPARATION.md)。

## 已发布 HumanGen RoboTwin 的转换

固定 RoboTwin 源码通过 `transforms3d.mat2quat` 返回 **wxyz**。发布的末端数组按该原生顺序导入；转换器和 policy 边界显式换为内部 xyzw，执行前换回 wxyz。

实际下载50任务2499条，43训练任务原始2149条。`place_object_stand` 只有49条，不能按过期的 info.json 总数推断存在的 episode。`convert_humangen` 只遍历实际 parquet 和视频，逐轨迹检查 `action[:-1] == state[1:]`、完整窗口动作往返及三相机 PTS，输出 `staged_manifest.json` 和离线审计。50 FPS 是导出序列的时间索引，不等于已证明控制器每条命令的物理执行频率。

```bash
python -m robotwin_adapt.convert_humangen \
  --source /data/HumanGen/robotwin_data --output /data/robotwin_eef/shards/click_bell \
  --task click_bell
python -m robotwin_adapt.merge_staged --root /data/robotwin_eef
python -m robotwin_adapt.verify_control --robotwin-root /opt/RoboTwin --output /results/control-replay
python -m robotwin_adapt.finalize_staged --root /data/robotwin_eef \
  --control-receipt /results/control-replay/PASS.json
```

43个分片全部完成才能合并。损坏视频默认失败。需要过滤时，先用 `video_integrity` 做审计；必须满足本地 SHA 与官方缓存 ETag 相同，且严格 FFmpeg 解码也报 InvalidData。人工复核输出后给转换器传 `--reject-invalid-video --rejection-allowlist /results/review.json`；只允许清单中的 task/episode/SHA，整条轨迹排除，不补帧。过滤记录与最后实际训练数量必须在实验中报告。

发布轨迹没有原始场景 seed/物体位姿，不能直接重建其原场景。`verify_control` 在固定模拟器生成 click_bell、press_stapler 专家轨迹，同 seed 分别执行原生 EEF 及当前 anchor 相对编码/解码回放，并检查三路真实 RGB。成功收据明确标记 `published_scene_reconstruction=false`。数据放行要求全量离线审计与这两种控制回放均成功；它们不能代替训练后策略评测。

专家初态筛选允许拒绝 `UnStableError`，以及有完整证据的“非空候选全部返回Failure”。后者通过观察固定模拟器的规划器返回值分类，不修改成功轨迹或成功判据。缺失目标但没有上述证据、空候选、未知状态及运行异常仍报错。控制回放和评测 seed bank 共用此规则，规则版本写入协议及收据；策略 rollout 自身的失败不触发换 seed。
