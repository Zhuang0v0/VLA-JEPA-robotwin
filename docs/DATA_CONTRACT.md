# 数据契约

不能根据`observation.state`列名推断其为末端状态。若原数据只有关节角，须用对应机器人FK或采集endpose得到末端状态，不能重命名关节列。

每episode NPZ：state/action均为float [N,16]；timestamp为严格递增的等间隔[N]；cam_high/cam_left_wrist/cam_right_wrist均为uint8 RGB [N,H,W,3]。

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

统计量为所有完整训练窗口的流式mean/std；零方差std置1。它不同于Zero-WAM quantile规范，不能直接复用旧统计量。尾部不足完整窗口直接丢弃，不做无mask的padding监督。
