"""LeRobot policy batches for the existing 50 Hz dual-arm absolute EEF shards."""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CAMERA_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
HELD_OUT = frozenset((
    "place_object_scale", "stamp_seal", "open_microwave", "move_stapler_pad",
    "place_bread_basket", "place_empty_cup", "stack_blocks_three",
))
VIDEO_FRAMES = 8
ACTION_STEPS = 7


def _validation_groups(groups, fraction, seed):
    """Choose whole human sources, as close as possible to the target episode count."""
    total = sum(map(len, groups.values()))
    target = max(1, round(total * fraction))
    order = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}/{group}".encode()).digest())
    subsets = {0: ()}
    for group in order:
        for size, selected in list(subsets.items()):
            subsets.setdefault(size + len(groups[group]), (*selected, group))
    eligible = [size for size in subsets if 0 < size < total]
    if not eligible:
        raise ValueError("A seen task needs at least two independent human sources")
    return set(subsets[min(eligible, key=lambda size: (abs(target - size), size))])


def plan_split(manifest, pairs, *, split_seed=42, val_fraction=0.1, expected_tasks=43):
    """Join the robot manifest with the published RGB pair index without opening any frames."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be strictly between zero and one")
    manifest_bytes = Path(manifest).read_bytes()
    pair_bytes = Path(pairs).read_bytes()
    doc = json.loads(manifest_bytes)
    required = dict(state="eef_absolute_xyzw_16", action="eef_absolute_xyzw_16",
                    alignment="obs_t_before_action_t", color="RGB", fps=50)
    if doc["contract"].get("alignment_verified") is not True or any(
        doc["contract"].get(key) != value for key, value in required.items()
    ):
        raise ValueError("Expected verified 50 Hz absolute EEF16 xyzw RGB contract")
    episodes = {ep["path"]: ep for ep in doc["episodes"]}
    if len(episodes) != len(doc["episodes"]):
        raise ValueError("Duplicate converted episode paths")
    by_task = defaultdict(lambda: defaultdict(list))
    robot_ids, assigned = set(), set()
    human_identity, human_by_path = {}, {}
    for line in pair_bytes.splitlines():
        row = json.loads(line)
        task, robot = row["task"], row["robot"]
        path, source = robot["converted_episode_path"], row["human_source_id"]
        ep = episodes.get(path)
        if (row["split"] != "train" or row["robot_labels_allowed"] is not True
                or row["exported_as_train_pair"] is not True or task in HELD_OUT):
            raise ValueError(f"Invalid training permission or held-out task: {task}")
        if (not ep or ep["task"] != task or ep["episode_id"] != robot["episode_id"]
                or ep["source_variant"] != robot["task_variant"] or not ep["instruction"].strip()
                or Path(path).is_absolute() or ".." in Path(path).parts):
            raise ValueError(f"Pair does not match robot episode: {path}")
        robot_id = (task, ep["episode_id"])
        if path in assigned or robot_id in robot_ids:
            raise ValueError(f"Duplicate robot episode: {path}")
        identity = (task, row["human_video_path"])
        if (not source or not identity[1] or human_identity.setdefault(source, identity) != identity
                or human_by_path.setdefault(identity[1], source) != source):
            raise ValueError(f"Inconsistent human source or video path: {source}")
        robot_ids.add(robot_id)
        assigned.add(path)
        by_task[task][source].append(dict(ep, human_source_id=source))
    if assigned != set(episodes) or len(by_task) != expected_tasks:
        raise ValueError("Pair coverage or seen-task count differs from converted manifest")
    train, validation = [], []
    for task, groups in sorted(by_task.items()):
        held = _validation_groups(groups, val_fraction, split_seed)
        for source, records in sorted(groups.items()):
            dest = validation if source in held else train
            dest.extend(sorted(records, key=lambda r: r["episode_id"]))
    return {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "pair_index_sha256": hashlib.sha256(pair_bytes).hexdigest(),
        "split_seed": split_seed, "val_fraction": val_fraction, "heldout_tasks": sorted(HELD_OUT),
        "train": train, "validation": validation,
    }


def canonical_eef_xyzw(values):
    """Copy dual-arm EEF poses; choose the sign of the first nonzero w,x,y,z component."""
    poses = np.array(values, copy=True)
    if poses.shape[-1:] != (16,):
        raise ValueError("Expected dual-arm EEF poses with 16 components")
    for start in (3, 11):
        quat = poses[..., start:start + 4]
        priority = quat[..., [3, 0, 1, 2]]
        first = np.argmax(priority != 0, axis=-1, keepdims=True)
        pivot = np.take_along_axis(priority, first, axis=-1)
        np.negative(quat, out=quat, where=pivot < 0)
    return poses


def _read_arrays(path, keys):
    arrays = {key: np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False) for key in keys}
    for key in ("state", "action"):
        if key in arrays:
            arrays[key] = canonical_eef_xyzw(arrays[key])
    return arrays


def _check_labels(data, path):
    state, action, timestamp = (data[k] for k in ("state", "action", "timestamp"))
    length = len(state)
    if length < VIDEO_FRAMES or state.shape != (length, 16) or action.shape != state.shape:
        raise ValueError(f"Insufficient rows or invalid EEF shape at {path}")
    for arr in (state, action):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite EEF labels at {path}")
        for start in (3, 11):
            norms = np.linalg.norm(arr[:, start:start + 4], axis=1)
            if not np.allclose(norms, 1, atol=1e-3, rtol=0):
                raise ValueError(f"Invalid xyzw quaternion norm at {path}")
    if (timestamp.shape != (length,) or not np.isfinite(timestamp).all()
            or not np.allclose(np.diff(timestamp), 0.02, atol=1e-4, rtol=1e-3)
            or not np.allclose(action[:-1], state[1:], atol=1e-5, rtol=0)):
        raise ValueError(f"50 Hz timestamp or next-state action alignment mismatch at {path}")
    return length


class _Moments:
    def __init__(self):
        self.n = 0
        self.mean = np.zeros(16)
        self.m2 = np.zeros(16)
        self.minimum = np.full(16, np.inf)
        self.maximum = np.full(16, -np.inf)

    def add(self, rows):
        values = np.asarray(rows, dtype=np.float64)
        count = len(values)
        mean = values.mean(axis=0)
        delta = mean - self.mean
        total = self.n + count
        self.m2 += np.square(values - mean).sum(axis=0) + delta**2 * (count * self.n / total)
        self.mean += delta * (count / total)
        self.n = total
        self.minimum = np.minimum(self.minimum, values.min(axis=0))
        self.maximum = np.maximum(self.maximum, values.max(axis=0))

    def stats(self):
        std = np.sqrt(self.m2 / self.n)
        return {key: value.astype(np.float32) for key, value in {
            "min": self.minimum, "max": self.maximum, "mean": self.mean,
            "std": np.where(std < 1e-6, 1.0, std),
        }.items()}


class WindowDataset:
    """Complete H7 action windows with all eight JEPA frames in the same episode."""
    def __init__(self, root, episodes, moments=None):
        self.root = Path(root)
        self.episodes = episodes
        counts = []
        self.fixed_indices = []
        seen_tasks = set()
        start = 0
        self._cached_path = None
        self._cached_arrays = None
        for ep in episodes:
            path = self.root / ep["path"]
            data = _read_arrays(path, ("state", "action", "timestamp"))
            length = _check_labels(data, path)
            windows = length - VIDEO_FRAMES + 1
            counts.append(windows)
            if moments is not None:
                # Every physical row that can supervise this split counts once.
                moments["observation.state"].add(data["state"][:windows])
                moments["action"].add(data["action"][:windows + ACTION_STEPS - 1])
            if ep["task"] not in seen_tasks:
                self.fixed_indices.append(start + windows // 2)
                seen_tasks.add(ep["task"])
            start += windows
        self.ends = list(accumulate(counts))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.ends, index)
        t = index - (self.ends[i - 1] if i else 0)
        ep = self.episodes[i]
        path = self.root / ep["path"]
        if path != self._cached_path:
            data = _read_arrays(path, ("state", "action", *CAMERAS))
            nrows = self.ends[i] - (self.ends[i - 1] if i else 0) + VIDEO_FRAMES - 1
            if data["state"].shape != (nrows, 16) or data["action"].shape != (nrows, 16):
                raise ValueError(f"Episode size changed at {path}")
            for name in CAMERAS:
                img = data[name]
                if img.ndim != 4 or img.shape[0] != nrows or img.shape[-1] != 3 or img.dtype != np.uint8:
                    raise ValueError(f"Invalid RGB array for {name} at {path}")
            self._cached_path, self._cached_arrays = path, data
        data = self._cached_arrays
        sample = {
            "task": ep["instruction"], "observation.state": data["state"][t].astype(np.float32),
            "action": data["action"][t:t + ACTION_STEPS].astype(np.float32),
        }
        for name, key in zip(CAMERAS, CAMERA_KEYS, strict=True):
            clip = data[name][t:t + VIDEO_FRAMES].transpose(0, 3, 1, 2)
            sample[key] = np.ascontiguousarray(clip, dtype=np.float32) / np.float32(255)
        return sample


@dataclass
class DataBundle:
    train: WindowDataset
    validation: WindowDataset
    stats: dict
    split: dict
    validation_indices: list[int]


def prepare_data(manifest, pairs, *, split_seed=42, val_fraction=0.1, expected_tasks=43):
    """Fit stats on training labels only; all images, states and targets in samples are raw."""
    import torch

    split = plan_split(manifest, pairs, split_seed=split_seed, val_fraction=val_fraction,
                       expected_tasks=expected_tasks)
    root = Path(manifest).parent
    moments = {key: _Moments() for key in ("observation.state", "action")}
    train = WindowDataset(root, split["train"], moments)
    val = WindowDataset(root, split["validation"])
    stats = {key: {name: torch.from_numpy(value) for name, value in acc.stats().items()}
             for key, acc in moments.items()}
    return DataBundle(train, val, stats, split, val.fixed_indices)
