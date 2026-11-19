"""Manifest-driven episodes: no tail padding, no held-out-task fitting."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .actions import encode_relative, encode_relative_windows, normalize, validate_eef

CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
HELD_OUT = frozenset(('place_object_scale', 'stamp_seal', 'open_microwave',
    'move_stapler_pad', 'place_bread_basket', 'place_empty_cup', 'stack_blocks_three'))

def read_manifest(path, expected_tasks=43, require_alignment_verified=True):
    path = Path(path).resolve()
    document = json.loads(path.read_text(encoding='utf-8'))
    contract = document['contract']
    required = {'state': 'eef_absolute_xyzw_16', 'action': 'eef_absolute_xyzw_16',
                'alignment': 'obs_t_before_action_t', 'color': 'RGB'}
    if any(contract.get(key) != value for key, value in required.items()):
        raise ValueError(f'Contract must explicitly declare {required}')
    if (require_alignment_verified and contract.get('alignment_verified') is not True) or float(contract.get('fps', 0)) <= 0:
        raise ValueError('Verified alignment and positive control fps required')
    episodes = document['episodes']
    tasks = {episode['task'] for episode in episodes}
    if any('-' in task for task in tasks):
        raise ValueError('Use canonical task names, not task-variant directory names')
    if tasks & HELD_OUT or len(tasks) != expected_tasks:
        raise ValueError(f'Train split violation: {len(tasks)} tasks, held-out={sorted(tasks & HELD_OUT)}')
    identifiers = [(entry['task'], entry['episode_id']) for entry in episodes]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Duplicate episodes')
    for entry in episodes:
        if not entry.get('instruction', '').strip():
            raise ValueError('Every episode needs a language instruction')
        entry['path'] = str((path.parent / entry['path']).resolve())
    return document

def load_episode(path):
    path = Path(path)
    keys = ('state', 'action', 'timestamp', *CAMERAS)
    if path.is_dir():
        data = {key: np.load(path / (key+'.npy'), mmap_mode='r', allow_pickle=False) for key in keys}
    else:
        with np.load(path, allow_pickle=False) as source:
            data = {key: source[key] for key in keys}
    length = len(data['state'])
    for key in ('state', 'action'):
        validate_eef(data[key])
        if data[key].shape != (length, 16):
            raise ValueError('state and action must both be [N,16]')
    if data['timestamp'].shape != (length,) or not np.isfinite(data['timestamp']).all() or np.any(np.diff(data['timestamp']) <= 0):
        raise ValueError('Timestamps must be finite and strictly increasing')
    for camera in CAMERAS:
        array = data[camera]
        if array.dtype != np.uint8 or array.ndim != 4 or array.shape[0] != length or array.shape[-1] != 3:
            raise ValueError(f'{camera} must be uint8 [N,H,W,3]')
    return data

def valid_starts(length, video_frames, action_horizon):
    # Complete windows only. action[t] is applied after obs[t].
    if video_frames < 2 or action_horizon < 1:
        raise ValueError('Invalid horizon')
    return range(max(0, length - max(video_frames, action_horizon) + 1))

class EpisodeDataset:
    def __init__(self, manifest, statistics, video_frames=8, action_horizon=7,
                 expected_tasks=43, image_size=224, video_size=256):
        self.manifest = read_manifest(manifest, expected_tasks)
        self.statistics = statistics
        self.frames, self.horizon = video_frames, action_horizon
        self.image_size, self.video_size = image_size, video_size
        self.index = []
        self.cached_path, self.cached_data = None, None
        for episode in self.manifest['episodes']:
            data = load_episode(episode['path'])
            if not np.allclose(np.diff(data['timestamp']), 1 / self.manifest['contract']['fps'], atol=1e-4, rtol=1e-3):
                raise ValueError('Control timestamps differ from declared fps; resampling must be explicit')
            self.index.extend((episode, start) for start in valid_starts(len(data['state']), self.frames, self.horizon))
        if not self.index:
            raise ValueError('No complete training windows')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        episode, start = self.index[index]
        if episode['path'] != self.cached_path:
            self.cached_data = load_episode(episode['path'])
            self.cached_path = episode['path']
        data = self.cached_data
        images, videos = [], []
        for camera in CAMERAS:
            frames = data[camera][start:start+self.frames]
            images.append(Image.fromarray(frames[0]).resize((self.image_size, self.image_size)))
            videos.append(np.stack([np.asarray(Image.fromarray(frame).resize((self.video_size, self.video_size))) for frame in frames]))
        anchor = data['state'][start]
        target = encode_relative(data['action'][start:start+self.horizon], anchor)
        return {'image': images, 'video': np.stack(videos), 'lang': episode['instruction'],
                'state': normalize(anchor[None], self.statistics['state']),
                'action': normalize(target, self.statistics['action'])}

def collate_examples(examples):
    return examples

class RunningMoments:
    def __init__(self):
        self.count, self.mean, self.m2 = 0, np.zeros(16), np.zeros(16)

    def add(self, rows):
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 16)
        count = len(rows)
        if not count:
            return
        mean = rows.mean(axis=0)
        delta = mean - self.mean
        total = self.count + count
        self.m2 += ((rows - mean) ** 2).sum(axis=0) + delta ** 2 * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def result(self):
        if not self.count:
            raise ValueError('No samples for statistics')
        std = np.sqrt(self.m2 / self.count)
        return {'mean': self.mean.tolist(), 'std': np.where(std < 1e-6, 1, std).tolist(), 'count': self.count}

def fit_statistics(manifest, frames=8, horizon=7, expected_tasks=43, progress=None):
    document = read_manifest(manifest, expected_tasks)
    state_moments, action_moments = RunningMoments(), RunningMoments()
    for episode_number, episode in enumerate(document['episodes'], 1):
        data = load_episode(episode['path'])
        starts = np.arange(len(valid_starts(len(data['state']), frames, horizon)))
        # Preserve every overlapping window and its weighting, but batch the
        # SciPy rotations instead of making four Rotation calls per window.
        for begin in range(0, len(starts), 512):
            indices = starts[begin:begin+512]
            anchors = data['state'][indices]
            targets = data['action'][indices[:, None] + np.arange(horizon)]
            state_moments.add(anchors)
            action_moments.add(encode_relative_windows(targets, anchors))
        if progress is not None and (episode_number % 100 == 0 or episode_number == len(document['episodes'])):
            progress({'episodes': episode_number, 'total_episodes': len(document['episodes']),
                      'state_samples': state_moments.count, 'action_samples': action_moments.count})
    return {'method': 'mean_std', 'state': state_moments.result(), 'action': action_moments.result(),
            'tasks': sorted({entry['task'] for entry in document['episodes']}),
            'contract': document['contract'], 'video_frames': frames, 'action_horizon': horizon}
