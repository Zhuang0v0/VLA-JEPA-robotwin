"""Manifest-driven episodes with explicit tail handling and train-only statistics."""
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from .actions import encode_relative, encode_relative_windows, normalize, validate_eef

CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
HELD_OUT = frozenset(('place_object_scale', 'stamp_seal', 'open_microwave',
    'move_stapler_pad', 'place_bread_basket', 'place_empty_cup', 'stack_blocks_three'))

def validate_tail_padding(policy):
    if policy not in ('drop', 'repeat_last'):
        raise ValueError('tail_padding must be drop or repeat_last')
    return policy

def window_indices(length, starts, width, tail_padding='drop'):
    """Index only one episode; True marks a repeated terminal frame/absolute target."""
    validate_tail_padding(tail_padding)
    if length < 1 or width < 1:
        raise ValueError('A training sequence needs at least one real row')
    indices = np.asarray(starts)[..., None] + np.arange(width)
    if np.any(indices < 0):
        raise ValueError('Window starts must be nonnegative')
    padded = indices >= length
    if tail_padding == 'drop' and padded.any():
        raise ValueError('Incomplete drop window')
    return np.minimum(indices, length-1), padded

def padding_counts(lengths, frames, horizon, tail_padding='drop'):
    """Counts match the actual training-window weighting, without materializing windows."""
    validate_tail_padding(tail_padding)
    result = dict(windows=0, action_padded_windows=0, action_padded_samples=0,
                  video_padded_windows=0, video_padded_frames=0)
    for length in lengths:
        result['windows'] += len(valid_starts(length, frames, horizon, tail_padding))
        if tail_padding == 'repeat_last':
            for width, window_key, sample_key in (
                    (horizon, 'action_padded_windows', 'action_padded_samples'),
                    (frames, 'video_padded_windows', 'video_padded_frames')):
                count = min(length, width-1)
                result[window_key] += count
                result[sample_key] += count*(2*width-count-1)//2
    return result

def read_manifest(path, expected_tasks=43, require_alignment_verified=True, resolve_paths=True):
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
    resolved_parents = {}
    for entry in episodes:
        if not entry.get('instruction', '').strip():
            raise ValueError('Every episode needs a language instruction')
        if resolve_paths:
            candidate = path.parent / entry['path']
            if candidate.parent not in resolved_parents:
                resolved_parents[candidate.parent] = candidate.parent.resolve()
            candidate = resolved_parents[candidate.parent] / candidate.name
            if candidate.name in ('', '.', '..') or candidate.is_symlink():
                candidate = candidate.resolve()
            entry['path'] = str(candidate)
    return document

def read_preflight(report_path, manifest, frames=8, horizon=7, expected_tasks=43, tail_padding='drop'):
    """Reuse validation metadata only for the exact manifest and window recipe."""
    report = json.loads(Path(report_path).read_text())
    if report.get('manifest_sha256') != hashlib.sha256(Path(manifest).read_bytes()).hexdigest():
        raise ValueError('Preflight manifest hash mismatch')
    document = read_manifest(manifest, expected_tasks, resolve_paths=False)
    stats = report['statistics']
    validate_tail_padding(tail_padding)
    tasks = sorted({row['task'] for row in document['episodes']})
    if (stats.get('method') != 'mean_std' or stats.get('video_frames') != frames
        or stats.get('action_horizon') != horizon or stats['tasks'] != tasks
        or stats.get('tail_padding', 'drop') != tail_padding
        or stats['contract'] != document['contract']):
        raise ValueError('Preflight recipe or data contract mismatch')
    rows = report['episodes']
    lengths = {(row['task'], row['episode_id']): row['rows'] for row in rows}
    expected = {(row['task'], row['episode_id']) for row in document['episodes']}
    if (len(lengths) != len(rows) or set(lengths) != expected
        or any(type(length) is not int or length < 1 for length in lengths.values())):
        raise ValueError('Preflight episode coverage mismatch')
    counts = padding_counts(lengths.values(), frames, horizon, tail_padding)
    windows = counts['windows']
    if windows < 1 or windows != report['windows'] or stats['state']['count'] != windows or stats['action']['count'] != windows*horizon:
        raise ValueError('Preflight sample counts mismatch')
    if (tail_padding == 'repeat_last' and
            (stats.get('padding_counts') != counts or stats.get('padded_action_supervision') != 'terminal_absolute_hold')):
        raise ValueError('Preflight padding counts or supervision mismatch')
    if 'padding_counts' in stats and stats['padding_counts'] != counts:
        raise ValueError('Preflight padding counts mismatch')
    for name in ('state', 'action'):
        mean, std = np.asarray(stats[name]['mean']), np.asarray(stats[name]['std'])
        if mean.shape != (16,) or std.shape != (16,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError('Invalid preflight statistics')
    return report, lengths

def load_episode(path):
    path = Path(path)
    keys = ('state', 'action', 'timestamp', *CAMERAS)
    if path.is_dir():
        data = {key: np.load(path / (key+'.npy'), mmap_mode='r', allow_pickle=False) for key in keys}
    else:
        with np.load(path, allow_pickle=False) as source:
            data = {key: source[key] for key in keys}
    length = len(data['state'])
    if length < 1:
        raise ValueError('An episode must contain at least one real row')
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

def valid_starts(length, video_frames, action_horizon, tail_padding='drop'):
    # drop uses complete windows only; action[t] is applied after obs[t].
    if video_frames < 2 or action_horizon < 1:
        raise ValueError('Invalid horizon')
    validate_tail_padding(tail_padding)
    if tail_padding == 'repeat_last':
        if length < 1:
            raise ValueError('repeat_last needs a nonempty episode')
        return range(length)
    return range(max(0, length - max(video_frames, action_horizon) + 1))

def _gripper_changes(path, length, min_delta):
    """Mark command changes at real anchor frames, strictly within one episode."""
    path = Path(path)
    if path.is_dir():
        actions = np.load(path / 'action.npy', mmap_mode='r', allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as archive:
            actions = archive['action']
    if actions.shape != (length, 16):
        raise ValueError(f'Unexpected action dimensions for gripper sampling: {path}')
    grippers = actions[:, [7, 15]].astype(np.float64)
    if not np.isfinite(grippers).all():
        raise ValueError(f'Nonfinite gripper commands: {path}')
    changes = np.zeros(length, dtype=bool)
    changes[1:] = (np.abs(np.diff(grippers, axis=0)) >= min_delta).any(axis=1)
    return changes

class EpisodeDataset:
    def __init__(self, manifest, statistics, video_frames=8, action_horizon=7,
                 expected_tasks=43, image_size=224, video_size=256, episode_lengths=None, tail_padding='drop',
                 human_store=None):
        self.manifest = read_manifest(manifest, expected_tasks)
        self.human_store = human_store
        self.human_pair_coverage = (human_store.validate_coverage(self.manifest['episodes'])
                                    if human_store is not None else None)
        self.statistics = statistics
        self.frames, self.horizon = video_frames, action_horizon
        self.tail_padding = validate_tail_padding(tail_padding)
        if statistics.get('tail_padding', 'drop') != self.tail_padding:
            raise ValueError('Dataset and statistics tail_padding policies differ')
        if (self.tail_padding == 'repeat_last'
                and statistics.get('padded_action_supervision') != 'terminal_absolute_hold'):
            raise ValueError('Repeat-last statistics must include terminal absolute hold supervision')
        if (statistics.get('video_frames', video_frames) != video_frames
                or statistics.get('action_horizon', action_horizon) != action_horizon):
            raise ValueError('Dataset and statistics window recipes differ')
        self.image_size, self.video_size = image_size, video_size
        self.index = []
        self.episode_lengths = {}
        self.cached_path, self.cached_data = None, None
        for episode in self.manifest['episodes']:
            key = (episode['task'], episode['episode_id'])
            if episode_lengths is None:
                data = load_episode(episode['path'])
                self.validate_timestamps(data)
                length = len(data['state'])
            else:
                length = episode_lengths[key]
            self.episode_lengths[key] = length
            self.index.extend((episode, start) for start in valid_starts(length, self.frames, self.horizon, self.tail_padding))
        if not self.index:
            raise ValueError('No training windows for the selected tail policy')
        if 'padding_counts' in statistics:
            expected_counts = padding_counts(self.episode_lengths.values(), self.frames, self.horizon, self.tail_padding)
            if statistics['padding_counts'] != expected_counts:
                raise ValueError('Dataset and statistics padding counts differ')

    def __len__(self):
        return len(self.index)

    def gripper_keyframe_indices(self, min_delta):
        """Only read actions; index order groups all valid starts of an episode."""
        indices = []
        previous = None
        for offset, (episode, start) in enumerate(self.index):
            if episode is not previous:
                length = self.episode_lengths[(episode['task'], episode['episode_id'])]
                changes = _gripper_changes(episode['path'], length, min_delta)
                previous = episode
            if changes[start]:
                indices.append(offset)
        return indices

    def validate_timestamps(self, data):
        if not np.allclose(np.diff(data['timestamp']), 1 / self.manifest['contract']['fps'], atol=1e-4, rtol=1e-3):
            raise ValueError('Control timestamps differ from declared fps; resampling must be explicit')

    def __getitem__(self, index):
        episode, start = self.index[index]
        if episode['path'] != self.cached_path:
            self.cached_data = load_episode(episode['path'])
            self.validate_timestamps(self.cached_data)
            if len(self.cached_data['state']) != self.episode_lengths[(episode['task'], episode['episode_id'])]:
                raise ValueError('Episode length changed after preflight')
            self.cached_path = episode['path']
        data = self.cached_data
        length = len(data['state'])
        video_indices, video_padding_mask = window_indices(length, start, self.frames, self.tail_padding)
        action_indices, action_padding_mask = window_indices(length, start, self.horizon, self.tail_padding)
        images, videos = [], []
        for camera in CAMERAS:
            frames = data[camera][video_indices]
            images.append(Image.fromarray(frames[0]).resize((self.image_size, self.image_size)))
            videos.append(np.stack([np.asarray(Image.fromarray(frame).resize((self.video_size, self.video_size))) for frame in frames]))
        anchor = data['state'][start]
        # Repeat the final absolute EEF target before relative encoding, preserving rotation and grippers.
        target = encode_relative(data['action'][action_indices], anchor)
        example = {'image': images, 'video': np.stack(videos), 'lang': episode['instruction'],
                'state': normalize(anchor[None], self.statistics['state']),
                'action': normalize(target, self.statistics['action']),
                'action_padding_mask': action_padding_mask, 'video_padding_mask': video_padding_mask}
        if self.human_store is not None:
            demo = self.human_store.get(episode['task'], episode['episode_id'])
            example.update(human_demo=demo, human_id=demo['human_id'], human_timestamps=demo['timestamps'])
        return example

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

def fit_statistics(manifest, frames=8, horizon=7, expected_tasks=43, progress=None, tail_padding='drop'):
    validate_tail_padding(tail_padding)
    document = read_manifest(manifest, expected_tasks)
    state_moments, action_moments = RunningMoments(), RunningMoments()
    lengths = []
    for episode_number, episode in enumerate(document['episodes'], 1):
        data = load_episode(episode['path'])
        length = len(data['state'])
        lengths.append(length)
        starts = np.arange(len(valid_starts(length, frames, horizon, tail_padding)))
        # Preserve every overlapping window and its weighting, but batch the
        # SciPy rotations instead of making four Rotation calls per window.
        for begin in range(0, len(starts), 512):
            indices = starts[begin:begin+512]
            anchors = data['state'][indices]
            target_indices, _ = window_indices(length, indices, horizon, tail_padding)
            targets = data['action'][target_indices]
            state_moments.add(anchors)
            action_moments.add(encode_relative_windows(targets, anchors))
        if progress is not None and (episode_number % 100 == 0 or episode_number == len(document['episodes'])):
            progress({'episodes': episode_number, 'total_episodes': len(document['episodes']),
                      'state_samples': state_moments.count, 'action_samples': action_moments.count})
    return {'method': 'mean_std', 'state': state_moments.result(), 'action': action_moments.result(),
            'tasks': sorted({entry['task'] for entry in document['episodes']}),
            'contract': document['contract'], 'video_frames': frames, 'action_horizon': horizon,
            'tail_padding': tail_padding, 'padding_counts': padding_counts(lengths, frames, horizon, tail_padding),
            'padded_action_supervision': 'terminal_absolute_hold' if tail_padding == 'repeat_last' else 'none'}
