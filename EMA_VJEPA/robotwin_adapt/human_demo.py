"""Exact robot-to-human joins and shared, auditable full-video RGB sampling.

``human_root`` is the HumanGen root containing ``human_data/``. Official
``icl_raw_data/`` prefixes are removed; no basename or same-task fallback is
used. Held-out rows in a published manifest are never exposed for training.
"""
import json
import math
import re
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys

import numpy as np

from .data import HELD_OUT


_EPISODE = re.compile(r"episode_(\d+)(?:_(\d+)_(\d+))?\.mp4$")
SAMPLING_VERSION = 'human_rgb_nearest_pts_12hz_terminal_v1'
HUMAN_DECODER_THREADS = 1


def _positive_fps(value):
    if isinstance(value, bool):
        raise ValueError('Sampling fps must be positive and finite')
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Sampling fps must be positive and finite')
    return value


def _episode_id(value):
    if isinstance(value, bool) or not re.fullmatch(r'\d+', str(value)):
        raise ValueError(f'Expected a nonnegative integer episode_id, got {value!r}')
    return int(value)


def _task(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError('Expected a nonempty canonical task name')
    if any(mark in value for mark in ('-', '/', '\\', ':', '\x00')) or value in ('.', '..'):
        raise ValueError(f'Expected a canonical task name, got {value!r}')
    return value


def _training_key(task, episode_id):
    task = _task(task)
    if task in HELD_OUT:
        raise ValueError(f'Held-out task cannot supply training human conditions: {task}')
    return task, _episode_id(episode_id)


def _rows(path):
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() == '.jsonl':
        payload = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        if isinstance(payload, dict):
            keys = [key for key in ('samples', 'pairs', 'episodes') if key in payload]
            if len(keys) != 1:
                raise ValueError('Pair manifest needs exactly one samples/pairs/episodes list')
            payload = payload[keys[0]]
    if not isinstance(payload, list) or not payload:
        raise ValueError('Pair manifest must contain a nonempty list of pairs')
    if not all(isinstance(row, dict) for row in payload):
        raise ValueError('Every pair manifest entry must be an object')
    return payload


def _robot_path_identity(value):
    parts = PurePosixPath(str(value).replace('\\', '/')).parts
    if '..' in parts or not parts or parts[0] == '/':
        raise ValueError(f'Invalid robot video path: {value!r}')
    try:
        video_index = parts.index('videos')
    except ValueError as error:
        raise ValueError(f'Robot video path needs a videos directory: {value!r}') from error
    if video_index < 1:
        raise ValueError(f'Robot video path needs a task directory: {value!r}')
    variant = parts[video_index - 1]
    task = _task(variant.split('-', 1)[0])
    match = _EPISODE.fullmatch(parts[-1])
    if match is None:
        raise ValueError(f'Invalid robot episode video filename: {value!r}')
    if match[2] is not None:
        raise ValueError('Robot interval clips need an explicit reviewed episode join')
    return task, int(match[1]), variant


def _pair_identity(row):
    robot = row.get('robot') or {}
    status = row.get('status_info') or {}
    if not isinstance(robot, dict) or not isinstance(status, dict):
        raise ValueError('Pair robot/status_info must be objects')
    if status.get('dataset', 'robotwin') != 'robotwin':
        raise ValueError('Only RoboTwin episode joins are supported')
    interval = robot.get('interval') or {}
    if not isinstance(interval, dict):
        raise ValueError('Robot interval must be an object')
    if (status.get('interval_enable') or status.get('use_interval_clip')
            or status.get('interval') is not None or robot.get('filename_interval')
            or interval.get('enabled') or interval.get('use_interval_clip')
            or interval.get('annotation') is not None):
        raise ValueError('Robot interval clips need an explicit reviewed episode join')
    identities = []
    if row.get('task') is not None and row.get('episode_id') is not None:
        identities.append((_task(row['task']), _episode_id(row['episode_id'])))
    if robot.get('episode_id') is not None:
        task = row.get('task', robot.get('task'))
        identities.append((_task(task), _episode_id(robot['episode_id'])))
    variant = robot.get('task_variant') or row.get('source_variant')
    for value in (status.get('video_rel_path'), row.get('robot_video_path'), robot.get('video_path')):
        if value:
            task, episode_id, path_variant = _robot_path_identity(value)
            identities.append((task, episode_id))
            if variant and variant != path_variant:
                raise ValueError('Robot source_variant disagrees with video path')
            variant = path_variant
    if not identities or any(key != identities[0] for key in identities[1:]):
        raise ValueError('Pair needs one unambiguous, consistent (task, episode_id) identity')
    task, episode_id = identities[0]
    if row.get('task') is not None and _task(row['task']) != task:
        raise ValueError('Pair task disagrees with robot video task')
    if variant and _task(variant.split('-', 1)[0]) != task:
        raise ValueError('Pair source_variant disagrees with task')
    return (task, episode_id), variant


def _human_path(root, value):
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('Every pair needs a human_video_path')
    normalized = value.replace('\\', '/')
    if PurePosixPath(normalized).is_absolute() or PureWindowsPath(value).drive:
        candidate = Path(value).resolve()
    else:
        parts = normalized.split('/')
        if any(part in ('', '.', '..') or ':' in part for part in parts):
            raise ValueError(f'Invalid human_video_path: {value!r}')
        if parts[0] == 'icl_raw_data':
            parts = parts[1:]
        candidate = root.joinpath(*parts).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f'human_video_path escapes human_root: {value!r}')
    return candidate


def _open_video(path):
    try:
        import av
    except ImportError as error:
        raise RuntimeError('Human RGB video decoding requires PyAV (the av package)') from error
    return av.open(str(path))


def _close_decode_resources(decoder, codec, *, preserve_error=False):
    """Release native decoder state even if Python AV objects await cyclic GC.

    The deployed PyAV 12.x exposes CodecContext.close(strict=False). Recent
    versions may omit that method; their container context still closes below.
    Do not force process-wide gc.collect() in every worker's hot input path.
    """
    pending = None
    for resource, kwargs in ((decoder, {}), (codec, {'strict': False})):
        close = getattr(resource, 'close', None)
        if callable(close):
            try:
                close(**kwargs)
            except Exception as error:
                # Always attempt both closes. Keep the original corrupt-video
                # or PTS error when cleanup itself encounters a secondary error.
                if pending is None:
                    pending = error
    if pending is not None and not preserve_error:
        raise pending


@contextmanager
def _single_thread_video(path):
    """Own container, generator and codec for exactly one complete decode."""
    with _open_video(path) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError(f'Expected exactly one human video stream, found {len(streams)}: {path}')
        stream = streams[0]
        codec = stream.codec_context
        decoder = None
        try:
            # FFmpeg's automatic count ignores torch.set_num_threads(1). With
            # many persistent DataLoader workers it can exhaust the UID's task
            # limit, even after container.close() while cycles await Python GC.
            # Set this before decoding opens the codec; do not change slice/
            # frame mode, frame skipping, colour conversion, or PTS sampling.
            codec.thread_count = HUMAN_DECODER_THREADS
            decoder = container.decode(stream)
            yield stream, decoder
        finally:
            _close_decode_resources(decoder, codec, preserve_error=sys.exc_info()[0] is not None)


def read_video(path, *, human_id=None, fps=12):
    """Decode the entire video and sample nearest PTS on a first-frame 12 Hz grid.

    Ties choose the earlier source frame. Duplicate selections are removed and
    the terminal source frame is retained, so short final task events are not
    lost. ``sampling_fps`` describes the requested grid; the returned timestamps
    are actual PTS relative to the first decoded frame, never invented grid
    times. A VFR source remains identifiable for downstream CFR-only processors.
    """
    fps = _positive_fps(fps)
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Missing human RGB video: {path}')
    selected, indices, pts, timestamps = [], [], [], []
    source_count, next_grid, previous = 0, 0, None
    origin, time_base, source_fps, dimensions = None, None, None, None
    is_cfr, max_cfr_deviation = True, 0.0

    def select(frame, index, raw_pts, timestamp):
        if indices and indices[-1] == index:
            return
        rgb = frame.to_ndarray(format='rgb24')
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 1:
            raise ValueError(f'Human video did not decode to uint8 RGB: {path}')
        selected.append(rgb)
        indices.append(index)
        pts.append(raw_pts)
        timestamps.append(timestamp)

    try:
        with _single_thread_video(path) as (stream, decoded_frames):
            source_fps = float(stream.average_rate or 0)
            if not math.isfinite(source_fps) or source_fps <= 0:
                raise ValueError(f'Human video needs a valid source average frame rate: {path}')
            declared_count = int(stream.frames or 0)
            for index, frame in enumerate(decoded_frames):
                if getattr(frame, 'is_corrupt', False):
                    raise ValueError(f'Corrupt decoded human video frame {index}: {path}')
                if frame.pts is None or frame.time_base is None or float(frame.time_base) <= 0:
                    raise ValueError(f'Human video frame {index} has no valid PTS/time_base: {path}')
                if time_base is None:
                    time_base = frame.time_base
                elif frame.time_base != time_base:
                    raise ValueError(f'Human video changes PTS time_base: {path}')
                raw_pts = int(frame.pts)
                absolute_time = float(raw_pts * time_base)
                if not math.isfinite(absolute_time):
                    raise ValueError(f'Non-finite human video PTS at frame {index}: {path}')
                if origin is None:
                    origin = absolute_time
                timestamp = absolute_time - origin
                size = (frame.height, frame.width)
                if dimensions is None:
                    dimensions = size
                elif size != dimensions:
                    raise ValueError(f'Human video changes resolution: {path}')
                if previous is not None:
                    if timestamp <= previous[3]:
                        raise ValueError(f'Human video PTS must increase strictly at frame {index}: {path}')
                    midpoint = (previous[3] + timestamp) / 2
                    while next_grid / fps <= midpoint + 1e-12:
                        select(*previous)
                        next_grid += 1
                deviation = abs(timestamp - index / source_fps)
                max_cfr_deviation = max(max_cfr_deviation, deviation)
                is_cfr = is_cfr and deviation <= 1e-4
                previous = (frame, index, raw_pts, timestamp)
                source_count += 1
            if source_count < 2:
                raise ValueError(f'Human video is too short: decoded {source_count} frames: {path}')
            if declared_count and declared_count != source_count:
                raise ValueError(f'Human video decoded frame count {source_count} differs from declared {declared_count}: {path}')
            while next_grid / fps <= previous[3] + 1e-12:
                select(*previous)
                next_grid += 1
            select(*previous)
    except Exception as error:
        # FFmpeg's InvalidDataError inherits ValueError. Preserve our explicit
        # validation/dependency errors, but give codec subclasses the same
        # full-video/path context as errors raised after partial decoding.
        if type(error) in (ValueError, FileNotFoundError, RuntimeError):
            raise
        raise ValueError(f'Failed to decode complete human RGB video {path}: {error}') from error
    if len(selected) < 2:
        raise ValueError(f'Human video is too short for temporal conditioning: {path}')
    result = {
        'frames': np.stack(selected),
        'timestamps': np.asarray(timestamps, dtype=np.float64),
        'frame_indices': np.asarray(indices, dtype=np.int64),
        'source_pts': np.asarray(pts, dtype=np.int64),
        'source_fps': source_fps,
        'sampling_fps': fps,
        'source_frame_count': source_count,
        'source_start_time': origin,
        'source_time_base': float(time_base),
        'source_time_base_num': time_base.numerator,
        'source_time_base_den': time_base.denominator,
        'source_is_cfr': bool(is_cfr),
        'source_max_cfr_deviation_sec': max_cfr_deviation,
        'sampling_method': 'nearest_pts_grid_with_terminal_frame',
        'sampling_version': SAMPLING_VERSION,
        'human_id': str(human_id) if human_id is not None else str(path),
        'video_path': str(path),
    }
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result


class HumanDemoStore:
    """Manifest-selected training demos with a bounded per-worker RGB LRU cache."""

    def __init__(self, pair_manifest, human_root, fps=12, cache_size=2,
                 max_cache_bytes=512 * 1024 * 1024):
        self.pair_manifest = Path(pair_manifest).resolve()
        self.human_root = Path(human_root).resolve()
        self.fps = _positive_fps(fps)
        self.sampling_version = SAMPLING_VERSION
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError('cache_size must be a nonnegative integer')
        if type(max_cache_bytes) is not int or max_cache_bytes < 0:
            raise ValueError('max_cache_bytes must be a nonnegative integer')
        if not self.human_root.is_dir():
            raise FileNotFoundError(f'Missing HumanGen root: {self.human_root}')
        self.cache_size, self.max_cache_bytes = cache_size, max_cache_bytes
        self._cache, self._cache_bytes, self._pairs = OrderedDict(), 0, {}
        self.excluded_held_out_pairs = 0
        human_paths = {}
        for row in _rows(self.pair_manifest):
            key, variant = _pair_identity(row)
            if key[0] in HELD_OUT or row.get('split') in ('eval', 'test', 'eval_prompt_only'):
                self.excluded_held_out_pairs += 1
                continue
            if row.get('split', 'train') != 'train' or row.get('robot_labels_allowed', True) is not True:
                raise ValueError(f'Pair is not authorized as a training split entry: {key}')
            if key in self._pairs:
                raise ValueError(f'Ambiguous duplicate human pair for robot episode {key}')
            path = _human_path(self.human_root, row.get('human_video_path'))
            human_id = row.get('human_id') or row.get('human_source_id')
            if not human_id:
                human_id = (f"{row['run']}:{row['sample_id']}"
                            if row.get('run') and row.get('sample_id') is not None else str(path))
            human_id = str(human_id)
            if human_id in human_paths and human_paths[human_id] != path:
                raise ValueError(f'Ambiguous paths for human_id {human_id!r}')
            human_paths[human_id] = path
            self._pairs[key] = {'human_id': human_id, 'video_path': path, 'source_variant': variant}
        if not self._pairs:
            raise ValueError('Pair manifest has no training human conditions')

    def _pair(self, task, episode_id):
        key = _training_key(task, episode_id)
        if key not in self._pairs:
            raise ValueError(f'Missing exact human pair for robot episode {key}')
        pair = self._pairs[key]
        if not pair['video_path'].is_file():
            raise FileNotFoundError(f"Missing human RGB video for {key}: {pair['video_path']}")
        return pair

    def validate_coverage(self, episodes):
        """Check joins and file presence without decoding or loading robot labels."""
        seen, paths, tasks = set(), set(), set()
        for row in episodes:
            key = _training_key(row['task'], row['episode_id'])
            if key in seen:
                raise ValueError(f'Duplicate requested robot episode: {key}')
            seen.add(key)
            pair = self._pair(*key)
            variant = row.get('source_variant')
            if variant and pair['source_variant'] and variant != pair['source_variant']:
                raise ValueError(f'Robot source_variant differs from paired source: {key}')
            paths.add(str(pair['video_path']))
            tasks.add(key[0])
        if not seen:
            raise ValueError('Human condition coverage requires nonempty training episodes')
        return {'episodes': len(seen), 'pairs': len(seen), 'unique_human_videos': len(paths),
                'tasks': sorted(tasks), 'sampling_fps': self.fps,
                'sampling_version': self.sampling_version,
                'pair_manifest': str(self.pair_manifest), 'human_root': str(self.human_root)}

    def get(self, task, episode_id):
        pair = self._pair(task, episode_id)
        key = (str(pair['video_path']), pair['human_id'])
        if key in self._cache:
            self._cache.move_to_end(key)
            return dict(self._cache[key][0])
        result = read_video(pair['video_path'], human_id=pair['human_id'], fps=self.fps)
        byte_size = sum(value.nbytes for value in result.values() if isinstance(value, np.ndarray))
        if self.cache_size and byte_size <= self.max_cache_bytes:
            while self._cache and (len(self._cache) >= self.cache_size
                                  or self._cache_bytes + byte_size > self.max_cache_bytes):
                _, (_, removed_bytes) = self._cache.popitem(last=False)
                self._cache_bytes -= removed_bytes
            self._cache[key] = (result, byte_size)
            self._cache_bytes += byte_size
        return dict(result)
