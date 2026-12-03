"""Explicit task-to-human-video bindings for evaluation, without training joins.

The JSON map is {task: {"video_path": "...", "human_id": "..."}}. Paths may
be absolute or relative to the map file. A string video path is also accepted;
its resolved path becomes the human ID. This permits held-out task references
without ever loading held-out robot labels through HumanDemoStore.
"""
import hashlib
import json
from pathlib import Path
import re


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('Duplicate human-demo-map key: ' + key)
        result[key] = value
    return result


def human_mode(model_config):
    return model_config.get('framework', {}).get('human_condition', {}).get('mode', 'none')


class HumanEvalCondition:
    """Bind one explicit reference per task; clear/rebind it for every episode."""
    def __init__(self, mode, demo_map=None, tasks=(), *, video_loader=None):
        if mode not in ('none', 'native_video'):
            raise ValueError('Unsupported saved human condition mode: ' + str(mode))
        self.mode = mode
        self._video_loader = video_loader
        self._cached_task = self._cached_demo = None
        self._descriptors, self._identities = {}, {}
        self.map_path = self.map_sha256 = None
        if mode == 'none':
            if demo_map is not None:
                raise ValueError('A robot-only baseline cannot consume --human-demo-map')
            return
        if demo_map is None:
            raise ValueError('native_video evaluation requires an explicit --human-demo-map')
        self.map_path = Path(demo_map).resolve()
        before = self._stat(self.map_path)
        mapping = json.loads(self.map_path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique_object)
        self.map_sha256 = file_sha256(self.map_path)
        if self._stat(self.map_path) != before:
            raise ValueError('Human demo map changed while being read')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError('Human demo map must be a nonempty task-to-video object')
        for task in mapping:
            if not isinstance(task, str) or re.fullmatch(r'[a-z][a-z0-9_]*', task) is None:
                raise ValueError('Human demo map needs canonical task names')
        selected = tuple(tasks) or tuple(mapping)
        missing = sorted(set(selected) - set(mapping))
        if missing:
            raise ValueError('Missing evaluation human references: ' + ', '.join(missing))
        for task in selected:
            row = mapping[task]
            if isinstance(row, str):
                row = {'video_path': row}
            if not isinstance(row, dict) or not isinstance(row.get('video_path'), str) or not row['video_path'].strip():
                raise ValueError('Human demo map needs video_path for task ' + task)
            video = (self.map_path.parent / row['video_path']).resolve()
            if not video.is_file():
                raise FileNotFoundError('Missing evaluation human video: ' + str(video))
            identity = self._stat(video)
            digest = file_sha256(video)
            if self._stat(video) != identity:
                raise ValueError('Human video changed while being hashed: ' + str(video))
            human_id = row.get('human_id', str(video))
            if not isinstance(human_id, str) or not human_id.strip():
                raise ValueError('Human demo map needs a nonempty human_id for task ' + task)
            self._descriptors[task] = dict(condition='human_video', human_id=human_id,
                human_video_path=str(video), human_video_sha256=digest,
                human_demo_map_sha256=self.map_sha256, human_sampling_fps=12)
            self._identities[task] = identity

    @staticmethod
    def _stat(path):
        value = Path(path).stat()
        return value.st_ino, value.st_size, value.st_mtime_ns

    def provenance(self):
        if self.mode == 'none':
            return {'condition': 'language_only'}
        return dict(condition='human_video', human_demo_map=str(self.map_path),
                    human_demo_map_sha256=self.map_sha256,
                    human_task_references={task: dict(row) for task, row in self._descriptors.items()})

    def bind_episode(self, policy, task):
        if self.mode == 'none':
            return {'condition': 'language_only'}
        # Clear first: a failed decode or missing target must never reuse an old goal.
        policy.clear_demo()
        if task not in self._descriptors:
            raise ValueError('No bound human reference for task ' + str(task))
        metadata = self._descriptors[task]
        if self._stat(metadata['human_video_path']) != self._identities[task]:
            raise ValueError('Evaluation human video changed: ' + metadata['human_video_path'])
        if task != self._cached_task:
            loader = self._video_loader
            if loader is None:
                from .human_demo import read_video
                loader = read_video
            demo = loader(metadata['human_video_path'], human_id=metadata['human_id'], fps=12)
            self._cached_demo, self._cached_task = demo, task
        actual_id = policy.set_demo(demo=self._cached_demo)
        if actual_id != metadata['human_id']:
            policy.clear_demo()
            raise ValueError('Bound policy human ID differs from evaluation mapping')
        return dict(metadata, human_sampling_version=str(self._cached_demo.get('sampling_version', 'unknown')))
