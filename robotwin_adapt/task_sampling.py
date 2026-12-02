"""Task-balanced global window sampling, with one distributed sharding owner.

Each draw first chooses a training task uniformly, then one valid dataset window
inside that task (uniform by default, optionally favoring gripper changes).
Draws are with replacement. All ranks must use the
same seed and epoch; Accelerate shards their identical global stream exactly
once. This sampler deliberately has no rank or num_replicas argument.

This is an explicit task-balanced adaptation. The reviewed Zero-WAM release
uses task-level resampling when building its task-diverse corpus, but its public
single-source RoboTwin loader concatenates task windows and uses an ordinary
DistributedSampler. Its multi-source mixture sampler balances source weights,
not individual task names. We do not describe this sampler as a byte-for-byte
reproduction of either public training path.
"""

from collections import defaultdict
import math
import random
import re


SAMPLING_VERSION = 'uniform_task_then_uniform_window_global_v1'
ZERO_WAM_REVIEWED_COMMIT = '08e2c4ae41e2b63573a299825cebe6753481407c'
ZERO_WAM_SOURCE_BASE = 'https://github.com/robbyant-research/Zero-WAM/blob/' + ZERO_WAM_REVIEWED_COMMIT


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return value


def _nonnegative_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name + ' must be a nonnegative integer')
    return value


class TaskBalancedWindowSampler:
    """A reproducible global index stream; no window-length task weighting.

    An epoch is a fixed number of *draws*, not a pass over every distinct
    window. Its length is rounded up to a full global optimizer update. A small
    task may repeat windows while some windows of a large task are not drawn.
    Equal probability does not mean every finite batch has identical counts.
    """

    def __init__(self, dataset, *, seed=42, epoch_samples=None,
                 global_update_samples=1, expected_tasks=None):
        self.seed = _nonnegative_int(seed, 'seed')
        self.epoch = 0
        self.global_update_samples = _positive_int(global_update_samples, 'global_update_samples')
        size = _positive_int(len(dataset), 'dataset length')
        index = getattr(dataset, 'index', None)
        if index is None or len(index) != size:
            raise ValueError('Task-balanced sampling requires the complete dataset.index')
        groups = defaultdict(list)
        for offset, item in enumerate(index):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError('Each dataset.index item must be (episode, start)')
            episode, start = item
            if not isinstance(episode, dict):
                raise ValueError('Each sampling window must name its episode task')
            task = episode.get('task')
            if not isinstance(task, str) or re.fullmatch(r'[a-z][a-z0-9_]*', task) is None:
                raise ValueError('Sampling requires canonical task names')
            if type(start) is not int or start < 0:
                raise ValueError('Window start must be a nonnegative integer')
            groups[task].append(offset)
        if expected_tasks is not None and len(groups) != _positive_int(expected_tasks, 'expected_tasks'):
            raise ValueError('Task-balanced sampling does not cover all expected training tasks')
        manifest = getattr(dataset, 'manifest', None)
        if isinstance(manifest, dict) and 'episodes' in manifest:
            declared = {episode['task'] for episode in manifest['episodes']}
            if set(groups) != declared:
                raise ValueError('Some manifest tasks have no valid sampling windows')
        requested = size if epoch_samples is None else _positive_int(epoch_samples, 'epoch_samples')
        self.requested_epoch_samples = requested
        self.epoch_samples = math.ceil(requested / self.global_update_samples) * self.global_update_samples
        self.dataset_windows = size
        self.tasks = tuple(sorted(groups))
        self.task_indices = tuple(tuple(groups[task]) for task in self.tasks)
        self.gripper_pools = None

    def _enable_gripper_weighting(self, indices, weight, min_delta):
        marked = set(indices)
        self.gripper_pools = []
        self.gripper_weight = weight
        self.gripper_min_delta = min_delta
        for windows in self.task_indices:
            keyframes = tuple(i for i in windows if i in marked)
            ordinary = tuple(i for i in windows if i not in marked)
            # For K keyframes and R ordinary windows, P(keyframe) = wK/(wK+R).
            probability = len(keyframes) / (len(keyframes) + len(ordinary) / weight)
            self.gripper_pools.append((keyframes, ordinary, probability))

    def __len__(self):
        return self.epoch_samples

    def set_epoch(self, epoch):
        self.epoch = _nonnegative_int(epoch, 'epoch')

    def __iter__(self):
        # This RNG is independent of model, worker, Python-global and torch RNGs.
        generator = random.Random(self.seed + self.epoch)
        groups = self.task_indices
        for _ in range(self.epoch_samples):
            task = generator.randrange(len(groups))
            windows = groups[task]
            if self.gripper_pools is not None:
                keyframes, ordinary, probability = self.gripper_pools[task]
                windows = keyframes if generator.random() < probability else ordinary
            yield windows[generator.randrange(len(windows))]

    def report(self):
        counts = {task: len(indices) for task, indices in zip(self.tasks, self.task_indices)}
        probability = 1.0 / len(self.tasks)
        result = dict(mode='balanced', sampling_version=SAMPLING_VERSION,
            rule='uniform_task_then_uniform_window', with_replacement=True,
            within_task_unit='valid_dataset_window', task_count=len(self.tasks),
            task_window_counts=counts, task_probabilities={task: probability for task in self.tasks},
            previous_uniform_window_task_probabilities={task: count / self.dataset_windows for task, count in counts.items()},
            dataset_windows=self.dataset_windows, requested_epoch_samples=self.requested_epoch_samples,
            epoch_samples=self.epoch_samples, global_update_samples=self.global_update_samples,
            full_global_updates_per_epoch=self.epoch_samples // self.global_update_samples,
            seed=self.seed, epoch=self.epoch, rank_sharding='accelerate_only',
            all_ranks_use_same_seed_and_epoch=True,
            normalization_statistics='unchanged train statistics; sampler changes draw probabilities only',
            zero_wam_reference=dict(reviewed_commit=ZERO_WAM_REVIEWED_COMMIT,
                training_loader=ZERO_WAM_SOURCE_BASE + '/wan_va/train.py',
                source_mixture_sampler=ZERO_WAM_SOURCE_BASE + '/wan_va/dataset/dataset_mixture.py',
                note='Task-balanced adaptation, not the released single-source RoboTwin DistributedSampler'))
        if self.gripper_pools is not None:
            result.update(sampling_version='uniform_task_gripper_weighted_window_v1',
                rule='uniform_task_then_gripper_weighted_window',
                gripper_keyframe_rule='anchor t>0; either absolute gripper command changes by >= min_delta since t-1',
                gripper_keyframe_weight=self.gripper_weight, gripper_keyframe_min_delta=self.gripper_min_delta,
                task_keyframe_counts={t:len(pool[0]) for t,pool in zip(self.tasks, self.gripper_pools)},
                task_keyframe_probabilities={t:pool[2] for t,pool in zip(self.tasks, self.gripper_pools)})
        return result


def make_task_sampler(dataset, settings, *, accelerator=None):
    """Return a global balanced sampler, or None for legacy window shuffle."""
    mode = settings.get('task_sampling', 'window_uniform')
    weight = settings.get('gripper_keyframe_weight', 1.0)
    min_delta = settings.get('gripper_keyframe_min_delta', 0.02)
    if type(weight) not in (float, int) or not math.isfinite(weight) or weight < 1:
        raise ValueError('gripper_keyframe_weight must be finite and >= 1')
    if type(min_delta) not in (float, int) or not math.isfinite(min_delta) or min_delta <= 0:
        raise ValueError('gripper_keyframe_min_delta must be positive and finite')
    if mode == 'window_uniform':
        if weight != 1:
            raise ValueError('Gripper keyframe weighting requires balanced task_sampling')
        return None
    if mode != 'balanced':
        raise ValueError('task_sampling must be balanced or window_uniform')
    world = _positive_int(settings.get('expected_world_size', 1), 'expected_world_size')
    batch = _positive_int(settings.get('batch_size', 1), 'batch_size')
    accumulation = _positive_int(settings.get('gradient_accumulation_steps', 1), 'gradient_accumulation_steps')
    effective = world * batch * accumulation
    if settings.get('expected_effective_batch', effective) != effective:
        raise ValueError('Task sampling effective batch differs from the launch recipe')
    sampler = TaskBalancedWindowSampler(dataset, seed=settings.get('seed', 42),
        epoch_samples=settings.get('task_sampling_epoch_samples'),
        global_update_samples=effective, expected_tasks=settings.get('expected_train_tasks'))
    if weight > 1:
        if accelerator is None or accelerator.num_processes == 1:
            indices = dataset.gripper_keyframe_indices(min_delta)
        else:
            from accelerate.utils import broadcast_object_list
            # All ranks have the same index. Scan the filesystem once at startup.
            payload = [None, None]
            if accelerator.is_main_process:
                try:
                    payload[0] = dataset.gripper_keyframe_indices(min_delta)
                except Exception as error:
                    payload[1] = f'{type(error).__name__}: {error}'
            indices, error_message = broadcast_object_list(payload)
            if error_message is not None:
                raise RuntimeError('Could not build gripper keyframe index: ' + error_message)
        sampler._enable_gripper_weighting(indices, weight, min_delta)
    return sampler


__all__ = ['TaskBalancedWindowSampler', 'make_task_sampler', 'SAMPLING_VERSION']
