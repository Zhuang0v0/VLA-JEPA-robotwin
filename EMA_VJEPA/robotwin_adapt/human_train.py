"""Independent human-conditioned H50/K32 experiment; never an old-run resume.

The CPU preflight reuses the exact robot preflight and checks pair coverage.
Training initializes every model tensor strictly, with fresh optimizer/RNG/data
order. This module deliberately does not import the old warmstart contracts.
"""
import argparse
from collections.abc import Mapping
from contextlib import ExitStack
import copy
from datetime import timedelta
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import re
import time


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def human_video_pixel_budget(settings):
    """Optional video-only resize bounds, persisted for identical inference."""
    result = {}
    for setting, field in (('human_video_max_pixels', 'video_max_pixels'),
                           ('human_video_min_pixels', 'video_min_pixels')):
        value = settings.get(setting)
        if value is not None:
            if type(value) is not int or value < 1:
                raise ValueError(setting + ' must be a positive integer when configured')
            result[field] = value
    if result and len(result) != 2:
        raise ValueError('human_video_min_pixels and human_video_max_pixels must be configured together')
    if ('video_min_pixels' in result and 'video_max_pixels' in result
            and result['video_min_pixels'] > result['video_max_pixels']):
        raise ValueError('human_video_min_pixels must not exceed human_video_max_pixels')
    return result


def validate_settings(settings):
    """Reject accidental changes to the agreed first human-input experiment."""
    fixed = dict(human_mode='native_video', human_fps=12, action_horizon=50,
                 execute_steps=32, video_frames=8, world_action_token_count=28,
                 wm_loss_weight=0.1,
                 tail_padding='repeat_last', padding_supervision='repeat_last_hold_target',
                 trainable_parameter_dtype='float32')
    for key, value in fixed.items():
        actual = settings.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            valid = type(actual) is int and actual == value
        else:
            valid = actual == value
        if not valid:
            raise ValueError(f'Human baseline requires {key}={value!r}')
    for key in ('manifest', 'human_pairs', 'human_root', 'source_run', 'source_checkpoint',
                'experiment_root', 'output', 'qwen_path', 'vjepa_path'):
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError('Explicit nonempty path required: ' + key)
    if not re.fullmatch('[0-9a-f]{64}', settings.get('source_checkpoint_sha256', '')):
        raise ValueError('source_checkpoint_sha256 must pin a lowercase SHA256')
    # No transfer/reset fallback, hidden adapter stage, or inherited LR offset.
    for key in ('pretrained_checkpoint', 'warmstart_model', 'initialization'):
        if settings.get(key) is not None:
            raise ValueError('Human training uses only strict source_checkpoint; remove ' + key)
    if settings.get('schedule_step_offset', 0) != 0:
        raise ValueError('New human experiment starts its schedule at step zero')
    if settings.get('human_max_frames') is not None:
        raise ValueError('Full 12 fps demonstrations must not be truncated with human_max_frames')
    human_video_pixel_budget(settings)
    for key in ('human_max_input_tokens', 'batch_size', 'gradient_accumulation_steps',
                'max_steps', 'save_every', 'expected_train_tasks'):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    fixed_accumulation = settings.get('fixed_gradient_accumulation_steps')
    if fixed_accumulation is not None:
        if type(fixed_accumulation) is not int or fixed_accumulation < 1:
            raise ValueError('fixed_gradient_accumulation_steps must be a positive integer when configured')
        if settings['gradient_accumulation_steps'] != fixed_accumulation:
            raise ValueError('gradient_accumulation_steps must equal fixed_gradient_accumulation_steps')
    for key, default in (('human_cache_size', 2), ('warmup_steps', 100)):
        value = settings.get(key, default)
        if type(value) is not int or value < 0:
            raise ValueError(key + ' must be a nonnegative integer')
    for key in ('learning_rate', 'max_grad_norm'):
        value = settings.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(key + ' must be finite and positive')
    decay = settings.get('weight_decay', 0.01)
    if isinstance(decay, bool) or not isinstance(decay, (float, int)) or not math.isfinite(decay) or decay < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    validation = settings.get('validation_manifest')
    if validation is not None:
        if not isinstance(validation, str) or not validation.strip():
            raise ValueError('validation_manifest must be an explicit nonempty path')
        for key, default in (('validation_every', 500), ('validation_batch_size', 1)):
            value = settings.get(key, default)
            if type(value) is not int or value < 1:
                raise ValueError(key + ' must be a positive integer')
        if type(settings.get('validation_seed', 7362)) is not int or settings.get('validation_seed', 7362) < 0:
            raise ValueError('validation_seed must be a nonnegative integer')
    elif settings.get('validation_every') not in (None, 0):
        raise ValueError('validation_every requires a separate validation_manifest')
    if type(settings.get('human_preprocess_in_workers', False)) is not bool:
        raise ValueError('human_preprocess_in_workers must be a boolean')
    if type(settings.get('world_encoder_cuda_graph', False)) is not bool:
        raise ValueError('world_encoder_cuda_graph must be a boolean')
    for key in ('optimize_training_host', 'train_world_encoder_context', 'cache_predictor_positions',
                'world_activation_checkpointing'):
        if type(settings.get(key, False)) is not bool:
            raise ValueError(key + ' must be a boolean')
    if settings.get('optimize_training_host') and not settings.get('human_preprocess_in_workers'):
        raise ValueError('optimize_training_host requires human_preprocess_in_workers')
    if settings.get('world_encoder_cuda_graph') and settings.get('train_world_encoder_context'):
        raise ValueError('The frozen CUDA graph is incompatible with a trainable online encoder')
    momentum = settings.get('world_ema_momentum')
    context = settings.get('world_context')
    if context not in ('causal_prefix', 'full_clip'):
        raise ValueError('world_context must be causal_prefix or full_clip')
    if context == 'full_clip' and momentum is None:
        raise ValueError('full_clip in human training requires world_ema_momentum')
    if momentum is not None:
        if type(momentum) not in (int, float) or not 0 <= momentum < 1:
            raise ValueError('world_ema_momentum must be in [0, 1)')
        if not settings.get('train_world_encoder_context'):
            raise ValueError('world_ema_momentum requires train_world_encoder_context')
    if type(settings.get('ddp_gradient_as_bucket_view', False)) is not bool:
        raise ValueError('ddp_gradient_as_bucket_view must be a boolean')
    if settings.get('qwen_checkpoint_scope', 'all') not in ('all', 'vision'):
        raise ValueError('qwen_checkpoint_scope must be all or vision')
    if type(settings.get('human_worker_threads', 1)) is not int or settings.get('human_worker_threads', 1) < 1:
        raise ValueError('human_worker_threads must be a positive integer')
    from .training_options import loader_options
    loader_options(settings)
    return dict(predicted_action_horizon=50, execute_steps=32, world_video_frames=8,
                world_context=context, wm_loss_weight=0.1,
                world_ema_momentum=momentum,
                tail_padding='repeat_last', padding_supervision='repeat_last_hold_target',
                wm_padded_video_supervision='exclude_entire_sample',
                human_sampling='full_video_12fps', human_condition='native_video')


def experiment_paths(settings):
    """An output must be a new child of a separate experiment root."""
    root = Path(settings['experiment_root']).resolve()
    output = Path(settings['output']).resolve()
    source = Path(settings['source_run']).resolve()
    checkpoint = Path(settings['source_checkpoint']).resolve()
    if output == root or root not in output.parents:
        raise ValueError('output must be a child of experiment_root')
    if root == source or root in source.parents or source in root.parents:
        raise ValueError('experiment_root and source_run must not overlap')
    if source not in checkpoint.parents:
        raise ValueError('source_checkpoint must belong to source_run')
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing experiment: ' + str(output))
    return root, output, source, checkpoint


def human_condition_config(settings):
    return dict(mode='native_video', fps=12,
                max_input_tokens=settings['human_max_input_tokens'],
                max_frames=None, sampling='full_video_12fps', **human_video_pixel_budget(settings))


def check_source_config(config):
    action = config['framework']['action_model']
    world = config['framework']['vj2_model']
    required = ((action, 'action_horizon', 50), (action, 'action_dim', 16),
                (action, 'state_dim', 16), (world, 'num_frames', 8),
                (world, 'num_views', 3), (world, 'context_mode', 'causal_prefix'),
                (world, 'loss_weight', 0.1))
    for section, key, value in required:
        if section.get(key) != value:
            raise ValueError('Source baseline model config differs: ' + key)
    human = config['framework'].get('human_condition', {})
    if human.get('mode', 'off') not in ('off', 'none', None):
        raise ValueError('source_run must be the robot-only baseline')


def prepare_inputs(settings, preflight_report):
    """No model, torch, Accelerator, or video decoding in this preflight."""
    from .data import read_manifest, read_preflight
    from .human_demo import HumanDemoStore
    recipe = validate_settings(settings)
    _, output, source, checkpoint = experiment_paths(settings)
    cached, lengths = read_preflight(preflight_report, settings['manifest'], 8, 50,
                                    settings['expected_train_tasks'], tail_padding='repeat_last')
    source_config_path = source / 'model_config.json'
    source_statistics_path = source / 'statistics.json'
    check_source_config(json.loads(source_config_path.read_text(encoding='utf-8')))
    if json.loads(source_statistics_path.read_text(encoding='utf-8')) != cached['statistics']:
        raise ValueError('Source normalization statistics differ from the formal train preflight')
    actual_hash = file_sha256(checkpoint)
    if actual_hash != settings['source_checkpoint_sha256']:
        raise ValueError('Source checkpoint SHA256 changed')
    manifest = read_manifest(settings['manifest'], settings['expected_train_tasks'])
    store = HumanDemoStore(settings['human_pairs'], settings['human_root'], fps=12,
                          cache_size=settings.get('human_cache_size', 2))
    coverage = store.validate_coverage(manifest['episodes'])
    report = dict(status='PASS', model_loaded=False, video_decoding_checked=False,
                  input_token_budget_checked=False, output=str(output),
                  windows=cached['windows'], execution_recipe=recipe, pair_coverage=coverage,
                  manifest_sha256=file_sha256(settings['manifest']),
                  human_pairs_sha256=file_sha256(settings['human_pairs']),
                  source_checkpoint_sha256=actual_hash,
                  source_model_config_sha256=file_sha256(source_config_path),
                  source_statistics_sha256=file_sha256(source_statistics_path),
                  robot_preflight_sha256=file_sha256(preflight_report),
                  human_sampling_version=store.sampling_version,
                  human_condition=human_condition_config(settings))
    if settings.get('validation_manifest') is not None:
        _, _, report['validation'] = prepare_validation(settings, cached['statistics'], store)
    return cached, lengths, store, report


def make_validation_selection(dataset):
    """Match the baseline's sorted three-anchor selection without importing torch."""
    groups = {}
    for index, (episode, start) in enumerate(dataset.index):
        groups.setdefault((episode['task'], episode['episode_id']), {})[int(start)] = index
    selected = []
    for (task, episode_id), mapping in sorted(groups.items()):
        last = max(mapping)
        for phase, start in (('start', 0), ('middle', last // 2), ('terminal', last)):
            if start not in mapping:
                raise ValueError('Validation repeat-last dataset is missing a fixed anchor')
            selected.append(dict(dataset_index=mapping[start], task=task, episode_id=episode_id,
                                 start=start, phase=phase))
    return selected


def prepare_validation(settings, statistics, store):
    """Use train normalization, disjoint seen-task trajectories and baseline anchors."""
    from .data import EpisodeDataset, read_manifest
    train = read_manifest(settings['manifest'], settings['expected_train_tasks'])
    validation = read_manifest(settings['validation_manifest'], settings['expected_train_tasks'])
    if validation['contract'] != train['contract']:
        raise ValueError('Validation data contract differs from training')
    train_keys = {(row['task'], row['episode_id']) for row in train['episodes']}
    validation_keys = {(row['task'], row['episode_id']) for row in validation['episodes']}
    train_paths = {str(Path(row['path']).resolve()) for row in train['episodes']}
    if train_keys & validation_keys or any(str(Path(row['path']).resolve()) in train_paths for row in validation['episodes']):
        raise ValueError('Validation trajectories overlap the training split')
    if {row['task'] for row in validation['episodes']} != {row['task'] for row in train['episodes']}:
        raise ValueError('Validation must use the same seen tasks as training')
    coverage = store.validate_coverage(validation['episodes'])
    val_statistics = copy.deepcopy(statistics)
    val_statistics.pop('padding_counts', None)
    dataset = EpisodeDataset(settings['validation_manifest'], val_statistics, 8, 50,
        settings['expected_train_tasks'], tail_padding='repeat_last', human_store=store)
    selection = make_validation_selection(dataset)
    source = Path(settings.get('validation_selection', str(Path(settings['source_run']) / 'validation_selection.json')))
    expected = json.loads(source.read_text(encoding='utf-8'))
    if selection != expected or len(selection) != 3 * settings['expected_train_tasks']:
        raise ValueError('Validation anchors differ from the frozen baseline selection')
    report = dict(manifest_sha256=file_sha256(settings['validation_manifest']),
        source_selection=str(source.resolve()), source_selection_sha256=file_sha256(source),
        selected_windows=len(selection), trajectories=len(validation['episodes']),
        pair_coverage=coverage, train_statistics_reused=True, robot_train_split_disjoint=True,
        scope='Held-out trajectories from seen training tasks; never the seven unseen tasks')
    return dataset, selection, report


def measure_fixed_validation(model, dataset, selection, statistics, seed=7362, batch_size=1):
    """Fixed-noise FLOW loss plus the baseline physical probe, restoring RNG/modes."""
    import random
    import numpy as np
    import torch
    from .stage_metrics import offline_action_probe
    if not selection or type(batch_size) is not int or batch_size < 1:
        raise ValueError('Fixed validation requires nonempty anchors and a positive batch size')
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    modes = [(module, module.training) for module in model.modules()]
    sums = [0.0, 0.0]
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(selection), batch_size):
                anchors = selection[start:start + batch_size]
                examples = [dataset[row['dataset_index']] for row in anchors]
                if any(example.get('human_demo') is None for example in examples):
                    raise ValueError('Fixed human validation requires the paired human demonstration')
                losses = model(examples=examples)
                for index, key in enumerate(('action_loss', 'wm_loss')):
                    value = losses[key]
                    if value.numel() != 1 or not bool(torch.isfinite(value)):
                        raise FloatingPointError('Nonfinite or nonscalar validation ' + key)
                    sums[index] += float(value.detach()) * len(examples)
        action_probe = offline_action_probe(model, dataset, selection, statistics, seed=seed, batch_size=batch_size)
        return dict(action_loss=sums[0] / len(selection), weighted_wm_loss=sums[1] / len(selection),
            total_loss=sum(sums) / len(selection), windows=len(selection), seed=seed,
            noise_policy='Fixed validation RNG reset at each measurement',
            action_prediction=action_probe,
            scope='Fixed seen-task held-out trajectories; not unseen-task tuning or closed-loop success')
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def strict_model_load(model, checkpoint, expected_sha256):
    """Validate every tensor before loading; seed a new EMA teacher from online weights."""
    import torch
    actual = file_sha256(checkpoint)
    if actual != expected_sha256:
        raise ValueError('Source checkpoint SHA256 changed')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    expected = model.state_dict()
    loaded_keys = len(state)
    teacher_prefix = 'world_ema_target.'
    teacher_origin = None
    if getattr(model, 'world_ema_target', None) is not None:
        if any(key.startswith(teacher_prefix) for key in state):
            teacher_origin = 'checkpoint_teacher'
        else:
            teacher_origin = 'checkpoint_online_encoder'
            for key in expected:
                if key.startswith(teacher_prefix):
                    source_key = 'vj_encoder.' + key[len(teacher_prefix):]
                    if source_key in state:
                        state[key] = state[source_key]
    if set(state) != set(expected):
        raise ValueError('Strict model keys differ: missing=%s unexpected=%s' %
                         (sorted(set(expected) - set(state)), sorted(set(state) - set(expected))))
    for name, tensor in state.items():
        target = expected[name]
        if not torch.is_tensor(tensor) or tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError('Strict checkpoint shape/dtype mismatch: ' + name)
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError('Nonfinite checkpoint tensor: ' + name)
    model.load_state_dict(state, strict=True)
    return dict(policy='strict_full_model_only', source_checkpoint=str(Path(checkpoint).resolve()),
                source_sha256=actual, loaded_keys=loaded_keys, world_ema_initialized_from=teacher_origin,
                skipped_keys=[], reset_keys=[],
                optimizer_restored=False, scheduler_restored=False, rng_restored=False,
                data_position_restored=False, new_run_initial_step=0, full_resume=False)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def compact_human_input_audit(audit, examples, *, expected_human_condition=None):
    """Retain counts/identities, checking that the audit belongs to this batch.

    Frames, source paths, per-frame timestamps, and positional-token arrays stay
    outside the JSONL. Log size therefore depends on batch size, not video length.
    """
    def count(row, key, minimum=0):
        value = row.get(key)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError('Invalid human input audit count: ' + key)
        return int(value)

    if not isinstance(audit, Mapping) or audit.get('schema_version') != 1:
        raise ValueError('Every human training microbatch requires a version-1 Qwen input audit')
    rows = audit.get('examples')
    if not isinstance(rows, (list, tuple)) or len(rows) != len(examples) or not rows:
        raise ValueError('Human input audit does not cover this microbatch')
    budget = count(audit, 'max_input_tokens', 1)
    padded_tokens = count(audit, 'padded_input_tokens', 1)
    if padded_tokens > budget:
        raise ValueError('Human input audit exceeds the configured input-token budget')
    expected = expected_human_condition or {}
    pixel_budget = {}
    for key in ('video_max_pixels', 'video_min_pixels'):
        wanted = expected.get(key)
        actual = audit.get(key)
        if wanted is not None and actual != wanted:
            raise ValueError('Human input audit video budget differs from the saved model configuration: ' + key)
        if actual is not None:
            pixel_budget[key] = count(audit, key, 1)
    if ('video_min_pixels' in pixel_budget and 'video_max_pixels' in pixel_budget
            and pixel_budget['video_min_pixels'] > pixel_budget['video_max_pixels']):
        raise ValueError('Human input audit minimum video pixels exceed maximum')
    resize_budget = audit.get('video_resize_budget')
    configured = any(expected.get(key) is not None for key in ('video_max_pixels', 'video_min_pixels'))
    if resize_budget is not None:
        if not isinstance(resize_budget, Mapping) or resize_budget.get('mode') not in ('explicit', 'processor_default'):
            raise ValueError('Human input audit has an invalid video resize policy')
        resize_budget = dict(resize_budget)
        for key in ('min_pixels', 'max_pixels', 'patch_size', 'merge_size', 'temporal_patch_size'):
            value = resize_budget.get(key)
            resize_budget[key] = None if value is None else count(resize_budget, key, 1)
        for field, flat in (('min_pixels', 'video_min_pixels'), ('max_pixels', 'video_max_pixels')):
            if flat in pixel_budget and resize_budget[field] != pixel_budget[flat]:
                raise ValueError('Human input audit flat/nested video budget differs: ' + flat)
    if configured and (resize_budget is None or resize_budget['mode'] != 'explicit'):
        raise ValueError('Configured video budget requires an explicit native resize audit')
    compact = []
    for row, example in zip(rows, examples):
        demo = example.get('human_demo')
        if not isinstance(row, Mapping) or not isinstance(demo, Mapping):
            raise ValueError('Human input audit needs a demonstration for every sample')
        human_id = demo.get('human_id')
        if not isinstance(human_id, str) or not human_id or row.get('human_id') != human_id:
            raise ValueError('Human input audit identity differs from the current dataset sample')
        version = demo.get('sampling_version')
        if not isinstance(version, str) or not version:
            raise ValueError('Dataset human demonstration is missing its sampling version')
        entry = dict(human_id=human_id, sampling_version=version)
        for key in ('source_frame_count', 'sampled_frames', 'processor_frames', 'input_tokens', 'video_visual_tokens'):
            entry[key] = count(row, key, 1)
        entry['temporal_padding_frames'] = count(row, 'temporal_padding_frames')
        sampled_frames = (count(demo, 'sampled_frames', 2) if demo.get('preprocessed') is True
                          else len(demo.get('frames', ())))
        if (entry['sampled_frames'] != sampled_frames
                or entry['source_frame_count'] != count(demo, 'source_frame_count', 1)):
            raise ValueError('Human input audit frame counts differ from the current dataset sample')
        if (entry['processor_frames'] != entry['sampled_frames'] + entry['temporal_padding_frames']
                or entry['temporal_padding_frames'] not in (0, 1)
                or entry['sampled_frames'] > entry['source_frame_count']):
            raise ValueError('Human input audit has invalid native temporal padding')
        if entry['input_tokens'] > padded_tokens:
            raise ValueError('Human input audit sample tokens exceed the padded batch length')
        for key in ('source_fps', 'sampling_fps'):
            value = float(row.get(key, float('nan')))
            if not math.isfinite(value) or value <= 0 or not math.isclose(value, float(demo.get(key, 0)), rel_tol=0, abs_tol=1e-6):
                raise ValueError('Human input audit FPS differs from the dataset: ' + key)
            entry[key] = value
        if not math.isclose(entry['sampling_fps'], 12, rel_tol=0, abs_tol=1e-6):
            raise ValueError('Human input audit must preserve full-video 12 fps sampling')
        robot_tokens = row.get('robot_image_visual_tokens')
        entry['robot_image_visual_tokens'] = None if robot_tokens is None else count(row, 'robot_image_visual_tokens')
        grid = row.get('video_grid_thw')
        if grid is not None:
            if len(grid) != 3:
                raise ValueError('Human input audit video grid must contain T,H,W')
            grid = [count({'dimension': value}, 'dimension', 1) for value in grid]
            entry['video_grid_thw'] = grid
        for key in ('video_pixel_volume', 'budget_reference_pixels'):
            value = row.get(key)
            entry[key] = None if value is None else count(row, key, 1)
        if configured and (grid is None or any(entry[key] is None for key in ('video_pixel_volume', 'budget_reference_pixels'))):
            raise ValueError('Configured video budget requires native grid and pixel counts')
        if resize_budget is not None and grid is not None:
            patch, temporal = resize_budget['patch_size'], resize_budget['temporal_patch_size']
            if configured and (patch is None or temporal is None):
                raise ValueError('Configured video budget requires native patch metadata')
            if patch is not None and temporal is not None:
                spatial_pixels = grid[1] * grid[2] * patch**2
                volume = grid[0] * temporal * spatial_pixels
                reference = min(entry['sampled_frames'], round(entry['sampled_frames'] / temporal) * temporal) * spatial_pixels
                if (entry['video_pixel_volume'] is not None and entry['video_pixel_volume'] != volume
                        or entry['budget_reference_pixels'] is not None and entry['budget_reference_pixels'] != reference):
                    raise ValueError('Human input audit pixel counts disagree with its native grid')
                maximum = resize_budget['max_pixels']
                # Native temporal padding may put actual volume over this nominal
                # resize cap; only the same conservative reference is bounded.
                if maximum is not None and reference > maximum:
                    raise ValueError('Human input audit native grid exceeds its video resize budget')
        compact.append(entry)
    result = dict(schema_version=1, batch_size=len(compact), max_input_tokens=budget,
                  padded_input_tokens=padded_tokens, examples=compact, **pixel_budget)
    if resize_budget is not None:
        result['video_resize_budget'] = resize_budget
    return result


def record_human_input_audit(output, audit, examples, *, rank, epoch, target_update_step,
                            microbatch_index, microbatch_in_update, expected_human_condition=None, stream=None):
    """One append per completed forward, before backward or optimizer mutation."""
    row = dict(rank=int(rank), epoch=int(epoch), target_update_step=int(target_update_step),
               microbatch_index=int(microbatch_index), microbatch_in_update=int(microbatch_in_update),
               human_input=compact_human_input_audit(audit, examples,
                   expected_human_condition=expected_human_condition))
    line = json.dumps(row, allow_nan=False) + '\n'
    if stream is None:
        with (Path(output) / f'human-inputs-rank{rank}.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(line)
    else:
        stream.write(line)
    return row


def accumulation_plugin(settings):
    """Keep complete accumulation groups even when a loader epoch ends mid-group."""
    from accelerate.utils import GradientAccumulationPlugin
    return GradientAccumulationPlugin(num_steps=settings['gradient_accumulation_steps'],
                                      sync_with_dataloader=False)


def train(settings, cached, lengths, store, preflight):
    with ExitStack() as streams:
        return _train(settings, cached, lengths, store, preflight, streams)


def _train(settings, cached, lengths, store, preflight, streams):
    import torch
    from torch.utils.data import DataLoader
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from accelerate.utils import InitProcessGroupKwargs, set_seed
    from omegaconf import OmegaConf
    from .checkpoint import save_model_snapshot
    from .data import EpisodeDataset, collate_examples
    from .precision import prepare_training_precision, assert_optimizer_precision
    from .runtime import build_model, make_model_config, select_cuda_device
    from .training_options import loader_options, window_coverage

    ddp_options = DistributedDataParallelKwargs(find_unused_parameters=True,
        gradient_as_bucket_view=settings.get('ddp_gradient_as_bucket_view', False))
    accelerator = Accelerator(gradient_accumulation_plugin=accumulation_plugin(settings),
        mixed_precision='bf16', kwargs_handlers=[ddp_options,
            InitProcessGroupKwargs(timeout=timedelta(hours=2))])
    if accelerator.device.type != 'cuda':
        raise RuntimeError('Training requires CUDA/FlashAttention2; use --preflight-only on CPU')
    select_cuda_device(accelerator.device)
    effective_batch = settings['batch_size'] * settings['gradient_accumulation_steps'] * accelerator.num_processes
    if accelerator.num_processes != settings.get('expected_world_size', accelerator.num_processes):
        raise ValueError('Configured world size differs from the launched processes')
    if effective_batch != settings.get('expected_effective_batch', effective_batch):
        raise ValueError('Configured effective batch differs from the launched recipe')
    # All ranks must finish checking nonexistence before rank zero creates it.
    _, output, _, _ = experiment_paths(settings)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=False)
        _write_json(output / 'settings.json', settings)
        OmegaConf.save(OmegaConf.create(settings), output / 'settings.yaml')
        _write_json(output / 'statistics.json', cached['statistics'])
        _write_json(output / 'human_preflight.json', preflight)
    accelerator.wait_for_everyone()
    set_seed(settings.get('seed', 42))
    dataset = EpisodeDataset(settings['manifest'], cached['statistics'], 8, 50,
        settings['expected_train_tasks'], episode_lengths=lengths, tail_padding='repeat_last', human_store=store)
    coverage = window_coverage(dataset)
    cfg = make_model_config(OmegaConf.create(settings))
    human_config = human_condition_config(settings)
    human_config.update(pair_manifest_sha256=preflight['human_pairs_sha256'],
                        sampling_version=preflight['human_sampling_version'])
    cfg.framework.human_condition = OmegaConf.create(human_config)
    host_optimized = settings.get('optimize_training_host', False)
    collator = collate_examples
    if settings.get('human_preprocess_in_workers', False):
        from .human_prefetch import HumanPrefetchCollator
        collator = HumanPrefetchCollator(OmegaConf.to_container(cfg, resolve=True),
            worker_threads=settings.get('human_worker_threads', 1), prepare_world=host_optimized)
    from .task_sampling import make_task_sampler
    sampler = make_task_sampler(dataset, settings, accelerator=accelerator)
    sampling_report = sampler.report() if sampler is not None else dict(mode='window_uniform',
        rank_sharding='Accelerate DataLoader sharding only', epoch_samples=len(dataset))
    if accelerator.is_main_process:
        _write_json(output / 'task_sampling.json', sampling_report)
    loader = DataLoader(dataset, batch_size=settings['batch_size'], shuffle=sampler is None, sampler=sampler,
        collate_fn=collator, drop_last=True,
        generator=torch.Generator().manual_seed(settings.get('seed', 42)), **loader_options(settings))
    if not len(loader):
        raise ValueError('Dataset has no complete batch')
    model = build_model(cfg)
    precision = prepare_training_precision(model, 'float32')
    initialization = strict_model_load(model, settings['source_checkpoint'], settings['source_checkpoint_sha256'])
    qwen = model.qwen_vl_interface.model
    checkpoint_scope = 'off'
    if settings.get('gradient_checkpointing', True):
        checkpoint_scope = settings.get('qwen_checkpoint_scope', 'all')
        checkpoint_target = qwen.model.visual if checkpoint_scope == 'vision' else qwen
        checkpoint_target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    qwen.config.use_cache = False
    world_checkpointing = settings.get('world_activation_checkpointing', False)
    if world_checkpointing:
        if settings.get('train_world_encoder_context', False):
            model.vj_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.vj_predictor.use_activation_checkpointing = True
    world_graph_setup = None
    if settings.get('world_encoder_cuda_graph', False):
        from .frozen_world_graph import prepare_before_ddp
        world_graph_setup = prepare_before_ddp(model, device=accelerator.device,
            batch=settings['batch_size'], frames=settings['video_frames'], views=3,
            context_mode=settings['world_context'])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=settings['learning_rate'], betas=(0.9, 0.95), weight_decay=settings.get('weight_decay', 0.01))
    assert_optimizer_precision(optimizer, 'float32')
    if optimizer.state:
        raise RuntimeError('New optimizer unexpectedly has inherited state')
    lineage = dict(kind='independent_human_condition_model_only_initialization', **initialization,
                   source_run=settings['source_run'], source_binding=preflight,
                   training_precision=precision, effective_batch=effective_batch,
                   world_encoder_graph_setup=world_graph_setup,
                   ddp_gradient_as_bucket_view=ddp_options.gradient_as_bucket_view,
                   qwen_checkpoint_scope=checkpoint_scope,
                   world_activation_checkpointing=world_checkpointing,
                   train_world_encoder_context=settings.get('train_world_encoder_context', False),
                   world_ema_momentum=settings.get('world_ema_momentum'),
                   optimize_training_host=host_optimized,
                   window_coverage=coverage, task_sampling=sampling_report, seed=settings.get('seed', 42),
                   input_pipeline=dict(cpu_preprocessing_in_workers=settings.get('human_preprocess_in_workers', False),
                       num_workers=settings.get('num_workers', 0), worker_threads=settings.get('human_worker_threads', 1),
                       prefetch_factor=settings.get('prefetch_factor', 1)))
    if accelerator.is_main_process:
        _write_json(output / 'model_config.json', OmegaConf.to_container(cfg, resolve=True))
        _write_json(output / 'lineage.json', lineage)
    _write_json(output / f'initialization-rank{accelerator.process_index}.json', initialization)
    placement = [True, True, False] if host_optimized else None
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader, device_placement=placement)
    audit_stream = None
    if host_optimized:
        audit_stream = streams.enter_context((output / f'human-inputs-rank{accelerator.process_index}.jsonl')
            .open('a', encoding='utf-8', buffering=1))
    optimizer.zero_grad()
    # Reset RNG after construction/loading; no RNG/sampler state is restored.
    set_seed(settings.get('seed', 42) + accelerator.process_index)
    model.train()
    validation_dataset = validation_selection = None
    if settings.get('validation_manifest') is not None and accelerator.is_main_process:
        validation_dataset, validation_selection, validation_binding = prepare_validation(settings, cached['statistics'], store)
        _write_json(output / 'validation_selection.json', validation_selection)
        _write_json(output / 'validation_binding.json', validation_binding)
        (output / 'validation').mkdir(exist_ok=False)
    def validate(completed_step):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            print(json.dumps(dict(phase='fixed_validation_start', step=completed_step,
                                  windows=len(validation_selection))), flush=True)
            measured = measure_fixed_validation(accelerator.unwrap_model(model), validation_dataset,
                validation_selection, cached['statistics'], seed=settings.get('validation_seed', 7362),
                batch_size=settings.get('validation_batch_size', 1))
            measured.update(step=completed_step, new_run_step=completed_step)
            _write_json(output / 'validation' / f'step-{completed_step}.json', measured)
            summary = {key: value for key, value in measured.items() if key != 'action_prediction'}
            with (output / 'validation_metrics.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(summary, allow_nan=False) + '\n')
            print(json.dumps(dict(phase='fixed_validation', **summary)), flush=True)
        accelerator.wait_for_everyone()
    if settings.get('validation_manifest') is not None:
        validate(0)
    step = epoch = 0
    totals = torch.zeros(3, dtype=torch.float64, device=accelerator.device)
    micro_count = microbatch_index = 0
    input_wait_seconds = worker_preprocess_seconds = 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = updated = input_finished = time.monotonic()
    while step < settings['max_steps']:
        if sampler is not None:
            sampler.set_epoch(epoch)
        if hasattr(loader, 'set_epoch'):
            loader.set_epoch(epoch)
        for batch in loader:
            input_wait_seconds += time.monotonic() - input_finished
            prepared = {}
            if settings.get('human_preprocess_in_workers', False):
                from .human_prefetch import unpack_prefetched_batch
                examples, prepared = unpack_prefetched_batch(batch)
                worker_preprocess_seconds += float(batch['worker_preprocess_seconds'])
            else:
                examples = batch
            with accelerator.accumulate(model):
                progress = step / settings['max_steps']
                factor = min((step + 1) / max(settings.get('warmup_steps', 100), 1), 1)
                factor *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group['lr'] = settings['learning_rate'] * factor
                losses = model(examples=examples, **prepared)
                microbatch_index += 1
                unwrapped = accelerator.unwrap_model(model)
                record_human_input_audit(output,
                    getattr(unwrapped.qwen_vl_interface, 'last_human_input_audit', None), examples,
                    rank=accelerator.process_index, epoch=epoch, target_update_step=step+1,
                    microbatch_index=microbatch_index, microbatch_in_update=micro_count+1,
                    expected_human_condition=human_config, stream=audit_stream)
                loss = losses['action_loss'] + losses['wm_loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                totals += torch.stack([loss.detach(), losses['action_loss'].detach(), losses['wm_loss'].detach()]).double()
                micro_count += 1
                accelerator.backward(loss)
                assert_optimizer_precision(optimizer, 'float32')
                if accelerator.sync_gradients:
                    gradient_norm = accelerator.clip_grad_norm_(model.parameters(), settings['max_grad_norm'])
                    if not torch.isfinite(gradient_norm):
                        raise FloatingPointError('Nonfinite training gradient norm')
                optimizer.step()
                # Accelerate skips AdamW.step on accumulation-only microbatches.
                # Every backward and every actual optimizer mutation still gets checked.
                if not host_optimized or accelerator.sync_gradients:
                    assert_optimizer_precision(optimizer, 'float32')
                optimizer.zero_grad()
            if not accelerator.sync_gradients:
                input_finished = time.monotonic()
                continue
            if accelerator.optimizer_step_was_skipped:
                totals.zero_()
                micro_count = 0
                input_wait_seconds = worker_preprocess_seconds = 0.0
                input_finished = time.monotonic()
                continue
            if unwrapped.world_ema_target is not None:
                unwrapped.world_ema_target.update(unwrapped.vj_encoder.encoder, settings['world_ema_momentum'])
            step += 1
            torch.cuda.synchronize()
            now = time.monotonic()
            measured = (accelerator.reduce(totals, reduction='mean') / micro_count).tolist()
            metrics = dict(step=step, new_run_step=step, epoch=epoch, total_loss=measured[0],
                action_loss=measured[1], wm_loss=measured[2], wm_loss_weight=0.1,
                update_seconds=now-updated, elapsed_seconds=now-started,
                gradient_norm=float(gradient_norm), learning_rate=optimizer.param_groups[0]['lr'],
                input_wait_seconds=input_wait_seconds,
                worker_preprocess_seconds=worker_preprocess_seconds,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
                rank=accelerator.process_index, world_size=accelerator.num_processes)
            metric_line = json.dumps(metrics, allow_nan=False)
            with (output / f'metrics-rank{accelerator.process_index}.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(metric_line + '\n')
            if accelerator.is_main_process:
                with (output / 'metrics.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(metric_line + '\n')
                print(metric_line, flush=True)
            totals.zero_()
            micro_count = 0
            input_wait_seconds = worker_preprocess_seconds = 0.0
            if settings.get('validation_manifest') is not None and (
                    step % settings.get('validation_every', 500) == 0 or step == settings['max_steps']):
                validate(step)
            if step % settings['save_every'] == 0 or step == settings['max_steps']:
                accelerator.wait_for_everyone()
                state = accelerator.get_state_dict(model)
                if accelerator.is_main_process:
                    snapshot = save_model_snapshot(state, output, step,
                        keep_recent=settings.get('keep_recent_checkpoints', 2),
                        milestone_every=settings.get('checkpoint_milestone_every', 1000))
                    with (output / 'checkpoints.jsonl').open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps(snapshot) + '\n')
                del state
                accelerator.wait_for_everyone()
            torch.cuda.synchronize()
            updated = input_finished = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            if step >= settings['max_steps']:
                break
        epoch += 1
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        _write_json(output / 'training_complete.json', dict(new_run_steps=step, full_resume=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--preflight-report', required=True, help='Exact formal H50 robot train preflight')
    parser.add_argument('--preflight-only', action='store_true', help='CPU pair/recipe checks; no model or video decoding')
    parser.add_argument('--preflight-output', help='Optional new JSON report; does not create the training output')
    args = parser.parse_args(argv)
    import yaml
    settings = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if not isinstance(settings, dict):
        parser.error('Configuration must be a YAML mapping')
    cached, lengths, store, preflight = prepare_inputs(settings, args.preflight_report)
    if args.preflight_output:
        with Path(args.preflight_output).open('x', encoding='utf-8') as handle:
            json.dump(preflight, handle, indent=2, allow_nan=False)
    if args.preflight_only:
        print(json.dumps(preflight, allow_nan=False), flush=True)
        return
    train(settings, cached, lengths, store, preflight)


if __name__ == '__main__':
    main()
