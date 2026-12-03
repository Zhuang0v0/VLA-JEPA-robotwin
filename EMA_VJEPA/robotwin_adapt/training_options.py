"""CPU-only recipe validation shared by training and preparation tools."""


def loader_options(settings):
    workers = settings.get('num_workers', 0)
    if type(workers) is not int or workers < 0:
        raise ValueError('num_workers must be a nonnegative integer')
    options = dict(num_workers=workers, pin_memory=bool(settings.get('pin_memory', False)))
    if workers:
        context = settings.get('multiprocessing_context', 'spawn')
        if context not in ('spawn', 'forkserver'):
            raise ValueError('CUDA training workers require spawn or forkserver')
        prefetch = settings.get('prefetch_factor', 1)
        if type(prefetch) is not int or prefetch < 1:
            raise ValueError('prefetch_factor must be a positive integer')
        options.update(multiprocessing_context=context,
                       persistent_workers=bool(settings.get('persistent_workers', True)),
                       prefetch_factor=prefetch)
    return options


def validate_execution_recipe(settings):
    horizon = settings.action_horizon
    execute = settings.get('execute_steps', 1)
    if type(horizon) is not int or type(execute) is not int or not 1 <= execute <= horizon:
        raise ValueError('Require integer action_horizon and 1 <= execute_steps <= action_horizon')
    if horizon == 50 and execute != 32:
        raise ValueError('The H50 baseline must explicitly declare execute_steps=32')
    if horizon == 50 and settings.get('warmstart_model'):
        raise ValueError('The H50 baseline starts from Pretrain partial transfer; model-only H7 warmstart requires an explicit migration recipe')
    padding = settings.get('tail_padding', 'drop')
    if padding not in ('drop', 'repeat_last'):
        raise ValueError('tail_padding must be drop or repeat_last')
    supervision = settings.get('padding_supervision', 'none')
    if padding == 'repeat_last' and supervision != 'repeat_last_hold_target':
        raise ValueError('repeat_last padding must declare its terminal hold-target supervision')
    return dict(predicted_action_horizon=horizon, execute_steps=execute,
                world_video_frames=settings.video_frames,
                world_model_covers_full_action_horizon=settings.video_frames >= horizon + 1,
                tail_padding=padding, padding_supervision=supervision,
                wm_padded_video_supervision='exclude_entire_sample' if padding == 'repeat_last' else 'none')


def window_coverage(dataset):
    """Check that complete-window filtering did not silently remove a training task."""
    counts = {row['task']: 0 for row in dataset.manifest['episodes']}
    short = 0
    for episode, start in dataset.index:
        counts[episode['task']] += 1
    for rows in dataset.episode_lengths.values():
        short += int(rows < max(dataset.frames, dataset.horizon))
    missing = sorted(task for task, count in counts.items() if not count)
    if missing:
        raise ValueError('No complete action windows for training tasks: ' + ', '.join(missing))
    padding = getattr(dataset, 'tail_padding', 'drop')
    return dict(windows_per_task=counts, episodes_too_short=0 if padding == 'repeat_last' else short,
                episodes_shorter_than_window=short, tail_padding=padding,
                window_span=max(dataset.frames, dataset.horizon))


def learning_rate_groups(report, parameter_names, new_prefixes=()):
    """Keep transferred weights while explicitly training new temporal positions faster."""
    names = set(parameter_names)
    loaded = set(report.get('lr_group_loaded', report['loaded']))
    overrides = set()
    for prefix in new_prefixes:
        if not isinstance(prefix, str) or not prefix:
            raise ValueError('Learning-rate override prefixes must be nonempty strings')
        matched = {name for name in names if name.startswith(prefix)}
        if not matched:
            raise ValueError('Learning-rate override matches no trainable parameters: ' + prefix)
        overrides.update(matched)
    loaded.difference_update(overrides)
    return loaded, sorted(overrides)


def nominal_sequence_timing(contract, horizon, execute):
    fps = float(contract['fps'])
    if fps <= 0:
        raise ValueError('Positive published dataset FPS required')
    return dict(time_base='published_dataset_index', dataset_nominal_fps=fps,
                dataset_index_dt_seconds=1 / fps,
                prediction_nominal_endpoint_seconds=horizon / fps,
                execution_nominal_endpoint_seconds=execute / fps,
                physical_control_period_verified=contract.get('physical_control_period_verified') is True,
                note='Nominal dataset durations do not establish a fixed RoboTwin take_action duration')
