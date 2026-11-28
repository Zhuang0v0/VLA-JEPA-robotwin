"""Independent human-conditioned H50/K32 experiment; never an old-run resume.

The CPU preflight reuses the exact robot preflight and checks pair coverage.
Training initializes every model tensor strictly, with fresh optimizer/RNG/data
order. This module deliberately does not import the old warmstart contracts.
"""
import argparse
from collections.abc import Mapping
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


def validate_settings(settings):
    """Reject accidental changes to the agreed first human-input experiment."""
    fixed = dict(human_mode='native_video', human_fps=12, action_horizon=50,
                 execute_steps=32, video_frames=8, world_action_token_count=28,
                 world_context='causal_prefix', wm_loss_weight=0.1,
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
    for key in ('human_max_input_tokens', 'batch_size', 'gradient_accumulation_steps',
                'max_steps', 'save_every', 'expected_train_tasks'):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError(key + ' must be a positive integer')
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
    return dict(predicted_action_horizon=50, execute_steps=32, world_video_frames=8,
                world_context='causal_prefix', wm_loss_weight=0.1,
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
                max_frames=None, sampling='full_video_12fps')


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
    return cached, lengths, store, report


def strict_model_load(model, checkpoint, expected_sha256):
    """Every key, shape, and storage dtype must match; no reset/partial path."""
    import torch
    actual = file_sha256(checkpoint)
    if actual != expected_sha256:
        raise ValueError('Source checkpoint SHA256 changed')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    expected = model.state_dict()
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
                source_sha256=actual, loaded_keys=len(state), skipped_keys=[], reset_keys=[],
                optimizer_restored=False, scheduler_restored=False, rng_restored=False,
                data_position_restored=False, new_run_initial_step=0, full_resume=False)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def compact_human_input_audit(audit, examples):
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
        if (entry['sampled_frames'] != len(demo.get('frames', ()))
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
        compact.append(entry)
    return dict(schema_version=1, batch_size=len(compact), max_input_tokens=budget,
                padded_input_tokens=padded_tokens, examples=compact)


def record_human_input_audit(output, audit, examples, *, rank, epoch, target_update_step,
                            microbatch_index, microbatch_in_update):
    """One append per completed forward, before backward or optimizer mutation."""
    row = dict(rank=int(rank), epoch=int(epoch), target_update_step=int(target_update_step),
               microbatch_index=int(microbatch_index), microbatch_in_update=int(microbatch_in_update),
               human_input=compact_human_input_audit(audit, examples))
    with (Path(output) / f'human-inputs-rank{rank}.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, allow_nan=False) + '\n')
    return row


def train(settings, cached, lengths, store, preflight):
    import torch
    from torch.utils.data import DataLoader
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from accelerate.utils import set_seed
    from omegaconf import OmegaConf
    from .checkpoint import save_model_snapshot
    from .data import EpisodeDataset, collate_examples
    from .precision import prepare_training_precision, assert_optimizer_precision
    from .runtime import build_model, make_model_config, select_cuda_device
    from .training_options import loader_options, window_coverage

    accelerator = Accelerator(gradient_accumulation_steps=settings['gradient_accumulation_steps'],
        mixed_precision='bf16', kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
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
    loader = DataLoader(dataset, batch_size=settings['batch_size'], shuffle=True,
        collate_fn=collate_examples, drop_last=True,
        generator=torch.Generator().manual_seed(settings.get('seed', 42)), **loader_options(settings))
    if not len(loader):
        raise ValueError('Dataset has no complete batch')
    cfg = make_model_config(OmegaConf.create(settings))
    human_config = human_condition_config(settings)
    human_config.update(pair_manifest_sha256=preflight['human_pairs_sha256'],
                        sampling_version=preflight['human_sampling_version'])
    cfg.framework.human_condition = OmegaConf.create(human_config)
    model = build_model(cfg)
    model.vj_encoder.requires_grad_(False)
    precision = prepare_training_precision(model, 'float32')
    initialization = strict_model_load(model, settings['source_checkpoint'], settings['source_checkpoint_sha256'])
    model.vj_encoder.requires_grad_(False)
    if settings.get('gradient_checkpointing', True):
        model.qwen_vl_interface.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.qwen_vl_interface.model.config.use_cache = False
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=settings['learning_rate'], betas=(0.9, 0.95), weight_decay=settings.get('weight_decay', 0.01))
    assert_optimizer_precision(optimizer, 'float32')
    if optimizer.state:
        raise RuntimeError('New optimizer unexpectedly has inherited state')
    lineage = dict(kind='independent_human_condition_model_only_initialization', **initialization,
                   source_run=settings['source_run'], source_binding=preflight,
                   training_precision=precision, effective_batch=effective_batch,
                   window_coverage=coverage, seed=settings.get('seed', 42))
    if accelerator.is_main_process:
        _write_json(output / 'model_config.json', OmegaConf.to_container(cfg, resolve=True))
        _write_json(output / 'lineage.json', lineage)
    _write_json(output / f'initialization-rank{accelerator.process_index}.json', initialization)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    optimizer.zero_grad()
    # Reset RNG after construction/loading; no RNG/sampler state is restored.
    set_seed(settings.get('seed', 42) + accelerator.process_index)
    model.train()
    step = epoch = 0
    totals = torch.zeros(3, dtype=torch.float64, device=accelerator.device)
    micro_count = microbatch_index = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = updated = time.monotonic()
    while step < settings['max_steps']:
        if hasattr(loader, 'set_epoch'):
            loader.set_epoch(epoch)
        for examples in loader:
            with accelerator.accumulate(model):
                progress = step / settings['max_steps']
                factor = min((step + 1) / max(settings.get('warmup_steps', 100), 1), 1)
                factor *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group['lr'] = settings['learning_rate'] * factor
                losses = model(examples=examples)
                microbatch_index += 1
                unwrapped = accelerator.unwrap_model(model)
                record_human_input_audit(output,
                    getattr(unwrapped.qwen_vl_interface, 'last_human_input_audit', None), examples,
                    rank=accelerator.process_index, epoch=epoch, target_update_step=step+1,
                    microbatch_index=microbatch_index, microbatch_in_update=micro_count+1)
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
                assert_optimizer_precision(optimizer, 'float32')
                optimizer.zero_grad()
            if not accelerator.sync_gradients:
                continue
            if accelerator.optimizer_step_was_skipped:
                totals.zero_()
                micro_count = 0
                continue
            step += 1
            torch.cuda.synchronize()
            now = time.monotonic()
            measured = (accelerator.reduce(totals, reduction='mean') / micro_count).tolist()
            metrics = dict(step=step, new_run_step=step, epoch=epoch, total_loss=measured[0],
                action_loss=measured[1], wm_loss=measured[2], wm_loss_weight=0.1,
                update_seconds=now-updated, elapsed_seconds=now-started,
                gradient_norm=float(gradient_norm), learning_rate=optimizer.param_groups[0]['lr'],
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
                rank=accelerator.process_index, world_size=accelerator.num_processes)
            with (output / f'metrics-rank{accelerator.process_index}.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(metrics, allow_nan=False) + '\n')
            if accelerator.is_main_process:
                with (output / 'metrics.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(metrics, allow_nan=False) + '\n')
                print(json.dumps(metrics), flush=True)
            totals.zero_()
            micro_count = 0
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
            updated = time.monotonic()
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
