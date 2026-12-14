"""RoboTwin-only fine-tuning. No human-video loader or upstream trainer side effects."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from .checkpoint import load_transfer, sha256_file, save_model_snapshot
from .data import EpisodeDataset, collate_examples, fit_statistics, read_preflight
from .runtime import build_model, make_model_config, select_cuda_device
from .warmstart import strict_model_warmstart
from .precision import prepare_training_precision, assert_optimizer_precision
from .training_options import loader_options, validate_execution_recipe, window_coverage, learning_rate_groups, nominal_sequence_timing
import os
import socket

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/legacy.yaml'))
    parser.add_argument('--max-steps', type=int, help='Optimizer updates. By default the cosine schedule follows this value.')
    parser.add_argument('--schedule-total-steps', type=int, help='Optional longer LR schedule for a prefix experiment')
    parser.add_argument('--output', help='New output directory, never overwritten')
    parser.add_argument('--print-plan', action='store_true', help='Print resolved settings without loading data, weights or GPUs')
    parser.add_argument('--preflight-only', action='store_true', help='Validate split/data/stats; no model or GPU required')
    parser.add_argument('--preflight-report', help='Reuse validated statistics and episode lengths for this exact manifest')
    parser.add_argument('--benchmark-updates', type=int, default=0, help='Stop after this many real updates and report memory/timing without saving model snapshots')
    parser.add_argument('--benchmark-warmup', type=int, default=2, help='Exclude initial updates from benchmark timing')
    args = parser.parse_args()
    from .step_plan import resolve_settings
    try:
        settings = resolve_settings(OmegaConf.load(args.config), args)
    except ValueError as exc:
        parser.error(str(exc))
    execution_recipe = validate_execution_recipe(settings)
    tail_padding = settings.get('tail_padding', 'drop')
    schedule_offset = settings.get('schedule_step_offset', 0)
    schedule_total_steps = settings.get('schedule_total_steps', settings.max_steps)
    output = Path(settings.output)
    if args.benchmark_updates < 0 or args.benchmark_warmup < 0:
        parser.error('Benchmark update counts must be nonnegative')
    if args.benchmark_updates and (args.preflight_only or args.benchmark_updates <= args.benchmark_warmup or args.benchmark_updates > settings.max_steps):
        parser.error('Benchmark needs warmup < updates <= max_steps and cannot be preflight-only')
    fast = os.environ.get('CAUSAL_FAST_INPUTS', '1' if settings.world_context == 'legacy' else '0') == '1'
    if args.print_plan:
        print(json.dumps(dict(settings=OmegaConf.to_container(settings, resolve=True),
                              fast_inputs=fast, benchmark_updates=args.benchmark_updates,
                              final_snapshot=None if (args.preflight_only or args.benchmark_updates)
                              else str(output / f'step-{settings.max_steps}.pt')), indent=2))
        return
    def statistics_progress(values):
        print(json.dumps({'phase': 'fit_statistics', **values}), flush=True)
    print(json.dumps({'phase': 'starting', 'output': str(output),
                      'preflight_only': args.preflight_only}), flush=True)
    if args.preflight_only:
        if args.preflight_report:
            parser.error('Fresh preflight cannot reuse a preflight report')
        # Isolated output to avoid overwriting an existing run accidentally.
        output.mkdir(parents=True, exist_ok=False)
        stats = fit_statistics(settings.manifest, settings.video_frames, settings.action_horizon,
                               settings.expected_train_tasks, progress=statistics_progress, tail_padding=tail_padding)
        dataset = EpisodeDataset(settings.manifest, stats, settings.video_frames, settings.action_horizon,
                                 settings.expected_train_tasks, tail_padding=tail_padding)
        coverage = window_coverage(dataset)
        (output / 'preflight.json').write_text(json.dumps({'windows': len(dataset), 'statistics': stats,
            'window_coverage': coverage, 'execution_recipe': execution_recipe,
            'timing': nominal_sequence_timing(stats['contract'], settings.action_horizon, execution_recipe['execute_steps']),
            'manifest_sha256': sha256_file(settings.manifest),
            'episodes': [{'task': task, 'episode_id': episode_id, 'rows': rows}
                         for (task, episode_id), rows in dataset.episode_lengths.items()]}, indent=2))
        print(json.dumps({'phase': 'preflight_complete', 'windows': len(dataset), 'output': str(output)}), flush=True)
        return
    accelerator = Accelerator(gradient_accumulation_steps=settings.gradient_accumulation_steps,
        mixed_precision='bf16', kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    if accelerator.device.type != 'cuda':
        raise RuntimeError('Training needs CUDA and the upstream FlashAttention2 dependencies')
    select_cuda_device(accelerator.device)
    set_seed(settings.seed)
    cached = None
    lengths = None
    if args.preflight_report:
        cached, lengths = read_preflight(args.preflight_report, settings.manifest,
            settings.video_frames, settings.action_horizon, settings.expected_train_tasks, tail_padding=tail_padding)
        print(json.dumps({'phase': 'preflight_reused', 'windows': cached['windows'],
                          'report_sha256': sha256_file(args.preflight_report)}), flush=True)
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=False)
        stats = cached['statistics'] if cached is not None else fit_statistics(settings.manifest,
            settings.video_frames, settings.action_horizon, settings.expected_train_tasks,
            progress=statistics_progress, tail_padding=tail_padding)
        (output / 'statistics.json').write_text(json.dumps(stats, indent=2))
        OmegaConf.save(settings, output / 'settings.yaml', resolve=True)
        (output / 'provenance.json').write_text(json.dumps({'manifest_sha256': sha256_file(settings.manifest),
            'upstream': 'ec907778b4af46a45742baf5ebfb2e055560346e',
            'initialization_only': True, 'human_demonstrations': False,
            'execution_recipe': execution_recipe,
            'timing': nominal_sequence_timing(stats['contract'], settings.action_horizon, execution_recipe['execute_steps']),
            'preflight_report_sha256': sha256_file(args.preflight_report) if args.preflight_report else None}, indent=2))
    accelerator.wait_for_everyone()
    stats = json.loads((output / 'statistics.json').read_text())
    dataset = EpisodeDataset(settings.manifest, stats, settings.video_frames, settings.action_horizon,
                             settings.expected_train_tasks, episode_lengths=lengths, tail_padding=tail_padding)
    coverage = window_coverage(dataset)
    loader_kwargs = loader_options(settings)
    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=True,
                        collate_fn=collate_examples, drop_last=True,
                        generator=torch.Generator().manual_seed(settings.seed) if args.benchmark_updates else None,
                        **loader_kwargs)
    if not len(loader):
        raise ValueError('Dataset smaller than one complete batch')
    cfg = make_model_config(settings)
    print(json.dumps({'phase': 'loading_model', 'windows': len(dataset)}), flush=True)
    model = build_model(cfg)
    model.vj_encoder.requires_grad_(False)
    parameter_dtype = settings.get('trainable_parameter_dtype', 'float32')
    # Promote before transfer: FP32 checkpoint values must not round through BF16.
    precision = prepare_training_precision(model, parameter_dtype)
    if settings.get('warmstart_model'):
        report = strict_model_warmstart(model, settings.warmstart_model,
            settings.warmstart_original_report,
            output / f'initialization-rank{accelerator.process_index}.json',
            settings.warmstart_sha256)
    else:
        report = load_transfer(model, settings.pretrained_checkpoint,
            output / f'initialization-rank{accelerator.process_index}.json', settings.initialization)
    model.vj_encoder.requires_grad_(False)
    if settings.gradient_checkpointing:
        if accelerator.num_processes > 1 or args.benchmark_updates:
            model.qwen_vl_interface.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            model.qwen_vl_interface.model.gradient_checkpointing_enable()
    model.qwen_vl_interface.model.config.use_cache = False
    if accelerator.is_main_process:
        (output / 'model_config.json').write_text(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))
    loaded, lr_overrides = learning_rate_groups(report,
        [name for name, param in model.named_parameters() if param.requires_grad],
        settings.get('learning_rate_new_prefixes', []))
    report['lr_group_loaded'] = sorted(loaded)
    report['learning_rate_new_overrides'] = lr_overrides
    (output / f'initialization-rank{accelerator.process_index}.json').write_text(json.dumps(report, indent=2))
    groups = []
    for is_loaded in (True, False):
        params = [param for key, param in model.named_parameters() if param.requires_grad and (key in loaded) == is_loaded]
        if params:
            groups.append({'params': params, 'loaded': is_loaded,
                'base_lr': settings.learning_rate_loaded if is_loaded else settings.learning_rate_new})
    optimizer = torch.optim.AdamW(groups, lr=settings.learning_rate_new,
        betas=(0.9, 0.95), weight_decay=settings.weight_decay)
    assert_optimizer_precision(optimizer, parameter_dtype)
    assert not optimizer.state, 'Warmstart optimizer must start empty'
    runtime = dict(fast_inputs=fast, max_steps=settings.max_steps, rank=accelerator.process_index, local_rank=accelerator.local_process_index,
        world_size=accelerator.num_processes, pid=os.getpid(), host=socket.gethostname(),
        cuda_device=str(accelerator.device),
        device_uuid=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
        batch_size_per_rank=settings.batch_size, gradient_accumulation_steps=settings.gradient_accumulation_steps,
        effective_batch=settings.batch_size*settings.gradient_accumulation_steps*accelerator.num_processes,
        dataloader=loader_kwargs, execution_recipe=execution_recipe, window_coverage=coverage,
        learning_rate_new_overrides=lr_overrides, training_precision=precision,
        optimizer_initial_state_entries=len(optimizer.state), optimizer_reinitialized=True,
        scheduler_reinitialized=True, initial_new_step=0, source_checkpoint_step=report.get('source_checkpoint_step'),
        schedule_step_offset=schedule_offset, schedule_total_steps=schedule_total_steps,
        lr_groups=[dict(loaded=g['loaded'], base_lr=g['base_lr'], parameter_tensors=len(g['params'])) for g in groups])
    (output/f'runtime-rank{accelerator.process_index}.json').write_text(json.dumps(runtime, indent=2))
    if settings.get('warmstart_model') or 'expected_world_size' in settings:
        if accelerator.num_processes != settings.get('expected_world_size', 2):
            raise ValueError('Training world size differs from the configured allocation')
        if runtime['effective_batch'] != settings.get('expected_effective_batch', 80):
            raise ValueError('Training effective batch differs from the configured recipe')
    if fast:
        from .fast_inputs import setup
        prepared=setup(model,dataset,settings.batch_size,accelerator.device)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    if not len(loader):
        raise ValueError('Distributed loader has no complete global batch')
    optimizer.zero_grad()
    step = epoch = 0
    log = output / 'metrics.jsonl'
    model.train()
    benchmark_metrics = []
    limit_updates = args.benchmark_updates or settings.max_steps
    if args.benchmark_updates:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    training_started = last_update = time.monotonic()
    print(json.dumps({'phase': 'training', 'max_steps': settings.max_steps,
                      'gradient_accumulation_steps': settings.gradient_accumulation_steps,
                      'benchmark_updates': args.benchmark_updates}), flush=True)
    while step < limit_updates:
        if hasattr(loader, 'set_epoch'):
            loader.set_epoch(epoch)
        batches=prepared.batches(loader,accelerator.device) if fast else ((ex,{}) for ex in loader)
        for examples,extra in batches:
            with accelerator.accumulate(model):
                schedule_step = schedule_offset + step
                progress = min(schedule_step / max(schedule_total_steps, 1), 1)
                factor = min((schedule_step + 1) / max(settings.warmup_steps, 1), 1) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
                for group in optimizer.param_groups:
                    group['lr'] = group['base_lr'] * factor
                    if group['loaded'] and schedule_step < settings.adapter_warmup_steps:
                        group['lr'] = 0.0
                losses = model(examples=examples,**extra)
                loss = losses['action_loss'] + losses['wm_loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                accelerator.backward(loss)
                if step == 0:
                    assert_optimizer_precision(optimizer, parameter_dtype)
                if accelerator.sync_gradients:
                    gradient_norm = accelerator.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
                    if not torch.isfinite(gradient_norm):
                        raise FloatingPointError('Non-finite training gradient norm')
                optimizer.step()
                if step == 0:
                    assert_optimizer_precision(optimizer, parameter_dtype)
                optimizer.zero_grad()
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                step += 1
                if args.benchmark_updates:
                    torch.cuda.synchronize()
                now = time.monotonic()
                metrics = {'step': step, 'gradient_norm': float(gradient_norm),
                    'update_seconds': now-last_update, 'elapsed_seconds': now-training_started,
                    **{key: accelerator.reduce(value.detach(), reduction='mean').item() for key, value in losses.items()}}
                last_update = now
                if args.benchmark_updates:
                    metrics.update(wall=time.time(),peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                                   peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
                    benchmark_metrics.append(metrics)
                if args.benchmark_updates:
                    from hashlib import sha256
                    sample_order=sha256()
                    for ex in examples:
                        sample_order.update(ex['lang'].encode())
                        sample_order.update(ex['state'].tobytes())
                        sample_order.update(ex['action'].tobytes())
                    metrics['sample_digest']=sample_order.hexdigest()
                metrics.update(rank=accelerator.process_index, world_size=accelerator.num_processes,
                    source_checkpoint_step=report.get('source_checkpoint_step'), new_run_step=step,
                    schedule_step=schedule_offset + step,
                    lr_loaded=next((group['lr'] for group in optimizer.param_groups if group['loaded']), None),
                    lr_new=next((group['lr'] for group in optimizer.param_groups if not group['loaded']), None))
                with (output/f'metrics-rank{accelerator.process_index}.jsonl').open('a') as rank_log:
                    rank_log.write(json.dumps(metrics)+'\n')
                if accelerator.is_main_process:
                    with log.open('a') as handle:
                        handle.write(json.dumps(metrics) + '\n')
                    print(json.dumps(metrics), flush=True)
                if not args.benchmark_updates and (step % settings.save_every == 0 or step == settings.max_steps
                        or (step == 1 and settings.get('save_first_checkpoint', False))):
                    accelerator.wait_for_everyone()
                    state = accelerator.get_state_dict(model)
                    if accelerator.is_main_process:
                        snapshot = save_model_snapshot(state, output, step,
                            keep_recent=settings.get('keep_recent_checkpoints'),
                            milestone_every=settings.get('checkpoint_milestone_every', 1000))
                        with (output/'checkpoints.jsonl').open('a') as handle:
                            handle.write(json.dumps(snapshot) + '\n')
                        print(json.dumps({'phase': 'checkpoint_saved', **snapshot}), flush=True)
                if step >= limit_updates:
                    break
        epoch += 1
    if args.benchmark_updates and accelerator.is_main_process:
        import hashlib
        h=hashlib.sha256()
        for name,tensor in accelerator.unwrap_model(model).named_parameters():
            if tensor.requires_grad:
                h.update(name.encode())
                h.update(memoryview(tensor.detach().cpu().contiguous().numpy()).cast('B'))
        (output/'trainable.sha256').write_text(h.hexdigest())
        measured = benchmark_metrics[args.benchmark_warmup:]
        durations = [row['update_seconds'] for row in measured]
        effective_batch = settings.batch_size * settings.gradient_accumulation_steps * accelerator.num_processes
        result = {'status': 'PASS', 'benchmark_only': True, 'batch_size': settings.batch_size,
            'gradient_checkpointing': bool(settings.gradient_checkpointing), 'kv_cache_enabled': False,
            'gradient_accumulation_steps': settings.gradient_accumulation_steps,
            'effective_batch_size': effective_batch, 'updates': len(benchmark_metrics),
            'warmup_updates': args.benchmark_warmup, 'measured_updates': len(measured),
            'mean_update_seconds': statistics.mean(durations),
            'median_update_seconds': statistics.median(durations),
            'min_update_seconds': min(durations), 'max_update_seconds': max(durations),
            'samples_per_second': effective_batch/statistics.mean(durations),
            'peak_allocated_gib': torch.cuda.max_memory_allocated()/1024**3,
            'peak_reserved_gib': torch.cuda.max_memory_reserved()/1024**3,
            'device_total_gib': torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory/1024**3,
            'metrics': benchmark_metrics}
        (output/'benchmark.json').write_text(json.dumps(result, indent=2))
        print(json.dumps({'phase': 'benchmark_complete', **result}), flush=True)

if __name__ == '__main__':
    main()
