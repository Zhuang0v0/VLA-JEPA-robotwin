"""RoboTwin-only fine-tuning. No human-video loader or upstream trainer side effects."""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from .checkpoint import load_transfer, sha256_file
from .data import EpisodeDataset, collate_examples, fit_statistics, read_preflight
from .runtime import build_model, make_model_config, select_cuda_device

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--preflight-only', action='store_true', help='Validate split/data/stats; no model or GPU required')
    parser.add_argument('--preflight-report', help='Reuse validated statistics and episode lengths for this exact manifest')
    args = parser.parse_args()
    settings = OmegaConf.load(args.config)
    output = Path(settings.output)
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
                               settings.expected_train_tasks, progress=statistics_progress)
        dataset = EpisodeDataset(settings.manifest, stats, settings.video_frames, settings.action_horizon, settings.expected_train_tasks)
        (output / 'preflight.json').write_text(json.dumps({'windows': len(dataset), 'statistics': stats,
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
            settings.video_frames, settings.action_horizon, settings.expected_train_tasks)
        print(json.dumps({'phase': 'preflight_reused', 'windows': cached['windows'],
                          'report_sha256': sha256_file(args.preflight_report)}), flush=True)
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=False)
        stats = cached['statistics'] if cached is not None else fit_statistics(settings.manifest,
            settings.video_frames, settings.action_horizon, settings.expected_train_tasks, progress=statistics_progress)
        (output / 'statistics.json').write_text(json.dumps(stats, indent=2))
        OmegaConf.save(settings, output / 'settings.yaml')
        (output / 'provenance.json').write_text(json.dumps({'manifest_sha256': sha256_file(settings.manifest),
            'upstream': 'ec907778b4af46a45742baf5ebfb2e055560346e',
            'initialization_only': True, 'human_demonstrations': False,
            'preflight_report_sha256': sha256_file(args.preflight_report) if args.preflight_report else None}, indent=2))
    accelerator.wait_for_everyone()
    stats = json.loads((output / 'statistics.json').read_text())
    dataset = EpisodeDataset(settings.manifest, stats, settings.video_frames, settings.action_horizon,
                             settings.expected_train_tasks, episode_lengths=lengths)
    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=True, num_workers=settings.num_workers,
                        collate_fn=collate_examples, drop_last=True)
    if not len(loader):
        raise ValueError('Dataset smaller than one complete batch')
    cfg = make_model_config(settings)
    print(json.dumps({'phase': 'loading_model', 'windows': len(dataset)}), flush=True)
    model = build_model(cfg)
    report = load_transfer(model, settings.pretrained_checkpoint,
        output / f'initialization-rank{accelerator.process_index}.json', settings.initialization)
    model.vj_encoder.requires_grad_(False)
    if settings.gradient_checkpointing:
        model.qwen_vl_interface.model.gradient_checkpointing_enable()
        model.qwen_vl_interface.model.config.use_cache = False
    if accelerator.is_main_process:
        (output / 'model_config.json').write_text(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))
    loaded = set(report['loaded'])
    groups = []
    for is_loaded in (True, False):
        params = [param for key, param in model.named_parameters() if param.requires_grad and (key in loaded) == is_loaded]
        if params:
            groups.append({'params': params, 'loaded': is_loaded,
                'base_lr': settings.learning_rate_loaded if is_loaded else settings.learning_rate_new})
    optimizer = torch.optim.AdamW(groups, lr=settings.learning_rate_new,
        betas=(0.9, 0.95), weight_decay=settings.weight_decay)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    optimizer.zero_grad()
    step = epoch = 0
    log = output / 'metrics.jsonl'
    model.train()
    training_started = last_update = time.monotonic()
    print(json.dumps({'phase': 'training', 'max_steps': settings.max_steps,
                      'gradient_accumulation_steps': settings.gradient_accumulation_steps}), flush=True)
    while step < settings.max_steps:
        if hasattr(loader, 'set_epoch'):
            loader.set_epoch(epoch)
        for examples in loader:
            with accelerator.accumulate(model):
                for group in optimizer.param_groups:
                    progress = min(step / max(settings.max_steps, 1), 1)
                    factor = min((step + 1) / max(settings.warmup_steps, 1), 1) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
                    group['lr'] = group['base_lr'] * factor
                    if group['loaded'] and step < settings.adapter_warmup_steps:
                        group['lr'] = 0.0
                losses = model(examples=examples)
                loss = losses['action_loss'] + losses['wm_loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    gradient_norm = accelerator.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
                    if not torch.isfinite(gradient_norm):
                        raise FloatingPointError('Non-finite training gradient norm')
                optimizer.step()
                optimizer.zero_grad()
            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                step += 1
                now = time.monotonic()
                metrics = {'step': step, 'gradient_norm': float(gradient_norm),
                    'update_seconds': now-last_update, 'elapsed_seconds': now-training_started,
                    **{key: accelerator.reduce(value.detach(), reduction='mean').item() for key, value in losses.items()}}
                last_update = now
                if accelerator.is_main_process:
                    with log.open('a') as handle:
                        handle.write(json.dumps(metrics) + '\n')
                    print(json.dumps(metrics), flush=True)
                if step % settings.save_every == 0 or step == settings.max_steps:
                    accelerator.wait_for_everyone()
                    state = accelerator.get_state_dict(model)
                    if accelerator.is_main_process:
                        torch.save(state, output / f'step-{step}.pt')
                if step >= settings.max_steps:
                    break
        epoch += 1

if __name__ == '__main__':
    main()
