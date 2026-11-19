"""Measure real optimizer updates, then bracket the single-GPU OOM boundary.

Each case uses a fresh process. This script never starts a full training run.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--baseline-config', required=True)
    parser.add_argument('--preflight-report', required=True)
    parser.add_argument('--max-batch', type=int, default=64)
    parser.add_argument('--continue-search', action='store_true', help='Extend a completed search using its existing measurements; never resume training')
    parser.add_argument('--disable-gradient-checkpointing', action='store_true')
    parser.add_argument('--fixed-batch-only', action='store_true', help='Compare divisors of effective batch 8; skip hardware boundary search')
    parser.add_argument('--confirm-capacity-batch', type=int, help='Additionally test a passing capacity batch for 32 updates; does not restart training')
    args = parser.parse_args()
    root = Path(args.run).resolve()
    assert os.environ.get('SLURM_JOB_ID') == '1345825'
    assert os.environ.get('CUDA_VISIBLE_DEVICES'), 'Use the existing allocated GPU'
    assert args.max_batch >= 8
    if args.confirm_capacity_batch is not None:
        assert args.continue_search and args.confirm_capacity_batch > 8
    base = OmegaConf.load(args.baseline_config)
    if args.disable_gradient_checkpointing:
        base.gradient_checkpointing = False
    assert base.batch_size * base.gradient_accumulation_steps == 8
    if args.continue_search:
        summary = json.loads((root/'benchmark_summary.json').read_text())
        assert summary['state'] == 'COMPLETE', 'Only extend an idle completed search'
        assert summary['preflight_report_sha256'] == hashlib.sha256(Path(args.preflight_report).read_bytes()).hexdigest()
        assert summary['paired_sampler_seed'] == int(base.seed)
        assert summary.get('gradient_checkpointing', True) == bool(base.gradient_checkpointing)
        summary.setdefault('search_extensions', []).append({'max_batch': args.max_batch,
            'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'started': datetime.now(timezone.utc).isoformat()})
        summary['state'] = 'RUNNING'
    else:
        (root/'cases').mkdir()
        summary = {'kind': 'single_gpu_real_data_capacity_and_throughput', 'state': 'RUNNING',
        'allocation': os.environ['SLURM_JOB_ID'], 'automatic_training_restart': False,
        'baseline_effective_batch': 8, 'paired_sampler_seed': int(base.seed),
        'gradient_checkpointing': bool(base.gradient_checkpointing),
        'capacity_search_performed': not args.fixed_batch_only,
        'source': json.loads((root/'code/DEPLOYED_REVISION.json').read_text()),
        'preflight_report_sha256': hashlib.sha256(Path(args.preflight_report).read_bytes()).hexdigest(),
        'cases': []}

    def save():
        summary['updated'] = datetime.now(timezone.utc).isoformat()
        temporary = root/'summary.tmp'
        temporary.write_text(json.dumps(summary, indent=2))
        temporary.replace(root/'benchmark_summary.json')

    def query():
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
        rows = result.stdout.strip().splitlines()
        assert len(rows) == 1, rows
        memory, utilization = (float(x.strip()) for x in rows[0].split(','))
        return memory, utilization

    # Pair the representative input stream across batch/accumulation settings.
    # Warm input I/O once; timings still include per-update loading/processing.
    summary['phase'] = 'warming_real_input_stream'
    save()
    import torch
    from torch.utils.data import DataLoader
    from robotwin_adapt.data import EpisodeDataset, read_preflight, collate_examples
    report, lengths = read_preflight(args.preflight_report, base.manifest,
        base.video_frames, base.action_horizon, base.expected_train_tasks)
    dataset = EpisodeDataset(base.manifest, report['statistics'], base.video_frames,
        base.action_horizon, base.expected_train_tasks, episode_lengths=lengths)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(base.seed), collate_fn=collate_examples)
    if not args.continue_search:
        for index, _ in enumerate(loader):
            if index >= 95:
                break
    del loader, dataset

    def trial(batch, accumulation, tag=None, updates=7, warmup=2, capacity_only=False):
        tag = tag or f'b{batch}_a{accumulation}'
        if args.continue_search:
            previous = [row for row in summary['cases'] if row['case'] == tag]
            if previous:
                row = previous[0]
                assert row['batch_size'] == batch and row['gradient_accumulation_steps'] == accumulation
                assert row['status'] in ('PASS', 'OOM')
                if row['status'] == 'PASS':
                    assert row['updates'] == updates and row['warmup_updates'] == warmup
                return row
        case = root/'cases'/tag
        settings = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        settings.output = str(case)
        settings.batch_size = batch
        settings.gradient_accumulation_steps = accumulation
        # Exercise the pretrained parameter group as well as the new interfaces.
        settings.adapter_warmup_steps = 1
        config = root/'cases'/(tag+'.yaml')
        OmegaConf.save(settings, config)
        summary.update(phase='testing', current_case=tag)
        save()
        for _ in range(20):
            if query()[0] < 1024:
                break
            time.sleep(.5)
        else:
            raise RuntimeError('GPU memory did not clear after the previous case')
        started = time.monotonic()
        peak_mib = 0
        utilization = []
        command = [sys.executable, '-u', '-m', 'robotwin_adapt.train', '--config', str(config),
            '--preflight-report', args.preflight_report, '--benchmark-updates', str(updates),
            '--benchmark-warmup', str(warmup)]
        with (root/'cases'/(tag+'.log')).open('x') as log, (root/'cases'/(tag+'-gpu.csv')).open('x') as gpu_log:
            gpu_log.write('seconds,memory_mib,utilization_percent\n')
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                memory, used = query()
                peak_mib = max(peak_mib, memory)
                utilization.append(used)
                gpu_log.write(f'{time.monotonic()-started:.3f},{memory},{used}\n')
                gpu_log.flush()
                if time.monotonic()-started > 900:
                    process.terminate()
                    process.wait(timeout=30)
                    raise RuntimeError(f'{tag} exceeded the bounded benchmark time')
                time.sleep(.5)
            returncode = process.wait()
        row = {'case': tag, 'batch_size': batch, 'gradient_accumulation_steps': accumulation,
            'effective_batch_size': batch*accumulation, 'capacity_only': capacity_only,
            'exit_code': returncode, 'wall_seconds': time.monotonic()-started,
            'sampled_peak_device_gib': peak_mib/1024,
            'sampled_mean_device_utilization_percent': statistics.mean(utilization) if utilization else None}
        if returncode == 0:
            result = json.loads((case/'benchmark.json').read_text())
            assert result['status'] == 'PASS' and result['updates'] == updates
            assert math.isfinite(result['mean_update_seconds'])
            row.update(result)
        else:
            tail = (root/'cases'/(tag+'.log')).read_text(errors='replace')[-12000:]
            row.update(status='OOM' if 'out of memory' in tail.lower() and 'cuda' in tail.lower() else 'ERROR', error_tail=tail)
        summary['cases'].append(row)
        save()
        print(json.dumps({'case': tag, 'status': row['status'], 'batch_size': batch,
            'peak_device_gib': row['sampled_peak_device_gib'],
            'peak_reserved_gib': row.get('peak_reserved_gib'),
            'seconds_per_update': row.get('mean_update_seconds')}), flush=True)
        if row['status'] == 'ERROR':
            raise RuntimeError(f'{tag} failed for a reason other than CUDA OOM')
        return row

    try:
        low, high = 0, None
        for batch in (1, 2, 4, 8):
            row = trial(batch, 8//batch)
            if row['status'] == 'OOM':
                high = batch
                break
            low = batch
        if not low:
            raise RuntimeError('Baseline batch 1 failed')
        if high is None and not args.fixed_batch_only:
            batch = 16
            while batch <= args.max_batch:
                row = trial(batch, 1, updates=3, warmup=1, capacity_only=True)
                if row['status'] == 'OOM':
                    high = batch
                    break
                low = batch
                batch *= 2
        while not args.fixed_batch_only and high is not None and high-low > 1:
            batch = (low+high)//2
            row = trial(batch, 1, updates=3, warmup=1, capacity_only=True)
            if row['status'] == 'OOM':
                high = batch
            else:
                low = batch
        summary.update(largest_passing_batch=low, smallest_oom_batch=high,
                       upper_boundary_proven=high is not None)
        comparable = [row for row in summary['cases'] if row['status'] == 'PASS'
                      and row['effective_batch_size'] == 8 and not row['capacity_only']]
        safe = [row for row in comparable if max(row['peak_reserved_gib'],row['sampled_peak_device_gib']) <= .9*row['device_total_gib']]
        best = min(safe or comparable, key=lambda row: row['mean_update_seconds'])
        confirmation = trial(best['batch_size'], best['gradient_accumulation_steps'],
            tag=f"confirm_b{best['batch_size']}_a{best['gradient_accumulation_steps']}", updates=32, warmup=4)
        assert confirmation['status'] == 'PASS'
        if args.confirm_capacity_batch is not None:
            batch = args.confirm_capacity_batch
            assert any(row['status'] == 'PASS' and row['batch_size'] == batch
                       and row['capacity_only'] for row in summary['cases']), 'Confirm a previously passing batch'
            capacity_confirmation = trial(batch, 1, tag=f'confirm_capacity_b{batch}',
                updates=32, warmup=4, capacity_only=True)
            summary['capacity_confirmation'] = {'case': capacity_confirmation['case'],
                'status': capacity_confirmation['status'], 'batch_size': batch,
                'requested_updates': 32}
        summary.update(state='COMPLETE', phase='complete',
            recommended_fixed_batch_configuration={'batch_size': best['batch_size'],
                'gradient_accumulation_steps': best['gradient_accumulation_steps'],
                'effective_batch_size': 8, 'confirmation_case': confirmation['case']})
        save()
        print(json.dumps({'state': 'COMPLETE', 'recommended': summary['recommended_fixed_batch_configuration'],
                          'largest_passing_batch': low, 'smallest_oom_batch': high}), flush=True)
    except Exception:
        summary.update(state='FAILED')
        save()
        raise


if __name__ == '__main__':
    main()
