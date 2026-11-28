"""Prepare or run an isolated H50/K32 experiment inside an existing allocation.

Preparation never submits Slurm jobs or starts training. GPU stages require an
explicit --execute and a Slurm GPU step; existing H7 training/evaluation is untouched.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import yaml

SERVER_ROOT = Path('/home/dengjjgroup/zhuangxy/vlajepa_context_scaling')
PROJECT = Path(__file__).resolve().parents[2]
STAGES = ('preflight', 'benchmark-single', 'benchmark', 'smoke', 'train')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def load_settings(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def recipe(template, root, output, batch_size=4, accumulation=5):
    value = load_settings(template)
    if batch_size < 1 or accumulation < 1 or batch_size * accumulation * 4 != 80:
        raise ValueError('Require per-rank batch × accumulation × four GPUs = 80')
    value.update(manifest=str(root / 'data/robotwin_eef/train_manifest.json'), output=str(output),
                 pretrained_checkpoint=str(root / 'models/VLA-JEPA/Pretrain/checkpoints/VLA-JEPA-pretrain.pt'),
                 qwen_path=str(root / 'models/Qwen3-VL-2B-Instruct'),
                 vjepa_path=str(root / 'models/vjepa2-vitl-fpc64-256'),
                 batch_size=batch_size, gradient_accumulation_steps=accumulation)
    if (value['action_horizon'], value['video_frames'], value['world_action_token_count'],
            value['execute_steps']) != (50, 8, 28, 32):
        raise ValueError('The dedicated recipe requires H50, video8, vocabulary28, K32')
    if (value.get('tail_padding') != 'repeat_last'
            or value.get('padding_supervision') != 'repeat_last_hold_target'):
        raise ValueError('The H50 recipe requires explicit repeat-last terminal hold targets')
    if value.get('warmstart_model') or value['initialization'] != 'partial':
        raise ValueError('This experiment starts from VLA-JEPA Pretrain, not an H7 RoboTwin warmstart')
    return value


def prepare(work, root, source=PROJECT, template=None, batch_size=4, accumulation=5):
    work, root, source = Path(work).resolve(), Path(root).resolve(), Path(source).resolve()
    if work == source or source in work.parents:
        raise ValueError('Experiment output must live outside the source repository')
    template = template or source / 'configs/robotwin_h50_exec32.yaml'
    base = recipe(template, root, work / 'full', batch_size, accumulation)
    work.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, work / 'code', ignore=shutil.ignore_patterns(
        '.git', '__pycache__', '*.pyc', '.venv', 'artifacts', 'outputs', 'checkpoints', '*.pt', '*.safetensors'))
    config_files = {}
    for stage in STAGES:
        value = dict(base, output=str(work / stage))
        if stage == 'train':
            value['output'] = str(work / 'full')
        elif stage == 'smoke':
            value.update(max_steps=10, save_every=10)
        elif stage == 'benchmark-single':
            value.update(gradient_accumulation_steps=1, expected_world_size=1,
                         expected_effective_batch=batch_size)
        path = work / (stage + '.yaml')
        path.write_text(yaml.safe_dump(value, sort_keys=False), encoding='utf-8')
        config_files[stage] = dict(path=str(path), sha256=sha256(path))
    inventory = {str(p.relative_to(work / 'code')): sha256(p) for p in sorted((work / 'code').rglob('*.py'))}
    document = dict(kind='h50_exec32_preparation', prepared=datetime.now(timezone.utc).isoformat(),
                    workspace=str(root), work=str(work), source=str(source), code_sha256=inventory,
                    configs=config_files, predicted_horizon=50, execute_steps=32,
                    wm_video_frames=8, world_action_token_count=28,
                    effective_batch=80, initialization='VLA-JEPA Pretrain partial', full_resume=False,
                    memory_configuration_measured=False, launched=False)
    save_json(work / 'experiment.json', document)
    return document


def stage_command(work, stage, python):
    work = Path(work)
    module = ['-m', 'robotwin_adapt.train', '--config', str(work / (stage + '.yaml'))]
    if stage == 'preflight':
        return [str(python), '-u', *module, '--preflight-only']
    module += ['--preflight-report', str(work / 'preflight/preflight.json')]
    if stage.startswith('benchmark'):
        module += ['--benchmark-updates', '8', '--benchmark-warmup', '2']
    if stage == 'benchmark-single':
        return [str(python), '-u', *module]
    return [str(python), '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
            '--nproc_per_node=4', *module]


def validate_preparation(work):
    work = Path(work)
    document = json.loads((work / 'experiment.json').read_text(encoding='utf-8'))
    for stage, row in document['configs'].items():
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Prepared configuration changed: ' + stage)
    for name, digest in document['code_sha256'].items():
        if sha256(work / 'code' / name) != digest:
            raise ValueError('Prepared source changed: ' + name)
    return document


def completed_stage(work, stage):
    path = Path(work) / (stage + '.receipt.json')
    return path.is_file() and json.loads(path.read_text(encoding='utf-8')).get('exit_code') == 0


def verify_allocation(path, expected_count):
    if path is None:
        raise RuntimeError('GPU execution requires an explicit --allocation-record JSON')
    allocation = json.loads(Path(path).read_text(encoding='utf-8'))
    step = os.environ.get('SLURM_STEP_ID', '')
    if (os.environ.get('SLURM_JOB_ID') != str(allocation['job']) or not step.isdigit()
            or socket.gethostname().split('.')[0] != allocation['node']):
        raise RuntimeError('Use a numeric srun step on the explicitly selected allocation/node')
    import torch
    visible = ['GPU-' + str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-')
               for i in range(torch.cuda.device_count())]
    allowed = allocation['gpu_uuids']
    if len(allowed) != 4 or len(set(allowed)) != 4 or len(visible) != expected_count or not set(visible) <= set(allowed):
        raise RuntimeError('Visible GPU UUIDs differ from the selected same-node four-GPU allocation')
    for device in visible:
        actual = subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=uuid',
                                          '--format=csv,noheader'], text=True).strip()
        if actual != device:
            raise RuntimeError('NVML/CUDA GPU UUID mismatch')
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                        '--format=csv,noheader,nounits'], text=True)
    for row in processes.splitlines():
        if any(device in row for device in visible) and row.split(',')[0].strip() != str(os.getpid()):
            raise RuntimeError('An explicitly selected GPU has another compute process; do not interrupt or share it')
    return dict(allocation, slurm_step=step, visible_gpu_uuids=visible,
                allocation_record_sha256=sha256(path))


def run_stage(work, stage, python, execute=False, allocation_record=None):
    work = Path(work).resolve()
    document = validate_preparation(work)
    command = stage_command(work, stage, python)
    if not execute:
        return dict(stage=stage, launched=False, command=command,
                    cwd=str(work / 'code'), requires_existing_slurm_gpu_step=stage != 'preflight')
    if stage != 'preflight':
        expected = 1 if stage == 'benchmark-single' else 4
        allocation = verify_allocation(allocation_record, expected)
        if not completed_stage(work, 'preflight'):
            raise RuntimeError('A fresh H50 preflight must complete first')
        # Do not inherit H7 preflight statistics; this validates H50 and the manifest hash.
        sys.path.insert(0, str(work / 'code'))
        from robotwin_adapt.data import read_preflight
        settings = load_settings(work / (stage + '.yaml'))
        read_preflight(work / 'preflight/preflight.json', settings['manifest'], 8, 50, 43,
                       tail_padding=settings['tail_padding'])
    if stage == 'train' and not all(completed_stage(work, s) for s in ('benchmark', 'smoke')):
        raise RuntimeError('Four-GPU benchmark and ten-update smoke must pass before full training')
    log = work / (stage + '.log')
    if log.exists():
        raise FileExistsError('Existing stage log is preserved; prepare another independent experiment')
    environment = dict(os.environ, PYTHONPATH=str(work / 'code'), PYTHONUNBUFFERED='1',
                       PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1')
    started = datetime.now(timezone.utc).isoformat()
    with log.open('x', encoding='utf-8') as output:
        result = subprocess.run(command, cwd=work / 'code', env=environment,
                                stdout=output, stderr=subprocess.STDOUT)
    receipt = dict(stage=stage, command=command, started=started,
                   ended=datetime.now(timezone.utc).isoformat(), exit_code=result.returncode,
                   config_sha256=document['configs'][stage]['sha256'], log=str(log),
                   allocation=os.environ.get('SLURM_JOB_ID'))
    if stage != 'preflight':
        receipt['gpu_binding'] = allocation
    if result.returncode == 0 and stage.startswith('benchmark'):
        report = json.loads((work / stage / 'benchmark.json').read_text(encoding='utf-8'))
        if report['status'] != 'PASS' or not math.isfinite(report['mean_update_seconds']):
            raise RuntimeError('GPU benchmark did not produce a finite PASS result')
        receipt['benchmark'] = {key: report[key] for key in ('mean_update_seconds', 'peak_allocated_gib',
                               'peak_reserved_gib', 'device_total_gib', 'effective_batch_size')}
    if result.returncode == 0 and stage == 'smoke':
        metrics = [json.loads(s) for s in (work / 'smoke/metrics.jsonl').read_text().splitlines()]
        if ([r['step'] for r in metrics] != list(range(1, 11))
                or any(not math.isfinite(r[k]) for r in metrics for k in ('action_loss', 'wm_loss', 'gradient_norm'))
                or not (work / 'smoke/step-10.pt').is_file()):
            raise RuntimeError('The ten-update smoke did not finish with finite loss/gradients and a checkpoint')
        receipt['validated_updates'] = 10
    save_json(work / (stage + '.receipt.json'), receipt)
    if result.returncode:
        raise RuntimeError(f'{stage} exited {result.returncode}; inspect {log}')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *STAGES))
    parser.add_argument('--root', type=Path, default=SERVER_ROOT)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--source', type=Path, default=PROJECT)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--accumulation', type=int, default=5)
    parser.add_argument('--execute', action='store_true', help='Execute this stage; otherwise print its command only')
    parser.add_argument('--allocation-record', type=Path,
                        help='GPU stages require explicit JSON job/node/four allocated GPU UUIDs')
    args = parser.parse_args()
    work = args.work or args.root / 'robotwin_training/h50_exec32_pretrain30000_tailpad_fp32'
    python = args.python or args.root / 'eval/envs/model/bin/python'
    if args.stage == 'prepare':
        result = prepare(work, args.root, args.source, batch_size=args.batch_size,
                         accumulation=args.accumulation)
    else:
        result = run_stage(work, args.stage, python, args.execute, args.allocation_record)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
