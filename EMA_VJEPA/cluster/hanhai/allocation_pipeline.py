"""Run validation and training sequentially inside an existing Slurm allocation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import shutil
import sys
import traceback


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--control-receipt', required=True)
    parser.add_argument('--gpu-receipt', required=True)
    parser.add_argument('--preflight-source', help='Already completed, manifest-bound preflight report')
    args = parser.parse_args()
    run = Path(args.run).resolve()
    code = run/'code'
    os.chdir(code)
    assert os.environ.get('SLURM_JOB_ID') == args.job_id, 'Use a step of the authorized allocation'
    assert os.environ.get('CUDA_VISIBLE_DEVICES'), 'Slurm must expose the allocated GPU'
    manifest = json.loads(Path(args.manifest).read_text())
    control = json.loads(Path(args.control_receipt).read_text())
    gpu = json.loads(Path(args.gpu_receipt).read_text())
    assert manifest['contract']['alignment_verified'] is True
    assert manifest['contract']['control_replay_verified'] is True
    assert manifest['validation']['control_receipt_sha256'] == digest(args.control_receipt)
    assert control['success'] is True and control['scope'] == 'fresh_expert_native_vs_relative_roundtrip'
    assert {row['task'] for row in control['results']} == {'click_bell', 'press_stapler'}
    for row in control['results']:
        assert set(row['replays']) == {'native', 'relative_roundtrip'}
        assert all(value['success'] is True for value in row['replays'].values())
    assert gpu['kind'] == 'synthetic_full_model_gpu_check'
    provenance = {'allocation': args.job_id, 'host': socket.gethostname(),
        'manifest_sha256': digest(args.manifest), 'control_receipt_sha256': digest(args.control_receipt),
        'gpu_receipt_sha256': digest(args.gpu_receipt),
        'source': json.loads((code/'DEPLOYED_REVISION.json').read_text())}
    (run/'execution_provenance.json').write_text(json.dumps(provenance, indent=2))
    status = dict(provenance, pid=os.getpid(), stages={})

    def save_status(state, stage):
        status.update(state=state, stage=stage, updated=datetime.now(timezone.utc).isoformat())
        temporary = run/'status.tmp'
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(run/'status.json')
        print(json.dumps({'state': state, 'stage': stage}), flush=True)

    def execute(stage, command):
        status['stages'][stage] = {'started': datetime.now(timezone.utc).isoformat(), 'command': command}
        save_status('RUNNING', stage)
        with (run/(stage+'.log')).open('x') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        status['stages'][stage].update(exit_code=result.returncode, ended=datetime.now(timezone.utc).isoformat())
        if result.returncode:
            raise RuntimeError(f'{stage} failed with exit code {result.returncode}; inspect {stage}.log')

    stage = 'checks'
    try:
        execute(stage, [sys.executable, '-u', '-m', 'unittest', 'discover', '-s', 'tests', '-v'])
        stage = 'preflight'
        if args.preflight_source:
            from robotwin_adapt.data import read_preflight
            read_preflight(args.preflight_source, args.manifest)
            (run/'preflight').mkdir()
            shutil.copyfile(args.preflight_source, run/'preflight/preflight.json')
            status['stages'][stage] = {'exit_code': 0, 'reused_from': args.preflight_source,
                'report_sha256': digest(args.preflight_source)}
            save_status('RUNNING', 'preflight_reused')
        else:
            execute(stage, [sys.executable, '-u', '-m', 'robotwin_adapt.train',
                           '--config', str(run/'preflight.yaml'), '--preflight-only'])
        preflight = json.loads((run/'preflight/preflight.json').read_text())
        assert preflight['windows'] > 0 and len(preflight['statistics']['tasks']) == 43
        for name in ('state', 'action'):
            stats = preflight['statistics'][name]
            assert stats['count'] > 0 and all(math.isfinite(x) for x in stats['mean'])
            assert all(math.isfinite(x) and x > 0 for x in stats['std'])
        stage = 'smoke'
        execute(stage, [sys.executable, '-u', '-m', 'robotwin_adapt.train', '--config', str(run/'smoke.yaml'),
                       '--preflight-report', str(run/'preflight/preflight.json')])
        metrics = [json.loads(line) for line in (run/'smoke/metrics.jsonl').read_text().splitlines()]
        assert [row['step'] for row in metrics] == [1, 2]
        assert all(math.isfinite(row[key]) for row in metrics for key in ('action_loss', 'wm_loss', 'gradient_norm'))
        assert (run/'smoke/step-2.pt').is_file()
        stage = 'full'
        execute(stage, [sys.executable, '-u', '-m', 'robotwin_adapt.train', '--config', str(run/'full.yaml'),
                       '--preflight-report', str(run/'preflight/preflight.json')])
        assert (run/'full/step-30000.pt').is_file()
        save_status('COMPLETE', stage)
    except Exception:
        status['error'] = traceback.format_exc()
        save_status('FAILED', stage)
        raise


if __name__ == '__main__':
    main()
