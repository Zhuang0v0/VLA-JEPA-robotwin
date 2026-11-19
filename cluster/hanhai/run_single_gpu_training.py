"""Start a fresh single-GPU run with model snapshots; no resume support."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    assert os.environ.get('SLURM_JOB_ID') == '1345825'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')
    source = json.loads((run/'code/DEPLOYED_REVISION.json').read_text())
    state = {'allocation': '1345825', 'host': socket.gethostname(), 'source': source,
        'initialization': 'fresh_pretrained_partial', 'full_resume': False,
        'output': str(run/'full'), 'stages': {}}

    def publish(status, stage):
        state.update(state=status, stage=stage, updated=datetime.now(timezone.utc).isoformat())
        temporary = run/'status.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(run/'status.json')

    for stage, command in (
        ('checks', [sys.executable, '-u', '-m', 'unittest', 'discover', '-s', 'tests', '-v']),
        ('full', [sys.executable, '-u', '-m', 'robotwin_adapt.train', '--config', str(run/'full.yaml'),
                  '--preflight-report', str(run/'verified_preflight.json')]),
    ):
        with (run/(stage+'.log')).open('x') as handle:
            child = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
            state['stages'][stage] = {'pid': child.pid, 'command': command,
                'started': datetime.now(timezone.utc).isoformat()}
            publish('RUNNING', stage)
            result = child.wait()
        state['stages'][stage].update(exit_code=result, ended=datetime.now(timezone.utc).isoformat())
        if result:
            publish('FAILED', stage)
            raise SystemExit(result)
    publish('COMPLETE', 'full')


if __name__ == '__main__':
    main()
