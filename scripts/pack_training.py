"""Check the default 60k run and create an offline handoff. No network access."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile

import yaml


def check(run):
    def load(name):
        return json.loads((run / name).read_bytes())

    settings = yaml.safe_load((run / 'settings.yaml').read_bytes())
    for key, expected in dict(max_steps=60000, schedule_total_steps=60000, seed=42,
                              objective='action_only', batch_size=16, initialization='partial',
                              expected_world_size=8, expected_effective_batch=128,
                              action_horizon=50, execute_steps=32).items():
        if settings[key] != expected:
            raise ValueError(f'Unexpected {key}: {settings[key]}')
    stats = load('statistics.json')
    if stats['state']['count'] != 448611 or stats['action']['count'] != 448611 * 50:
        raise ValueError('Wrong sample counts')
    if load('model_config.json')['framework']['name'] != 'LegacyVLAOnly':
        raise ValueError('Wrong model')
    if load('provenance.json')['manifest_sha256'] not in {
        '2f6d174d02da57ebdf43ea1e74d432f02acfa630e4889a8bf0b92f6849b34292',
        '91e05f1df2cbe95d53e73481c52ebaee1276a36479b7a6b38b863d6ebabf7f71',
    }:
        raise ValueError('Unknown training split')
    files = ['step-60000.pt', 'model_config.json', 'statistics.json', 'settings.yaml',
             'provenance.json', 'metrics.jsonl', 'checkpoints.jsonl']
    for rank in range(8):
        runtime = f'runtime-rank{rank}.json'
        init = f'initialization-rank{rank}.json'
        files.extend([runtime, init])
        if load(runtime)['effective_batch'] != 128 or load(init)['source_sha256'] != (
                'fd929c79d9bbd0bda56c0b952c7acb470d93c6241a519013fe5248c3f3ea5fab'):
            raise ValueError(f'Bad initialization or batch on rank {rank}')
        with (run / f'metrics-rank{rank}.jsonl').open() as stream:
            count = 0
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                if (row['step'] != count or row['rank'] != rank or row['world_size'] != 8
                        or not math.isfinite(row['action_loss']) or 'wm_loss' in row):
                    raise ValueError(f'Invalid metrics: rank {rank}, line {count}')
            if count != 60000:
                raise ValueError(f'Incomplete rank {rank}: {count}/60000')
    last = json.loads((run / 'checkpoints.jsonl').read_text().splitlines()[-1])
    if last['step'] != 60000 or last['bytes'] != (run / files[0]).stat().st_size or last['bytes'] <= 0:
        raise ValueError('Final weight missing or size mismatch')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    files = check(run)
    dest = run.parent / 'vla-only-60k.tar'
    files += ['git-commit.txt', 'pip-freeze.txt', 'train_manifest.json']
    for name in files:
        if not (run / name).is_file() or (run / name).is_symlink():
            raise ValueError(f'Missing or linked file: {name}')
    if hashlib.sha256((run / 'train_manifest.json').read_bytes()).hexdigest() != json.loads(
            (run / 'provenance.json').read_bytes())['manifest_sha256']:
        raise ValueError('Wrong manifest for this run')
    with tarfile.open(dest, 'x', dereference=True) as tar:
        for name in files:
            tar.add(run / name, arcname='seed42/' + name, recursive=False)
    h = hashlib.sha256()
    with dest.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    checksum = dest.with_suffix('.tar.sha256')
    checksum.write_text(f'{h.hexdigest()}  {dest.name}\n')
    print('Verified training receipts. Share privately:', dest, checksum)


if __name__ == '__main__':
    main()
