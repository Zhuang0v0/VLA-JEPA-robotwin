"""Compare complete rollout pairs from the same seed bank. Positive delta favors JEPA."""
import argparse
import json
from pathlib import Path
from .checkpoint import sha256_file
from .data import HELD_OUT


def read_run(path, variant, bank, expected):
    meta = json.loads(path.with_suffix('.provenance.json').read_text())
    if (meta['variant'] != variant or meta['execute_steps'] != 32
            or meta['seed_bank_sha256'] != sha256_file(bank)):
        raise ValueError(f'Incorrect variant, K or bank for {path}')
    scores = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row['task'], row['seed'], row['episode_seed'])
        if (key in scores or key not in expected or row['instruction'] != expected[key]
                or type(row['success']) is not bool):
            raise ValueError(f'Invalid or duplicate scene {key}')
        scores[key] = row['success']
    if scores.keys() != expected.keys():
        raise ValueError(f'Incomplete rollout in {path}')
    return meta, scores


def compare(bank, legacy, action_only):
    data = json.loads(bank.read_text())
    expected = {(task, int(group), scene): data['instructions'][group][task][str(scene)]
                for group, tasks in data['accepted_seeds'].items()
                for task, scenes in tasks.items() for scene in scenes}
    if not expected or len(expected) != sum(len(s) for t in data['accepted_seeds'].values() for s in t.values()):
        raise ValueError('Empty or duplicate seed bank')
    a, left = read_run(legacy, 'legacy', bank, expected)
    b, right = read_run(action_only, 'action_only', bank, expected)
    for field in ('protocol', 'condition', 'statistics_content_sha256', 'checkpoint_step'):
        if a[field] != b[field]:
            raise ValueError(f'Different {field}')
    if a['checkpoint_sha256'] == b['checkpoint_sha256']:
        raise ValueError('Same checkpoint on both sides')

    def summarize(keys):
        n = len(keys)
        l, r = sum(left[k] for k in keys), sum(right[k] for k in keys)
        return dict(episodes=n, legacy_pct=100*l/n, action_only_pct=100*r/n,
                    jepa_gain_pp=100*(l-r)/n,
                    legacy_only_wins=sum(left[k] and not right[k] for k in keys),
                    action_only_wins=sum(right[k] and not left[k] for k in keys))

    groups = {'overall': list(expected)}
    tasks = {}
    for key in expected:
        groups.setdefault('held_out' if key[0] in HELD_OUT else 'seen', []).append(key)
        tasks.setdefault(key[0], []).append(key)
    return dict(groups={k: summarize(v) for k, v in groups.items()},
                tasks={k: summarize(v) for k, v in sorted(tasks.items())})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'legacy', 'action_only'):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
