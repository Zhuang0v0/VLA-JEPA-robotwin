"""Score seven tasks using shared accepted-seed lists, never duplicate slots."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .data import HELD_OUT

def summarize(records, accepted_seeds, trials=100):
    grouped = defaultdict(dict)
    for row in records:
        task, seed, episode_seed = row['task'], str(row['seed']), row['episode_seed']
        if task not in HELD_OUT or type(row['success']) is not bool:
            raise ValueError('Unknown task or non-boolean success')
        if episode_seed in grouped[(task, seed)]:
            raise ValueError('Duplicate episode')
        grouped[(task, seed)][episode_seed] = row['success']
    seeds = sorted(accepted_seeds)
    if len(seeds) != 3 or set(grouped) != {(task, seed) for task in HELD_OUT for seed in seeds}:
        raise ValueError('Need exactly 7 tasks x 3 seeds')
    rates = {}
    for task in sorted(HELD_OUT):
        values = []
        for seed in seeds:
            expected = accepted_seeds[seed][task]
            actual = grouped[(task, seed)]
            if len(expected) != trials or len(set(expected)) != trials or set(actual) != set(expected):
                raise ValueError('Incomplete rollouts or seed mismatch')
            values.append(float(np.mean(list(actual.values()))))
        rates[task] = values
    macros = np.array(list(rates.values())).mean(axis=0)
    return {'task_rates_by_seed': rates, 'macro_by_seed': macros.tolist(),
        'macro_mean': float(macros.mean()), 'macro_std_population': float(macros.std(ddof=0)),
        'seed_order': seeds, 'trials_per_task_seed': trials, 'total': len(records)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--records', required=True)
    parser.add_argument('--accepted-seeds', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.records).read_text().splitlines() if line.strip()]
    bank = json.loads(Path(args.accepted_seeds).read_text())
    result = summarize(rows, bank.get('accepted_seeds', bank))
    Path(args.output).write_text(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
