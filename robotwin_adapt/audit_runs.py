"""Check real H50 run receipts before interpreting an action-only comparison."""
import argparse
import json
from pathlib import Path
import yaml

WORLD = ('vj_encoder.', 'vj_predictor.')


def require(ok, label):
    if not ok:
        raise ValueError(f'Unmatched training evidence: {label}')


def check_settings(a, b):
    a, b = dict(a), dict(b)
    require(a.pop('world_context') == 'legacy' and a.pop('wm_loss_weight') == 0.1
            and a.pop('world_action_token_count') == 28, 'legacy control')
    a.pop('vjepa_path')
    require(b.pop('objective') == 'action_only', 'treatment')
    require(a.pop('output') != b.pop('output'), 'independent outputs')
    for key in ('manifest', 'pretrained_checkpoint', 'qwen_path'):
        require(Path(a.pop(key)).name == Path(b.pop(key)).name, key)
    require(a['initialization'] == 'partial' and not a.get('warmstart_model')
            and a['schedule_step_offset'] == 0, 'fresh Pretrain')
    for key in sorted(set(a) | set(b)):
        require(key in a and key in b and a[key] == b[key], key)


def audit(legacy, action_only):
    runs = (legacy, action_only)

    def pair(file):
        return [json.loads((root / file).read_text(encoding='utf-8')) for root in runs]

    a, b = [yaml.safe_load((root / 'settings.yaml').read_text(encoding='utf-8')) for root in runs]
    check_settings(a, b)
    left, right = pair('provenance.json')
    require(left['manifest_sha256'] == right['manifest_sha256'], 'manifest SHA-256')
    stats, other = pair('statistics.json')
    require(stats == other, 'normalization and split')
    f, g = [cfg['framework'] for cfg in pair('model_config.json')]
    require(f['action_model'] == g['action_model'] and f['vj2_model']['context_mode'] == 'legacy'
            and g['name'] == 'LegacyVLAOnly', 'model')
    src = None
    for rank in range(a['expected_world_size']):
        x, y = pair(f'initialization-rank{rank}.json')
        src = src or x['source_sha256']
        require(x['source_sha256'] == y['source_sha256'] == src, f'Pretrain SHA-256 rank {rank}')
        for key in ('loaded', 'reset', 'lr_group_loaded', 'learning_rate_new_overrides'):
            require({k for k in x[key] if not k.startswith(WORLD)} == set(y[key]), f'{key} rank {rank}')
        x, y = pair(f'runtime-rank{rank}.json')
        for r in (x, y):
            require(r['rank'] == rank and r['world_size'] == a['expected_world_size']
                    and r['effective_batch'] == a['expected_effective_batch']
                    and r['optimizer_initial_state_entries'] == 0 and r['source_checkpoint_step'] is None,
                    f'fresh run rank {rank}')
        for key in ('batch_size_per_rank', 'gradient_accumulation_steps', 'dataloader',
                    'window_coverage', 'schedule_step_offset', 'schedule_total_steps'):
            require(x[key] == y[key], f'{key} rank {rank}')
        for key in ('trainable_parameter_dtype', 'forward_autocast'):
            require(x['training_precision'][key] == y['training_precision'][key], key)
        require([(v['loaded'], v['base_lr']) for v in x['lr_groups']] ==
                [(v['loaded'], v['base_lr']) for v in y['lr_groups']], 'optimizer groups')
    return dict(matched_training_receipts=True, pretrain_sha256=src,
                manifest_sha256=left['manifest_sha256'], ranks=a['expected_world_size'],
                scheduled_updates=a['max_steps'], effective_batch=a['expected_effective_batch'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('legacy', type=Path)
    parser.add_argument('action_only', type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
