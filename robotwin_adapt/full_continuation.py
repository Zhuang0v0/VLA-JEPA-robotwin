"""Strict one-time state migration from the verified H50 400-step pilot.

Only runtime duration and checkpoint/validation cadence may change. This file
does not load weights, rewrite checkpoints, advance a sampler, or draw RNG.
The caller must use the parent's original bindings in load_full_checkpoint,
then call validate_resume_proof before building any prefetched batches.
"""
import hashlib
import json
import re


PARENT_TRAINER_SHA256 = 'eb0f9c20c8e152405879bf059289f1edb963cdc76583da7de8f7bbeab6198c49'
TRAINER = 'robotwin_adapt/stage_a_train.py'
ADDED_CODE = frozenset(('robotwin_adapt/full_continuation.py', 'robotwin_adapt/full_retention.py'))
CONFIG_CHANGES = {
    'max_steps': (500, 30000),
    'stage_optimizer_limit': (500, 30000),
    'stage_name': ('A', 'full30000'),
    'save_every': (100, 1000),
    'validation_every': (100, 500),
}
CONFIG_ADDITIONS = {
    'milestone_steps': [10000, 20000, 25000, 30000],
    'keep_full_checkpoints': 2,
}
_SHA256 = re.compile(r'[0-9a-f]{64}\Z')


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same(left, right):
    # Preserve type distinctions such as False/0 that ordinary == would accept.
    return _canonical(left) == _canonical(right)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _code_map(value, label):
    _require(type(value) is dict and bool(value), label + ' must be a nonempty source map')
    for name, digest in value.items():
        _require(type(name) is str and name.endswith('.py') and not name.startswith('/')
                 and '..' not in name.split('/'), label + ' contains an invalid source name')
        _require(type(digest) is str and bool(_SHA256.fullmatch(digest)), label + ' contains an invalid SHA256')


def validate_parent_transition(parent_bindings, new_bindings, *, expected_new_code):
    """Validate an allowlisted transition; expected_new_code is deployment-pinned.

    expected_new_code must come from the separately frozen deployment manifest,
    not be derived from new_bindings. All unchanged source files, model/data
    fingerprints, LR recipe, precision, topology and determinism stay identical.
    """
    _require(type(parent_bindings) is dict and type(new_bindings) is dict, 'Bindings must be dictionaries')
    _require(set(parent_bindings) == set(new_bindings), 'Top-level binding keys changed')
    _require(parent_bindings.get('diagnostic') is False and new_bindings.get('diagnostic') is False,
             'Only the real formal pilot can initialize full training')
    _require(type(parent_bindings.get('world_size')) is int and parent_bindings['world_size'] == 8,
             'Parent must be eight-rank DDP')
    for key in set(parent_bindings) - {'config', 'code'}:
        _require(_same(parent_bindings[key], new_bindings[key]), 'Immutable binding changed: ' + key)

    old_cfg = parent_bindings.get('config')
    new_cfg = new_bindings.get('config')
    _require(type(old_cfg) is dict and type(new_cfg) is dict, 'Config bindings must be dictionaries')
    _require(set(new_cfg) == set(old_cfg) | set(CONFIG_ADDITIONS), 'Unexpected config additions/removals')
    _require(not (set(old_cfg) & set(CONFIG_ADDITIONS)), 'Parent already contains full-run policy additions')
    for key, (before, after) in CONFIG_CHANGES.items():
        _require(key in old_cfg and _same(old_cfg[key], before) and _same(new_cfg[key], after),
                 'Unapproved runtime transition: ' + key)
    for key, expected in CONFIG_ADDITIONS.items():
        _require(_same(new_cfg[key], expected), 'Unapproved full-run policy: ' + key)
    for key in set(old_cfg) - set(CONFIG_CHANGES):
        _require(_same(old_cfg[key], new_cfg[key]), 'Training recipe changed: ' + key)
    _require(old_cfg.get('automatic_extension_allowed') is False
             and new_cfg.get('automatic_extension_allowed') is False,
             'Both runs must forbid extending beyond their explicit endpoint')
    required = dict(action_horizon=50, execute_steps=32, tail_padding='repeat_last',
                    trainable_parameter_dtype='float32', expected_world_size=8,
                    expected_effective_batch=80, batch_size=10, gradient_accumulation_steps=1,
                    prefetch_workers=2, prefetch_batches=4, deferred_audit=True,
                    adapter_warmup_steps=50, warmup_steps=1000,
                    schedule_total_steps=30000, schedule_step_offset=0)
    for key, expected in required.items():
        _require(key in old_cfg and _same(old_cfg[key], expected), 'Parent recipe not approved: ' + key)

    old_code = parent_bindings.get('code')
    new_code = new_bindings.get('code')
    _code_map(old_code, 'Parent code')
    _code_map(new_code, 'New code')
    _code_map(expected_new_code, 'Frozen deployment code')
    _require(_same(new_code, expected_new_code), 'Current code differs from frozen deployment manifest')
    _require(old_code.get(TRAINER) == PARENT_TRAINER_SHA256, 'Parent trainer is not the verified optimized pilot')
    _require(set(new_code) == set(old_code) | ADDED_CODE, 'Only the two continuation modules may be added')
    _require(not (set(old_code) & ADDED_CODE), 'Parent already contains continuation modules')
    _require(new_code[TRAINER] != old_code[TRAINER], 'New trainer must explicitly implement the new endpoint')
    for name in set(old_code) - {TRAINER}:
        _require(old_code[name] == new_code[name], 'Model/data/checkpoint source changed: ' + name)

    return dict(status='PASS_ALLOWLISTED_TRANSITION', format='h50_full30000_transition_v1',
                parent_bindings_sha256=_digest(parent_bindings),
                new_bindings_sha256=_digest(new_bindings),
                expected_parent_step=400, stop_after=30000,
                config_changes={key: dict(before=old, after=new) for key, (old, new) in CONFIG_CHANGES.items()},
                config_additions=json.loads(_canonical(CONFIG_ADDITIONS)),
                changed_code=[TRAINER], added_code=sorted(ADDED_CODE),
                model_optimizer_scheduler_data_recipe_unchanged=True,
                checkpoint_loaded=False,
                scope='Source/config transition only; complete load and per-rank resume proof remain required')


def validate_resume_proof(restored, saved_rank_state, saved_scheduler, *, actual_sampler,
                          actual_scheduler, actual_rng_sha256, saved_rng_sha256):
    """Verify a live rank immediately after the unmodified full checkpoint load.

    The caller captures actual_rng_sha256 immediately after load; it obtains
    saved_rng_sha256 using the same full RNG fingerprint on verified rank-N.pt.
    actual_sampler/actual_scheduler are live state_dict values, not restored
    return metadata copied back into the proof.
    """
    for name, value in (('restored', restored), ('saved rank state', saved_rank_state),
                        ('saved scheduler', saved_scheduler), ('actual sampler', actual_sampler),
                        ('actual scheduler', actual_scheduler)):
        _require(type(value) is dict, name + ' must be a dictionary')
    rank = saved_rank_state.get('rank')
    _require(type(rank) is int and 0 <= rank < 8, 'Invalid saved rank')
    _require(restored.get('full_resume') is True and restored.get('restored_rng') is True,
             'Complete checkpoint load was not established')
    for key, expected in (('global_step', 400), ('world_size', 8), ('rank', rank)):
        _require(type(restored.get(key)) is int and restored[key] == expected, 'Restored identity mismatch: ' + key)
        _require(type(saved_rank_state.get(key)) is int and saved_rank_state[key] == expected,
                 'Saved rank identity mismatch: ' + key)
    _require(saved_rank_state.get('format') == 'h50_pilot_full_state_v1', 'Unsupported saved rank format')
    _require(restored.get('scaler_present') is False and restored.get('ema_present') is False,
             'Unexpected mixed precision scaler or EMA')

    saved_sampler = saved_rank_state.get('sampler')
    _require(type(saved_sampler) is dict, 'Saved sampler is missing')
    _require(_same(saved_sampler, restored.get('sampler')) and _same(saved_sampler, actual_sampler),
             'Live sampler differs from saved committed data cursor')
    for key, expected in dict(batch_size=10, world_size=8, rank=rank, consumed_local_examples=4000).items():
        _require(type(saved_sampler.get(key)) is int and saved_sampler[key] == expected,
                 'Saved sampler progress/topology mismatch: ' + key)
    _require(_same(saved_scheduler, restored.get('scheduler')) and _same(saved_scheduler, actual_scheduler),
             'Live scheduler differs from saved state')
    _require(type(saved_scheduler.get('completed_steps')) is int and saved_scheduler['completed_steps'] == 400,
             'Scheduler did not resume update 400')
    recipe = saved_scheduler.get('recipe')
    _require(_same(recipe, dict(warmup_steps=1000, adapter_warmup_steps=50,
                               schedule_total_steps=30000, schedule_offset=0)),
             'Scheduler recipe changed or warmup restarted')
    for label, digest in (('actual', actual_rng_sha256), ('saved', saved_rng_sha256)):
        _require(type(digest) is str and bool(_SHA256.fullmatch(digest)), 'Invalid ' + label + ' RNG digest')
    _require(actual_rng_sha256 == saved_rng_sha256, 'Rank RNG differs after complete restore')
    return dict(status='PASS_LIVE_RESUME', format='h50_full30000_resume_v1', rank=rank, world_size=8,
                restored_step=400, next_optimizer_step=401, rng_sha256=actual_rng_sha256,
                sampler_sha256=_digest(actual_sampler), scheduler_sha256=_digest(actual_scheduler),
                consumed_local_examples=4000, no_cold_initialization=True,
                sampler_exact=True, scheduler_exact=True, rng_exact=True,
                proof_scope='Unmodified full_state.load verified model/Adam files; this verifies live rank RNG and committed sampler/scheduler before further updates')
