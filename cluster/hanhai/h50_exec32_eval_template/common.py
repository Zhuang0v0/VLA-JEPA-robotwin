"""CPU-only contracts for the isolated, explicitly selected 30k evaluation."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

ROOT = Path('/home/dengjjgroup/zhuangxy/vlajepa_context_scaling')
EXPECTED_RUN = ROOT / 'robotwin_training/20261123_4a100_recover15000'
EXPECTED_OUT = ROOT / 'robotwin_eval/20261124_30000_rt_exec7'
EVAL_OVERLAYS = {
    'robotwin_adapt/eval_robotwin.py': '914cbbe5d3bf528ecb4eae319793b8aa92b9cd119f689c4b0568236c1fd5cedc',
    'robotwin_adapt/expert_validation.py': 'a179c1726a92766b9350513472abcca3f280475d49e19dedb6ed6ee1c02a3293',
}
HELD_OUT = ('move_stapler_pad', 'open_microwave', 'place_bread_basket',
            'place_empty_cup', 'place_object_scale', 'stack_blocks_three', 'stamp_seal')
REQUIRED_CODE = ('robotwin_adapt/policy.py', 'robotwin_adapt/actions.py',
                 'robotwin_adapt/eval_robotwin.py', 'robotwin_adapt/data.py',
                 'robotwin_adapt/runtime.py', 'robotwin_adapt/expert_validation.py')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    """Unique temporary names also permit four independent task writers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as destination:
            json.dump(value, destination, indent=2, sort_keys=True)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def canonical_task(task):
    if not isinstance(task, str) or re.fullmatch(r'[a-z][a-z0-9_]*', task) is None:
        raise ValueError('Invalid canonical task name')
    return task


def validate_config(config):
    if config.get('human_demo_map') is not None or config.get('human_mode', 'none') != 'none':
        raise ValueError('This fixed legacy evaluation template does not support human conditions; '
                         'use robotwin_adapt.eval_robotwin rollout --human-demo-map with a new evaluation protocol')
    if config['equivalent_step'] != 30000 or config['new_run_step'] != 15000:
        raise ValueError('This isolated harness permits only equivalent 30000')
    if Path(config['run']) != EXPECTED_RUN or Path(config['code_path']) != EXPECTED_OUT / 'code':
        raise ValueError('Require the final old-run training source and configuration')
    if config.get('renderer_mode', 'rt') != 'rt':
        raise ValueError('Only original RT is authorized by this run configuration')
    if (config['seeds'] != [0] or config['trials_per_task'] != 10
            or config['execute_steps'] != 7 or config['predicted_horizon'] != 7):
        raise ValueError('Fixed 10-trial, seed-group-zero, predict-seven execute-seven protocol required')
    slots = config['slots']
    if len(slots) != 4 or len({slot['uuid'] for slot in slots}) != 4:
        raise ValueError('Require four distinct allocated GPU UUID slots')
    expected_jobs = {'1347602': 'gnode19', '1350316': 'gnode20'}
    expected_uuids = {
        '1347602': {'GPU-dcdd9e05-0990-3bcd-054d-d32c50058754', 'GPU-122ba06b-5dce-ca67-d1cf-70fc74c4f8be'},
        '1350316': {'GPU-ebc00fa8-6b2b-ebee-f326-491956cc7a39', 'GPU-f4cee1aa-96ae-5afe-977d-2bf17d2d9dcc'},
    }
    for slot in slots:
        if (expected_jobs.get(slot['job']) != slot['node']
                or slot['uuid'] not in expected_uuids.get(slot['job'], set())):
            raise ValueError('Unexpected old-run GPU allocation')
    if any(sum(slot['job'] == job for slot in slots) != 2 for job in expected_jobs):
        raise ValueError('Require two slots on each existing two-GPU allocation')
    for key in ('checkpoint_sha256', 'model_config_sha256', 'statistics_sha256'):
        if re.fullmatch('[0-9a-f]{64}', config[key]) is None:
            raise ValueError('Missing immutable file hash: ' + key)
    return config


def task_groups(manifest):
    seen = sorted({canonical_task(row['task']) for row in manifest['episodes']})
    if len(seen) != 43 or set(seen) & set(HELD_OUT):
        raise ValueError('Training manifest violates the 43/7 task split')
    return {'seen': seen, 'unseen': list(HELD_OUT)}


def slice_bank(bank, task, expected_protocol, trials=10, allow_partial=False):
    """Preserve the full-group protocol fingerprint in a single-task bank."""
    canonical_task(task)
    if bank['protocol'] != expected_protocol:
        raise ValueError('Seed-bank full-group protocol changed')
    if set(bank['accepted_seeds']) != {'0'}:
        raise ValueError('Unexpected seed groups')
    accepted = bank['accepted_seeds']['0'].get(task, [])
    instructions = bank['instructions']['0'].get(task, {})
    if (len(accepted) > trials or len(set(accepted)) != len(accepted)
            or any(type(seed) is not int or str(seed) not in instructions for seed in accepted)
            or (not allow_partial and len(accepted) != trials)):
        raise ValueError('Incomplete or invalid task seed coverage')
    result = dict(protocol=bank['protocol'], accepted_seeds={'0': {task: accepted}},
                  instructions={'0': {task: {str(seed): instructions[str(seed)] for seed in accepted}}},
                  rejected=[row for row in bank.get('rejected', []) if row['task'] == task])
    if 'seed_start' in bank:
        result['seed_start'] = bank['seed_start']
    if 'next_candidates' in bank:
        candidate = bank['next_candidates']['0'][task]
        result['next_candidates'] = {'0': {task: candidate}}
    return result


def summarize(rows, banks):
    expected = {(task, int(seed), episode) for bank in banks
                for seed, tasks in bank['accepted_seeds'].items()
                for task, episodes in tasks.items() for episode in episodes}
    if not expected:
        raise ValueError('No expected evaluation episodes')
    observed = {}
    for row in rows:
        if row.get('predicted_horizon') != 7 or row.get('execute_steps') != 7:
            raise ValueError('A result is not a predict-seven execute-seven episode')
        key = (row['task'], row['seed'], row['episode_seed'])
        if key in observed or key not in expected or type(row['success']) is not bool:
            raise ValueError('Duplicate, unexpected or non-boolean evaluation result')
        observed[key] = row['success']
    if set(observed) != expected:
        raise ValueError('Incomplete expected evaluation coverage')
    per_task = {}
    for task in sorted({key[0] for key in expected}):
        outcomes = [success for key, success in observed.items() if key[0] == task]
        per_task[task] = dict(successes=sum(outcomes), episodes=len(outcomes),
                              success_rate=sum(outcomes) / len(outcomes))
    return dict(kind='training_monitor', equivalent_step=30000, predicted_horizon=7, execute_steps=7, per_task=per_task,
                total_episodes=len(observed), successes=sum(observed.values()),
                macro_success_rate=sum(row['success_rate'] for row in per_task.values()) / len(per_task),
                micro_success_rate=sum(observed.values()) / len(observed))


def code_manifest(path):
    path = Path(path)
    for name in REQUIRED_CODE:
        if not (path / name).is_file():
            raise ValueError('Missing final training source: ' + name)
    return {file.relative_to(path).as_posix(): sha256(file) for file in sorted(path.rglob('*.py'))}


def verified_code_manifest(config):
    baseline = code_manifest(Path(config['run']) / 'code')
    actual = code_manifest(config['code_path'])
    if set(actual) != set(baseline):
        raise ValueError('Evaluation source file inventory differs from the final training snapshot')
    for name, digest in actual.items():
        expected = EVAL_OVERLAYS.get(name, baseline[name])
        if digest != expected:
            raise ValueError('Unreviewed source change: ' + name)
    return actual


def stat_identity(path):
    value = Path(path).stat()
    # NFS mount device IDs may differ across login/compute nodes; inode and content metadata must not.
    return dict(inode=value.st_ino, bytes=value.st_size, mtime_ns=value.st_mtime_ns)


def freeze_inputs(out, config):
    """Hash the large checkpoint once, then require its exact stat identity per worker."""
    out = Path(out)
    if config.get('human_demo_map') is not None or config.get('human_mode', 'none') != 'none':
        raise ValueError('This fixed legacy evaluation template does not support human conditions; '
                         'use robotwin_adapt.eval_robotwin rollout --human-demo-map with a new evaluation protocol')
    run = Path(config['run'])
    files = {'checkpoint': Path(config['checkpoint']), 'model_config': run / 'full/model_config.json',
             'statistics': run / 'full/statistics.json'}
    model_config = json.loads(files['model_config'].read_text())
    if model_config.get('framework', {}).get('human_condition', {}).get('mode', 'none') != 'none':
        raise ValueError('This fixed legacy evaluation template cannot evaluate a native-video checkpoint; '
                         'use robotwin_adapt.eval_robotwin rollout --human-demo-map with a new evaluation protocol')
    binding = {'equivalent_step': 30000, 'new_run_step': 15000, 'renderer_mode': 'rt',
               'config': config, 'files': {}, 'code_sha256': verified_code_manifest(config),
               'evaluation_only_overlays': EVAL_OVERLAYS}
    for name, path in files.items():
        before = stat_identity(path)
        digest = sha256(path)
        if digest != config[name + '_sha256'] or stat_identity(path) != before:
            raise ValueError('Immutable input hash or stat identity changed: ' + name)
        binding['files'][name] = dict(path=str(path), sha256=digest, stat=before)
    destination = out / 'inputs.binding.json'
    if destination.exists():
        if json.loads(destination.read_text()) != binding:
            raise ValueError('Existing isolated run has a different input binding')
    else:
        save_json(destination, binding)
    return binding


def verify_inputs(out, config):
    binding = json.loads((Path(out) / 'inputs.binding.json').read_text())
    if binding['config'] != config or binding['code_sha256'] != verified_code_manifest(config):
        raise ValueError('Configuration or final training source changed')
    for row in binding['files'].values():
        if stat_identity(row['path']) != row['stat']:
            raise ValueError('A previously hashed input file changed')
    return binding
