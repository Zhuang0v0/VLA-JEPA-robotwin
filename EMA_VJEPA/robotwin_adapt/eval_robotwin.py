"""Reference RoboTwin driver: prepare shared expert-valid seeds, then roll out.

Requires the pinned simulator and Zero-WAM's two success-condition files.
Never silently skips model/runtime errors. No simulator rollout has been
validated by shipping this driver alone; see docs/VALIDATION.md.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import yaml
from .checkpoint import sha256_file
from .data import HELD_OUT
from .expert_validation import EXPERT_SEED_FILTER, ExpertPlanningFailure, guard_expert_planning

def environment_config(root):
    def read(path):
        return yaml.safe_load(path.read_text())
    args = read(root / 'task_config/demo_clean.yml')
    types = read(root / 'task_config/_embodiment_config.yml')
    camera = read(root / 'task_config/_camera_config.yml')[args['camera']['head_camera_type']]
    args.update(head_camera_h=camera['h'], head_camera_w=camera['w'])
    embodiment = args['embodiment']
    if len(embodiment) == 1:
        left = right = types[embodiment[0]]['file_path']
        args['dual_arm_embodied'] = True
    elif len(embodiment) == 3:
        left, right = (types[name]['file_path'] for name in embodiment[:2])
        args.update(dual_arm_embodied=False, embodiment_dis=embodiment[2])
    else:
        raise ValueError('Unexpected embodiment layout')
    args.update(left_robot_file=left, right_robot_file=right,
                left_embodiment_config=read(Path(left) / 'config.yml'),
                right_embodiment_config=read(Path(right) / 'config.yml'),
                eval_mode=True, render_freq=0, save_data=False, eval_video_save_dir=None, task_config='demo_clean',
                policy_name='VLA_JEPA', ckpt_setting='robotwin_adapt')
    return args

def evaluation_tasks(tasks=None):
    selected = tuple(HELD_OUT if tasks is None else tasks)
    if (not selected or len(set(selected)) != len(selected)
            or any(not isinstance(task, str) or re.fullmatch(r'[a-z][a-z0-9_]*', task) is None
                   for task in selected)):
        raise ValueError('Require distinct canonical evaluation task names')
    return tuple(sorted(selected))

def protocol(root, zero_wam, tasks=None):
    selected = evaluation_tasks(tasks)
    if (root / '.git').exists():
        revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    else:
        # Verified source archives carry a provenance file; no fabricated git history.
        provenance = json.loads((root / 'SOURCE_PROVENANCE.json').read_text())
        revision = provenance['commit']
    if not revision.startswith('2eeec322'):
        raise ValueError('Expected RoboTwin revision 2eeec322')
    hashes = {}
    # Retain the held-out fingerprint and bind any additional selected tasks.
    task_files = set(HELD_OUT) | set(selected)
    paths = [root / 'envs' / f'{task}.py' for task in sorted(task_files)]
    paths += list((root / 'task_config').rglob('*.yml'))
    for path in paths:
        hashes[str(path.relative_to(root))] = sha256_file(path)
    for task in ('stamp_seal', 'move_stapler_pad'):
        expected = zero_wam / 'evaluation/robotwin/envs' / f'{task}.py'
        if sha256_file(root / 'envs' / f'{task}.py') != sha256_file(expected):
            raise ValueError(f'Install Zero-WAM success condition for {task} before evaluation')
    fingerprint = {'robotwin_revision': revision, 'files_sha256': hashes, 'task_config': 'demo_clean',
                   'expert_seed_filter': EXPERT_SEED_FILTER}
    if tasks is not None:
        fingerprint['evaluation_tasks'] = list(selected)
    return fingerprint

def make_env(task):
    return getattr(importlib.import_module(f'envs.{task}'), task)()

def save_partial_bank(path, bank):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as destination:
        json.dump(bank, destination, indent=2)
        destination.flush()
        os.fsync(destination.fileno())
    temporary.replace(path)

def prepare_bank(options, config, fingerprint):
    from description.utils.generate_episode_instructions import generate_episode_descriptions
    from envs.utils.create_actor import UnStableError
    bank = {'protocol': fingerprint, 'accepted_seeds': {}, 'instructions': {}, 'rejected': []}
    tasks = evaluation_tasks(getattr(options, 'tasks', None) or None)
    seed_start = getattr(options, 'seed_start', None)
    if seed_start is not None:
        if type(seed_start) is not int or seed_start < 0:
            raise ValueError('Require a nonnegative seed start')
        bank['seed_start'] = seed_start
    incremental = getattr(options, 'incremental_bank', False)
    if incremental:
        path = Path(options.bank)
        if path.exists():
            bank = json.loads(path.read_text())
            if bank['protocol'] != fingerprint or bank.get('seed_start') != seed_start:
                raise ValueError('Partial seed bank protocol or seed start changed')
            if not isinstance(bank.get('next_candidates'), dict):
                raise ValueError('Partial seed bank has no candidate progress')
            if any(set(group) - set(tasks) for group in bank['accepted_seeds'].values()):
                raise ValueError('Partial seed bank contains other tasks')
        else:
            bank['next_candidates'] = {}
    for seed in options.seeds:
        seed_key = str(seed)
        bank['accepted_seeds'].setdefault(seed_key, {})
        bank['instructions'].setdefault(seed_key, {})
        if incremental:
            bank['next_candidates'].setdefault(seed_key, {})
        for task in tasks:
            accepted = bank['accepted_seeds'][seed_key].setdefault(task, [])
            instructions = bank['instructions'][seed_key].setdefault(task, {})
            first_candidate = 100000 * (1 + seed) if seed_start is None else seed_start + 100000 * seed
            candidate = bank['next_candidates'][seed_key].get(task, first_candidate) if incremental else first_candidate
            if (type(candidate) is not int or candidate < first_candidate
                    or len(accepted) > options.trials or len(set(accepted)) != len(accepted)
                    or any(type(value) is not int or value >= candidate or str(value) not in instructions
                           for value in accepted)):
                raise ValueError('Partial seed bank contains invalid candidate progress')
            env = make_env(task)
            attempts = candidate - first_candidate
            while len(accepted) < options.trials:
                attempts += 1
                if attempts > options.trials * 100:
                    raise RuntimeError(f'Too many rejected expert seeds for {task}')
                kwargs = dict(config, task_name=task)
                try:
                    env.setup_demo(now_ep_num=len(accepted), seed=candidate, is_test=True, **kwargs)
                    guard_expert_planning(env)
                    episode_info = env.play_once()
                    valid = bool(env.plan_success and env.check_success())
                    if valid:
                        descriptions = generate_episode_descriptions(task, [episode_info['info']], options.trials)
                        instruction = descriptions[0]['seen'][0]
                    else:
                        bank['rejected'].append({'task': task, 'seed': seed, 'episode_seed': candidate, 'reason': 'expert_failed'})
                except (UnStableError, ExpertPlanningFailure) as error:
                    valid = False
                    bank['rejected'].append({'task': task, 'seed': seed, 'episode_seed': candidate,
                        'reason': repr(error), 'planner_evidence': getattr(error, 'diagnostics', [])})
                finally:
                    env.close_env()
                if valid:
                    accepted.append(candidate)
                    instructions[str(candidate)] = instruction
                candidate += 1
                if incremental:
                    bank['next_candidates'][seed_key][task] = candidate
                    save_partial_bank(options.bank, bank)
            bank['accepted_seeds'][seed_key][task] = accepted
            bank['instructions'][seed_key][task] = instructions
    if incremental:
        save_partial_bank(options.bank, bank)
    else:
        Path(options.bank).write_text(json.dumps(bank, indent=2))

def run_bank(options, config, fingerprint):
    from .policy import RobotwinPolicy, execute_prediction
    from .human_eval import HumanEvalCondition, human_mode
    bank = json.loads(Path(options.bank).read_text())
    if bank['protocol'] != fingerprint:
        raise ValueError('Simulator/config differs from the accepted-seed bank')
    selected = evaluation_tasks(getattr(options, 'tasks', None) or None)
    if getattr(options, 'tasks', None) and any(set(tasks) != set(selected)
                                               for tasks in bank['accepted_seeds'].values()):
        raise ValueError('Accepted-seed bank differs from the selected evaluation tasks')
    if getattr(options, 'seed_start', None) is not None and bank.get('seed_start') != options.seed_start:
        raise ValueError('Accepted-seed bank differs from the selected seed start')
    saved_model_config = json.loads((Path(options.run) / 'model_config.json').read_text())
    saved_horizon = saved_model_config.get('framework', {}).get('action_model', {}).get('action_horizon')
    if human_mode(saved_model_config) == 'native_video' and saved_horizon == 50 and options.execute_steps != 32:
        raise ValueError('Native H50 evaluation requires explicit --execute-steps 32 to preserve the trained K32 protocol')
    condition = HumanEvalCondition(human_mode(saved_model_config),
                                  getattr(options, 'human_demo_map', None), selected)
    policy = RobotwinPolicy(options.run, options.checkpoint, options.device)
    output = Path(options.records)
    # No resume-by-skipping: preserve one independently complete result set.
    with output.open('x') as destination:
        output.with_suffix('.provenance.json').write_text(json.dumps({
            'protocol': fingerprint, 'checkpoint_sha256': sha256_file(options.checkpoint),
            'seed_bank_sha256': sha256_file(options.bank),
            'statistics_sha256': sha256_file(Path(options.run) / 'statistics.json'),
            'model_config_sha256': sha256_file(Path(options.run) / 'model_config.json'),
            'execute_steps': options.execute_steps, **condition.provenance(),
        }, indent=2))
        for seed, tasks in bank['accepted_seeds'].items():
            for task, episode_seeds in tasks.items():
                if task not in selected:
                    raise ValueError('Unknown evaluation task')
                env = make_env(task)
                for episode_id, episode_seed in enumerate(episode_seeds):
                    try:
                        env.setup_demo(now_ep_num=episode_id, seed=episode_seed, is_test=True, **dict(config, task_name=task))
                        instruction = bank['instructions'][seed][task][str(episode_seed)]
                        env.set_instruction(instruction=instruction)
                        episode_condition = condition.bind_episode(policy, task)
                        success = False
                        while env.take_action_cnt < env.step_lim:
                            before = env.take_action_cnt
                            if execute_prediction(env, policy, instruction, options.execute_steps):
                                success = True
                                break
                            if env.take_action_cnt == before:
                                raise RuntimeError('Simulator did not advance')
                        row = {'task': task, 'seed': int(seed), 'episode_seed': episode_seed,
                               'success': success, 'instruction': instruction, **episode_condition}
                        destination.write(json.dumps(row) + '\n')
                        destination.flush()
                    finally:
                        env.close_env()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare-seeds', 'rollout'])
    parser.add_argument('--robotwin-root', required=True)
    parser.add_argument('--zero-wam-root', required=True)
    parser.add_argument('--bank', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--tasks', nargs='+', help='Canonical task names; defaults to the seven held-out tasks')
    parser.add_argument('--seed-start', type=int, help='First candidate for seed group zero; groups remain 100000 apart')
    parser.add_argument('--run')
    parser.add_argument('--checkpoint')
    parser.add_argument('--records')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--human-demo-map', help='JSON task -> {video_path,human_id}; required for native_video models')
    parser.add_argument('--execute-steps', type=int, default=1, help='Native H50 evaluation requires 32')
    options = parser.parse_args()
    root, zero_wam = Path(options.robotwin_root).resolve(), Path(options.zero_wam_root).resolve()
    options.bank = str(Path(options.bank).resolve())
    for key in ('run', 'checkpoint', 'records', 'human_demo_map'):
        if getattr(options, key):
            setattr(options, key, str(Path(getattr(options, key)).resolve()))
    if options.mode == 'rollout' and not all((options.run, options.checkpoint, options.records)):
        parser.error('rollout needs --run, --checkpoint, --records')
    if options.mode == 'prepare-seeds' and Path(options.bank).exists():
        raise FileExistsError('Seed bank already exists')
    if options.tasks is not None:
        options.tasks = list(evaluation_tasks(options.tasks))
    if options.seed_start is not None and options.seed_start < 0:
        parser.error('seed-start must be nonnegative')
    fingerprint = protocol(root, zero_wam, options.tasks)
    sys.path.insert(0, str(root))
    os.chdir(root)
    config = environment_config(root)
    fingerprint['environment_config'] = config
    if options.trials < 1 or len(set(options.seeds)) != len(options.seeds):
        raise ValueError('Require positive trials and distinct seeds')
    if options.mode == 'prepare-seeds':
        prepare_bank(options, config, fingerprint)
    else:
        run_bank(options, config, fingerprint)

if __name__ == '__main__':
    main()
