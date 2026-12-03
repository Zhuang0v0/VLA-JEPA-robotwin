"""Four independent UUID slots; no legacy milestone supervisor is opened."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import time
import uuid

from common import (freeze_inputs, save_json, sha256, summarize, task_groups, validate_config,
                    verify_inputs)

OUT = Path(__file__).resolve().parent


def work_items(groups, selected=None):
    # Start two seen and two unseen tasks, then let every free GPU claim the next task.
    first = [('unseen', groups['unseen'][0]), ('seen', groups['seen'][0]),
             ('unseen', groups['unseen'][1]), ('seen', groups['seen'][1])]
    items = first + [(group, task) for group in ('unseen', 'seen') for task in groups[group]
                     if (group, task) not in first]
    if selected:
        wanted = set(selected)
        if wanted - {task for _, task in items}:
            raise ValueError('Selected diagnostic task is outside the fixed split')
        items = [item for item in items if item[1] in wanted]
    return items


def queued_items(work):
    """Queue.get_nowait is an atomic whole-task claim shared by the four GPU slots."""
    while True:
        try:
            yield work.get_nowait()
        except Empty:
            return


def command(config, slot_index, group, task, attempt, diagnostic_actions=0, episode_seed=None, prepare_only=False):
    slot = config['slots'][slot_index]
    result = ['srun', '--jobid=' + slot['job'], '--overlap', '--exact', '--nodes=1', '--ntasks=1',
              '--cpus-per-task=2', '--gres=gpu:a100:2', '--nodelist=' + slot['node'],
              '--job-name=vlj-30k7-' + str(slot_index), 'env', 'CUDA_VISIBLE_DEVICES=' + slot['uuid'],
              'VLA_EVAL_ATTEMPT_ID=' + attempt, 'bash', str(OUT / 'eval_job.sh'),
              '--slot', str(slot_index), '--group', group, '--task', task]
    if diagnostic_actions:
        result += ['--diagnostic-actions', str(diagnostic_actions), '--episode-seed', str(episode_seed)]
    if prepare_only:
        result.append('--prepare-only')
    return result


def timeout_step_target(status, attempt, slot):
    step = status.get('slurm_step')
    if (status.get('attempt_id') == attempt and status.get('job') == slot['job']
            and isinstance(step, str) and step.isascii() and step.isdigit() and int(step) > 0):
        return slot['job'] + '.' + step
    return None


def terminate_attempt(child, directory, attempt, slot):
    """Only this run's numeric Slurm step and owned srun process group are cancelled."""
    try:
        status = json.loads((directory / 'status.json').read_text())
    except (OSError, ValueError):
        status = {}
    target = timeout_step_target(status, attempt, slot)
    if target:
        subprocess.run(['scancel', '--signal=KILL', target], check=False, timeout=30)
    if child.poll() is None:
        if os.getpgid(child.pid) != child.pid:
            raise RuntimeError('The evaluation srun is not an owned process group')
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=30)


def run_slot(config, slot_index, items, args):
    slot = config['slots'][slot_index]
    state_path = OUT / 'slots' / f'{slot_index}.json'
    for group, task in queued_items(items):
        consecutive_failures = 0
        completed = 0
        directory = OUT / 'tasks' / group / task / ('preparation' if args.prepare_only else 'evaluation')
        if args.diagnostic_actions:
            directory = OUT / 'tasks' / group / task / 'diagnostics' / f'seed-{args.episode_seed}-actions-{args.diagnostic_actions}'
        while True:
            if (OUT / 'pause_requested.json').exists():
                save_json(state_path, dict(state='PAUSED', slot=slot_index, **slot))
                return
            attempt = uuid.uuid4().hex
            log = OUT / 'logs' / f'{group}-{task}-{attempt}.log'
            log.parent.mkdir(exist_ok=True)
            save_json(state_path, dict(state='RUNNING', slot=slot_index, group=group, task=task,
                      attempt_id=attempt, log=str(log), **slot))
            timed_out = False
            with log.open('w') as output:
                child = subprocess.Popen(command(config, slot_index, group, task, attempt,
                                         args.diagnostic_actions, args.episode_seed, args.prepare_only), stdout=output,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = child.wait(timeout=config.get('episode_wall_timeout_seconds', 18000))
                except subprocess.TimeoutExpired:
                    timed_out = True
                    terminate_attempt(child, directory, attempt, slot)
                    code = 124
            if code == 0:
                break
            if code == 76:
                consecutive_failures = 0
                completed += 1
                if args.max_completed_episodes and completed >= args.max_completed_episodes:
                    save_json(state_path, dict(state='LIMIT_REACHED', slot=slot_index, task=task,
                              completed_this_session=completed, **slot))
                    return
                continue
            if code == 75:
                save_json(state_path, dict(state='PAUSED', slot=slot_index, task=task, returncode=code, **slot))
                return
            consecutive_failures += 1
            save_json(directory / 'infrastructure_failure.json', dict(
                attempt_id=attempt, returncode=code, wall_timeout=timed_out, log=str(log),
                consecutive_failures=consecutive_failures, counted_as_policy_failure=False,
                updated=datetime.now(timezone.utc).isoformat()))
            if consecutive_failures >= config.get('maximum_infrastructure_retries', 2):
                save_json(directory / 'blocked.json', dict(state='BLOCKED', slot=slot_index, task=task,
                          reason='Repeated infrastructure failure; task remains incomplete', **slot))
                break
            time.sleep(2)
    save_json(state_path, dict(state='SLOT_PASS_FINISHED', slot=slot_index, **slot))


def aggregate(config, groups):
    """A group is scored only when all its expected task/episode records exist."""
    result = dict(equivalent_step=30000, checkpoint_sha256=config['checkpoint_sha256'],
                  predicted_horizon=config['predicted_horizon'], execute_steps=config['execute_steps'], groups={})
    for group, tasks in groups.items():
        banks, rows = [], []
        missing = []
        for task in tasks:
            root = OUT / 'tasks' / group / task
            bank = root / 'seed_bank.json'
            if not bank.exists():
                missing.append(task)
                continue
            bank_value = json.loads(bank.read_text())
            banks.append(bank_value)
            if not (root / 'binding.json').exists():
                missing.append(task)
                continue
            binding = json.loads((root / 'binding.json').read_text())
            bank_sha = sha256(bank)
            if (binding['group'] != group or binding['task'] != task
                    or binding['checkpoint_sha256'] != config['checkpoint_sha256']
                    or binding['seed_bank_sha256'] != bank_sha
                    or binding['input_binding_sha256'] != sha256(OUT / 'inputs.binding.json')
                    or binding.get('predicted_horizon') != config['predicted_horizon']
                    or binding.get('execute_steps') != config['execute_steps']
                    or not binding['renderer']['official_rt_protocol']):
                raise ValueError('Task binding changed while aggregating results')
            for path in (root / 'records').glob('*.json'):
                record = json.loads(path.read_text())
                if (record['checkpoint_sha256'] != config['checkpoint_sha256']
                        or record['seed_bank_sha256'] != bank_sha
                        or record.get('predicted_horizon') != config['predicted_horizon']
                        or record.get('execute_steps') != config['execute_steps']
                        or record['renderer_mode'] != 'rt' or record['diagnostic_only'] is not False):
                    raise ValueError('A result has the wrong checkpoint, bank or scoring protocol')
                rows.append(record)
        expected = len(tasks) * 10
        if missing or len(rows) != expected:
            result['groups'][group] = dict(state='INCOMPLETE', completed_records=len(rows),
                                           expected_records=expected, missing_task_banks=missing)
            continue
        summary = summarize(rows, banks)
        summary['state'] = 'COMPLETE'
        result['groups'][group] = summary
    save_json(OUT / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true', help='Actually start fixed-bank formal episodes')
    parser.add_argument('--diagnostic-tasks', help='Comma-separated task names for bounded diagnostics only')
    parser.add_argument('--diagnostic-actions', type=int, default=0)
    parser.add_argument('--episode-seed', type=int, default=100002)
    parser.add_argument('--max-completed-episodes', type=int, default=0,
                        help='Bound formal one-episode smoke tests per slot; zero means complete coverage')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true', help='Only complete expert-valid task scene banks')
    args = parser.parse_args()
    if bool(args.diagnostic_tasks) != bool(args.diagnostic_actions):
        parser.error('Diagnostic task selection and positive action limit must be supplied together')
    if args.diagnostic_actions < 0 or args.max_completed_episodes < 0:
        parser.error('Limits must be nonnegative')
    if args.prepare_only and (args.diagnostic_actions or args.max_completed_episodes):
        parser.error('Preparation cannot also run scored or diagnostic model episodes')
    config = validate_config(json.loads((OUT / 'protocol.json').read_text()))
    groups = task_groups(json.loads((Path(config['manifest'])).read_text()))
    if args.aggregate_only:
        verify_inputs(OUT, config)
        print(json.dumps(aggregate(config, groups)), flush=True)
        return 0
    freeze_inputs(OUT, config)
    save_json(OUT / 'task_split.json', dict(tasks=groups, seen_scene_seed_start=900000,
              description='43 training-task new fixed scenes and 7 held-out task fixed scenes'))
    if not args.launch:
        print(json.dumps(dict(state='CHECKED_NOT_LAUNCHED', equivalent_step=30000,
                              tasks={key: len(value) for key, value in groups.items()})), flush=True)
        return 0
    import fcntl
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        items = work_items(groups, args.diagnostic_tasks.split(',') if args.diagnostic_tasks else None)
        # A task has one owner until all its episodes complete or an infrastructure block is recorded.
        pending = Queue()
        for item in items:
            pending.put(item)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run_slot, config, index, pending, args) for index in range(4)]
            for future in futures:
                future.result()
        print(json.dumps(aggregate(config, groups)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
