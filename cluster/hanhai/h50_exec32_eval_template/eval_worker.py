"""One isolated 30k task, one CUDA UUID, one episode per fresh process."""
import argparse
from datetime import datetime, timezone
import faulthandler
import functools
import gc
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from types import SimpleNamespace

from common import (ROOT, canonical_task, save_json, sha256, slice_bank,
                    summarize, task_groups, validate_config, verify_inputs)

OUT = Path(__file__).resolve().parent
SIM = ROOT / 'code/RoboTwin'
ZERO = ROOT / 'code/Zero-WAM'
STOP_REQUESTED = False


class PauseEvaluation(RuntimeError):
    pass


def stop_requested(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def check_pause():
    if STOP_REQUESTED or (OUT / 'pause_requested.json').exists():
        raise PauseEvaluation('Isolated 30k evaluation explicitly paused')


def normalize_pci(value):
    domain, bus, slot = value.lower().removeprefix('pci:').split(':')
    return f'{int(domain, 16):04x}:{bus}:{slot}'


def heartbeat_timeout(config, stage):
    if stage in {'starting', 'model_load_begin', 'setup_begin'}:
        return config.get('initialization_idle_timeout_seconds', 300)
    return config.get('native_idle_timeout_seconds', 180)


def setup_gpu(config, slot):
    import torch
    import sapien
    from sapien import render
    if (os.environ.get('SLURM_JOB_ID') != slot['job']
            or socket.gethostname().split('.')[0] != slot['node']
            or os.environ.get('CUDA_VISIBLE_DEVICES') != slot['uuid']
            or torch.cuda.device_count() != 1):
        raise RuntimeError('Wrong allocation, host, UUID binding or CUDA device count')
    torch.cuda.set_device(0)
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    if uuid != slot['uuid']:
        raise RuntimeError('Visible CUDA UUID differs from the assigned slot')
    free, total = torch.cuda.mem_get_info()
    if free < config.get('minimum_free_gpu_gib', 60) * 1024**3:
        raise PauseEvaluation('The requested GPU is not sufficiently free')
    pci = normalize_pci(subprocess.check_output(
        ['nvidia-smi', '-i', uuid, '--query-gpu=pci.bus_id', '--format=csv,noheader'], text=True).strip())
    render.set_global_config(max_num_materials=50000, max_num_textures=50000)
    anchor = render.RenderSystem(sapien.Device('pci:' + pci))
    if normalize_pci(anchor.device.pci_string) != pci:
        raise RuntimeError('SAPIEN renderer selected another GPU')
    return anchor, pci, dict(slot, actual_cuda_uuid=uuid, pci=pci, free_bytes=free, total_bytes=total)


def task_bank(config, driver, environment, fingerprint, group, task, directory):
    """Reuse complete banks/fragments; continue only this task's partial expert search."""
    destination = directory / 'seed_bank.json'
    if destination.exists():
        bank = json.loads(destination.read_text())
        slice_bank(bank, task, fingerprint)
        return bank
    legacy = Path(config['seed_source_root'])
    reuse = Path(config.get('seed_reuse_root', config['seed_source_root']))
    sources = [reuse / 'tasks' / group / task / 'seed_bank.json',
               legacy / ('shared_seed_bank.json' if group == 'unseen' else 'seen_seed_bank.json'),
               legacy / f'{group}-seed-fragments' / f'{task}.json']
    for source in sources:
        if source.exists():
            bank = json.loads(source.read_text())
            if task not in bank['accepted_seeds'].get('0', {}):
                continue
            sliced = slice_bank(bank, task, fingerprint)
            save_json(destination, sliced)
            save_json(directory / 'seed_source.json', dict(path=str(source), sha256=sha256(source)))
            return sliced
    if group == 'unseen':
        raise RuntimeError('The already validated unseen seed bank is unavailable; do not regenerate it')
    partial = directory / 'bank.preparing.json'
    partial_sources = [reuse / 'tasks' / group / task / 'bank.preparing.json',
                       legacy / 'seen-seed-fragments' / f'{task}.preparing.json']
    for source in partial_sources:
        if not partial.exists() and source.exists():
            sliced = slice_bank(json.loads(source.read_text()), task, fingerprint, allow_partial=True)
            save_json(partial, sliced)
            save_json(directory / 'seed_source.json', dict(path=str(source), sha256=sha256(source)))
    options = SimpleNamespace(seeds=[0], trials=10, tasks=[task], seed_start=900000,
                              bank=str(partial), incremental_bank=True)
    driver.prepare_bank(options, environment, fingerprint)
    sliced = slice_bank(json.loads(partial.read_text()), task, fingerprint)
    save_json(destination, sliced)
    return sliced


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True, choices=('seen', 'unseen'))
    parser.add_argument('--task', required=True, type=canonical_task)
    parser.add_argument('--slot', required=True, type=int, choices=range(4))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--diagnostic-actions', type=int, default=0)
    parser.add_argument('--episode-seed', type=int)
    args = parser.parse_args()
    if args.diagnostic_actions < 0 or (args.prepare_only and args.diagnostic_actions):
        parser.error('Invalid diagnostic/preparation combination')
    if args.episode_seed is not None and not args.diagnostic_actions:
        parser.error('--episode-seed is diagnostic-only; formal evaluation always covers the fixed bank')
    config = validate_config(json.loads((OUT / 'protocol.json').read_text()))
    inputs = verify_inputs(OUT, config)
    sys.path.insert(0, config['code_path'])
    from renderer_runtime import initialize_renderer_environment, configure_renderer
    from policy_camera_runtime import restrict_policy_cameras
    from curobo_graph_alias_runtime import install as install_planner_patch
    initialize_renderer_environment('rt')
    slot = config['slots'][args.slot]
    task_root = OUT / 'tasks' / args.group / args.task
    directory = task_root / ('preparation' if args.prepare_only else 'evaluation')
    if args.diagnostic_actions:
        directory = task_root / 'diagnostics' / f'seed-{args.episode_seed}-actions-{args.diagnostic_actions}'
    directory.mkdir(parents=True, exist_ok=True)
    attempt = os.environ.get('VLA_EVAL_ATTEMPT_ID', f'manual-{os.getpid()}')
    context = dict(task=args.task, group=args.group, attempt_id=attempt, job=slot['job'],
                   slot=args.slot, slurm_step=os.environ.get('SLURM_STEP_ID'), pid=os.getpid())
    def heartbeat(stage, **details):
        faulthandler.dump_traceback_later(heartbeat_timeout(config, stage), exit=True)
        context.update(details)
        save_json(directory / 'heartbeat.json', dict(context, stage=stage,
                  updated=datetime.now(timezone.utc).isoformat()))
    def status(state, **details):
        save_json(directory / 'status.json', dict(context, state=state,
                  updated=datetime.now(timezone.utc).isoformat(), **details))
    faulthandler.enable(file=sys.stderr, all_threads=True)
    faulthandler.register(signal.SIGUSR2, file=sys.stderr, all_threads=True)
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGUSR1, stop_requested)
    (OUT / 'locks').mkdir(exist_ok=True)
    with (OUT / 'locks' / (slot['uuid'] + '.lock')).open('a') as gpu_lock, (task_root / 'task.lock').open('a') as task_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(task_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        try:
            check_pause()
            status('RUNNING', diagnostic_only=bool(args.diagnostic_actions))
            heartbeat('starting')
            import torch
            from accelerate.utils import set_seed
            from robotwin_adapt import eval_robotwin as driver
            from robotwin_adapt.data import read_manifest
            manifest = read_manifest(ROOT / 'data/robotwin_eef/train_manifest.json', 43, resolve_paths=False)
            groups = task_groups(manifest)
            if args.task not in groups[args.group]:
                raise ValueError('Task is not in the requested fixed group')
            # Fingerprint all 43 seen tasks before selecting a single task.
            fingerprint = driver.protocol(SIM, ZERO, tasks=groups['seen']) if args.group == 'seen' else driver.protocol(SIM, ZERO)
            sys.path.insert(0, str(SIM))
            os.chdir(SIM)
            environment = driver.environment_config(SIM)
            fingerprint['environment_config'] = environment
            anchor, pci, gpu = setup_gpu(config, slot)
            renderer = configure_renderer('rt')
            save_json(directory / 'gpu.json', gpu)
            save_json(directory / 'renderer.json', renderer)
            original_make = driver.make_env
            def checked_env(task):
                env = original_make(task)
                original_setup, original_close = env.setup_demo, env.close_env
                opened = False
                @functools.wraps(original_setup)
                def setup(*positional, **kwargs):
                    nonlocal opened
                    check_pause()
                    save_json(directory / 'expert_planner_runtime.json', install_planner_patch())
                    set_seed(kwargs['seed'])
                    opened = True
                    heartbeat('setup_begin', episode_seed=kwargs['seed'])
                    result = original_setup(*positional, **kwargs)
                    camera = restrict_policy_cameras(env)
                    if normalize_pci(env.scene.render_system.device.pci_string) != pci:
                        raise RuntimeError('Environment renderer differs from the requested CUDA GPU')
                    heartbeat('setup_ready', episode_seed=kwargs['seed'])
                    save_json(directory / 'camera.json', camera)
                    return result
                def close(*positional, **kwargs):
                    nonlocal opened
                    if not opened:
                        return
                    opened = False
                    heartbeat('close_begin')
                    kwargs['clear_cache'] = True
                    result = original_close(*positional, **kwargs)
                    heartbeat('close_ready')
                    return result
                env.setup_demo, env.close_env = setup, close
                original_obs, original_action = env.get_obs, env.take_action
                def observation():
                    check_pause()
                    heartbeat('observation_begin', actions=int(env.take_action_cnt))
                    result = original_obs()
                    heartbeat('observation_ready', actions=int(env.take_action_cnt))
                    return result
                def action(*positional, **kwargs):
                    check_pause()
                    heartbeat('control_begin', actions=int(env.take_action_cnt))
                    result = original_action(*positional, **kwargs)
                    heartbeat('control_ready', actions=int(env.take_action_cnt))
                    return result
                env.get_obs, env.take_action = observation, action
                return env
            driver.make_env = checked_env
            set_seed(42)
            bank = task_bank(config, driver, environment, fingerprint, args.group, args.task, task_root)
            bank_sha = sha256(task_root / 'seed_bank.json')
            binding = dict(equivalent_step=30000, checkpoint_sha256=config['checkpoint_sha256'],
                           input_binding_sha256=sha256(OUT / 'inputs.binding.json'),
                           seed_bank_sha256=bank_sha, full_group_protocol=fingerprint,
                           group=args.group, task=args.task, predicted_horizon=config['predicted_horizon'],
                           execute_steps=config['execute_steps'], renderer=renderer)
            binding_path = task_root / 'binding.json'
            if binding_path.exists() and json.loads(binding_path.read_text()) != binding:
                raise RuntimeError('Existing task evaluation binding changed')
            save_json(binding_path, binding)
            if args.prepare_only:
                save_json(directory / 'summary.json', dict(kind='expert_seed_bank_only',
                          control_smoke_verified=False, episodes=10, seed_bank_sha256=bank_sha))
                status('COMPLETE', kind='expert_seed_bank_only')
                return 0
            records = task_root / 'records'
            records.mkdir(exist_ok=True)
            episodes = bank['accepted_seeds']['0'][args.task]
            if args.diagnostic_actions:
                if args.episode_seed not in episodes:
                    raise ValueError('Diagnostic seed must be in the expert-valid fixed bank')
                selected = [(episodes.index(args.episode_seed), args.episode_seed)]
            else:
                selected = [(i, seed) for i, seed in enumerate(episodes)
                            if not (records / f'{seed}.json').exists()]
            if not selected:
                result = summarize([json.loads(path.read_text()) for path in records.glob('*.json')], [bank])
                result['binding'] = binding
                save_json(directory / 'summary.json', result)
                status('COMPLETE')
                return 0
            from robotwin_adapt.policy import RobotwinPolicy, execute_prediction
            check_pause()
            heartbeat('model_load_begin')
            policy = RobotwinPolicy(str(Path(config['run']) / 'full'), config['checkpoint'])
            if policy.model.config.framework.action_model.action_horizon != config['predicted_horizon']:
                raise RuntimeError('The loaded model does not predict the bound seven-action horizon')
            policy.model.vj_encoder.cpu()
            policy.model.vj_predictor.cpu()
            torch.cuda.empty_cache()
            heartbeat('model_load_ready')
            original_predict = policy.predict
            policy_calls = 0
            def predict(*positional, **kwargs):
                nonlocal policy_calls
                policy_calls += 1
                heartbeat('policy_begin', policy_calls=policy_calls)
                result = original_predict(*positional, **kwargs)
                heartbeat('policy_ready')
                return result
            policy.predict = predict
            episode_id, episode = selected[0]
            env = driver.make_env(args.task)
            try:
                env.setup_demo(now_ep_num=episode_id, seed=episode, is_test=True,
                               **dict(environment, task_name=args.task))
                instruction = bank['instructions']['0'][args.task][str(episode)]
                env.set_instruction(instruction=instruction)
                success = False
                limit = min(env.step_lim, args.diagnostic_actions) if args.diagnostic_actions else env.step_lim
                while env.take_action_cnt < limit:
                    check_pause()
                    if torch.cuda.mem_get_info()[0] < 8 * 1024**3:
                        raise PauseEvaluation('Unexpected GPU memory pressure')
                    before = env.take_action_cnt
                    requested_steps = min(config['execute_steps'], limit - before)
                    if execute_prediction(env, policy, instruction, requested_steps):
                        success = True
                        break
                    if env.take_action_cnt == before:
                        raise RuntimeError('Simulator did not advance')
                    heartbeat('chunk_complete', actions=int(env.take_action_cnt),
                              chunk_requested_steps=requested_steps,
                              chunk_executed_steps=int(env.take_action_cnt-before), policy_calls=policy_calls)
                record = dict(task=args.task, seed=0, episode_seed=episode, success=success,
                              actions=env.take_action_cnt, step_limit=env.step_lim, instruction=instruction,
                              checkpoint_sha256=config['checkpoint_sha256'], seed_bank_sha256=bank_sha,
                              predicted_horizon=config['predicted_horizon'], execute_steps=config['execute_steps'],
                              policy_calls=policy_calls,
                              renderer_mode='rt', diagnostic_only=bool(args.diagnostic_actions))
            finally:
                env.close_env()
                del env
                gc.collect()
                torch.cuda.empty_cache()
            # Native hangs / exceptions never reach this commit, and cannot become policy failures.
            if args.diagnostic_actions:
                save_json(directory / 'summary.json', dict(record, kind='unscored_control_diagnostic'))
                status('COMPLETE', kind='unscored_control_diagnostic')
                return 0
            save_json(records / f'{episode}.json', record)
            heartbeat('episode_committed', episode_seed=episode)
            status('RESTARTING', reason='One completed episode per fresh process', episode_seed=episode)
            return 76
        except PauseEvaluation as error:
            status('PAUSED', error=str(error))
            return 75
        except BaseException as error:
            status('FAILED', error=type(error).__name__ + ': ' + str(error))
            raise
        finally:
            faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    sys.exit(main())
