"""One fixed 60k-evaluation -> human-conditioned training gate.

No allocation request, evaluation mutation, task queue, alternate command,
checkpoint fallback, or automatic restart is provided by this launcher.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import socket
import subprocess
import time
import traceback

ROOT = Path('/home/dengjjgroup/zhuangxy/vlajepa_context_scaling')
EXPERIMENT = ROOT / 'experiments/20261128_k50h32_human_condition/quarter_budget_acc10_20261128'
CODE = EXPERIMENT / 'code'
EVALUATION = ROOT / 'robotwin_eval/20261128_h50k32_step60000_full50'
CONFIG = CODE / 'configs/human_native_12fps_formal.yaml'
PREFLIGHT = ROOT / 'robotwin_validation/h50_k32_stage_a_20261125_8gpu/preflight_train/preflight.json'
PYTHON = ROOT / 'eval/envs/model/bin/python'
BINDING = EXPERIMENT / 'audit/formal_launch_binding.json'
JOB = '1355803'
NODE = 'gnode05'
CHECKPOINT_SHA = 'c8834fe334101fa93e0522392628fdd92e9be85abd9f0efef244bf3cb6b64835'
UUIDS = ('GPU-e112b90e-4f5e-c4e5-68e8-c16a8d814a7f', 'GPU-88ea1303-f689-5302-6766-fe18d94423ee',
         'GPU-d7959100-2f0a-9ead-b39c-288de4bfc0dd', 'GPU-7fce3d91-9d8e-88ca-464b-bd0c4157552e',
         'GPU-903de3c8-6a8d-abc9-d7ab-3297f977a253', 'GPU-5eb4a055-7b9a-db3a-4b13-40aacf830bc2',
         'GPU-e1a987af-e00f-29cd-7a74-00bcd7ae7219', 'GPU-9e20c409-7761-2d39-3ea5-baa5a2a78efd')
REQUIRED_CODE = {'cluster/hanhai/start_human_after_eval.py', 'robotwin_adapt/human_train.py',
    'robotwin_adapt/human_demo.py', 'robotwin_adapt/human_inputs.py', 'robotwin_adapt/human_eval.py',
    'robotwin_adapt/data.py', 'robotwin_adapt/runtime.py', 'robotwin_adapt/policy.py',
    'starVLA/model/framework/VLA_JEPA.py', 'starVLA/model/modules/vlm/QWen3.py',
    'robotwin_adapt/human_prefetch.py', 'robotwin_adapt/qwen_inputs.py',
    'robotwin_adapt/task_sampling.py'}
GAP_POLICY = 'finished_with_infrastructure_gaps'
PINNED_MISSING_SCENES = [
    dict(group='seen', task='place_fan', seed=0, episode_seed=900007),
    dict(group='unseen', task='move_stapler_pad', seed=0, episode_seed=100008),
]


class GateBlocked(RuntimeError):
    pass


class GateStopped(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise GateBlocked(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value, *, create_only=False):
    path = Path(path)
    if create_only:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def process_identity(pid):
    # Field 22 of Linux /proc/PID/stat; account for spaces in the process name.
    raw = Path(f'/proc/{pid}/stat').read_text()
    return raw[raw.rfind(')') + 2:].split()[19]


def state(name, **details):
    value = dict(state=name, pid=os.getpid(), gate_process_start=process_identity(os.getpid()),
        at_beijing=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        evaluation_root=str(EVALUATION), experiment_root=str(EXPERIMENT), **details)
    save_json(EXPERIMENT / 'audit/formal_training_state.json', value)
    print(json.dumps(value), flush=True)


def check_stop(experiment=EXPERIMENT, evaluation=EVALUATION):
    markers = [evaluation / 'pause_requested.json', experiment / 'stop_requested.json',
               experiment / 'audit/formal_training_stop_requested.json']
    found = [str(path) for path in markers if path.exists()]
    if found:
        raise GateStopped('Explicit pause/stop marker: ' + ', '.join(found))


def canonical_scenes(scenes):
    require(isinstance(scenes, list), 'Missing scenes must be an explicit list')
    for row in scenes:
        require(isinstance(row, dict) and set(row) == {'group', 'task', 'seed', 'episode_seed'}
                and row['group'] in {'seen', 'unseen'} and isinstance(row['task'], str)
                and type(row['seed']) is int and row['seed'] == 0
                and type(row['episode_seed']) is int and row['episode_seed'] >= 0,
                'Invalid missing-scene tuple')
    values = sorted((r['group'], r['task'], r['seed'], r['episode_seed']) for r in scenes)
    require(len(values) == len(set(values)), 'Duplicate missing-scene authorization')
    return [dict(group=g, task=t, seed=s, episode_seed=e) for g, t, s, e in values]


def completion_policy(value):
    policy = value.get('completion_policy', 'full_500')
    require(policy in {'full_500', GAP_POLICY}, 'Unknown evaluation completion policy')
    allowed = canonical_scenes(value.get('allowed_missing_scenes', []))
    if policy == GAP_POLICY:
        require(value.get('user_authorized_infrastructure_gaps') is True,
                'Starting after infrastructure gaps requires the explicit new user authorization')
        require(allowed == canonical_scenes(PINNED_MISSING_SCENES),
                'Only the two specifically authorized infrastructure gaps may be accepted')
    else:
        require(not allowed, 'The full-500 policy cannot authorize missing scenes')
    return dict(completion_policy=policy, allowed_missing_scenes=allowed,
                user_authorized_infrastructure_gaps=value.get('user_authorized_infrastructure_gaps') is True)


def verify_binding(code=CODE, config=CONFIG, binding_path=BINDING):
    value = read(binding_path)
    require(value.get('schema') == 'human_formal_launch_v1', 'Unknown formal launch binding schema')
    policy = completion_policy(value)
    require(value.get('config_sha256') == sha256(config), 'Formal configuration SHA256 changed')
    files = value.get('code_files')
    require(isinstance(files, dict) and REQUIRED_CODE <= set(files), 'Required code hashes are missing')
    for name, digest in files.items():
        path = PurePosixPath(name)
        require(not path.is_absolute() and '..' not in path.parts and '\\' not in name,
                'Code binding path must remain relative to the independent code directory')
        require(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest), 'Invalid code hash')
        target = code / name
        require(target.is_file() and code.resolve() in target.resolve().parents,
                'Code binding leaves its fixed directory: ' + name)
        require(sha256(target) == digest, 'Code SHA256 changed: ' + name)
    import yaml
    settings = yaml.safe_load(Path(config).read_text(encoding='utf-8'))
    require(settings.get('source_checkpoint_sha256') == CHECKPOINT_SHA,
            'Formal training must use the reviewed 60000-step source')
    require(settings.get('human_mode') == 'native_video' and settings.get('human_fps') == 12,
            'Formal training human input recipe changed')
    require(settings.get('expected_world_size') == 8, 'Formal training requires eight ranks')
    require(settings.get('gradient_accumulation_steps') == settings.get('fixed_gradient_accumulation_steps') == 10,
            'Quarter-budget training must retain TEN accumulation microbatches')
    require(settings.get('batch_size') == 1 and settings.get('expected_effective_batch') == 80,
            'Quarter-budget training requires batch1 per rank and effective batch80')
    require(settings.get('human_video_max_pixels') == 6291456 and settings.get('human_video_min_pixels') == 4096,
            'Formal human video must use the explicit quarter pixel budget')
    require(settings.get('num_workers') in (4, 8), 'Formal workers must be the measured 4 or 8 per rank')
    require(type(settings.get('max_steps')) is int and settings['max_steps'] > 0,
            'Formal training endpoint must be an explicit positive update count')
    output = Path(settings['output']).resolve()
    require(output != EXPERIMENT and EXPERIMENT in output.parents, 'Output leaves the fixed experiment')
    require(not output.exists(), 'Training output already exists; no restart or duplicate launch')
    return dict(binding_sha256=sha256(binding_path), config_sha256=sha256(config),
                code_files=len(files), output=str(output), git_commit=value.get('git_commit'),
                expected_new_run_steps=settings['max_steps'], **policy)


def evaluation_ready(evaluation=EVALUATION, *, policy='full_500'):
    require(policy in {'full_500', GAP_POLICY}, 'Unknown evaluation completion policy')
    supervisor_path = evaluation / 'audit/after_training_state.json'
    completion_path = evaluation / 'completion.json'
    supervisor = read(supervisor_path) if supervisor_path.is_file() else {}
    completion = read(completion_path) if completion_path.is_file() else {}
    terminal_failures = {'FAILED', 'BLOCKED', 'PAUSED', 'CANCELLED_BY_EVALUATION_PAUSE'}
    if policy == 'full_500':
        terminal_failures.add('INCOMPLETE')
    require(supervisor.get('state') not in terminal_failures,
            'Evaluation did not complete successfully: ' + str(supervisor.get('state')))
    finished_states = {'COMPLETE', 'INCOMPLETE'} if policy == GAP_POLICY else {'COMPLETE'}
    if supervisor.get('state') not in finished_states:
        return False, dict(supervisor_state=supervisor.get('state'),
                          completed_records=completion.get('completed_records'))
    require(supervisor.get('checkpoint_sha256') == CHECKPOINT_SHA, 'Supervisor checkpoint differs')
    require(supervisor.get('expected_video_tasks') == 50 and supervisor.get('missing_task_videos') == [],
            'Evaluation supervisor has incomplete task-video coverage')
    if policy == GAP_POLICY:
        require(supervisor.get('controller_returncode') == 0, 'Evaluation controller did not exit cleanly')
    expected_count = 500 if supervisor['state'] == 'COMPLETE' else 498
    require(completion.get('state') == supervisor['state'] and completion.get('expected_records') == 500
            and completion.get('completed_records') == expected_count,
            'Evaluation completion count does not match the authorized terminal boundary')
    return True, dict(supervisor_state=supervisor['state'], completed_records=expected_count,
                      formal_full_suite_score_available=expected_count == 500)


def verify_records(evaluation=EVALUATION, *, policy='full_500', allowed_missing_scenes=None):
    require(policy in {'full_500', GAP_POLICY}, 'Unknown evaluation completion policy')
    allowed = canonical_scenes(allowed_missing_scenes or [])
    if policy == GAP_POLICY:
        require(allowed == canonical_scenes(PINNED_MISSING_SCENES), 'Infrastructure gaps differ from the fixed authorization')
    else:
        require(not allowed, 'The full-500 policy cannot authorize missing scenes')
    config = read(evaluation / 'protocol.json')
    require(config.get('equivalent_step') == 60000 and config.get('checkpoint_sha256') == CHECKPOINT_SHA,
            'Evaluation protocol is not the reviewed 60000-step baseline')
    require(config.get('predicted_horizon') == 50 and config.get('execute_steps') == 32,
            'Evaluation action protocol changed')
    groups = read(evaluation / 'task_split.json')['tasks']
    require(set(groups) == {'seen', 'unseen'} and len(groups['seen']) == 43 and len(groups['unseen']) == 7,
            'Evaluation is not the fixed 43/7 task split')
    tasks = groups['seen'] + groups['unseen']
    require(len(set(tasks)) == 50 and all(re.fullmatch(r'[a-z][a-z0-9_]*', t) for t in tasks),
            'Duplicate or invalid evaluation task')
    input_digest = sha256(evaluation / 'inputs.binding.json')
    expected_records = set()
    missing_scenes = []
    bank_count = 0
    for group, selected in groups.items():
        for task in selected:
            folder = evaluation / 'tasks' / group / task
            bank_path = folder / 'seed_bank.json'
            bank = read(bank_path)
            seeds = bank['accepted_seeds']['0'][task]
            instructions = bank['instructions']['0'][task]
            require(len(seeds) == len(set(seeds)) == 10 and all(type(s) is int and s >= 0 for s in seeds),
                    'Task does not contain ten unique original scene seeds: ' + task)
            bank_digest = sha256(bank_path)
            binding = read(folder / 'binding.json')
            require(binding.get('task') == task and binding.get('group') == group
                    and binding.get('checkpoint_sha256') == CHECKPOINT_SHA
                    and binding.get('seed_bank_sha256') == bank_digest
                    and binding.get('input_binding_sha256') == input_digest
                    and binding.get('predicted_horizon') == 50 and binding.get('execute_steps') == 32
                    and binding.get('renderer', {}).get('official_rt_protocol') is True,
                    'Task binding is invalid: ' + task)
            bank_count += 1
            for seed in seeds:
                path = folder / 'records' / f'{seed}.json'
                expected_records.add(path)
                if not path.is_file() and policy == GAP_POLICY:
                    missing_scenes.append(dict(group=group, task=task, seed=0, episode_seed=seed))
                    continue
                row = read(path)
                require(row.get('task') == task and row.get('seed') == 0 and row.get('episode_seed') == seed
                        and row.get('checkpoint_sha256') == CHECKPOINT_SHA
                        and row.get('seed_bank_sha256') == bank_digest
                        and row.get('instruction') == instructions.get(str(seed))
                        and isinstance(row.get('instruction'), str)
                        and row.get('predicted_horizon') == 50 and row.get('execute_steps') == 32
                        and row.get('renderer_mode') == 'rt' and row.get('diagnostic_only') is False
                        and type(row.get('success')) is bool, 'Invalid formal evaluation record: ' + str(path))
    actual = set(evaluation.glob('tasks/*/*/records/*.json'))
    require(len(expected_records) == 500 and actual <= expected_records, 'Missing or extra formal scene records')
    missing_scenes = canonical_scenes(missing_scenes)
    if policy == 'full_500':
        require(actual == expected_records, 'Missing or extra formal scene records')
    else:
        require(missing_scenes in ([], allowed), 'Actual missing scenes differ from the two authorized infrastructure gaps')
        require(len(actual) + len(missing_scenes) == 500, 'Record count differs from the authorized missing tuples')
    completion = read(evaluation / 'completion.json')
    require(completion.get('completed_records') == len(actual), 'Completion claim differs from actual valid records')
    require(len(list(evaluation.glob('tasks/*/*/seed_bank.json'))) == bank_count == 50,
            'Extra or missing fixed scene bank')
    record_manifest = [(str(path.relative_to(evaluation)), sha256(path)) for path in sorted(actual)]
    record_digest = hashlib.sha256(json.dumps(record_manifest, separators=(',', ':')).encode()).hexdigest()
    return dict(valid_records=len(actual), expected_records=500, valid_tasks=50,
                missing_scenes=missing_scenes, formal_full_suite_score_available=not missing_scenes,
                records_manifest_sha256=record_digest, checkpoint_sha256=CHECKPOINT_SHA,
                completion_sha256=sha256(evaluation / 'completion.json'),
                supervisor_sha256=sha256(evaluation / 'audit/after_training_state.json'))


def allocation_ready():
    result = subprocess.run(['squeue', '-j', JOB, '-h', '-o', '%T|%N'],
                            capture_output=True, text=True, timeout=30, check=True)
    require(result.stdout.strip() == 'RUNNING|' + NODE,
            'Existing allocation is no longer running on the reviewed node: ' + result.stdout)


def idle_step_names(text):
    names = [row.strip() for row in text.splitlines() if row.strip()]
    return [name for name in names if name not in {'batch', 'extern'}]


def steps_idle():
    result = subprocess.run(['squeue', '-s', '-j', JOB, '-h', '-o', '%j'],
                            capture_output=True, text=True, timeout=30, check=True)
    busy = idle_step_names(result.stdout)
    return not busy, busy


def validate_gpu_probe(value):
    require(value.get('host') == NODE, 'GPU probe ran on the wrong node')
    rows = [row.split(',') for row in value['gpus'].splitlines() if row.strip()]
    require(len(rows) == 8 and {row[0].strip() for row in rows} == set(UUIDS), 'Allocated GPU UUIDs changed')
    require(all(len(row) == 2 and 0 <= int(row[1]) <= 256 for row in rows),
            'An allocated GPU is not idle (256 MiB limit); training was not started')
    require(not value['processes'].strip(), 'Compute processes remain on an allocated GPU')
    return value


def gpu_idle_probe():
    script = "import json,socket,subprocess;print(json.dumps(dict(host=socket.gethostname().split('.')[0],gpus=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True),processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True))))"
    command = ['srun', '--jobid=' + JOB, '--overlap', '--exact', '--nodes=1', '--ntasks=1',
        '--cpus-per-task=8', '--gres=gpu:a100:8', '--nodelist=' + NODE, '--time=00:02:00',
        '--job-name=human-formal-idle-probe', '/usr/bin/python3', '-c', script]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=True)
    return validate_gpu_probe(json.loads(result.stdout))


def training_command():
    # srun launches one torchrun parent with all eight GPUs from the existing allocation.
    return ['srun', '--jobid=' + JOB, '--overlap', '--exact', '--nodes=1', '--ntasks=1',
        '--cpus-per-task=64', '--cpu-bind=none', '--gres=gpu:a100:8', '--nodelist=' + NODE,
        '--job-name=human-quarter-acc10', '/usr/bin/env', 'CUDA_VISIBLE_DEVICES=' + ','.join(UUIDS),
        'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2',
        'TOKENIZERS_PARALLELISM=false', 'PYTHONDONTWRITEBYTECODE=1', 'HF_HUB_OFFLINE=1',
        'TRANSFORMERS_OFFLINE=1', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        str(PYTHON), '-u', '-m', 'torch.distributed.run',
        '--standalone', '--nnodes=1', '--nproc_per_node=8', '--module', 'robotwin_adapt.human_train',
        '--config', str(CONFIG), '--preflight-report', str(PREFLIGHT)]


def latest_training_update(output):
    """An srun PID is not evidence that a model update has occurred."""
    path = Path(output) / 'metrics.jsonl'
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        size = path.stat().st_size
        stream.seek(max(0, size - 16384))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue  # The writer may be midway through its newest append.
        if type(row.get('new_run_step')) is int and row['new_run_step'] >= 1:
            return {key: row.get(key) for key in ('new_run_step', 'total_loss', 'action_loss',
                    'wm_loss', 'learning_rate', 'peak_allocated_gib', 'world_size')}
    return None


@contextmanager
def exclusive_lock(path):
    import fcntl
    with Path(path).open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def require_scope():
    require(Path(__file__).resolve() == CODE / 'cluster/hanhai/start_human_after_eval.py',
            'The fixed gate must run from the independent experiment code directory')
    require(not any(p.is_symlink() for p in (EXPERIMENT, *EXPERIMENT.parents)), 'Symlinked experiment root')
    require((EXPERIMENT / 'audit').is_dir() and (EXPERIMENT / 'logs').is_dir(), 'Deployment is incomplete')


def run(check_only=False, wait_seconds=86400, poll_seconds=60):
    require_scope()
    deadline = time.monotonic() + wait_seconds
    with exclusive_lock(EXPERIMENT / 'audit/formal_training.lock'):
        claim_path = EXPERIMENT / 'audit/formal_training_claim.json'
        require(not claim_path.exists(), 'A launch claim already exists; automatic retries are disabled')
        binding = verify_binding()
        while True:
            check_stop()
            allocation_ready()
            ready, evidence = evaluation_ready(policy=binding.get('completion_policy', 'full_500'))
            if ready:
                idle, busy = steps_idle()
            else:
                idle, busy = False, []
            if ready and idle:
                try:
                    # Evaluation controller/recovery both use this lock. Never signal them.
                    with exclusive_lock(EVALUATION / 'controller.lock'):
                        check_stop()
                        refreshed = verify_binding()
                        require(refreshed.get('binding_sha256') == binding.get('binding_sha256'),
                                'Launch binding changed while the gate was waiting')
                        binding = refreshed
                        require(evaluation_ready(policy=binding.get('completion_policy', 'full_500'))[0],
                                'Evaluation completion changed while acquiring lock')
                        records = verify_records(policy=binding.get('completion_policy', 'full_500'),
                            allowed_missing_scenes=binding.get('allowed_missing_scenes', []))
                        allocation_ready()
                        require(steps_idle()[0], 'A step started while checking the launch boundary')
                        probe = gpu_idle_probe()
                        check_stop()
                        if check_only:
                            state('CHECKED_NOT_LAUNCHED', **binding, evaluation=records, gpu_probe=probe)
                            return 0
                        command = training_command()
                        claim = dict(gate_pid=os.getpid(), gate_process_start=process_identity(os.getpid()),
                            command=command, **binding, evaluation=records, gpu_probe=probe)
                        save_json(claim_path, claim, create_only=True)
                        log_path = EXPERIMENT / 'logs/formal_training.log'
                        with log_path.open('x', encoding='utf-8') as log:
                            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True, cwd=CODE,
                                env=dict(os.environ, SLURM_EXPORT_ENV='ALL', SRUN_EXPORT_ENV='ALL'))
                            child_identity = process_identity(child.pid)
                            state('TRAINING_LAUNCHING', child_pid=child.pid, child_process_start=child_identity,
                                  log=str(log_path), **binding, evaluation=records)
                        break
                except BlockingIOError:
                    busy = ['evaluation-controller-lock']
            if check_only:
                state('CHECKED_WAITING', **binding, evaluation=evidence, busy_steps=busy)
                return 2
            require(time.monotonic() < deadline, 'Evaluation/resources did not reach the boundary within the bounded wait')
            state('WAITING_FOR_EVALUATION' if not ready else 'WAITING_FOR_RESOURCES',
                  **binding, evaluation=evidence, busy_steps=busy)
            time.sleep(min(poll_seconds, max(0, deadline-time.monotonic())))

        # The launch claim persists even after failure: never silently restart a partial run.
        while child.poll() is None:
            if (EXPERIMENT / 'stop_requested.json').exists() or (EXPERIMENT / 'audit/formal_training_stop_requested.json').exists():
                if process_identity(child.pid) == child_identity:
                    os.killpg(child.pid, signal.SIGTERM)
                state('TRAINING_STOP_REQUESTED', child_pid=child.pid, child_process_start=child_identity)
                child.wait(timeout=120)
                raise GateStopped('Formal training stop marker was observed')
            update = latest_training_update(binding['output'])
            if update is not None:
                state('TRAINING_RUNNING', child_pid=child.pid, child_process_start=child_identity,
                      latest_update=update, **binding)
            time.sleep(poll_seconds)
        code = child.wait()
        require(code == 0, 'Formal training process failed, returncode=' + str(code))
        completion = read(Path(binding['output']) / 'training_complete.json')
        require(completion.get('new_run_steps') == binding['expected_new_run_steps'],
                'Training exited without the exact configured endpoint')
        state('TRAINING_COMPLETE', returncode=code, completion=completion, **binding)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--wait-seconds', type=int, default=86400)
    parser.add_argument('--poll-seconds', type=int, default=60)
    args = parser.parse_args(argv)
    if not 1 <= args.wait_seconds <= 86400 or not 1 <= args.poll_seconds <= 60:
        parser.error('Wait must be 1..86400 seconds; poll must be 1..60 seconds')
    try:
        return run(args.check_only, args.wait_seconds, args.poll_seconds)
    except BlockingIOError:
        print(json.dumps(dict(state='REFUSED_DUPLICATE_ACTIVE_GATE')), flush=True)
        return 73
    except GateStopped as error:
        state('STOPPED', reason=str(error))
        return 75
    except BaseException as error:
        state('BLOCKED' if isinstance(error, GateBlocked) else 'FAILED',
              error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
