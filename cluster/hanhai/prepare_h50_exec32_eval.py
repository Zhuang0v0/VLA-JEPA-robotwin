"""Prepare a separate H50/K32 four-GPU harness from the verified H7/K7 template.

This command writes new files only. It neither starts an evaluator nor edits the
current H7 evaluations. Run it after a genuine H50 checkpoint has been trained.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shlex

SERVER_ROOT = Path('/home/dengjjgroup/zhuangxy/vlajepa_context_scaling')
TEMPLATE_SHA256 = {
    'common.py': '139b4db65f197d5a23d92d64edd0af063af79dcd471641ae668a99f0853729c4',
    'controller.py': '59847881f0736bc00e49506bc07d1b9dec3ed70344edacd4cb75324c1ab57b32',
    'eval_worker.py': '172529909e8408f67b8827621b0e59b77b20b148f62b1585d073caf42398da5a',
    'eval_job.sh': 'd7f81e0e1b5ca912be9ffcde44f7fb487f8f21a4576b300b0517af891eba1937',
    'prepare_code.py': 'af4667fdc0f7d2b2771f2d660dcdabb357e2f9ce2d074c973f11b2e09fba2927',
    'renderer_runtime.py': '0a4d925606bb5ce938bf8bba9541166ab2a65e5ed1fe26469ecfad482570732a',
    'policy_camera_runtime.py': '140dfc5c41de019ce6b50f33f6dc52cb3bc98c5b9507bf55457711fd5331f9b9',
    'curobo_graph_alias_runtime.py': '1bd15ef480ca1622ce30c9b17672fff795f1542e36a856c176a0666cc8e25c90',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def replace_function(source, name, body):
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1]) + body.rstrip() + '\n' + ''.join(lines[node.end_lineno:])


def change_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Reviewed template no longer has exactly one expected patch: ' + old)
    return source.replace(old, new, 1)


def validate_slots(slots):
    if len(slots) != 4 or len({s['uuid'] for s in slots}) != 4:
        raise ValueError('Supply exactly four distinct allocated GPUs')
    for slot in slots:
        if (re.fullmatch(r'\d+', str(slot['job'])) is None
                or re.fullmatch(r'[a-zA-Z0-9_-]+', slot['node']) is None
                or re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', slot['uuid']) is None):
            raise ValueError('Invalid explicit allocation/node/GPU UUID slot')
    for job in {s['job'] for s in slots}:
        if len({s['node'] for s in slots if s['job'] == job}) != 1:
            raise ValueError('Each selected allocation must be on one known node')


def generated_common(source, root, run, out, slots):
    source = change_once(source, "ROOT = Path('/home/dengjjgroup/zhuangxy/vlajepa_context_scaling')", f'ROOT = Path({str(root)!r})')
    source = change_once(source, "EXPECTED_RUN = ROOT / 'robotwin_training/20261123_4a100_recover15000'", f'EXPECTED_RUN = Path({str(run)!r})')
    source = change_once(source, "EXPECTED_OUT = ROOT / 'robotwin_eval/20261124_30000_rt_exec7'", f'EXPECTED_OUT = Path({str(out)!r})\nEXPECTED_SLOTS = {slots!r}')
    body = '''def validate_config(config):
    if config['equivalent_step'] != 30000 or config['new_run_step'] != 30000:
        raise ValueError('Require the independent H50 training step-30000 checkpoint')
    if Path(config['run']) != EXPECTED_RUN or Path(config['code_path']) != EXPECTED_OUT / 'code':
        raise ValueError('H50 model source/output binding changed')
    if config.get('renderer_mode') != 'rt':
        raise ValueError('Only the original RT rendering protocol is selected')
    if (config['seeds'] != [0] or config['trials_per_task'] != 10
            or config['predicted_horizon'] != 50 or config['execute_steps'] != 32):
        raise ValueError('Require the fixed H50/K32 43-seen/7-unseen monitoring protocol')
    if config['slots'] != EXPECTED_SLOTS:
        raise ValueError('The explicitly selected GPU allocation changed')
    for key in ('checkpoint_sha256', 'model_config_sha256', 'statistics_sha256'):
        if re.fullmatch('[0-9a-f]{64}', config[key]) is None:
            raise ValueError('Missing immutable model/config/statistics hash')
    return config
'''
    source = replace_function(source, 'validate_config', body)
    source = change_once(source, "row.get('predicted_horizon') != 7 or row.get('execute_steps') != 7", "row.get('predicted_horizon') != 50 or row.get('execute_steps') != 32")
    source = source.replace('predict-seven execute-seven episode', 'predict-fifty execute-thirty-two episode')
    source = change_once(source, 'predicted_horizon=7, execute_steps=7, per_task=per_task', 'predicted_horizon=50, execute_steps=32, per_task=per_task')
    source = change_once(source, "'new_run_step': 15000", "'new_run_step': 30000")
    ast.parse(source)
    return source


def prepare(root, run, checkpoint, out, template, slots, seed_reuse_root=None):
    root, run, checkpoint, out, template = map(lambda p: Path(p).resolve(), (root, run, checkpoint, out, template))
    validate_slots(slots)
    if out == template or out in template.parents or template in out.parents:
        raise ValueError('New evaluation output must be separate from the live H7/K7 template')
    if checkpoint.parent != run / 'full' or checkpoint.name != 'step-30000.pt':
        raise ValueError('Use the independent H50 run/full/step-30000.pt, not an H7 or warmstart checkpoint')
    model_config = json.loads((run / 'full/model_config.json').read_text(encoding='utf-8'))
    action = model_config['framework']['action_model']
    if action['action_horizon'] != 50 or action['future_action_window_size'] != 49:
        raise ValueError('The completed training run is not an H50 model')
    statistics = json.loads((run / 'full/statistics.json').read_text(encoding='utf-8'))
    if statistics['action_horizon'] != 50 or statistics['video_frames'] != 8:
        raise ValueError('Require newly fitted H50 statistics, not statistics from an H7 run')
    if (statistics.get('tail_padding') != 'repeat_last'
            or statistics.get('padded_action_supervision') != 'terminal_absolute_hold'):
        raise ValueError('Require the H50 repeat-last hold-target training statistics')
    runtime = json.loads((run / 'full/runtime-rank0.json').read_text(encoding='utf-8'))
    execution = runtime['execution_recipe']
    if execution['predicted_action_horizon'] != 50 or execution['execute_steps'] != 32:
        raise ValueError('The recorded training execution recipe is not H50/K32')
    published = [json.loads(line) for line in (run / 'full/checkpoints.jsonl').read_text(encoding='utf-8').splitlines()]
    final = [row for row in published if row.get('step') == 30000 and Path(row['path']).resolve() == checkpoint]
    if len(final) != 1 or final[0]['bytes'] != checkpoint.stat().st_size:
        raise ValueError('The checkpoint is not the final model published by this H50 training run')
    sources = {}
    for name, expected in TEMPLATE_SHA256.items():
        if sha256(template / name) != expected:
            raise ValueError('Audited runtime template changed; review before generating: ' + name)
        sources[name] = (template / name).read_text(encoding='utf-8')
    sources['common.py'] = generated_common(sources['common.py'], root, run, out, slots)
    sources['controller.py'] = change_once(sources['controller.py'], "'--gres=gpu:a100:2'", "'--gres=gpu:a100:' + str(sum(s['job'] == slot['job'] for s in config['slots']))")
    sources['controller.py'] = change_once(sources['controller.py'], 'vlj-30k7-', 'vlj-h50k32-')
    guard = """    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader,nounits'], text=True)
    competing = [row for row in processes.splitlines() if slot['uuid'] in row
                 and row.split(',')[0].strip() != str(os.getpid())]
    if competing:
        raise PauseEvaluation('The selected GPU already has another compute process; do not share it')
"""
    sources['eval_worker.py'] = change_once(sources['eval_worker.py'],
        "    free, total = torch.cuda.mem_get_info()\n", guard + "    free, total = torch.cuda.mem_get_info()\n")
    sources['eval_job.sh'] = change_once(sources['eval_job.sh'], 'ROOT=/home/dengjjgroup/zhuangxy/vlajepa_context_scaling', 'ROOT=' + shlex.quote(str(root)))
    config = dict(kind='training_monitor', equivalent_step=30000, new_run_step=30000,
                  run=str(run), code_path=str(out / 'code'), checkpoint=str(checkpoint),
                  checkpoint_sha256=sha256(checkpoint),
                  model_config_sha256=sha256(run / 'full/model_config.json'),
                  statistics_sha256=sha256(run / 'full/statistics.json'),
                  manifest=str(root / 'data/robotwin_eef/train_manifest.json'),
                  seed_source_root=str(root / 'robotwin_eval/20261122_4a100_milestones'),
                  seed_reuse_root=str(seed_reuse_root or root / 'robotwin_eval/20261124_30000_rt_exec7'), renderer_mode='rt', task_config='demo_clean',
                  seeds=[0], trials_per_task=10, predicted_horizon=50, execute_steps=32,
                  minimum_free_gpu_gib=60, initialization_idle_timeout_seconds=300,
                  native_idle_timeout_seconds=180, episode_wall_timeout_seconds=18000,
                  maximum_infrastructure_retries=2, slots=slots, scheduling='dynamic_task_queue')
    for name, text in sources.items():
        if name.endswith('.py'):
            ast.parse(text)
    out.mkdir(parents=True, exist_ok=False)
    for name, text in sources.items():
        (out / name).write_text(text, encoding='utf-8', newline='\n')
    (out / 'protocol.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    provenance = dict(state='PREPARED_NOT_LAUNCHED', template=str(template), template_sha256=TEMPLATE_SHA256,
                      generated_sha256={n: sha256(out / n) for n in sources},
                      prepared_protocol=config,
                      training_runtime_sha256=sha256(run / 'full/runtime-rank0.json'),
                      training_checkpoint_log_sha256=sha256(run / 'full/checkpoints.jsonl'),
                      patches=['Independent H50/K32 checkpoint and scoring binding',
                               'Explicit four-GPU UUID slots; per-allocation GPU count',
                               'Dynamic task queue, camera/planner runtime and failure handling retained'],
                      records_copied=False, seed_banks_copied=False,
                      validation_commands=[['/opt/python/3.10.14/bin/python3.10', str(out / 'prepare_code.py')],
                                           ['/opt/python/3.10.14/bin/python3.10', str(out / 'controller.py')]],
                      launch_command=['/opt/python/3.10.14/bin/python3.10', str(out / 'controller.py'), '--launch'])
    (out / 'preparation.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=SERVER_ROOT)
    parser.add_argument('--run', type=Path, required=True, help='Independent H50 training directory containing code/ and full/')
    parser.add_argument('--checkpoint', type=Path, help='Defaults to RUN/full/step-30000.pt')
    parser.add_argument('--output', type=Path, required=True, help='New, nonexistent H50/K32 evaluation output root')
    parser.add_argument('--template', type=Path, default=Path(__file__).resolve().parent / 'h50_exec32_eval_template',
                        help='Bundled verified H7/K7 runtime source; read only')
    parser.add_argument('--seed-reuse-root', type=Path, help='Existing scene bank root; never copy its scores')
    parser.add_argument('--slots', type=Path, required=True, help='JSON list of four explicitly selected job/node/GPU UUID objects')
    args = parser.parse_args()
    template = args.template
    checkpoint = args.checkpoint or args.run / 'full/step-30000.pt'
    result = prepare(args.root, args.run, checkpoint, args.output, template,
                     json.loads(args.slots.read_text(encoding='utf-8')), args.seed_reuse_root)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
