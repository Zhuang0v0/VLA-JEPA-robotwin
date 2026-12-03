"""Short, isolated runs through the real human_train path; never save weights.

Examples (launch with the same eight-rank Accelerate configuration as training)::

    accelerate launch ... -m robotwin_adapt.profile_human_training \
      --config formal.yaml --preflight-report robot_preflight.json \
      --output /experiment/diagnostics/stages --updates 4 --profile-update 3 --torch-trace

    # Uninstrumented throughput comparison; global batch remains 8 * 2 * 5 = 80.
    accelerate launch ... -m robotwin_adapt.profile_human_training \
      --config formal.yaml --preflight-report robot_preflight.json \
      --output /experiment/diagnostics/b2a5 --updates 4 --profile-update 0 \
      --batch-size 2 --gradient-accumulation-steps 5

Only process-local wrappers are installed. human_train.py, its DDP reducer,
losses, optimizer, source checkpoint and LR schedule are unchanged. The driver
stops at the existing synchronized end-of-update memory-reset boundary. A
fresh optimizer is discarded. Profiled timing is diagnostic, not throughput.
All imports at module scope are standard-library so contracts can run on CPU
machines without torch installed.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack, nullcontext
import copy
import functools
import inspect
import json
import os
from pathlib import Path
import threading
import time
from types import MethodType
from unittest.mock import patch


class DiagnosticComplete(Exception):
    """Expected exit, raised after an original training update is fully logged."""


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def diagnostic_settings(settings, *, output, updates, profile_update,
                        batch_size=None, gradient_accumulation_steps=None,
                        gradient_checkpointing=None, num_workers=None):
    """Retain formal schedule and source; require a new, separate output tree."""
    if type(updates) is not int or not 1 <= updates <= 100:
        raise ValueError('updates must be an integer in [1,100]')
    if type(profile_update) is not int or not 0 <= profile_update <= updates:
        raise ValueError('profile_update must be zero (off) or an observed update')
    if settings.get('max_steps', 0) <= updates:
        raise ValueError('Keep formal max_steps >= updates+1; do not shorten the LR schedule')
    original = Path(settings['output']).resolve()
    target = Path(output).resolve()
    root = Path(settings['experiment_root']).resolve()
    source = Path(settings['source_run']).resolve()
    if (root not in target.parents or target == original or original in target.parents
            or target in original.parents or target == source or source in target.parents
            or target in source.parents):
        raise ValueError('Diagnostic output must be a separate new child of experiment_root')
    # A dedicated subtree keeps diagnostics visibly separate from formal runs.
    if target.relative_to(root).parts[0] not in ('diagnostics', 'profiling', 'benchmarks'):
        raise ValueError('Use experiment_root/{diagnostics,profiling,benchmarks}/NEW_NAME')
    if target.exists():
        raise FileExistsError('Refusing existing diagnostic output: ' + str(target))
    result = copy.deepcopy(settings)
    result['output'] = str(target)
    result['validation_manifest'] = None
    result['validation_every'] = 0
    # Avoid even gathering a full state dict in these disposable short runs.
    result['save_every'] = max(settings['save_every'], updates + 1)
    for key, value in (('batch_size', batch_size),
                       ('gradient_accumulation_steps', gradient_accumulation_steps),
                       ('gradient_checkpointing', gradient_checkpointing),
                       ('num_workers', num_workers)):
        if value is not None:
            result[key] = value
    for key in ('batch_size', 'gradient_accumulation_steps'):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(key + ' must be positive')
    if type(result.get('gradient_checkpointing', True)) is not bool:
        raise ValueError('gradient_checkpointing must be boolean')
    if type(result.get('num_workers', 0)) is not int or result.get('num_workers', 0) < 0:
        raise ValueError('num_workers must be nonnegative')
    world = result.get('expected_world_size')
    expected = result.get('expected_effective_batch')
    if world and expected and result['batch_size'] * result['gradient_accumulation_steps'] * world != expected:
        raise ValueError('Diagnostic comparison must preserve expected_effective_batch')
    return result


class UpdateCounter:
    """Count optimizer updates, not microbatches; testable without torch/CUDA."""
    def __init__(self, accumulation, updates, profile_update):
        self.accumulation = accumulation
        self.updates = updates
        self.profile_update = profile_update
        self.completed = self.micro = 0
        self.pending = False
        self.skipped_updates = 0

    @property
    def active(self):
        return self.profile_update > 0 and self.completed + 1 == self.profile_update and self.micro > 0

    def forward(self):
        if self.pending or self.micro >= self.accumulation:
            raise RuntimeError('Unexpected forward before the original update-end boundary')
        self.micro += 1

    def optimizer(self, sync_gradients, skipped=False):
        if not sync_gradients:
            return
        if self.micro != self.accumulation:
            raise RuntimeError('DDP update did not contain the configured accumulation group')
        if skipped:
            self.skipped_updates += 1
            self.micro = 0
        else:
            self.pending = True

    def boundary(self):
        if not self.pending:
            return False  # Initial memory reset, before the first batch.
        self.completed += 1
        self.pending = False
        self.micro = 0
        return self.completed >= self.updates


def summarize_spans(rows):
    """All module totals are inclusive; parent/child totals must not be added."""
    groups = {}
    for row in rows:
        key = (row['phase'], row['stage'])
        group = groups.setdefault(key, dict(phase=key[0], stage=key[1], calls=0,
                                            cuda_stream_ms_inclusive=0., host_wall_ms_inclusive=0.))
        group['calls'] += 1
        group['cuda_stream_ms_inclusive'] += row['cuda_stream_ms']
        group['host_wall_ms_inclusive'] += row['host_wall_ms']
    return sorted(groups.values(), key=lambda row: (row['phase'], -row['cuda_stream_ms_inclusive']))


def nccl_summary(events):
    """Report actual GPU events separately from CPU c10d enqueue operators."""
    kernels, annotations, host = [], [], []
    for event in events:
        name = str(event.name)
        device = str(getattr(event, 'device_type', '')).upper()
        if 'CUDA' in device and 'nccl' in name.lower():
            interval = getattr(event, 'time_range', None)
            duration = interval.elapsed_us() if interval is not None else getattr(event, 'device_time_total', 0.)
            row = dict(name=name, duration_us=float(duration))
            # Kineto can emit a GPU-side ``nccl:all_reduce`` annotation with
            # exactly the same interval as its ncclDevKernel_* CUDA kernel.
            # Counting both doubles communication activity, even before any
            # compute/communication overlap is considered.
            if name.strip().lower().startswith('nccl:'):
                annotations.append(row)
            else:
                kernels.append(row)
        elif 'CUDA' not in device and any(token in name.lower() for token in ('c10d', 'nccl')):
            host.append(dict(name=name, cpu_time_us=float(getattr(event, 'cpu_time_total', 0.))))
    return dict(gpu_kernel_count=len(kernels), gpu_kernel_duration_sum_ms=sum(x['duration_us'] for x in kernels)/1000,
                gpu_kernels=kernels, gpu_annotation_count=len(annotations),
                gpu_annotation_duration_sum_ms=sum(x['duration_us'] for x in annotations)/1000,
                gpu_annotations=annotations, cpu_enqueue_operators=host,
                interpretation='GPU kernel durations may overlap compute or each other; do not add to or subtract from update wall time. CPU enqueue time is not NCCL GPU duration.')


def resolve_qwen_modules(qwen):
    """Resolve supported Qwen2.5/Qwen3 layouts, failing instead of mislabelling."""
    def choose(paths, required_child):
        for path in paths:
            item = qwen
            for part in path.split('.'):
                item = getattr(item, part, None)
                if item is None:
                    break
            if item is not None and hasattr(item, required_child):
                return path, item
        raise RuntimeError('Cannot identify Qwen module with ' + required_child)
    visual = choose(('model.visual', 'visual'), 'blocks')
    decoder = choose(('model.language_model', 'language_model', 'model'), 'layers')
    return visual, decoder


class StageRecorder:
    """CUDA event spans on the issuing stream; no per-module synchronize."""
    def __init__(self, torch, counter, output, rank, torch_trace=False, trace_ranks=(0,)):
        self.torch, self.counter, self.output, self.rank = torch, counter, Path(output), rank
        self.phase = 'idle'
        self.events, self.observations = [], []
        self.trace_enabled = torch_trace and rank in trace_ranks and counter.profile_update > 0
        self.profiler = None
        self.trace_started = False
        self.module_manifest = {}

    @contextmanager
    def phase_scope(self, phase):
        before = self.phase
        self.phase = phase
        try:
            yield
        finally:
            self.phase = before

    @contextmanager
    def span(self, stage, **detail):
        if not self.counter.active:
            yield
            return
        start = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)
        record = dict(stage=stage, phase=self.phase, microbatch=self.counter.micro, **detail)
        annotation = self.torch.profiler.record_function('diagnostic/' + self.phase + '/' + stage) if self.profiler else nullcontext()
        before = time.perf_counter()
        start.record()
        with annotation:
            try:
                yield
            finally:
                end.record()
                record['host_wall_ms'] = (time.perf_counter() - before) * 1000
                self.events.append((record, start, end))

    def maybe_start_trace(self):
        if (self.trace_enabled and not self.trace_started and self.counter.active
                and self.counter.micro == self.counter.accumulation):
            self.profiler = self.torch.profiler.profile(
                activities=[self.torch.profiler.ProfilerActivity.CPU, self.torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False, profile_memory=False, with_stack=False)
            self.profiler.start()
            self.trace_started = True

    def stop_trace(self, export=True):
        if self.profiler is None:
            return None
        profiler, self.profiler = self.profiler, None
        profiler.stop()
        if not export:
            return None
        stem = f'rank{self.rank}-update{self.counter.profile_update}'
        profiler.export_chrome_trace(str(self.output / ('trace-' + stem + '.json')))
        report = nccl_summary(profiler.events())
        report['scope'] = 'Only the LAST microbatch of this accumulation group, plus its optimizer and original update-end control; this is the DDP-synchronizing microbatch.'
        write_json(self.output / ('nccl-' + stem + '.json'), report)
        return report

    def flush(self):
        # human_train already synchronized all CUDA work before this boundary.
        rows = []
        for row, start, end in self.events:
            rows.append(dict(row, cuda_stream_ms=float(start.elapsed_time(end))))
        report = dict(schema_version=1, rank=self.rank, update=self.counter.profile_update,
            gradient_accumulation_steps=self.counter.accumulation,
            scope='All microbatches of ONE optimizer update on this rank',
            timing_semantics=[
                'CUDA events measure elapsed time on the issuing CUDA stream, including launch/CPU gaps and dependencies, not pure kernel busy time.',
                'Every span is inclusive; parents contain children. Do not add module totals to parents or add host wall to CUDA stream time.',
                'Backward-phase module forward hooks measure activation-checkpoint forward RECOMPUTATION, not gradient-kernel execution.',
                'Backward_total includes gradient kernels, checkpoint recomputation and overlapped DDP communication. Trace is required to separate kernel work.',
                'Qwen visual may run separately for robot images and human video. The decoder sees their combined token sequence.',
                'Frozen VJEPA full and prefix calls are forward-only. Four calls alone do not establish the largest bottleneck.',
                'Instrumentation perturbs this update; use --profile-update 0 for throughput comparisons.'],
            module_manifest=self.module_manifest, summary_inclusive=summarize_spans(rows),
            spans=rows, observations=self.observations)
        write_json(self.output / f'profile-rank{self.rank}-update{self.counter.profile_update}.json', report)
        self.events.clear()

    def install_modules(self, model, stack):
        qwen = model.qwen_vl_interface.model
        (visual_path, visual), (decoder_path, decoder) = resolve_qwen_modules(qwen)
        self.module_manifest = dict(qwen_class=type(qwen).__name__, visual_path=visual_path,
            visual_class=type(visual).__name__, visual_blocks=len(visual.blocks),
            decoder_path=decoder_path, decoder_class=type(decoder).__name__, decoder_layers=len(decoder.layers))

        def hook(module, stage, **detail):
            scopes = defaultdict(list)
            def before(_module, args):
                context = self.span(stage, **detail)
                scopes[threading.get_ident()].append(context)
                context.__enter__()
            def after(_module, args, result):
                scopes[threading.get_ident()].pop().__exit__(None, None, None)
                if self.counter.active and stage == 'qwen_lm_head' and result is not None:
                    self.observations.append(dict(stage=stage, phase=self.phase,
                        microbatch=self.counter.micro, output_shape=list(result.shape)))
            stack.callback(module.register_forward_pre_hook(before).remove)
            # Non-reentrant checkpointing may stop a recomputed block early.
            stack.callback(module.register_forward_hook(after, always_call=True).remove)

        hook(qwen, 'qwen_total')
        hook(visual, 'qwen_visual_total')
        hook(decoder, 'qwen_decoder_total')
        for index, block in enumerate(visual.blocks):
            hook(block, 'qwen_visual_blocks', layer=index)
        for index, block in enumerate(decoder.layers):
            hook(block, 'qwen_decoder_blocks', layer=index)
        if hasattr(qwen, 'lm_head'):
            hook(qwen.lm_head, 'qwen_lm_head')
        hook(model.vj_predictor, 'world_predictor')
        hook(model.action_model, 'action_expert')
        original = model.vj_encoder.get_vision_features
        @functools.wraps(original)
        def vision(*args, **kwargs):
            pixels = kwargs.get('pixel_values_videos', args[0] if args else None)
            with self.span('vjepa_encoder', frames=int(pixels.shape[1]) if pixels is not None else None):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(model.vj_encoder, 'get_vision_features', vision))


def install_runtime_wrappers(torch, recorder, stack):
    """Wrap only call sites, never DDP communication hooks or model tensors."""
    from accelerate import Accelerator
    from accelerate.optimizer import AcceleratedOptimizer
    from . import runtime, world_model, checkpoint
    counter = recorder.counter
    build = runtime.build_model

    @functools.wraps(build)
    def build_model(cfg):
        model = build(cfg)
        if counter.profile_update:
            recorder.install_modules(model, stack)
        forward = model.forward
        @functools.wraps(forward)
        def model_forward(_self, *args, **kwargs):
            counter.forward()
            recorder.maybe_start_trace()
            with recorder.phase_scope('forward'), recorder.span('forward_total'):
                return forward(*args, **kwargs)
        stack.enter_context(patch.object(model, 'forward', MethodType(model_forward, model)))
        return model
    stack.enter_context(patch.object(runtime, 'build_model', build_model))

    def wrap_phase(owner, name, stage, phase):
        original = getattr(owner, name)
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            with recorder.phase_scope(phase), recorder.span(stage):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(owner, name, wrapped))
    wrap_phase(Accelerator, 'backward', 'backward_total', 'backward')
    wrap_phase(Accelerator, 'clip_grad_norm_', 'clip_grad_norm', 'control')
    wrap_phase(Accelerator, 'reduce', 'metrics_reduce', 'control')
    if counter.profile_update:
        wrap_phase(world_model, 'encode_world_states', 'world_encode_with_cpu_preprocess', 'forward')

    step = AcceleratedOptimizer.step
    @functools.wraps(step)
    def optimizer_step(self, *args, **kwargs):
        sync = self.gradient_state.sync_gradients
        context = recorder.span('optimizer_step') if sync else nullcontext()
        with recorder.phase_scope('optimizer'), context:
            result = step(self, *args, **kwargs)
        counter.optimizer(sync, bool(self.step_was_skipped))
        return result
    stack.enter_context(patch.object(AcceleratedOptimizer, 'step', optimizer_step))

    reset = torch.cuda.reset_peak_memory_stats
    @functools.wraps(reset)
    def reset_at_boundary(*args, **kwargs):
        result = reset(*args, **kwargs)
        caller = inspect.currentframe().f_back
        owning_train = caller.f_code.co_name in ('train', '_train') and Path(caller.f_code.co_filename).name == 'human_train.py'
        del caller
        if owning_train and counter.pending:
            selected = counter.active
            if selected:
                recorder.stop_trace()
                recorder.flush()
            if counter.boundary():
                raise DiagnosticComplete()
        return result
    stack.enter_context(patch.object(torch.cuda, 'reset_peak_memory_stats', reset_at_boundary))

    def forbid_snapshot(*args, **kwargs):
        raise RuntimeError('Diagnostic process must never save model/optimizer weights')
    stack.enter_context(patch.object(checkpoint, 'save_model_snapshot', forbid_snapshot))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--preflight-report', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--updates', type=int, default=4, help='Optimizer updates, not microbatches')
    parser.add_argument('--profile-update', type=int, default=3, help='One fully instrumented update; 0 disables profiling')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--gradient-accumulation-steps', type=int)
    parser.add_argument('--gradient-checkpointing', choices=('on', 'off'))
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--torch-trace', action='store_true', help='Trace only last/synchronizing microbatch of selected update')
    parser.add_argument('--trace-ranks', default='0', help='Comma-separated process ranks; default rank0 to limit overhead')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import yaml
    original = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    checkpointing = None if args.gradient_checkpointing is None else args.gradient_checkpointing == 'on'
    settings = diagnostic_settings(original, output=args.output, updates=args.updates,
        profile_update=args.profile_update, batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=checkpointing, num_workers=args.num_workers)
    trace_ranks = tuple(int(rank.strip()) for rank in args.trace_ranks.split(','))
    if any(rank < 0 or rank >= settings.get('expected_world_size', 1) for rank in trace_ranks):
        raise ValueError('trace-ranks must belong to the configured world')
    from . import human_train
    cached, lengths, store, preflight = human_train.prepare_inputs(settings, args.preflight_report)
    import torch
    rank = int(os.environ.get('RANK', '0'))
    counter = UpdateCounter(settings['gradient_accumulation_steps'], args.updates, args.profile_update)
    recorder = StageRecorder(torch, counter, settings['output'], rank, args.torch_trace, trace_ranks)
    try:
        with ExitStack() as stack:
            install_runtime_wrappers(torch, recorder, stack)
            try:
                human_train.train(settings, cached, lengths, store, preflight)
            finally:
                recorder.stop_trace(export=False)
    except DiagnosticComplete:
        pass
    else:
        raise RuntimeError('Original training exited without reaching the diagnostic boundary')
    # All ranks terminate at an existing update boundary; never change DDP hooks.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    report = dict(status='COMPLETE', diagnostic_only=True, optimizer_updates=counter.completed,
        profile_update=args.profile_update, skipped_updates=counter.skipped_updates,
        gradient_accumulation_steps=counter.accumulation, microbatches_per_rank=counter.completed*counter.accumulation,
        batch_size=settings['batch_size'], world_size=settings.get('expected_world_size'),
        effective_batch=settings['batch_size']*counter.accumulation*settings.get('expected_world_size', 1),
        gradient_checkpointing=settings.get('gradient_checkpointing', True), num_workers=settings.get('num_workers', 0),
        formal_output=original['output'], diagnostic_output=settings['output'], source_checkpoint=settings['source_checkpoint'],
        model_or_optimizer_saved=False, validation_run=False, max_steps_preserved=settings['max_steps'],
        lr_schedule='Original max_steps/warmup/step-zero schedule preserved; this is fresh source-weight initialization, not a full optimizer resume.',
        measurement='Instrumented update is not throughput evidence. For batch/checkpointing comparison run profile-update=0 and compare original metrics-rank*.jsonl after first-update warmup.',
        accumulation_meaning='Each optimizer update sums/averages this many local forward/backward microbatches; DDP synchronization occurs on the last one. Eight ranks x batch1 x accum10 = batch80; batch2 x accum5 also =80.')
    write_json(Path(settings['output']) / f'diagnostic-complete-rank{rank}.json', report)
    if rank == 0:
        write_json(Path(settings['output']) / 'diagnostic_complete.json', report)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
