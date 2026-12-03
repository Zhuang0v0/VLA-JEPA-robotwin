"""Prepare complete Qwen human-video inputs inside CPU DataLoader workers.

The shared CPU builder is also used by the normal model input path. Only
prepared tensors, current robot observations/labels and compact demonstration
metadata cross the multiprocessing queue; decoded human RGB stays in workers.
"""
from collections.abc import Mapping
import copy
import os
import time


PREFETCH_SCHEMA = 'human_cpu_prefetch_v1'
_DEMO_METADATA = ('human_id', 'video_path', 'source_fps', 'sampling_fps',
                  'source_frame_count', 'sampling_version', 'source_start_time')


def compact_demo(demo):
    """Drop full RGB/PTS arrays only after the processor consumed them."""
    if not isinstance(demo, Mapping) or 'frames' not in demo:
        raise ValueError('Worker preprocessing requires the original human RGB demonstration')
    if not isinstance(demo.get('human_id'), str) or not demo['human_id']:
        raise ValueError('Worker preprocessing requires an explicit human ID')
    result = {key: demo[key] for key in _DEMO_METADATA if key in demo}
    result.update(sampled_frames=len(demo['frames']), preprocessed=True)
    if result['sampled_frames'] < 2:
        raise ValueError('Worker preprocessing needs at least two real human frames')
    return result


def unpack_prefetched_batch(batch):
    """Validate the worker/main-process envelope without importing CUDA code."""
    if not isinstance(batch, Mapping) or batch.get('schema') != PREFETCH_SCHEMA:
        raise ValueError('Expected a versioned human CPU-prefetch batch')
    examples = batch.get('examples')
    inputs = batch.get('prebuilt_qwen_inputs')
    audit = batch.get('human_input_audit')
    if not isinstance(examples, (list, tuple)) or not examples:
        raise ValueError('Prefetched human batch needs nonempty robot examples')
    if not isinstance(inputs, Mapping) or 'input_ids' not in inputs:
        raise ValueError('Prefetched human batch is missing prepared Qwen tensors')
    if not isinstance(audit, Mapping) or len(audit.get('examples', ())) != len(examples):
        raise ValueError('Prefetched human input audit does not cover the batch')
    for example in examples:
        demo = example.get('human_demo')
        if not isinstance(demo, Mapping) or demo.get('preprocessed') is not True:
            raise ValueError('Prefetched human batch needs compact processed demonstration metadata')
        if 'frames' in demo or 'human_timestamps' in example:
            raise ValueError('Decoded human RGB/timestamps must not cross the worker queue')
    prepared = dict(prebuilt_qwen_inputs=inputs, human_input_audit=audit)
    if 'world_pixels' in batch:
        prepared['world_pixels'] = batch['world_pixels']
    return list(examples), prepared


class HumanPrefetchCollator:
    """Picklable, lazy, process-local processor for spawn/forkserver loaders.

    ``processor_factory`` and ``input_builder`` are optional module-level test
    seams. Production always uses the installed native AutoProcessor and the
    same shared Qwen builder as model-side preprocessing.
    """
    def __init__(self, config, *, worker_threads=1, processor_factory=None,
                 input_builder=None, processor_preparer=None, prompt_factory=None, prepare_world=False):
        if not isinstance(config, Mapping):
            raise ValueError('Worker model config must be a plain mapping')
        if type(worker_threads) is not int or worker_threads < 1:
            raise ValueError('human_worker_threads must be a positive integer')
        self.config_data = copy.deepcopy(dict(config))
        self.worker_threads = worker_threads
        self.prepare_world = prepare_world
        self._world_processor = None
        self.processor_factory = processor_factory
        self.input_builder = input_builder
        self.processor_preparer = processor_preparer
        self.prompt_factory = prompt_factory
        self._processor = self._config = self._owner_pid = self._token_binding = None

    def __getstate__(self):
        # A collator may have been exercised on CPU before a worker benchmark.
        # Never pickle a live tokenizer/thread pool into newly spawned workers.
        state = dict(self.__dict__)
        state.update(_processor=None, _config=None, _owner_pid=None, _token_binding=None, _world_processor=None)
        return state

    def _initialize(self):
        if self._processor is not None and self._owner_pid == os.getpid():
            return
        import torch
        from torch.utils.data import get_worker_info
        in_worker = get_worker_info() is not None
        if in_worker:
            torch.set_num_threads(self.worker_threads)
            torch.set_grad_enabled(False)
        if in_worker and torch.cuda.is_initialized():
            raise RuntimeError('Human CPU preprocessing must not initialize CUDA')
        self._config = copy.deepcopy(self.config_data)
        path = self._config['framework']['qwenvl']['base_vlm']
        if self.processor_factory is None:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        else:
            processor = self.processor_factory(path)
        if self.processor_preparer is None:
            from .qwen_inputs import prepare_worker_processor
            prepared = prepare_worker_processor(processor, self._config)
        else:
            prepared = self.processor_preparer(processor, self._config)
        if not isinstance(prepared, Mapping) or not prepared.get('action_token_ids'):
            raise ValueError('Worker processor did not register the model action tokens')
        self._token_binding = dict(action=list(prepared['action_token_ids']),
                                   embodied=prepared['embodied_action_token_id'])
        self._processor = processor
        if self.prepare_world:
            from transformers import AutoVideoProcessor
            self._world_processor = AutoVideoProcessor.from_pretrained(
                self._config['framework']['vj2_model']['base_encoder'], local_files_only=True)
        self._owner_pid = os.getpid()

    def __call__(self, examples):
        if not isinstance(examples, (list, tuple)) or not examples:
            raise ValueError('Human CPU preprocessing needs a nonempty batch')
        self._initialize()
        if any('action' not in example or example.get('human_demo') is None for example in examples):
            raise ValueError('Prefetched human training requires robot action labels and paired demonstrations')
        from .qwen_inputs import action_prompt_values, build_qwenvl_inputs_cpu
        prompt_factory = self.prompt_factory or action_prompt_values
        builder = self.input_builder or build_qwenvl_inputs_cpu
        started = time.monotonic()
        inputs, audit = builder(self._processor, self._config,
            images=[example['image'] for example in examples],
            instructions=[example['lang'] for example in examples],
            prompt_replace_dict=prompt_factory(self._config),
            prompt_template=self._config['datasets']['vla_data'].get('CoT_prompt', ''),
            human_demos=[example['human_demo'] for example in examples])
        audit = dict(audit, worker_special_token_ids=copy.deepcopy(self._token_binding))
        compact = []
        for example in examples:
            item = dict(example)
            item['human_demo'] = compact_demo(example['human_demo'])
            item.pop('human_timestamps', None)
            compact.append(item)
        # Keep the tensor batch first so generic batch-size discovery finds
        # input_ids[B,L], not a nested robot video/50-action target dimension.
        result = dict(prebuilt_qwen_inputs=dict(inputs), schema=PREFETCH_SCHEMA, examples=compact,
            human_input_audit=audit,
            worker_preprocess_seconds=time.monotonic()-started, worker_pid=os.getpid())
        if self.prepare_world:
            import numpy as np
            from .world_model import prepare_world_pixels
            videos = np.stack([item.pop('video') for item in compact]).transpose(0,1,2,5,3,4)
            result['world_pixels'] = prepare_world_pixels(self._world_processor, videos)
            result['worker_preprocess_seconds'] = time.monotonic() - started
        unpack_prefetched_batch(result)
        return result
