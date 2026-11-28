"""Complete optimizer-boundary checkpoints for the isolated H50/K32 pilot.

Supports ordinary replicated DDP/AdamW, not FSDP/ZeRO or an already-prefetched
DataLoader. A checkpoint is valid only after COMPLETE.json is published. Paths
are create-only and no retention/deletion policy is implemented.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

FORMAT = 'h50_pilot_full_state_v1'


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    with temporary.open('xb') as stream:
        # Serialize live tensor references; do not clone all weights/moments to
        # CPU or construct multiple full-model copies on a rank.
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _torch_load(path):
    # All files are locally produced/trusted and verified against the manifest.
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False)


class StatefulDistributedBatchSampler:
    """Deterministic global permutation and explicitly committed data cursor.

    A global microbatch consists of consecutive rank-local batches from the
    epoch permutation. ``peek_batch`` does not advance progress; call
    ``commit_batch(indices)`` only after its forward/backward was consumed.
    The private CPU Generator never consumes the model's global RNG. Dataset
    index ordering, world size and local batch size are binding state.
    """
    def __init__(self, size, batch_size, rank=0, world_size=1, seed=0,
                 dataset_fingerprint=None, shuffle=True):
        values = (size, batch_size, rank, world_size, seed)
        if any(type(x) is not int for x in values):
            raise TypeError('Sampler integer arguments must be integers')
        if size < 1 or batch_size < 1 or world_size < 1 or not 0 <= rank < world_size or seed < 0:
            raise ValueError('Invalid sampler shape/rank/seed')
        self.size, self.batch_size = size, batch_size
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.dataset_fingerprint = dataset_fingerprint
        self.shuffle = bool(shuffle)
        self.batches_per_epoch = size // (batch_size * world_size)
        if self.batches_per_epoch < 1:
            raise ValueError('Dataset has no complete distributed global microbatch')
        self.epoch = self.cursor = self.consumed_local_examples = 0
        self._permutation_epoch, self._permutation = None, None

    def _normalise_epoch(self):
        if self.cursor == self.batches_per_epoch:
            self.epoch += 1
            self.cursor = 0
        if not 0 <= self.cursor < self.batches_per_epoch:
            raise RuntimeError('Invalid sampler cursor')

    def peek_batch(self):
        self._normalise_epoch()
        if self._permutation_epoch != self.epoch:
            generator = torch.Generator(device='cpu').manual_seed(self.seed + self.epoch)
            self._permutation = (torch.randperm(self.size, generator=generator)
                                 if self.shuffle else torch.arange(self.size))
            self._permutation_epoch = self.epoch
        offset = (self.cursor * self.world_size + self.rank) * self.batch_size
        return self._permutation[offset:offset + self.batch_size].tolist()

    def commit_batch(self, indices):
        expected = self.peek_batch()
        if list(indices) != expected:
            raise ValueError('Commit must match the last unconsumed rank-local batch')
        self.cursor += 1
        self.consumed_local_examples += self.batch_size

    def state_dict(self):
        return dict(size=self.size, batch_size=self.batch_size, rank=self.rank,
                    world_size=self.world_size, seed=self.seed, shuffle=self.shuffle,
                    dataset_fingerprint=self.dataset_fingerprint, epoch=self.epoch,
                    cursor=self.cursor, consumed_local_examples=self.consumed_local_examples,
                    batches_per_epoch=self.batches_per_epoch,
                    ordering='global_randperm_then_consecutive_rank_batches_drop_last')

    def load_state_dict(self, state):
        own = self.state_dict()
        for key in own:
            if key not in ('epoch', 'cursor', 'consumed_local_examples') and state.get(key) != own[key]:
                raise ValueError('Sampler binding mismatch: ' + key)
        epoch, cursor, consumed = (state[k] for k in ('epoch', 'cursor', 'consumed_local_examples'))
        if (any(type(x) is not int for x in (epoch, cursor, consumed)) or epoch < 0
                or not 0 <= cursor <= self.batches_per_epoch
                or consumed != (epoch * self.batches_per_epoch + cursor) * self.batch_size):
            raise ValueError('Invalid committed sampler progress')
        self.epoch, self.cursor, self.consumed_local_examples = epoch, cursor, consumed
        self._permutation_epoch, self._permutation = None, None


class ExplicitLRSchedule:
    """The original warmup/cosine/loaded-adapter schedule, with saved progress.

    Call prepare_update() before each optimizer update's microbatches and step()
    once after a real successful optimizer update. ``completed_steps`` is the
    real global optimizer-update count, not the microbatch count.
    """
    def __init__(self, optimizer, warmup_steps, adapter_warmup_steps,
                 schedule_total_steps, schedule_offset=0):
        self.optimizer = optimizer
        self.recipe = dict(warmup_steps=int(warmup_steps),
            adapter_warmup_steps=int(adapter_warmup_steps),
            schedule_total_steps=int(schedule_total_steps), schedule_offset=int(schedule_offset))
        if min(self.recipe.values()) < 0 or self.recipe['schedule_total_steps'] < 1:
            raise ValueError('Invalid scheduler recipe')
        self.groups = []
        for group in optimizer.param_groups:
            group.setdefault('base_lr', group['lr'])
            group.setdefault('loaded', False)
            self.groups.append(dict(base_lr=float(group['base_lr']), loaded=bool(group['loaded'])))
        self.completed_steps = 0

    def prepare_update(self):
        step = self.recipe['schedule_offset'] + self.completed_steps
        progress = min(step / self.recipe['schedule_total_steps'], 1)
        factor = min((step + 1) / max(self.recipe['warmup_steps'], 1), 1) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group, binding in zip(self.optimizer.param_groups, self.groups):
            group['lr'] = binding['base_lr'] * factor
            if binding['loaded'] and step < self.recipe['adapter_warmup_steps']:
                group['lr'] = 0.0
        return [float(x['lr']) for x in self.optimizer.param_groups]

    def step(self):
        self.completed_steps += 1

    def state_dict(self):
        return dict(kind='explicit_original_warmup_cosine_v1', recipe=self.recipe,
                    groups=self.groups, completed_steps=self.completed_steps)

    def load_state_dict(self, state):
        own = self.state_dict()
        if any(state.get(k) != own[k] for k in ('kind', 'recipe', 'groups')):
            raise ValueError('Scheduler recipe/parameter groups changed on resume')
        completed = state.get('completed_steps')
        if type(completed) is not int or completed < 0:
            raise ValueError('Invalid saved scheduler update progress')
        self.completed_steps = completed


def capture_rng(cuda_devices=None):
    if cuda_devices is None:
        cuda_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    devices = [int(x) for x in cuda_devices]
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(),
                cuda={str(i): torch.cuda.get_rng_state(i) for i in devices},
                cuda_devices=devices,
                scope='CPU generators plus each explicitly used CUDA device of this rank')


def restore_rng(state, cuda_devices=None):
    devices = state['cuda_devices'] if cuda_devices is None else list(cuda_devices)
    if [int(i) for i in devices] != state['cuda_devices']:
        raise ValueError('Active rank CUDA RNG device list changed')
    if devices and not torch.cuda.is_available():
        raise ValueError('Cannot restore CUDA RNG without CUDA')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    for i in devices:
        torch.cuda.set_rng_state(state['cuda'][str(i)], int(i))


def optimizer_parameter_binding(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    groups = []
    for group in optimizer.param_groups:
        group_names = []
        for parameter in group['params']:
            if id(parameter) not in names:
                raise ValueError('Optimizer contains a parameter outside the model')
            group_names.append(names[id(parameter)])
        groups.append(group_names)
    return groups


def assert_fp32_training(model, optimizer=None):
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.is_floating_point() and parameter.dtype != torch.float32:
            raise ValueError('Trainable model parameter is not FP32: ' + name)
    if optimizer is not None:
        for group in optimizer.param_groups:
            for parameter in group['params']:
                if parameter.dtype != torch.float32:
                    raise ValueError('Optimizer parameter must be FP32')
                for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                    value = optimizer.state.get(parameter, {}).get(key)
                    if value is not None and value.dtype != torch.float32:
                        raise ValueError('Adam moment is not FP32: ' + key)


def tensor_sha256(tensor, chunk_elements=1024 * 1024):
    """Full bytes, copied in bounded chunks; never an evenly sampled checksum."""
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError('Full digest currently requires a contiguous strided tensor')
    flat = tensor.detach().reshape(-1)
    digest = hashlib.sha256()
    for start in range(0, flat.numel(), chunk_elements):
        chunk = flat[start:start + chunk_elements].contiguous().view(torch.uint8).cpu()
        digest.update(chunk.numpy().tobytes())
    return digest.hexdigest()


def training_state_digest(model, optimizer, scheduler, sampler, cuda_devices=None):
    """Byte hashes of every model/optimizer tensor, plus rank RNG/data progress.

    Read-only; no random draw or model forward. Full hashing is intentionally
    an infrequent recovery-test check, not per-update training telemetry.
    """
    model_rows = []
    for name, tensor in model.state_dict().items():
        model_rows.append(dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype),
                               sha256=tensor_sha256(tensor), elements=tensor.numel()))
    names = {id(p): n for n, p in model.named_parameters()}
    optimizer_rows = []
    for parameter, state in optimizer.state.items():
        for key, value in sorted(state.items()):
            row = dict(parameter=names[id(parameter)], key=key)
            if isinstance(value, torch.Tensor):
                row.update(shape=list(value.shape), dtype=str(value.dtype), elements=value.numel(),
                           sha256=tensor_sha256(value))
            else:
                row['value'] = canonical(value)
            optimizer_rows.append(row)
    rng = capture_rng(cuda_devices)
    rng_rows = dict(python=repr(rng['python']), numpy=repr(rng['numpy']),
                    torch_cpu=tensor_sha256(rng['torch_cpu']),
                    cuda={k:tensor_sha256(v) for k,v in rng['cuda'].items()})
    result = dict(model=model_rows, optimizer=optimizer_rows,
                  optimizer_groups=[{k:v for k,v in g.items() if k!='params'} for g in optimizer.param_groups],
                  scheduler=scheduler.state_dict(), sampler=sampler.state_dict(), rng=rng_rows)
    for key in ('model', 'optimizer', 'rng'):
        result[key+'_sha256'] = hashlib.sha256(json.dumps(result[key], sort_keys=True).encode()).hexdigest()
    result['scope'] = 'Every byte of every model/optimizer tensor, bounded CPU chunks; all rank-active RNG and committed sampler progress'
    return canonical(result)


def _barrier_function(barrier):
    if barrier is not None:
        return barrier
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.barrier
    return lambda: None


def _rank_world(rank, world_size):
    if rank is None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if world_size is None:
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    if not 0 <= rank < world_size:
        raise ValueError('Invalid rank/world size')
    return rank, world_size


def save_full_checkpoint(path, model, optimizer, scheduler, sampler, global_step,
                         bindings, metadata=None, scaler=None, ema=None,
                         accumulation_microstep=0, rank=None, world_size=None,
                         barrier=None, cuda_devices=None, integrity_hash=True):
    """Collective save on every rank after optimizer.zero_grad(set_to_none=True).

    ``model`` must be unwrapped ordinary DDP; ``optimizer`` must be its raw
    replicated optimizer (unwrap AcceleratedOptimizer.optimizer). All ranks
    must call with the same new directory. Only rank0 serializes model/Adam.
    Binding values should include config, code, manifest, statistics hashes and
    immutable model/data recipes, excluding only output paths/process-local IDs.
    """
    rank, world_size = _rank_world(rank, world_size)
    barrier = _barrier_function(barrier)
    path = Path(path)
    if (type(global_step) is not int or global_step < 1 or accumulation_microstep != 0
            or scheduler.completed_steps != global_step):
        raise ValueError('Checkpoint must be at a completed real optimizer-update boundary')
    if sampler.rank != rank or sampler.world_size != world_size:
        raise ValueError('Sampler rank topology does not match checkpoint topology')
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('Clear gradients with set_to_none=True before saving at a boundary')
    assert_fp32_training(model, optimizer)
    binding = canonical(bindings)
    metadata = canonical(metadata or {})
    rng = capture_rng(cuda_devices)
    if rank == 0:
        path.mkdir(parents=True, exist_ok=False)
    barrier()
    rank_file = f'rank-{rank}.pt'
    rank_state = dict(format=FORMAT, rank=rank, world_size=world_size, global_step=global_step,
                      rng=rng, sampler=sampler.state_dict(), bindings=binding)
    _write_torch(path / rank_file, rank_state)
    if rank == 0:
        started = time.monotonic()
        _write_torch(path / 'model.pt', model.state_dict())
        _write_torch(path / 'optimizer.pt', optimizer.state_dict())
        _write_json(path / 'scheduler.json', canonical(scheduler.state_dict()))
        if scaler is not None:
            _write_torch(path / 'scaler.pt', scaler.state_dict())
        if ema is not None:
            _write_torch(path / 'ema.pt', ema.state_dict())
        _write_json(path / 'global.json', dict(format=FORMAT, global_step=global_step,
            world_size=world_size, bindings=binding, metadata=metadata,
            optimizer_class=type(optimizer).__module__ + '.' + type(optimizer).__qualname__,
            optimizer_parameter_names=optimizer_parameter_binding(model, optimizer),
            module_training_modes={name:module.training for name,module in model.named_modules()},
            scaler_present=scaler is not None, ema_present=ema is not None,
            mixed_precision_state='bf16 has no GradScaler' if scaler is None else 'scaler.pt',
            accumulation_microstep=0, serialization_seconds=time.monotonic()-started))
    barrier()
    # Rank0 only publishes completion after all per-rank states are durable.
    if rank == 0:
        files = ['model.pt', 'optimizer.pt', 'scheduler.json', 'global.json']
        files += [f'rank-{i}.pt' for i in range(world_size)]
        files += ['scaler.pt'] if scaler is not None else []
        files += ['ema.pt'] if ema is not None else []
        manifest = []
        for name in files:
            p = path / name
            row = dict(path=name, bytes=p.stat().st_size)
            if integrity_hash:
                row['sha256'] = file_sha256(p)
            manifest.append(row)
        _write_json(path / 'COMPLETE.json', dict(format=FORMAT, global_step=global_step,
            world_size=world_size, files=manifest, integrity='sha256' if integrity_hash else 'size_only'))
    barrier()
    # Serialization and barriers should not sample model RNG; restoring makes
    # this guarantee explicit even if an external serializer/wrapper does.
    restore_rng(rng, cuda_devices)
    return dict(path=str(path), global_step=global_step, rank=rank, world_size=world_size,
                full_resume=True, scaler_present=scaler is not None, ema_present=ema is not None)


def load_full_checkpoint(path, model, optimizer, scheduler, sampler, bindings,
                         scaler=None, ema=None, rank=None, world_size=None,
                         barrier=None, cuda_devices=None, verify_hash=True):
    """Collectively restore complete state; restore this rank's RNG last."""
    rank, world_size = _rank_world(rank, world_size)
    barrier = _barrier_function(barrier)
    path = Path(path)
    complete = json.loads((path / 'COMPLETE.json').read_text(encoding='utf-8'))
    global_state = json.loads((path / 'global.json').read_text(encoding='utf-8'))
    if complete.get('format') != FORMAT or global_state.get('format') != FORMAT:
        raise ValueError('Unknown/incomplete full-state checkpoint format')
    if (complete.get('world_size') != world_size or global_state.get('world_size') != world_size
            or sampler.rank != rank or sampler.world_size != world_size):
        raise ValueError('World size/rank cannot change for exact resume')
    if global_state.get('bindings') != canonical(bindings):
        raise ValueError('Config/code/model/data fingerprint changed on resume')
    if (global_state['scaler_present'] != (scaler is not None)
            or global_state['ema_present'] != (ema is not None)):
        raise ValueError('Scaler or EMA presence changed on resume')
    if global_state['optimizer_class'] != type(optimizer).__module__ + '.' + type(optimizer).__qualname__:
        raise ValueError('Optimizer implementation changed on resume')
    if global_state['optimizer_parameter_names'] != optimizer_parameter_binding(model, optimizer):
        raise ValueError('Optimizer parameter order/groups changed on resume')
    expected = {'model.pt', 'optimizer.pt', 'scheduler.json', 'global.json'}
    expected |= {f'rank-{i}.pt' for i in range(world_size)}
    expected |= {'scaler.pt'} if scaler is not None else set()
    expected |= {'ema.pt'} if ema is not None else set()
    if {x['path'] for x in complete['files']} != expected or len(complete['files']) != len(expected):
        raise ValueError('Checkpoint file manifest coverage mismatch')
    # Only rank0 reads all giant file hashes; other ranks wait for verification
    # then independently validate their rank identity and immutable bindings.
    if rank == 0:
        for entry in complete['files']:
            p = path / entry['path']
            if p.stat().st_size != entry['bytes']:
                raise ValueError('Checkpoint file size mismatch: ' + entry['path'])
            if verify_hash and ('sha256' not in entry or file_sha256(p) != entry['sha256']):
                raise ValueError('Checkpoint file SHA mismatch: ' + entry['path'])
    barrier()
    state = _torch_load(path / f'rank-{rank}.pt')
    step = global_state['global_step']
    if (state.get('format') != FORMAT or state.get('rank') != rank or state.get('world_size') != world_size
            or state.get('global_step') != step or complete.get('global_step') != step
            or state.get('bindings') != canonical(bindings)):
        raise ValueError('Per-rank state identity/step/binding mismatch')
    assert_fp32_training(model)
    weights = _torch_load(path / 'model.pt')
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.is_floating_point() and weights[name].dtype != torch.float32:
            raise ValueError('Saved trainable model value is not FP32: ' + name)
    model.load_state_dict(weights, strict=True)
    del weights
    modules=dict(model.named_modules())
    if set(modules)!=set(global_state['module_training_modes']):
        raise ValueError('Model module tree changed on resume')
    for name,training in global_state['module_training_modes'].items():
        modules[name].training=training
    optimizer.load_state_dict(_torch_load(path / 'optimizer.pt'))
    scheduler.load_state_dict(json.loads((path / 'scheduler.json').read_text(encoding='utf-8')))
    sampler.load_state_dict(state['sampler'])
    if scheduler.completed_steps != step:
        raise ValueError('Scheduler/global optimizer step mismatch')
    if scaler is not None:
        scaler.load_state_dict(_torch_load(path / 'scaler.pt'))
    if ema is not None:
        ema.load_state_dict(_torch_load(path / 'ema.pt'))
    optimizer.zero_grad(set_to_none=True)
    assert_fp32_training(model, optimizer)
    barrier()
    restore_rng(state['rng'], cuda_devices)
    return dict(global_step=step, rank=rank, world_size=world_size, metadata=global_state['metadata'],
                path=str(path), full_resume=True, restored_rng=True,
                sampler=sampler.state_dict(), scheduler=scheduler.state_dict(),
                scaler_present=scaler is not None, ema_present=ema is not None)
