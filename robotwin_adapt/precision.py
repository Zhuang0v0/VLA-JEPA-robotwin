"""Explicit optimizer storage precision, separate from BF16 forward autocast."""
import torch


def prepare_training_precision(model, parameter_dtype='float32'):
    """Promote trainable parameters before checkpoint loading and optimizer creation.

    Parameter objects remain unchanged, preserving shared/tied parameters. Frozen
    encoders retain their storage dtype. This must not run after gradients exist.
    """
    if parameter_dtype not in ('float32', 'model'):
        raise ValueError('trainable_parameter_dtype must be float32 or model')
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if any(p.grad is not None for _, p in trainable):
        raise RuntimeError('Set parameter precision before backward/optimizer initialization')
    converted = 0
    for name, parameter in trainable:
        if not parameter.is_floating_point():
            raise TypeError(f'Nonfloating trainable parameter: {name}')
        if parameter_dtype == 'float32' and parameter.dtype != torch.float32:
            parameter.data = parameter.data.to(dtype=torch.float32)
            converted += 1
    counts = {}
    for _, parameter in trainable:
        dtype = str(parameter.dtype)
        counts[dtype] = counts.get(dtype, 0) + parameter.numel()
    return dict(trainable_parameter_dtype=parameter_dtype, forward_autocast='bfloat16',
                converted_parameter_tensors=converted, trainable_elements_by_dtype=counts,
                optimizer_master_parameters=parameter_dtype == 'float32')


def assert_optimizer_precision(optimizer, parameter_dtype='float32'):
    """Fail before silent low-precision updates; inspect initialized Adam moments."""
    if parameter_dtype == 'model':
        return
    if parameter_dtype != 'float32':
        raise ValueError('Unknown optimizer parameter precision')
    optimizer = getattr(optimizer, 'optimizer', optimizer)
    for group in optimizer.param_groups:
        for parameter in group['params']:
            if parameter.dtype != torch.float32:
                raise RuntimeError('Optimizer trainable parameter is not FP32')
            if parameter.grad is not None and parameter.grad.dtype != torch.float32:
                raise RuntimeError('Optimizer gradient is not FP32')
            for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                value = optimizer.state.get(parameter, {}).get(key)
                if value is not None and value.dtype != torch.float32:
                    raise RuntimeError(f'Optimizer {key} is not FP32')
