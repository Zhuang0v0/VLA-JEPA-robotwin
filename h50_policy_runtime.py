"""Load exact FP32 trained parameters; reuse the trained policy's action decoding."""
import json
from pathlib import Path


def H50Policy(run, checkpoint, device='cuda:0'):
    import torch
    from robotwin_adapt.policy import RobotwinPolicy
    from robotwin_adapt.runtime import build_model, read_saved_config
    from robotwin_adapt.precision import prepare_training_precision

    torch.cuda.set_device(torch.device(device))
    policy = RobotwinPolicy.__new__(RobotwinPolicy)
    policy.statistics = json.loads((Path(run)/'statistics.json').read_text())
    # The upstream Qwen constructor initially uses CUDA; move to CPU before FP32 promotion.
    model = build_model(read_saved_config(run)).cpu()
    torch.cuda.empty_cache()
    # Match the precision used before training and before the offline validation probe.
    precision = prepare_training_precision(model, 'float32')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(weights, strict=True)
    loaded_state = model.state_dict()
    preserved = all(not value.is_floating_point() or value.dtype == loaded_state[name].dtype
                    for name, value in weights.items())
    if not preserved:
        raise ValueError('Strict load would silently change a saved parameter or buffer dtype')
    del weights, loaded_state
    if model.config.framework.action_model.action_horizon != 50:
        raise ValueError('Only the exact saved H50 model is permitted')
    # predict_action uses only these two direct children; world-model modules remain on CPU.
    children = dict(model.named_children())
    if (set(children) != {'qwen_vl_interface', 'action_model', 'vj_encoder', 'vj_predictor'}
            or list(model.named_parameters(recurse=False)) or list(model.named_buffers(recurse=False))):
        raise ValueError('Unexpected root model modules or tensors; re-audit inference placement')
    children['qwen_vl_interface'].to(device)
    children['action_model'].to(device)
    children['vj_encoder'].cpu()
    children['vj_predictor'].cpu()
    model.requires_grad_(False)
    model.eval()
    policy.model = model
    policy.load_receipt = dict(checkpoint=str(checkpoint), strict_load=True,
        saved_floating_dtypes_preserved=True, precision=precision,
        predicted_horizon=50, world_action_token_bank_size=28,
        unused_world_model_modules='CPU; not called by model.predict_action',
        inference_modules='Qwen and action_model on the pinned CUDA device',
        action_decoder='Unmodified RobotwinPolicy.predict: one observation anchor per chunk, relative->absolute xyz/xyzw/gripper')
    return policy
