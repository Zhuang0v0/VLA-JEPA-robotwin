"""Transfer weights by declared policy, never by shape alone."""
import hashlib
import json
from pathlib import Path
import torch

INTERFACES = (
    'action_model.action_encoder.', 'action_model.action_decoder.',
    'action_model.state_encoder.', 'vj_predictor.predictor_embed.',
    'vj_predictor.predictor_proj.',
)

def transfer_state(model, state, policy='partial'):
    """Model must be freshly constructed: excluded tensors keep constructor init."""
    if policy not in ('partial', 'reset_heads'):
        raise ValueError('policy must be partial or reset_heads')
    excluded = INTERFACES if policy == 'partial' else ('action_model.', 'vj_predictor.')
    destination = model.state_dict()
    loaded, reset, unexpected, mismatch = {}, {}, [], {}
    for key, value in state.items():
        if key not in destination:
            unexpected.append(key)
        elif key.startswith(excluded):
            reset[key] = 'semantic_interface_reset'
        elif value.shape != destination[key].shape:
            mismatch[key] = {'source': list(value.shape), 'target': list(destination[key].shape)}
        else:
            loaded[key] = value
    # Fail closed: token embeddings or backbone changes must not be silently lost.
    missing = [key for key in destination if key not in loaded and not key.startswith(excluded)]
    if mismatch or missing or unexpected:
        raise ValueError(json.dumps({'unplanned_shape_mismatch': mismatch, 'unplanned_missing': missing, 'unexpected': unexpected}))
    model.load_state_dict(loaded, strict=False)
    for key in destination:
        if key not in loaded:
            reset.setdefault(key, 'policy_reset')
    return {'policy': policy, 'loaded': sorted(loaded), 'reset': reset,
            'loaded_tensor_elements': sum(x.numel() for x in loaded.values()),
            'note': 'Loading is initialization only; transferred behavior is not guaranteed.'}

def load_transfer(model, path, report_path, policy='partial'):
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    report = transfer_state(model, state, policy)
    report['source_sha256'] = sha256_file(path)
    Path(report_path).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
