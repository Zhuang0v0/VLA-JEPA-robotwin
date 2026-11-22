"""Strict model-only warmstart with the original optimizer group classification."""
import json
from pathlib import Path
import torch
from .checkpoint import INTERFACES, sha256_file


def strict_model_warmstart(model, path, original_report, report_path, expected_sha256):
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError('Warmstart checkpoint SHA256 changed')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    destination = model.state_dict()
    if set(state) != set(destination):
        raise ValueError('Warmstart model keys differ: missing=%s unexpected=%s' %
                         (sorted(set(destination)-set(state)), sorted(set(state)-set(destination))))
    for key, value in state.items():
        target = destination[key]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError('Warmstart shape/dtype mismatch: '+key)
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('Nonfinite checkpoint tensor: '+key)
    # Read the old classification only to preserve learning-rate groups. Every
    # tensor, including every interface excluded by partial transfer, loads here.
    original = json.loads(Path(original_report).read_text())
    lr_loaded = set(original['loaded'])
    if lr_loaded & set(original['reset']) or lr_loaded | set(original['reset']) != set(destination):
        raise ValueError('Original optimizer group classification does not cover this model')
    result = model.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    for key, target in model.state_dict().items():
        if not torch.equal(target.detach().cpu(), state[key]):
            raise ValueError('Warmstart tensor verification failed: '+key)
    interface_counts = {prefix: sum(k.startswith(prefix) for k in state) for prefix in INTERFACES}
    if not all(interface_counts.values()):
        raise ValueError('An action/world-model interface is absent')
    report = dict(policy='strict_full_model_warmstart', source=str(path), source_sha256=actual_sha256,
        source_checkpoint_step=int(Path(path).stem.split('-')[-1]), new_run_initial_step=0,
        loaded=sorted(state), reset={}, missing=[], unexpected=[],
        verified_equal_tensors=len(state), loaded_tensor_elements=sum(t.numel() for t in state.values()),
        interface_tensor_counts=interface_counts, optimizer_restored=False,
        scheduler_restored=False, rng_restored=False, data_position_restored=False,
        full_resume=False, original_lr_group_report_sha256=sha256_file(original_report),
        lr_group_loaded=sorted(lr_loaded))
    Path(report_path).write_text(json.dumps(report, indent=2))
    return report
