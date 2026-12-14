"""One model configuration for training and deployment."""
import json
import os
from pathlib import Path
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]

def select_cuda_device(device):
    """Normalize an unindexed single-GPU Accelerate device before set_device."""
    import torch
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('CUDA device required')
    index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(index)
    return torch.device('cuda', index)

def make_model_config(settings):
    cfg = OmegaConf.load(ROOT / 'configs/model.yaml')
    if settings.action_horizon != cfg.framework.action_model.action_horizon:
        raise ValueError('Expected H50')
    cfg.framework.qwenvl.base_vlm = settings.qwen_path
    return cfg


def build_model(cfg):
    from starVLA.model.framework.vla_only import LegacyVLAOnly
    if cfg.framework.name != 'LegacyVLAOnly':
        raise ValueError('Use the VLA-only run configuration')
    return LegacyVLAOnly(cfg)


def read_saved_config(run, legacy_reference=False):
    cfg = OmegaConf.create(json.loads((Path(run) / 'model_config.json').read_text()))
    if legacy_reference:
        # Inference only. Both variants use exactly the same VLA and decoder.
        target = OmegaConf.load(ROOT / 'configs/model.yaml')
        f = cfg.framework
        ref = target.framework
        if (f.name != 'VLA_JEPA' or f.vj2_model.context_mode != 'legacy'
                or f.vj2_model.num_frames != 8 or f.action_model != ref.action_model
                or any(f.vj2_model.get(k) != v for k, v in ref.queries.items() if k != 'latent_groups')
                or any(cfg.datasets.vla_data.get(k) != v for k, v in target.datasets.vla_data.items())):
            raise ValueError('Expected the matching H50 legacy policy')
        ref.qwenvl = f.qwenvl
        cfg = target
    if os.environ.get('VLA_QWEN_PATH'):
        cfg.framework.qwenvl.base_vlm = os.environ['VLA_QWEN_PATH']
    return cfg
