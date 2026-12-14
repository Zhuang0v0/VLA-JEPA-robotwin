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
    horizon = settings.action_horizon
    token_count = getattr(settings, 'world_action_token_count', None)
    if settings.video_frames != 8 or type(horizon) is not int or horizon not in (7, 50):
        raise ValueError('RoboTwin transfer supports 8 video frames with an explicit 7- or 50-action recipe')
    if horizon == 50 and token_count != 28:
        raise ValueError('The 50-action transfer recipe requires world_action_token_count=28 to preserve pretrained token IDs')
    if token_count is not None and (type(token_count) is not int or token_count != 28):
        raise ValueError('RoboTwin pretrained transfer preserves the original bank of 28 world-action token types')
    cfg = OmegaConf.load(ROOT / 'scripts/configs/vlajepa_libero_ft.yaml')
    cfg.framework.qwenvl.base_vlm = settings.qwen_path
    cfg.framework.vj2_model.base_encoder = settings.vjepa_path
    cfg.framework.vj2_model.num_views = 3
    cfg.framework.vj2_model.num_frames = settings.video_frames
    cfg.framework.vj2_model.context_mode = settings.world_context
    cfg.framework.vj2_model.loss_weight = settings.wm_loss_weight
    if token_count is not None:
        # This bank conditions the short video world model; it is independent of actuator horizon.
        cfg.framework.vj2_model.action_token_bank_size = token_count
    cfg.framework.action_model.action_dim = 16
    cfg.framework.action_model.state_dim = 16
    cfg.framework.action_model.action_horizon = settings.action_horizon
    cfg.framework.action_model.future_action_window_size = settings.action_horizon - 1
    cfg.framework.action_model.past_action_window_size = 0
    cfg.trainer.pretrained_checkpoint = None
    # Data are supplied by EpisodeDataset; no upstream mixture or video loader.
    cfg.datasets.vla_data.with_state = True
    cfg.datasets.vla_data.image_size = 224
    cfg.datasets.vla_data.action_horizon = horizon
    return cfg

def build_model(cfg):
    from starVLA.model.framework import build_framework
    return build_framework(cfg)

def read_saved_config(run):
    cfg = OmegaConf.create(json.loads((Path(run) / 'model_config.json').read_text()))
    if os.environ.get('VLA_QWEN_PATH'):
        cfg.framework.qwenvl.base_vlm = os.environ['VLA_QWEN_PATH']
    if os.environ.get('VLA_VJEPA_PATH'):
        cfg.framework.vj2_model.base_encoder = os.environ['VLA_VJEPA_PATH']
    return cfg
