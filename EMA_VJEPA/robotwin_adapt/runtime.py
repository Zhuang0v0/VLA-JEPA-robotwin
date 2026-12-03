"""One model configuration for training and deployment."""
import json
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
    cfg.framework.vj2_model.cuda_graph = bool(getattr(settings, 'world_encoder_cuda_graph', False))
    cfg.framework.vj2_model.train_context = bool(getattr(settings, 'train_world_encoder_context', False))
    cfg.framework.vj2_model.ema_momentum = getattr(settings, 'world_ema_momentum', None)
    cfg.framework.vj2_model.cache_predictor_positions = bool(getattr(settings, 'cache_predictor_positions', False))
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
    human_mode = getattr(settings, 'human_mode', 'none')
    if human_mode not in ('none', 'native_video'):
        raise ValueError('human_mode must be none or native_video')
    if human_mode == 'native_video':
        from robotwin_adapt.human_train import human_video_pixel_budget
        fps = float(getattr(settings, 'human_fps', 12))
        limit = getattr(settings, 'human_max_input_tokens', 32768)
        if fps != 12 or type(limit) is not int or limit < 1:
            raise ValueError('Human conditions require full-duration 12 fps and a positive input-token budget')
        cfg.framework.human_condition = dict(mode=human_mode, fps=fps, max_input_tokens=limit,
            max_frames=None, coverage='full_duration', **human_video_pixel_budget({
                key: getattr(settings, key, None)
                for key in ('human_video_max_pixels', 'human_video_min_pixels')}))
    return cfg

def build_model(cfg):
    from starVLA.model.framework import build_framework
    return build_framework(cfg)

def read_saved_config(run):
    return OmegaConf.create(json.loads((Path(run) / 'model_config.json').read_text()))
