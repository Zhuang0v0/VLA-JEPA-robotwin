"""One model configuration for training and deployment."""
import json
from pathlib import Path
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]

def make_model_config(settings):
    cfg = OmegaConf.load(ROOT / 'scripts/configs/vlajepa_libero_ft.yaml')
    cfg.framework.qwenvl.base_vlm = settings.qwen_path
    cfg.framework.vj2_model.base_encoder = settings.vjepa_path
    cfg.framework.vj2_model.num_views = 3
    cfg.framework.vj2_model.num_frames = settings.video_frames
    cfg.framework.vj2_model.context_mode = settings.world_context
    cfg.framework.vj2_model.loss_weight = settings.wm_loss_weight
    cfg.framework.action_model.action_dim = 16
    cfg.framework.action_model.state_dim = 16
    cfg.framework.action_model.action_horizon = settings.action_horizon
    cfg.framework.action_model.future_action_window_size = settings.action_horizon - 1
    cfg.framework.action_model.past_action_window_size = 0
    cfg.trainer.pretrained_checkpoint = None
    # Data are supplied by EpisodeDataset; no upstream mixture or video loader.
    cfg.datasets.vla_data.with_state = True
    cfg.datasets.vla_data.image_size = 224
    if settings.video_frames != 8 or settings.action_horizon != 7:
        raise ValueError('Initial transfer recipe preserves 8 frames / 7 actions and the checkpoint token vocabulary')
    return cfg

def build_model(cfg):
    from starVLA.model.framework import build_framework
    return build_framework(cfg)

def read_saved_config(run):
    return OmegaConf.create(json.loads((Path(run) / 'model_config.json').read_text()))
