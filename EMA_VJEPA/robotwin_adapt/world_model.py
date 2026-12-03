"""Multi-view world states from full clips or separately encoded causal prefixes."""
from contextlib import nullcontext
from copy import deepcopy
import torch
import torch.nn.functional as F


class EMAVisionTarget(torch.nn.Module):
    """Independent FP32 teacher containing only the V-JEPA2 visual trunk."""

    def __init__(self, online_encoder):
        super().__init__()
        self.encoder = deepcopy(online_encoder).float().requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Parent model.train() also recurses into registered children.
        return super().train(False)

    @torch.no_grad()
    def forward(self, pixels):
        return self.encoder(pixel_values_videos=pixels).last_hidden_state

    @torch.no_grad()
    def update(self, online_encoder, momentum):
        for teacher, online in zip(self.encoder.parameters(), online_encoder.parameters(), strict=True):
            teacher.lerp_(online, 1.0 - momentum)
        for teacher, online in zip(self.encoder.buffers(), online_encoder.buffers(), strict=True):
            teacher.copy_(online)


def world_prediction_loss(prediction, target, video_padding_masks=None):
    """Mean sample loss; any synthetic video frame disables that sample's WM loss.

    The target encoder attends across its complete clip, so even an apparently
    real tubelet can contain information from repeated padding frames. A clip
    with any padding therefore contributes graph-connected zero. Other clips
    keep their original L1 loss; the batch denominator remains the sample count.
    """
    if video_padding_masks is None:
        return F.l1_loss(prediction, target, reduction='mean')
    padding = torch.as_tensor(video_padding_masks, device=prediction.device)
    if (padding.dtype != torch.bool or padding.ndim != 2 or padding.shape[1] < 1
            or prediction.ndim < 2 or prediction.shape != target.shape
            or prediction.shape[0] != padding.shape[0] or prediction.shape[0] < 1):
        raise ValueError('Require matching prediction/target tensors and boolean video padding mask [B,T]')
    real = (~padding.any(dim=1)).reshape(prediction.shape[0], *([1] * (prediction.ndim - 1)))
    # Select before computing L1 so invalid padded entries cannot cause 0*NaN.
    valid_prediction = torch.where(real, prediction, torch.zeros_like(prediction))
    valid_target = torch.where(real, target, torch.zeros_like(target))
    errors = F.l1_loss(valid_prediction, valid_target, reduction='none')
    return errors.reshape(prediction.shape[0], -1).mean(dim=1).mean()

def merge_views(encoded, batch, views, temporal):
    if encoded.ndim != 3 or encoded.shape[0] != batch * views or encoded.shape[1] % temporal:
        raise ValueError('Invalid encoder output or temporal/token count')
    _, count, dim = encoded.shape
    return (encoded.reshape(batch, views, temporal, count // temporal, dim)
            .permute(0, 2, 3, 1, 4).contiguous()
            .reshape(batch, count, views * dim))

def world_states_from_pixels(encoder, pixels, batch, views, context_mode, *, train_context=False,
                            target_encoder=None):
    """pixels=[B*V,T,C,H,W]; shift input and target by one tubelet."""
    tubelet = encoder.config.tubelet_size
    frames = pixels.shape[1]
    if frames % tubelet or frames // tubelet < 2:
        raise ValueError('Need at least two complete tubelets')
    if context_mode not in ('legacy', 'causal_prefix', 'full_clip'):
        raise ValueError('Unknown context mode')
    temporal = frames // tubelet
    if train_context and context_mode == 'legacy':
        raise ValueError('legacy reuses the frozen target for context')
    if context_mode == 'full_clip' and (target_encoder is None or not train_context):
        raise ValueError('full_clip requires a trainable online encoder and a separate EMA target')
    # An inference-only cast cached here must not be reused by a trainable prefix.
    target_amp = (torch.autocast(pixels.device.type, enabled=torch.is_autocast_enabled(pixels.device.type),
        dtype=torch.get_autocast_dtype(pixels.device.type), cache_enabled=False) if train_context else nullcontext())
    with torch.no_grad(), target_amp:
        full = (encoder.get_vision_features(pixel_values_videos=pixels) if target_encoder is None
                else target_encoder(pixels))
    merged = merge_views(full, batch, views, temporal)
    per_step = merged.shape[1] // temporal
    target = merged[:, per_step:]
    if context_mode == 'legacy':
        return merged[:, :-per_step], target
    if context_mode == 'full_clip':
        # A separate, differentiable full clip. The teacher supplies only the labels.
        online = encoder.get_vision_features(pixel_values_videos=pixels)
        return merge_views(online, batch, views, temporal)[:, :-per_step], target
    contexts = []
    for position in range(temporal - 1):
        prefix = pixels[:, :(position + 1) * tubelet]
        with torch.set_grad_enabled(train_context and torch.is_grad_enabled()):
            encoded = encoder.get_vision_features(pixel_values_videos=prefix)
        prefix_merged = merge_views(encoded, batch, views, position + 1)
        if prefix_merged.shape[1] // (position + 1) != per_step:
            raise ValueError('Encoder changed spatial token count for prefix')
        contexts.append(prefix_merged[:, -per_step:])
    return torch.cat(contexts, dim=1), target

def prepare_world_pixels(processor, videos):
    """Apply the native processor to each [T,C,H,W] view on CPU."""
    batch, views, frames, channels, height, width = videos.shape
    if channels != 3:
        raise ValueError(f'Expected RGB views, got {videos.shape}')
    flattened = videos.reshape(batch * views, frames, channels, height, width)
    return torch.cat([processor(videos=video, return_tensors='pt')['pixel_values_videos']
                      for video in flattened], dim=0)


def encode_world_states(encoder, processor, videos, num_views, context_mode, *, cuda_graph=False,
                        prepared_pixels=None, train_context=False, target_encoder=None):
    if prepared_pixels is None:
        batch, views = videos.shape[:2]
        if views != num_views:
            raise ValueError(f'Expected {num_views} views, got {views}')
        prepared_pixels = prepare_world_pixels(processor, videos)
    else:
        if videos is not None or prepared_pixels.ndim != 5 or prepared_pixels.shape[0] % num_views:
            raise ValueError('Invalid worker-prepared world pixel layout')
        views = num_views
        batch = prepared_pixels.shape[0] // views
    pixels = prepared_pixels.to(encoder.device, non_blocking=True)
    if cuda_graph:
        if train_context or target_encoder is not None:
            raise ValueError('The frozen encoder graph cannot train the online encoder')
        from .frozen_world_graph import replay_frozen_world
        return replay_frozen_world(encoder, pixels, batch=batch, views=views, context_mode=context_mode)
    return world_states_from_pixels(encoder, pixels, batch, views, context_mode,
                                   train_context=train_context, target_encoder=target_encoder)
