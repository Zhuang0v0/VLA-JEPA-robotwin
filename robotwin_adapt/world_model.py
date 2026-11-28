"""Multi-view aggregation with raw-frame-prefix causal context."""
import torch
import torch.nn.functional as F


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

@torch.no_grad()
def world_states_from_pixels(encoder, pixels, batch, views, context_mode):
    """pixels=[B*V,T,C,H,W]; causal at tubelet boundaries, not individual frames."""
    tubelet = encoder.config.tubelet_size
    frames = pixels.shape[1]
    if frames % tubelet or frames // tubelet < 2:
        raise ValueError('Need at least two complete tubelets')
    if context_mode not in ('legacy', 'causal_prefix'):
        raise ValueError('Unknown context mode')
    temporal = frames // tubelet
    full = encoder.get_vision_features(pixel_values_videos=pixels)
    merged = merge_views(full, batch, views, temporal)
    per_step = merged.shape[1] // temporal
    target = merged[:, per_step:]
    if context_mode == 'legacy':
        return merged[:, :-per_step], target
    contexts = []
    for position in range(temporal - 1):
        prefix = pixels[:, :(position + 1) * tubelet]
        encoded = encoder.get_vision_features(pixel_values_videos=prefix)
        prefix_merged = merge_views(encoded, batch, views, position + 1)
        if prefix_merged.shape[1] // (position + 1) != per_step:
            raise ValueError('Encoder changed spatial token count for prefix')
        contexts.append(prefix_merged[:, -per_step:])
    return torch.cat(contexts, dim=1), target

def encode_world_states(encoder, processor, videos, num_views, context_mode):
    # Upstream forward has already converted [B,V,T,H,W,C] to channel-first.
    batch, views, frames, channels, height, width = videos.shape
    if views != num_views or channels != 3:
        raise ValueError(f'Expected {num_views} RGB views, got {videos.shape}')
    flattened = videos.reshape(batch * views, frames, channels, height, width)
    pixels = torch.cat([processor(videos=video, return_tensors='pt')['pixel_values_videos']
                        for video in flattened], dim=0).to(encoder.device)
    return world_states_from_pixels(encoder, pixels, batch, views, context_mode)
