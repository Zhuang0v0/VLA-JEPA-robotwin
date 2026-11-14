"""Multi-view aggregation with raw-frame-prefix causal context."""
import torch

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
