"""CUDA Graph replay for deterministic, frozen world encoders only.

Capture preserves the full clip and every separately encoded causal prefix.
Static outputs are cloned before returning so a later replay cannot overwrite
tensors saved by the trainable world predictor's backward pass. This object is
not an nn.Module and does not add keys to the model checkpoint.
"""
import torch


class FrozenWorldGraph:
    def __init__(self, encoder, pixels, *, batch, views, context_mode):
        if pixels.device.type != 'cuda':
            raise ValueError('Frozen world CUDA Graph requires CUDA pixels')
        if encoder.training or any(p.requires_grad for p in encoder.parameters()):
            raise ValueError('CUDA Graph replay requires an eval-mode frozen encoder')
        self.key = (tuple(pixels.shape), pixels.dtype, pixels.device, batch, views, context_mode,
                    torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'))
        self.encoder = encoder
        self.static_pixels = pixels.detach().clone()
        self.graph = torch.cuda.CUDAGraph()
        self.replays = 0
        from .world_model import world_states_from_pixels

        def run():
            return world_states_from_pixels(encoder, self.static_pixels, batch, views, context_mode)

        current = torch.cuda.current_stream(pixels.device)
        warmup = torch.cuda.Stream(device=pixels.device)
        warmup.wait_stream(current)
        with torch.cuda.stream(warmup), torch.no_grad():
            for _ in range(3):
                warm = run()
            del warm
        current.wait_stream(warmup)
        with torch.cuda.device(pixels.device), torch.cuda.graph(self.graph, stream=warmup), torch.no_grad():
            self.static_outputs = run()

    @torch.no_grad()
    def __call__(self, pixels, *, batch, views, context_mode):
        key = (tuple(pixels.shape), pixels.dtype, pixels.device, batch, views, context_mode,
               torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'))
        if key != self.key:
            raise ValueError('Frozen world CUDA Graph input shape/dtype/device/context changed')
        if self.encoder.training or any(p.requires_grad for p in self.encoder.parameters()):
            raise ValueError('Frozen encoder mode changed after graph capture')
        self.static_pixels.copy_(pixels)
        self.graph.replay()
        self.replays += 1
        return tuple(value.clone() for value in self.static_outputs)


def replay_frozen_world(encoder, pixels, *, batch, views, context_mode):
    """One bounded graph per encoder; reject shape changes rather than grow pools."""
    cache = getattr(encoder, '_robotwin_frozen_world_graph', None)
    if cache is None:
        cache = FrozenWorldGraph(encoder, pixels, batch=batch, views=views, context_mode=context_mode)
        encoder._robotwin_frozen_world_graph = cache
    return cache(pixels, batch=batch, views=views, context_mode=context_mode)


def prepare_before_ddp(model, *, device, batch, frames, views, context_mode):
    """Capture before DDP construction/collectives, using native processor shapes.

    Dummy pixels only establish fixed buffers. Every training call overwrites
    the graph input with its actual processed video. No training sample, RNG
    draw, optimizer update or trainable forward is consumed by this preparation.
    """
    import numpy as np
    from .world_model import encode_world_states
    model.to(device)
    model.vj_encoder.eval()
    size = model.vj_encoder.config.image_size
    if isinstance(size, (tuple, list)):
        height, width = size
    else:
        height = width = size
    dummy = np.zeros((batch, views, frames, 3, height, width), dtype=np.uint8)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        outputs = encode_world_states(model.vj_encoder, model.vj_processor, dummy,
            num_views=views, context_mode=context_mode, cuda_graph=True)
    del outputs
    return dict(captured_before_ddp=True, batch=batch, frames=frames, views=views)
