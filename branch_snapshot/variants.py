from types import MethodType

def install(model,case):
    assert case in ('baseline1','positions','graph','combined','baseline2')
    if case in ('positions','combined'):
        from .vj2_modules import ACRoPEAttention
        for block in model.vj_predictor.predictor_blocks:
            attn=block.attn
            assert type(attn).__name__=='ACRoPEAttention'
            attn.cache_rotary_positions=True
            attn._rotary_tables={}
            attn._rotate_pair=MethodType(ACRoPEAttention._rotate_pair,attn)
            attn.forward=MethodType(ACRoPEAttention.forward,attn)
    if case in ('graph','combined'):
        from . import world_model as snapshot
        from .frozen_world_graph import replay_frozen_world
        from robotwin_adapt import world_model
        assert snapshot.world_states_from_pixels is world_model.world_states_from_pixels
        def replay(encoder,pixels,batch,views,context_mode):
            if not model.training:
                return snapshot.world_states_from_pixels(encoder,pixels,batch,views,context_mode)
            return replay_frozen_world(encoder,pixels,batch=batch,views=views,context_mode=context_mode)
        world_model.world_states_from_pixels=replay
