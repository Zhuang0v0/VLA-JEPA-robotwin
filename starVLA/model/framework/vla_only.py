# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0.
# Adapted from VLA_JEPA by Junqiu YU / Fudan University and Jinhui YE / HKUST.
"""Legacy robot policy. Both query families stay in the causal prompt."""
import numpy as np
import torch
from torch import nn


def action_positions(ids, token_id, count):
    mask = ids.eq(token_id)
    if not torch.all(mask.sum(dim=1) == count):
        raise ValueError(f'Expected {count} embodied queries per instruction')
    return mask.nonzero(as_tuple=True)


class LegacyVLAOnly(nn.Module):
    def __init__(self, config):
        super().__init__()
        from starVLA.model.modules.vlm.QWen3 import _QWen3_VL_Interface
        from starVLA.model.modules.action_model.GR00T_ActionHeader import get_action_model

        self.config = config
        self.qwen_vl_interface = _QWen3_VL_Interface(config)
        interface = self.qwen_vl_interface
        tokenizer = interface.processor.tokenizer
        q = config.framework.queries
        # Preserve registration order even for the 25 types absent from this prompt.
        tokens = [q.special_action_token.format(i) for i in range(q.action_token_bank_size)]
        for token in tokens + [q.embodied_action_token]:
            if token not in tokenizer.get_vocab():
                tokenizer.add_tokens([token], special_tokens=True)
        self.action_token_ids = [tokenizer.convert_tokens_to_ids(t) for t in tokens]
        self.embodied_action_token_id = tokenizer.convert_tokens_to_ids(q.embodied_action_token)
        if interface.model.get_input_embeddings().weight.size(0) < len(tokenizer):
            interface.model.resize_token_embeddings(len(tokenizer))
        # Legacy used 8 frames / 2 frames per tubelet - 1 = 3 groups.
        self.replace_prompt = ''.join(t * q.num_action_tokens_per_timestep
                                      for t in tokens[:q.latent_groups])
        self.query_count = q.num_embodied_action_tokens_per_instruction
        self.embodied_replace_prompt = q.embodied_action_token * self.query_count
        head = config.framework.action_model
        head.diffusion_model_cfg.cross_attention_dim = interface.model.config.hidden_size
        self.action_model = get_action_model(config=config)
        self.future_action_window_size = head.future_action_window_size
        self.past_action_window_size = head.past_action_window_size
        self.chunk_len = 1 + self.future_action_window_size + self.past_action_window_size

    def _encode(self, images, instructions, prepared_qwen=None, prepared_positions=None):
        inputs = prepared_qwen
        if inputs is None:
            inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=images, instructions=instructions,
                prompt_replace_dict={'{actions}': self.replace_prompt,
                                     '{e_actions}': self.embodied_replace_prompt},
                prompt_template=self.config.datasets.vla_data.CoT_prompt)
        if prepared_positions is None:
            prepared_positions = action_positions(inputs['input_ids'], self.embodied_action_token_id,
                                                  self.query_count)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=inputs['input_ids'].is_cuda):
            outputs = self.qwen_vl_interface(**inputs, output_attentions=False,
                                             output_hidden_states=True, return_dict=True)
            hidden = outputs.hidden_states[-1]
            return hidden[prepared_positions].view(hidden.size(0), self.query_count, hidden.size(-1))

    def forward(self, examples, prepared_qwen=None, prepared_positions=None):
        if not examples or any('action' not in e or 'state' not in e for e in examples):
            raise ValueError('Robot action and state supervision required')
        queries = self._encode([e['image'] for e in examples], [e['lang'] for e in examples],
                               prepared_qwen, prepared_positions)
        with torch.autocast('cuda', enabled=False):
            def stack(key):
                return torch.tensor(np.stack([e[key] for e in examples]),
                                    device=queries.device, dtype=torch.float32)

            actions, state = stack('action'), stack('state')
            head = self.config.framework.action_model
            if actions.shape != (len(examples), self.chunk_len, head.action_dim):
                raise ValueError('Expected a complete H50 action chunk per sample')
            if state.shape != (len(examples), 1, head.state_dim):
                raise ValueError('Expected one current state per sample')
            # Repeated terminal hold targets remain supervised, as in legacy.
            repeats = self.config.trainer.repeated_diffusion_steps
            loss = self.action_model(queries.float().repeat(repeats, 1, 1),
                                     actions.repeat(repeats, 1, 1), state.repeat(repeats, 1, 1))
        return {'action_loss': loss}

    @torch.inference_mode()
    def predict_action(self, batch_images, instructions, state=None, **kwargs):
        size = self.config.datasets.vla_data.image_size
        images = [[image.resize((size, size)) for image in views] for views in batch_images]
        queries = self._encode(images, instructions)
        # Match the original cast through the backbone activation dtype during rollout.
        if state is not None:
            state = torch.from_numpy(np.array(state)).to(queries.device, dtype=queries.dtype).float()
        with torch.autocast('cuda', enabled=False):
            predicted = self.action_model.predict_action(queries.float(), state)
        if predicted.shape != (len(images), self.chunk_len, self.config.framework.action_model.action_dim):
            raise RuntimeError('Unexpected prediction shape')
        return {'normalized_actions': predicted.cpu().numpy(),
                'embodied_action_tokens': queries.float().cpu().numpy()}
