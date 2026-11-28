"""CPU contracts for shared preprocessing and hidden-only LM-head restriction."""
import ast
import copy
from functools import partial
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robotwin_adapt.qwen_inputs import (action_prompt_values, build_qwenvl_inputs_cpu,
    hidden_only_forward_kwargs, input_binding, prepare_worker_processor, validate_prebuilt_human_inputs)
from robotwin_adapt.human_inputs import process_human_inputs
from tests.test_human_inputs import FakeProcessor, demo


class Config(dict):
    __getattr__ = dict.__getitem__


def config():
    return Config(framework=Config(human_condition=Config(mode='native_video', max_input_tokens=32768),
        action_model=Config(action_horizon=50), vj2_model=Config(action_token_bank_size=28, num_frames=8,
        special_action_token='<|action_{}|>', embodied_action_token='<|embodied_action|>',
        num_action_tokens_per_timestep=8, num_embodied_action_tokens_per_instruction=4)),
        datasets=Config(vla_data=Config(CoT_prompt='Instruction: {instruction}. {actions}{e_actions}')))


def prepared():
    item = demo(sampling_version='sample-v1')
    images = [[np.zeros((64, 64, 3), dtype=np.uint8)] * 3]
    cfg = config()
    values = action_prompt_values(cfg)
    processor = FakeProcessor()
    with patch('robotwin_adapt.human_inputs.process_human_inputs',
               side_effect=partial(process_human_inputs, metadata_factory=SimpleNamespace)):
        inputs, audit = build_qwenvl_inputs_cpu(processor, cfg, images, ['Move'], human_demos=[item],
            prompt_replace_dict=values, prompt_template=cfg.datasets.vla_data.CoT_prompt)
    compact = {key: value for key, value in item.items() if key not in ('frames', 'timestamps', 'frame_indices')}
    compact.update(preprocessed=True, sampled_frames=len(item['frames']))
    examples = [dict(image=images[0], lang='Move', human_demo=compact)]
    return inputs, audit, examples, values, cfg


class QwenPrebuiltContractTests(unittest.TestCase):
    def test_hidden_only_optimization_preserves_baseline_and_ce_requests(self):
        source = dict(output_hidden_states=True, input_ids='ids')
        result = hidden_only_forward_kwargs(config(), source)
        self.assertEqual(result['logits_to_keep'], 1)
        self.assertNotIn('logits_to_keep', source)
        baseline = config(); baseline.framework.human_condition['mode'] = 'none'
        self.assertNotIn('logits_to_keep', hidden_only_forward_kwargs(baseline, source))
        self.assertNotIn('logits_to_keep', hidden_only_forward_kwargs(config(), dict(source, labels='labels')))
        self.assertNotIn('logits_to_keep', hidden_only_forward_kwargs(config(), dict(input_ids='ids')))
        self.assertEqual(hidden_only_forward_kwargs(config(), dict(source, logits_to_keep=0))['logits_to_keep'], 0)

    def test_worker_tokenizer_order_and_query_strings_match_model_contract(self):
        class Tokenizer:
            padding_side = 'right'
            def __init__(self): self.vocab = {'existing': 0}
            def get_vocab(self): return self.vocab
            def add_tokens(self, names, special_tokens):
                self.assert_special = special_tokens
                for name in names: self.vocab[name] = len(self.vocab)
                return len(names)
            def convert_tokens_to_ids(self, token): return self.vocab[token]
        processor = SimpleNamespace(tokenizer=Tokenizer())
        result = prepare_worker_processor(processor, config())
        self.assertEqual(result['action_token_ids'], list(range(1, 29)))
        self.assertEqual(result['embodied_action_token_id'], 29)
        self.assertEqual(processor.tokenizer.padding_side, 'left')
        self.assertEqual(result['prompt_replace_dict']['{actions}'], ''.join(f'<|action_{i}|>' * 8 for i in range(3)))
        self.assertEqual(result['prompt_replace_dict']['{e_actions}'], '<|embodied_action|>' * 4)
        self.assertEqual(prepare_worker_processor(processor, config()), result)

    def test_raw_and_compact_identity_binding_match_without_raw_rgb(self):
        inputs, audit, examples, values, cfg = prepared()
        self.assertIs(validate_prebuilt_human_inputs(inputs, audit, examples,
            prompt_replace_dict=values, prompt_template=cfg.datasets.vla_data.CoT_prompt), inputs)
        self.assertNotIn('frames', examples[0]['human_demo'])

    def test_stale_robot_text_human_and_query_are_rejected(self):
        inputs, audit, examples, values, cfg = prepared()
        mutations = [lambda e: e[0].update(lang='Another task'),
                     lambda e: e[0]['human_demo'].update(human_id='Other human'),
                     lambda e: e[0]['human_demo'].update(sampled_frames=3),
                     lambda e: e[0]['image'][0].__setitem__((0, 0, 0), 1)]
        for mutate in mutations:
            changed = copy.deepcopy(examples); mutate(changed)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                validate_prebuilt_human_inputs(inputs, audit, changed,
                    prompt_replace_dict=values, prompt_template=cfg.datasets.vla_data.CoT_prompt)
        with self.assertRaises(ValueError):
            validate_prebuilt_human_inputs(inputs, audit, examples,
                prompt_replace_dict=dict(values, **{'{e_actions}': 'wrong'}), prompt_template=cfg.datasets.vla_data.CoT_prompt)

    def test_missing_native_tensors_and_wrong_audit_are_rejected(self):
        inputs, audit, examples, values, cfg = prepared()
        for key in ('pixel_values_videos', 'video_grid_thw', 'image_grid_thw', 'pixel_values'):
            incomplete = dict(inputs); incomplete.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_prebuilt_human_inputs(incomplete, audit, examples,
                    prompt_replace_dict=values, prompt_template=cfg.datasets.vla_data.CoT_prompt)
        wrong = copy.deepcopy(audit); wrong['examples'][0]['source_frame_count'] += 1
        with self.assertRaises(ValueError):
            validate_prebuilt_human_inputs(inputs, wrong, examples,
                prompt_replace_dict=values, prompt_template=cfg.datasets.vla_data.CoT_prompt)

    def test_shared_builder_preserves_actual_prompt_and_robot_baseline_path(self):
        processor = FakeProcessor()
        cfg = config(); values = action_prompt_values(cfg)
        images = [[np.zeros((64,64,3), dtype=np.uint8)] * 3]
        inputs, audit = build_qwenvl_inputs_cpu(processor, cfg, images, ['Move'],
            prompt_replace_dict=values, prompt_template=cfg.datasets.vla_data.CoT_prompt)
        self.assertIsNone(audit)
        self.assertIs(processor.template_kwargs['tokenize'], True)
        self.assertEqual(processor.messages[0][0]['content'][-1]['text'],
            'Instruction: Move. ' + values['{actions}'] + values['{e_actions}'])


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'CPU PyTorch/Transformers required for true tiny-Qwen consistency test')
class TinyQwenLogitConsistencyTests(unittest.TestCase):
    def test_limiting_logits_preserves_hidden_features_and_their_gradients(self):
        import torch
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        torch.manual_seed(109)
        cfg = Qwen3VLConfig()
        text = cfg.text_config
        for key, value in dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                               max_position_embeddings=128, attention_dropout=0.0).items():
            setattr(text, key, value)
        text.rope_scaling = {'rope_type': 'default', 'mrope_section': [2, 1, 1]}
        vision = cfg.vision_config
        for key, value in dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                               out_hidden_size=32, deepstack_visual_indexes=[]).items():
            setattr(vision, key, value)
        model = Qwen3VLForConditionalGeneration(cfg).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        mask = torch.ones_like(ids)
        results=[]
        for keep in (0, 1):
            model.zero_grad(set_to_none=True)
            output=model(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                         logits_to_keep=keep, use_cache=False)
            hidden=output.hidden_states[-1]
            hidden.square().mean().backward()
            results.append((hidden.detach().clone(), output.logits.detach().clone(),
                {name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None}))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        self.assertEqual(tuple(results[0][1].shape), (1,6,64))
        self.assertEqual(tuple(results[1][1].shape), (1,1,64))
        torch.testing.assert_close(results[0][1][:,-1:], results[1][1])
        self.assertEqual(set(results[0][2]), set(results[1][2]))
        for name in results[0][2]:
            torch.testing.assert_close(results[0][2][name], results[1][2][name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
