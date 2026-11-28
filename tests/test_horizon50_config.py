"""CPU contracts for H50 while retaining the H7 pretrained token identities.

The actual runtime function and model constructor/tokenizer methods are executed
with small dependency stand-ins; no pretrained weights or GPU are loaded.
"""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'starVLA/model/framework/VLA_JEPA.py'


class Config(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


def config_tree(value):
    if isinstance(value, dict):
        return Config({key: config_tree(item) for key, item in value.items()})
    if isinstance(value, list):
        return [config_tree(item) for item in value]
    return value


def actual_nodes(path, names, namespace):
    source = ast.parse(Path(path).read_text(encoding='utf-8'))
    nodes = [copy.deepcopy(node) for node in source.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[])),
                 str(path), 'exec'), namespace)
    return namespace


def settings(horizon=7, token_count=None):
    values = dict(action_horizon=horizon, video_frames=8, qwen_path='unchanged-qwen-base',
                  vjepa_path='unchanged-vjepa-base', world_context='causal_prefix', wm_loss_weight=.1)
    if token_count is not None:
        values['world_action_token_count'] = token_count
    return SimpleNamespace(**values)


def make_config(value):
    namespace = dict(ROOT=ROOT, OmegaConf=SimpleNamespace(
        load=lambda path: config_tree(yaml.safe_load(Path(path).read_text(encoding='utf-8')))))
    return actual_nodes(ROOT / 'robotwin_adapt/runtime.py', {'make_model_config'}, namespace)['make_model_config'](value)


class Tokenizer:
    def __init__(self):
        self.vocabulary = {f'base_{i}': i for i in range(1000)}

    def get_vocab(self):
        return dict(self.vocabulary)

    def add_tokens(self, tokens, special_tokens=False):
        added = 0
        for token in tokens:
            if token not in self.vocabulary:
                self.vocabulary[token] = len(self.vocabulary)
                added += 1
        return added

    def convert_tokens_to_ids(self, token):
        return self.vocabulary[token]

    def __len__(self):
        return len(self.vocabulary)


def construct_actual_framework(config):
    class Base:
        pass
    class Encoder:
        config = SimpleNamespace(tubelet_size=2, image_size=256, hidden_size=1024)
        def requires_grad_(self, value):
            return self
        def eval(self):
            return self
    class LanguageModel:
        config = SimpleNamespace(hidden_size=2048)
        embedding_rows = 2048
        def get_input_embeddings(self):
            return SimpleNamespace(weight=SimpleNamespace(size=lambda dim: self.embedding_rows))
        def resize_token_embeddings(self, count):
            self.embedding_rows = count
    interface = SimpleNamespace(processor=SimpleNamespace(tokenizer=Tokenizer()), model=LanguageModel())
    namespace = dict(FakeBase=Base, get_vlm_model=lambda **kwargs: interface,
                     get_action_model=lambda **kwargs: SimpleNamespace(config=kwargs['config'].framework.action_model),
                     AutoModel=SimpleNamespace(from_pretrained=lambda path: Encoder()),
                     AutoVideoProcessor=SimpleNamespace(from_pretrained=lambda path: object()),
                     VisionTransformerPredictorAC=lambda **kwargs: kwargs,
                     logger=SimpleNamespace(info=lambda *args: None, warning=lambda *args: None))
    tree = ast.parse(MODEL.read_text(encoding='utf-8'))
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'resolve_action_token_bank_size')
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'VLA_JEPA')
    methods = [copy.deepcopy(n) for n in model.body if isinstance(n, ast.FunctionDef)
               and n.name in {'__init__', 'expand_tokenizer'}]
    tiny = ast.ClassDef(name='ActualConstructor', bases=[ast.Name(id='FakeBase', ctx=ast.Load())],
                        keywords=[], body=methods, decorator_list=[])
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, helper, tiny], type_ignores=[])),
                 str(MODEL), 'exec'), namespace)
    return namespace['ActualConstructor'](config)


class HorizonConfigurationTests(unittest.TestCase):
    def test_h7_default_keeps_legacy_bank_and_video_recipe(self):
        config = make_config(settings())
        self.assertNotIn('action_token_bank_size', config.framework.vj2_model)
        model = construct_actual_framework(config)
        self.assertEqual(len(model.action_token_ids), 28)
        self.assertEqual(model.chunk_len, 7)
        self.assertEqual(config.framework.vj2_model.num_frames, 8)
        self.assertEqual(config.framework.vj2_model.num_views, 3)

    def test_h50_explicit_recipe_preserves_token_ids_and_embedding_size(self):
        legacy = construct_actual_framework(make_config(settings()))
        config = make_config(settings(50, 28))
        adapted = construct_actual_framework(config)
        self.assertEqual(adapted.action_token_ids, legacy.action_token_ids)
        self.assertEqual(adapted.embodied_action_token_id, legacy.embodied_action_token_id)
        self.assertEqual(len(adapted.qwen_vl_interface.processor.tokenizer),
                         len(legacy.qwen_vl_interface.processor.tokenizer))
        self.assertEqual(adapted.qwen_vl_interface.model.embedding_rows,
                         legacy.qwen_vl_interface.model.embedding_rows)
        self.assertEqual(adapted.replace_prompt, legacy.replace_prompt)
        self.assertEqual(adapted.embodied_replace_prompt, legacy.embodied_replace_prompt)
        self.assertEqual(adapted.chunk_len, 50)
        self.assertEqual(config.framework.action_model.future_action_window_size, 49)
        self.assertEqual(config.framework.action_model.action_dim, 16)
        self.assertEqual(config.framework.action_model.state_dim, 16)
        self.assertEqual(config.datasets.vla_data.action_horizon, 50)
        self.assertEqual(config.framework.vj2_model.num_frames, 8)
        self.assertEqual(config.framework.vj2_model.context_mode, 'causal_prefix')
        self.assertEqual(adapted.vj_predictor['num_frames'], 4)

    def test_h50_rejects_implicit_or_expanded_token_bank(self):
        for value in [settings(50), settings(50, 200), settings(50, True)]:
            with self.assertRaises(ValueError):
                make_config(value)

    def test_direct_h50_model_requires_explicit_bank(self):
        config = make_config(settings())
        config.framework.action_model.action_horizon = 50
        config.framework.action_model.future_action_window_size = 49
        with self.assertRaisesRegex(ValueError, 'explicit'):
            construct_actual_framework(config)

    def test_long_action_horizon_does_not_extend_world_video(self):
        value = settings(50, 28)
        value.video_frames = 50
        with self.assertRaisesRegex(ValueError, '8 video frames'):
            make_config(value)


if __name__ == '__main__':
    unittest.main(verbosity=2)
