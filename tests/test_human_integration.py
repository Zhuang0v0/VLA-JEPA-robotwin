"""Contracts across robot samples, explicit model conditions and policy episodes."""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from robotwin_adapt.data import EpisodeDataset, CAMERAS


class HumanDatasetIntegrationTests(unittest.TestCase):
    def test_human_fields_do_not_replace_robot_video_or_action_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            episode = root / 'episode'
            episode.mkdir()
            state = np.zeros((60, 16), dtype=np.float32)
            state[:, [6, 14]] = 1
            for name, array in dict(state=state, action=state.copy(), timestamp=np.arange(60)/50,
                                    **{name: np.zeros((60, 8, 8, 3), dtype=np.uint8) for name in CAMERAS}).items():
                np.save(episode / (name + '.npy'), array)
            contract = dict(state='eef_absolute_xyzw_16', action='eef_absolute_xyzw_16',
                            alignment='obs_t_before_action_t', color='RGB', fps=50, alignment_verified=True)
            path = root / 'manifest.json'
            path.write_text(json.dumps(dict(contract=contract, episodes=[dict(task='click_bell', episode_id=7,
                                           path='episode', instruction='Ring the bell.')])))
            stats = dict(tail_padding='repeat_last', padded_action_supervision='terminal_absolute_hold',
                         video_frames=8, action_horizon=50,
                         state=dict(mean=[0.0]*16, std=[1.0]*16), action=dict(mean=[0.0]*16, std=[1.0]*16))
            demo = dict(human_id='demo-A', frames=np.ones((3, 32, 32, 3), dtype=np.uint8), timestamps=np.array([0,.08,.16]))
            class Store:
                def validate_coverage(self, rows):
                    self.rows = rows
                    return {'episodes': len(rows)}
                def get(self, task, episode_id):
                    self.key = (task, episode_id)
                    return demo
            store = Store()
            plain = EpisodeDataset(path, stats, 8, 50, 1, tail_padding='repeat_last')[0]
            conditioned = EpisodeDataset(path, stats, 8, 50, 1, tail_padding='repeat_last', human_store=store)[0]
            self.assertEqual(store.key, ('click_bell', 7))
            self.assertIs(conditioned['human_demo'], demo)
            self.assertEqual(conditioned['human_id'], 'demo-A')
            for key in ('video', 'state', 'action', 'action_padding_mask', 'video_padding_mask'):
                np.testing.assert_array_equal(plain[key], conditioned[key])
            self.assertEqual(conditioned['video'].shape, (3, 8, 256, 256, 3))
            self.assertEqual(conditioned['action'].shape, (50, 16))

    def test_configured_model_cannot_silently_drop_missing_human_conditions(self):
        source = Path(__file__).resolve().parents[1] / 'starVLA/model/framework/VLA_JEPA.py'
        cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef) and n.name == 'VLA_JEPA')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_human_inputs')
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
        check = namespace['_human_inputs']
        native = SimpleNamespace(config=SimpleNamespace(framework={'human_condition': {'mode': 'native_video'}}))
        baseline = SimpleNamespace(config=SimpleNamespace(framework={}))
        for demos in (None, [None], []):
            with self.subTest(demos=demos), self.assertRaises(ValueError):
                check(native, demos, 1)
        value = [{'human_id': 'A'}]
        self.assertEqual(check(native, value, 1), {'human_demos': value})
        self.assertEqual(check(baseline, None, 1), {})
        with self.assertRaises(ValueError):
            check(baseline, value, 1)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'CPU PyTorch is required for policy integration')
class HumanPolicyIntegrationTests(unittest.TestCase):
    def test_episode_demo_binding_reaches_model_and_must_be_replaced_after_clear(self):
        from robotwin_adapt.policy import RobotwinPolicy
        class Model:
            config = SimpleNamespace(framework=SimpleNamespace(
                action_model=SimpleNamespace(action_horizon=50),
                get=lambda key, default=None: {'mode': 'native_video'} if key == 'human_condition' else default))
            def predict_action(self, **kwargs):
                self.inputs = kwargs
                return {'normalized_actions': np.zeros((1, 50, 16), dtype=np.float32)}
        policy = RobotwinPolicy.__new__(RobotwinPolicy)
        policy.model, policy.human_demo = Model(), None
        mean = np.zeros(16); mean[[6, 14]] = 1
        policy.statistics = dict(state=dict(mean=[0]*16, std=[1]*16), action=dict(mean=mean.tolist(), std=[1]*16))
        observation = dict(endpose=dict(left_endpose=[0,0,0,1,0,0,0], right_endpose=[0,0,0,1,0,0,0],
                                       left_gripper=.5, right_gripper=.5),
                           observation={name: {'rgb': np.zeros((8,8,3), dtype=np.uint8)} for name in ('head_camera','left_camera','right_camera')})
        with self.assertRaises(RuntimeError):
            policy.predict(observation, 'Task', 32)
        demo = {'human_id': 'A'}
        self.assertEqual(policy.set_demo(demo=demo), 'A')
        self.assertEqual(policy.predict(observation, 'Task', 32).shape, (32, 16))
        self.assertIs(policy.model.inputs['human_demos'][0], demo)
        policy.clear_demo()
        with self.assertRaises(RuntimeError):
            policy.predict(observation, 'Task', 32)


if __name__ == '__main__':
    unittest.main()
