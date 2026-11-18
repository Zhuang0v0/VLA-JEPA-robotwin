"""Seed rejection must not conceal missing assets or simulator/runtime errors."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
from robotwin_adapt import eval_robotwin


class UnStableError(Exception):
    pass


class SeedBankFailureTests(unittest.TestCase):
    def execute(self, first_error):
        descriptions=ModuleType('description.utils.generate_episode_instructions')
        descriptions.generate_episode_descriptions=lambda *args: [{'seen':['move']}]
        actors=ModuleType('envs.utils.create_actor')
        actors.UnStableError=UnStableError
        class Environment:
            plan_success=True
            calls=0
            closes=0
            def setup_demo(self, **kwargs):
                self.calls+=1
                if self.calls==1:
                    raise first_error
            def play_once(self): return {'info':{}}
            def check_success(self): return True
            def close_env(self): self.closes+=1
        environment=Environment()
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'bank.json'
            options=SimpleNamespace(seeds=[0],trials=1,bank=str(target))
            with patch.dict(sys.modules,{'description.utils.generate_episode_instructions':descriptions,
                                         'envs.utils.create_actor':actors}), \
                 patch.object(eval_robotwin,'HELD_OUT',{'task'}), \
                 patch.object(eval_robotwin,'make_env',return_value=environment):
                if isinstance(first_error,UnStableError):
                    eval_robotwin.prepare_bank(options,{}, {})
                    bank=json.loads(target.read_text())
                    self.assertEqual(environment.calls,2)
                    self.assertEqual(len(bank['rejected']),1)
                else:
                    with self.assertRaisesRegex(RuntimeError,'missing asset'):
                        eval_robotwin.prepare_bank(options,{}, {})
                    self.assertEqual(environment.calls,1)
                    self.assertFalse(target.exists())
            self.assertEqual(environment.closes,environment.calls)

    def test_runtime_error_stops_instead_of_replacing_seed(self):
        self.execute(RuntimeError('missing asset'))

    def test_known_unstable_scene_can_reject_seed(self):
        self.execute(UnStableError('unstable object'))


if __name__=='__main__': unittest.main()
