import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from robotwin_adapt.finalize_staged import main

class AcceptanceGateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.control=self.root/'control.json'
        self.receipt={'success':True,'scope':'fresh_expert_native_vs_relative_roundtrip',
            'results':[{'task':task,'replays':{'native':{'success':True},'relative_roundtrip':{'success':True}}}
                       for task in ('click_bell','press_stapler')]}
        self.episodes=[]
        for i in range(43):
            task=f'training_task_{i}'
            shard=self.root/'shards'/task
            shard.mkdir(parents=True)
            (shard/'offline_audit.json').write_text(json.dumps({'episodes':[{'task':task,'episode':0,'next_state_error':0}]}))
            self.episodes.append({'task':task,'episode_id':0,'instruction':'move','path':f'shards/{task}/episode-0'})
        self.contract={'state':'eef_absolute_xyzw_16','action':'eef_absolute_xyzw_16','alignment':'obs_t_before_action_t',
            'alignment_verified':False,'control_replay_verified':False,'fps':50,'color':'RGB'}
        (self.root/'staged_manifest.json').write_text(json.dumps({'contract':self.contract,'episodes':self.episodes}))

    def tearDown(self): self.temp.cleanup()

    def run_gate(self):
        self.control.write_text(json.dumps(self.receipt))
        with patch.object(sys,'argv',['finalize','--root',str(self.root),'--control-receipt',str(self.control)]):
            main()

    def test_failed_replay_never_promotes(self):
        self.receipt['results'][1]['replays']['relative_roundtrip']['success']=False
        with self.assertRaises(ValueError): self.run_gate()
        self.assertFalse((self.root/'train_manifest.json').exists())

    def test_incomplete_offline_coverage_never_promotes(self):
        (self.root/'shards/training_task_1/offline_audit.json').write_text(json.dumps({'episodes':[]}))
        with self.assertRaises(ValueError): self.run_gate()
        self.assertFalse((self.root/'train_manifest.json').exists())

    def test_missing_replay_modes_never_promotes(self):
        self.receipt['results'][0]['replays']={}
        with self.assertRaises(ValueError): self.run_gate()
        self.assertFalse((self.root/'train_manifest.json').exists())

    def test_valid_evidence_preserves_scope(self):
        self.run_gate()
        document=json.loads((self.root/'train_manifest.json').read_text())
        self.assertTrue(document['contract']['alignment_verified'])
        self.assertFalse(document['contract']['published_scene_reconstruction'])
        self.assertEqual(document['contract']['control_validation_scope'],self.receipt['scope'])

if __name__=='__main__': unittest.main()
