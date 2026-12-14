"""Synthetic run receipts. The actual training folders are not needed for CI."""
import json
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import yaml

from robotwin_adapt.audit_runs import audit
from robotwin_adapt.runtime import ROOT, make_model_config


class ReceiptTests(unittest.TestCase):
    def test_require_matching_inputs_and_all_ranks(self):
        ref = OmegaConf.load(Path(__file__).with_name('legacy_60k.yaml'))
        only = OmegaConf.load(ROOT / 'configs/vla_only.yaml')
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d)/'control', Path(d)/'treatment'
            for root, cfg, model in [(old, ref.settings, ref.model), (new, only, make_model_config(only))]:
                root.mkdir()
                OmegaConf.save(cfg, root/'settings.yaml', resolve=True)
                (root/'model_config.json').write_text(json.dumps(OmegaConf.to_container(model, resolve=True)))
                (root/'provenance.json').write_text(json.dumps({'manifest_sha256': 'shared'}))
                (root/'statistics.json').write_text('{"same": true}')
                for rank in range(8):
                    init = dict(source_sha256='pretrain', loaded=['vlm'] + (['vj_encoder.test'] if root == old else []),
                                reset={'action_model.action_encoder.weight': 'reset'}, lr_group_loaded=['vlm'],
                                learning_rate_new_overrides=['action_model.position_embedding.weight'])
                    run = dict(rank=rank, world_size=8, effective_batch=128, optimizer_initial_state_entries=0,
                               source_checkpoint_step=None, batch_size_per_rank=16, gradient_accumulation_steps=1,
                               dataloader={}, window_coverage={}, schedule_step_offset=0, schedule_total_steps=60000,
                               training_precision=dict(trainable_parameter_dtype='float32', forward_autocast='bfloat16'),
                               lr_groups=[dict(loaded=True, base_lr=1e-5)])
                    (root/f'initialization-rank{rank}.json').write_text(json.dumps(init))
                    (root/f'runtime-rank{rank}.json').write_text(json.dumps(run))
            self.assertEqual(audit(old, new)['ranks'], 8)
            for filename, field, bad in [
                ('settings.yaml', 'learning_rate_new', 0.0002),
                ('provenance.json', 'manifest_sha256', 'other'),
                ('initialization-rank7.json', 'source_sha256', 'other'),
                ('runtime-rank3.json', 'source_checkpoint_step', 60000),
                ('runtime-rank0.json', 'effective_batch', 80),
            ]:
                with self.subTest(field=field):
                    path = new / filename
                    original = path.read_text()
                    path.write_text(json.dumps({**yaml.safe_load(original), field: bad}))
                    with self.assertRaisesRegex(ValueError, 'Unmatched'):
                        audit(old, new)
                    path.write_text(original)
