import json
from pathlib import Path
import tempfile
import unittest
from robotwin_adapt.compare import compare, sha256_file
from robotwin_adapt.eval_robotwin import checkpoint_step


class PairedTests(unittest.TestCase):
    def test_require_named_snapshot(self):
        self.assertEqual(checkpoint_step('run/step-60000.pt'), 60000)
        with self.assertRaises(ValueError):
            checkpoint_step('model.pt')

    def test_gain_and_incomplete_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            bank, left, right = [Path(d)/n for n in ('bank.json', 'a.jsonl', 'b.jsonl')]
            bank.write_text(json.dumps(dict(accepted_seeds={'0': {'move': [1, 2]}},
                                            instructions={'0': {'move': {'1': 'x', '2': 'y'}}})))
            for path, name, scores in [(left, 'legacy', [True, True]), (right, 'action_only', [True, False])]:
                path.with_suffix('.provenance.json').write_text(json.dumps(dict(
                    variant=name, protocol={}, checkpoint_step=60000, execute_steps=32, condition='language_only',
                    seed_bank_sha256=sha256_file(bank), statistics_content_sha256='same', checkpoint_sha256=name)))
                path.write_text(''.join(json.dumps(dict(task='move', seed=0, episode_seed=i+1,
                                                       instruction='xy'[i], success=s)) + '\n'
                                        for i, s in enumerate(scores)))
            self.assertEqual(compare(bank, left, right)['groups']['overall']['jepa_gain_pp'], 50)
            meta = right.with_suffix('.provenance.json')
            original = json.loads(meta.read_text())
            for key, bad in [('checkpoint_step', 30000), ('statistics_content_sha256', 'other'),
                             ('protocol', {'other': True}), ('execute_steps', 1)]:
                with self.subTest(key=key):
                    meta.write_text(json.dumps({**original, key: bad}))
                    with self.assertRaises(ValueError):
                        compare(bank, left, right)
            meta.write_text(json.dumps(original))
            right.write_text(right.read_text().splitlines()[0])
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                compare(bank, left, right)
