from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from robotwin_adapt.checkpoint import save_model_snapshot


class ModelSnapshotTests(unittest.TestCase):
    def test_snapshot_stays_raw_state_dict_for_existing_eval(self):
        with tempfile.TemporaryDirectory() as directory:
            state = {'action.weight': torch.arange(8).reshape(2, 4)}
            receipt = save_model_snapshot(state, directory, 1)
            restored = torch.load(receipt['path'], weights_only=True, mmap=True)
            self.assertEqual(set(restored), set(state))
            torch.testing.assert_close(restored['action.weight'], state['action.weight'])
            self.assertFalse(receipt['full_resume'])

    def test_retention_preserves_recent_milestones_and_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'step-not-a-snapshot.pt').write_text('unrelated')
            for step in (1, 25, 50, 1000, 1025, 1050, 1075):
                save_model_snapshot({'weight': torch.tensor(step)}, folder, step,
                                    keep_recent=3, milestone_every=1000)
            self.assertEqual({p.name for p in folder.glob('*.pt')},
                {'step-1000.pt', 'step-1025.pt', 'step-1050.pt', 'step-1075.pt',
                 'step-not-a-snapshot.pt'})

    def test_failed_write_does_not_publish_partial_weights_or_prune_previous(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            save_model_snapshot({'weight': torch.tensor(1)}, folder, 1)
            def interrupted_write(value, handle):
                handle.write(b'partial')
                raise OSError('simulated interrupted checkpoint write')
            with patch('robotwin_adapt.checkpoint.torch.save', side_effect=interrupted_write):
                with self.assertRaises(OSError):
                    save_model_snapshot({'weight': torch.tensor(25)}, folder, 25, keep_recent=1)
            self.assertEqual({p.name for p in folder.iterdir()}, {'step-1.pt'})
            self.assertEqual(torch.load(folder/'step-1.pt', weights_only=True)['weight'].item(), 1)
