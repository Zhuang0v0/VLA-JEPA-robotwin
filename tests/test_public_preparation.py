import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import types

from robotwin_adapt import prepare_humangen as prep


class PublicPreparationTests(unittest.TestCase):
    def test_split_and_download_scope(self):
        items = prep.selection()
        self.assertEqual(items[0], ('adjust_bottle-demo_clean_collect_200-1000', 42))
        self.assertEqual(len(items), 2100)
        self.assertFalse(any(v.startswith('pick_dual_bottles-') and i == 610 for v, i in items))
        calls = []

        def fetch(repo, name, **kwargs):
            calls.append((repo, name, kwargs['revision'], kwargs['repo_type']))

        stub = types.SimpleNamespace(hf_hub_download=fetch)
        with patch.dict(sys.modules, {'huggingface_hub': stub}), patch('builtins.print'):
            prep.download(Path('unused'), items, 2)
        self.assertEqual(len(set(calls)), 8486)
        self.assertTrue(all(repo == 'Robbyant-Research/HumanGen'
                            and name.startswith('robotwin_data/')
                            and rev == prep.DATA_REV and kind == 'dataset'
                            for repo, name, rev, kind in calls))
        self.assertEqual(sum(name.endswith('.mp4') for _, name, _, _ in calls), 6300)

    def test_reject_incomplete_manifest(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected split'):
            prep.manifest_bytes([])
