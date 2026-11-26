import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lerobot_robotwin_finetune.data import CAMERAS, CAMERA_KEYS, plan_split, prepare_data


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.manifest, self.pairs = root/"train_manifest.json", root/"pairs.jsonl"
        self.contract = dict(state="eef_absolute_xyzw_16", action="eef_absolute_xyzw_16",
                             alignment="obs_t_before_action_t", alignment_verified=True,
                             color="RGB", fps=50)
        episodes, self.pair_rows = [], []
        for task, name in enumerate(("click_bell", "adjust_bottle")):
            for episode in range(6):
                subdir = f"{name}/{episode}"
                group = f"{name}/{episode // 2}"
                ep = dict(path=subdir, task=name, instruction=f"Recorded task {name}", episode_id=episode,
                          source_variant=f"{name}-demo")
                episodes.append(ep)
                self.pair_rows.append(dict(
                    task=name, human_source_id=group, human_video_path=f"{group}.mp4",
                    split="train", robot_labels_allowed=True, exported_as_train_pair=True,
                    robot=dict(converted_episode_path=subdir, task_variant=ep["source_variant"],
                               episode_id=episode),
                ))
                path = root/subdir
                path.mkdir(parents=True)
                state = np.zeros((11, 16), np.float32)
                state[:, [6, 14]] = 1
                state[:, 0] = (task * 10 + episode) * 100 + np.arange(11)
                np.save(path/"state.npy", state)
                np.save(path/"action.npy", np.vstack([state[1:], state[-1:]]))
                np.save(path/"timestamp.npy", np.arange(11)/50)
                for i, camera in enumerate(CAMERAS):
                    frames = np.zeros((11, 4, 3, 3), np.uint8)
                    frames[:, :, :, i] = np.arange(11, dtype=np.uint8)[:, None, None] + 1
                    np.save(path/f"{camera}.npy", frames)
        self.manifest.write_text(json.dumps(dict(contract=self.contract, episodes=episodes)))
        self.write_pairs()

    def write_pairs(self):
        self.pairs.write_text("\n".join(map(json.dumps, self.pair_rows)))

    def split(self):
        return plan_split(self.manifest, self.pairs, expected_tasks=2)

    def test_prompt_group_split_is_order_invariant_and_task_stratified(self):
        result = self.split()
        self.pair_rows.reverse()
        self.write_pairs()
        repeated = self.split()
        for name in ("train", "validation"):
            self.assertEqual(result[name], repeated[name])
            self.assertEqual({r["task"] for r in result[name]}, {"click_bell", "adjust_bottle"})
        self.assertFalse({r["human_source_id"] for r in result["train"]}
                         & {r["human_source_id"] for r in result["validation"]})

    def test_heldout_and_duplicate_records_rejected(self):
        self.pair_rows[0]["task"] = "open_microwave"
        self.write_pairs()
        with self.assertRaisesRegex(ValueError, "held-out"):
            self.split()
        self.pair_rows[0] = self.pair_rows[1]
        self.write_pairs()
        with self.assertRaisesRegex(ValueError, "Duplicate robot"):
            self.split()

    def test_native_default_batch_alignment_tail_and_normalization(self):
        from torch.utils.data import default_collate

        b = prepare_data(self.manifest, self.pairs, expected_tasks=2)
        self.assertEqual(len(b.validation_indices), 2)
        self.assertEqual(len(b.train), 4 * len(b.split["train"]))
        batch = default_collate([b.train[0], b.train[3]])
        self.assertEqual(tuple(batch["action"].shape), (2, 7, 16))
        self.assertEqual(tuple(batch["observation.state"].shape), (2, 16))
        for i, key in enumerate(CAMERA_KEYS):
            self.assertEqual(tuple(batch[key].shape), (2, 8, 3, 4, 3))
            np.testing.assert_allclose(batch[key][1, :, i, 0, 0], np.arange(4, 12)/255)
        np.testing.assert_equal(batch["action"][:, 0, 0].numpy(), batch["observation.state"][:, 0].numpy()+1)
        labels = [np.load(self.manifest.parent/ep["path"]/"action.npy")[:10]
                  for ep in b.split["train"]]
        used = np.concatenate(labels)
        for key, expected in (("min", used.min(0)), ("max", used.max(0)), ("mean", used.mean(0))):
            np.testing.assert_allclose(b.stats["action"][key], expected)
        self.assertEqual(b.stats["action"]["std"][6].item(), 1)
        with self.assertRaises(IndexError):
            _ = b.train[len(b.train)]
        # Perturb only a validation trajectory while preserving the physical alignment.
        path = self.manifest.parent / b.split["validation"][0]["path"]
        for key in ("state", "action"):
            vals = np.load(path / f"{key}.npy")
            vals[:, 0] += 10000
            np.save(path / f"{key}.npy", vals)
        b2 = prepare_data(self.manifest, self.pairs, expected_tasks=2)
        for feature, fields in b.stats.items():
            for key, expected in fields.items():
                np.testing.assert_array_equal(expected, b2.stats[feature][key])

    def test_misaligned_actions_rejected(self):
        path = self.manifest.parent / "click_bell/0/action.npy"
        labels = np.load(path)
        labels[2, 0] += 1
        np.save(path, labels)
        with self.assertRaisesRegex(ValueError, "alignment mismatch"):
            prepare_data(self.manifest, self.pairs, expected_tasks=2)

    def test_equivalent_quaternion_signs_give_identical_windows_and_stats(self):
        ep = self.split()["train"][0]
        path = self.manifest.parent / ep["path"]
        # Right arm makes a 180-degree turn about y (w = x = 0).
        for key in ("state", "action"):
            rows = np.load(path / f"{key}.npy")
            rows[:, 11:15] = [0, 1, 0, 0]
            np.save(path / f"{key}.npy", rows)
        reference = prepare_data(self.manifest, self.pairs, expected_tasks=2)
        expected = reference.train[0]
        for key in ("state", "action"):
            rows = np.load(path / f"{key}.npy")
            rows[:, 3:7] *= -1
            # At t and t+1 this arm has opposite signs for the same rotation.
            rows[::2, 11:15] *= -1
            np.save(path / f"{key}.npy", rows)
        shifted = prepare_data(self.manifest, self.pairs, expected_tasks=2)
        actual = shifted.train[0]
        for feature in ("observation.state", "action"):
            np.testing.assert_array_equal(expected[feature], actual[feature])
            for key, values in reference.stats[feature].items():
                np.testing.assert_array_equal(values, shifted.stats[feature][key])
        self.assertEqual(np.load(path / "state.npy")[0, 12], -1)  # shard was never modified


if __name__ == "__main__":
    unittest.main()
