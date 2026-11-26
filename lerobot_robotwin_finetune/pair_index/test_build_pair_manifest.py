"""Leakage and source identity checks for the metadata-only pair exporter."""

import copy
import unittest

import build_pair_manifest as pairs


def sample(task="click_bell", episode=1, human_id=1, filename=None):
    name = f"{human_id:03d}_robotwin_task"
    robot = f"{task}-demo_clean_collect_200-1000/videos/chunk-000/observation.images.cam_high/"
    return {
        "run": "run_test", "sample": name, "sample_id": human_id,
        "status_info": {
            "dataset": "robotwin", "sample_id": str(human_id),
            "video_rel_path": robot + (filename or f"episode_{episode:06d}.mp4"),
            "interval_enable": False, "interval": None, "use_interval_clip": False,
        },
        "human_video_path": f"icl_raw_data/human_data/robotwin/run_test/samples/{name}/generated_video_test.mp4",
        "semantic_score": 5, "physics_score": 5,
    }


def manifest(*samples):
    return {"samples": list(samples)}


def converted(task="click_bell", episode=1):
    return {"episodes": [{"task": task, "episode_id": episode,
                           "source_variant": f"{task}-demo_clean_collect_200-1000",
                           "path": f"shards/{task}/episode-{episode:06d}"}]}


class PairManifestTests(unittest.TestCase):
    def test_official_task_split_and_eval_prompts_contain_no_robot_targets(self):
        rows, train, prompts, excluded, summary = pairs.build(
            manifest(sample(), sample("stamp_seal", human_id=2)), converted())
        self.assertEqual([row["task"] for row in train], ["click_bell"])
        self.assertEqual(rows[1]["split"], "eval_prompt_only")
        self.assertFalse(rows[1]["robot_labels_allowed"])
        self.assertNotIn("robot", prompts[0])
        self.assertEqual(excluded[0]["exclusion_reason"], "held_out_robot_labels_forbidden")
        self.assertEqual(summary["task_split_pair_counts"], {"train": 1, "eval_prompt_only": 1})

    def test_one_human_to_many_robots_is_preserved(self):
        rows, train, _, _, summary = pairs.build(manifest(sample(), sample(episode=2)))
        self.assertEqual(len(train), 2)
        self.assertEqual(len({row["pair_id"] for row in rows}), 2)
        self.assertEqual(len({row["human_source_id"] for row in rows}), 1)
        self.assertEqual(summary["unique_human_videos"], 1)
        self.assertEqual(summary["max_pairs_per_human_source"], 2)

    def test_exact_duplicate_pair_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate pair"):
            pairs.build(manifest(sample(), sample()))

    def test_run_sample_id_collision_is_rejected(self):
        second = sample(episode=2)
        second["sample"] = "001_robotwin_another"
        second["human_video_path"] = second["human_video_path"].replace("001_robotwin_task", second["sample"])
        with self.assertRaisesRegex(ValueError, "collision"):
            pairs.build(manifest(sample(), second))

    def test_cross_split_human_reuse_is_reported_then_optional_strictly_excluded(self):
        source = manifest(sample(), sample("stamp_seal"))
        _, official_train, _, _, summary = pairs.build(source)
        self.assertEqual(len(official_train), 1)
        self.assertEqual(len(summary["cross_split_source_overlap"]["human_source_id"]), 1)
        _, strict_train, _, excluded, summary = pairs.build(source, protocol="strict_source_disjoint")
        self.assertEqual(strict_train, [])
        self.assertEqual(excluded[0]["split"], "train")
        self.assertEqual(summary["exclusion_reasons"]["human_source_overlaps_eval"], 1)

    def test_missing_converted_robot_is_excluded_without_filling(self):
        _, train, _, excluded, summary = pairs.build(manifest(sample(), sample(episode=2)), converted())
        self.assertEqual(len(train), 1)
        self.assertEqual(excluded[0]["robot"]["episode_id"], 2)
        self.assertEqual(summary["exclusion_reasons"]["robot_episode_missing_from_converted_manifest"], 1)

    def test_converted_manifest_cannot_contain_held_out_robot_labels(self):
        with self.assertRaisesRegex(ValueError, "held-out robot labels"):
            pairs.build(manifest(sample()), converted("stamp_seal"))

    def test_interval_filename_maps_to_base_episode_but_not_whole_episode_training(self):
        row = sample(filename="episode_000001_12_24.mp4")
        row["status_info"]["original_video_rel_path"] = sample()["status_info"]["video_rel_path"]
        rows, train, _, excluded, _ = pairs.build(manifest(row), converted())
        robot = rows[0]["robot"]
        self.assertEqual(robot["episode_id"], 1)
        self.assertTrue(robot["parquet_path"].endswith("episode_000001.parquet"))
        self.assertEqual(robot["filename_interval"]["start"], 12)
        self.assertEqual(robot["filename_interval"]["end"], 24)
        self.assertEqual(train, [])
        self.assertEqual(excluded[0]["exclusion_reason"], "interval_mapping_requires_review")

    def test_enabled_interval_without_annotation_is_rejected(self):
        row = sample()
        row["status_info"]["interval_enable"] = True
        with self.assertRaisesRegex(ValueError, "missing its annotation"):
            pairs.build(manifest(row))

    def test_absolute_and_traversal_paths_are_rejected(self):
        for path in ("/tmp/video.mp4", "C:\\data\\video.mp4", "C:video.mp4", "../video.mp4",
                     "human_data/../video.mp4", "\\\\server\\share\\video.mp4"):
            with self.subTest(path=path):
                row = sample()
                row["human_video_path"] = path
                with self.assertRaises(ValueError):
                    pairs.build(manifest(row))

    def test_bad_score_unknown_task_and_identity_mismatch_are_rejected(self):
        for mutation in (
            lambda row: row.update(semantic_score=float("nan")),
            lambda row: row["status_info"].update(dataset="other"),
            lambda row: row["status_info"].update(sample_id="999"),
            lambda row: row["status_info"].update(video_rel_path=row["status_info"]["video_rel_path"].replace("click_bell", "unknown_task")),
        ):
            row = copy.deepcopy(sample())
            mutation(row)
            with self.assertRaises(ValueError):
                pairs.build(manifest(row))

    def test_declared_counts_are_not_used_as_observed_counts(self):
        source = manifest(sample())
        source["stats"] = {"total_samples": 2500}
        *_, summary = pairs.build(source)
        self.assertEqual(summary["actual_pair_count"], 1)
        self.assertEqual(summary["declared_total_samples"], 2500)
        self.assertTrue(summary["warnings"])


if __name__ == "__main__":
    unittest.main()
