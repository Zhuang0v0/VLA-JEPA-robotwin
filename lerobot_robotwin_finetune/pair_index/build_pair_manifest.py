#!/usr/bin/env python3
"""Audit HumanGen RoboTwin pairs and export task-isolated RGB manifests.

Standard library only. This reads metadata, never videos, latents or actions.
An export is a data index, not permission to train and not a visual QC result.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath


HELD_OUT = frozenset({
    "place_object_scale", "stamp_seal", "open_microwave", "move_stapler_pad",
    "place_bread_basket", "place_empty_cup", "stack_blocks_three",
})
ROBOTWIN_TASKS = frozenset({
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block",
    "handover_mic", "hanging_mug", "lift_pot", "move_can_pot", "move_pillbottle_pad",
    "move_playingcard_away", "move_stapler_pad", "open_laptop", "open_microwave",
    "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket",
    "place_cans_plasticbox", "place_container_plate", "place_dual_shoes", "place_empty_cup",
    "place_fan", "place_mouse_pad", "place_object_basket", "place_object_scale",
    "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler",
    "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object",
    "shake_bottle", "shake_bottle_horizontally", "stack_blocks_three", "stack_blocks_two",
    "stack_bowls_three", "stack_bowls_two", "stamp_seal", "turn_switch",
})
EPISODE_RE = re.compile(r"^episode_(\d{6})(?:_(\d+)_(\d+))?\.mp4$")
PROTOCOLS = ("official_task_split", "strict_source_disjoint")


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def relative_path(value, field):
    """Accept portable relative file paths, never absolute paths or traversal."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError(f"{field}: expected a nonempty relative path")
    normalized = value.replace("\\", "/")
    if PurePosixPath(normalized).is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"{field}: absolute paths are forbidden")
    pieces = normalized.split("/")
    if any(part in ("", ".", "..") or ":" in part for part in pieces):
        raise ValueError(f"{field}: empty, dot, parent or drive path component")
    return "/".join(pieces)


def integer_id(value, field):
    if isinstance(value, bool) or not re.fullmatch(r"\d+", str(value)):
        raise ValueError(f"{field}: expected a nonnegative integer identifier")
    return int(value)


def task_from_variant(value):
    value = relative_path(value, "robot_task_variant")
    if "/" in value:
        raise ValueError("robot_task_variant: expected one directory name")
    task = value.split("-", 1)[0]
    if task not in ROBOTWIN_TASKS:
        raise ValueError(f"unknown RoboTwin task: {task}")
    return task


def parse_robot_path(value):
    normalized = relative_path(value, "robot_video_path")
    if normalized.startswith("icl_raw_data/robotwin_data/"):
        normalized = normalized[len("icl_raw_data/robotwin_data/"):]
    elif normalized.startswith("robotwin_data/"):
        normalized = normalized[len("robotwin_data/"):]
    parts = normalized.split("/")
    if (len(parts) != 5 or parts[1] != "videos"
            or not re.fullmatch(r"chunk-\d{3,}", parts[2])
            or not parts[3].startswith("observation.images.")):
        raise ValueError(f"unexpected RoboTwin video layout: {normalized}")
    match = EPISODE_RE.fullmatch(parts[4])
    if match is None:
        raise ValueError(f"invalid episode video filename: {parts[4]}")
    episode = int(match[1])
    encoded_interval = None
    if match[2] is not None:
        start, end = int(match[2]), int(match[3])
        if start >= end:
            raise ValueError("filename interval: start must be smaller than end")
        encoded_interval = {"start": start, "end": end, "unit": "source_frame_index",
                            "end_semantics": "unverified_source_encoding"}
    task = task_from_variant(parts[0])
    return {
        "task": task, "task_variant": parts[0], "episode_id": episode,
        "camera": parts[3], "video_path": normalized,
        "parquet_path": f"{parts[0]}/data/{parts[2]}/episode_{episode:06d}.parquet",
        "source_episode_id": f"{parts[0]}:episode_{episode:06d}",
        "filename_interval": encoded_interval,
    }


def human_path(value):
    normalized = relative_path(value, "human_video_path")
    if normalized.startswith("icl_raw_data/"):
        normalized = normalized[len("icl_raw_data/"):]
    parts = normalized.split("/")
    if (len(parts) != 6 or parts[:2] != ["human_data", "robotwin"]
            or parts[3] != "samples" or not parts[5].endswith(".mp4")):
        raise ValueError(f"unexpected HumanGen human video layout: {normalized}")
    return normalized


def score(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field}: expected a finite numeric published QC score")
    return value


def check_interval(status):
    """Preserve interval annotations; do not invent frame/second conversions."""
    enabled = status.get("interval_enable", False)
    clipped = status.get("use_interval_clip", False)
    if type(enabled) is not bool or type(clipped) is not bool:
        raise ValueError("interval_enable/use_interval_clip must be boolean")
    annotation = status.get("interval")
    if (enabled or clipped) and annotation is None:
        raise ValueError("enabled interval is missing its annotation")
    if annotation is not None and not isinstance(annotation, (list, dict)):
        raise ValueError("interval annotation must be a list or object")
    if isinstance(annotation, list):
        if (len(annotation) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                     or not math.isfinite(x) for x in annotation)
                or annotation[0] < 0 or annotation[0] >= annotation[1]):
            raise ValueError("interval list must be an increasing nonnegative numeric pair")
    return {"enabled": enabled, "use_interval_clip": clipped, "annotation": annotation,
            "units": "not_assumed_from_annotation"}


def load_converted_index(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        raise ValueError("train manifest: expected an object with episodes list")
    index = {}
    for item in payload["episodes"]:
        if not isinstance(item, dict):
            raise ValueError("train manifest: episode entry must be an object")
        variant = relative_path(item["source_variant"], "source_variant")
        task = task_from_variant(variant)
        if task != item.get("task"):
            raise ValueError("train manifest: task disagrees with source_variant")
        if task in HELD_OUT:
            raise ValueError(f"train manifest contains held-out robot labels: {task}")
        episode = integer_id(item["episode_id"], "episode_id")
        key = (variant, episode)
        if key in index:
            raise ValueError(f"duplicate converted robot episode: {key}")
        index[key] = relative_path(item["path"], "converted_episode_path")
    return index


def normalized_pair(sample, row_index):
    if not isinstance(sample, dict) or not isinstance(sample.get("status_info"), dict):
        raise ValueError(f"sample {row_index}: expected sample and status_info objects")
    status = sample["status_info"]
    if status.get("dataset") != "robotwin":
        raise ValueError(f"sample {row_index}: dataset must be robotwin")
    run = relative_path(sample["run"], "run")
    name = relative_path(sample["sample"], "sample")
    if "/" in run or "/" in name:
        raise ValueError("run/sample must be single path components")
    sample_id = integer_id(sample["sample_id"], "sample_id")
    if integer_id(status["sample_id"], "status_info.sample_id") != sample_id:
        raise ValueError("top-level and status_info sample_id disagree")
    human = human_path(sample["human_video_path"])
    if human.split("/")[2] != run or human.split("/")[4] != name:
        raise ValueError("human video path disagrees with run/sample identity")
    if integer_id(name.split("_", 1)[0], "sample name id") != sample_id:
        raise ValueError("sample directory id disagrees with sample_id")
    robot = parse_robot_path(status["video_rel_path"])
    original = parse_robot_path(status.get("original_video_rel_path") or status["video_rel_path"])
    if robot["task"] != original["task"] or robot["episode_id"] != original["episode_id"]:
        raise ValueError("robot source/original path disagree on task or episode")
    robot["original_video_path"] = original["video_path"]
    robot["interval"] = check_interval(status)
    human_id = f"{run}:{sample_id}"
    pair_id = digest({"human_source_id": human_id, "human_video_path": human,
                      "robot_video_path": robot["video_path"], "interval": robot["interval"]})
    task = robot.pop("task")
    return {
        "schema_version": "humangen_rgb_pair_v1", "pair_id": pair_id,
        "source_row_index": row_index, "source_dataset": "robotwin", "task": task,
        "split": "eval_prompt_only" if task in HELD_OUT else "train",
        "run": run, "sample_id": sample_id, "sample": name,
        "human_source_id": human_id, "human_video_path": human, "robot": robot,
        "captions": {key: sample.get(key, "") for key in (
            "robot_task_name", "robot_dense_caption", "human_task_name", "human_dense_caption")},
        "published_qc": {"semantic_score": score(sample["semantic_score"], "semantic_score"),
                         "physics_score": score(sample["physics_score"], "physics_score")},
    }


def overlaps(rows, key):
    memberships = collections.defaultdict(set)
    tasks = collections.defaultdict(set)
    for row in rows:
        identity = key(row)
        memberships[identity].add(row["split"])
        tasks[identity].add(row["task"])
    return [{"identity": identity, "tasks": sorted(tasks[identity])}
            for identity, splits in sorted(memberships.items()) if len(splits) > 1]


def build(payload, converted_manifest=None, protocol="official_task_split"):
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol: {protocol}")
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        raise ValueError("official manifest must be an object with a samples list")
    if not payload["samples"]:
        raise ValueError("official manifest has no samples")
    rows = [normalized_pair(sample, i) for i, sample in enumerate(payload["samples"])]
    pair_ids = set()
    human_ids = {}
    for row in rows:
        if row["pair_id"] in pair_ids:
            raise ValueError(f"duplicate pair at source row {row['source_row_index']}")
        pair_ids.add(row["pair_id"])
        identity = row["human_source_id"]
        if identity in human_ids and human_ids[identity] != row["human_video_path"]:
            raise ValueError(f"run/sample_id collision with different human paths: {identity}")
        human_ids[identity] = row["human_video_path"]
    overlap_report = {
        "human_source_id": overlaps(rows, lambda row: row["human_source_id"]),
        "human_video_path": overlaps(rows, lambda row: row["human_video_path"]),
        "robot_source_episode_id": overlaps(rows, lambda row: row["robot"]["source_episode_id"]),
    }
    overlapping_ids = {item["identity"] for item in overlap_report["human_source_id"]}
    overlapping_paths = {item["identity"] for item in overlap_report["human_video_path"]}
    converted = None if converted_manifest is None else load_converted_index(converted_manifest)
    train = []
    excluded = []
    eval_prompts = {}
    by_task = collections.defaultdict(collections.Counter)
    reasons = collections.Counter()
    qc_histogram = collections.Counter()
    for row in rows:
        robot = row["robot"]
        key = (robot["task_variant"], robot["episode_id"])
        robot["converted_episode_path"] = converted.get(key) if converted is not None else None
        row["robot_materialization"] = ("not_checked" if converted is None else
                                         "in_converted_manifest" if key in converted else
                                         "missing_from_converted_manifest")
        reason = None
        if row["split"] == "eval_prompt_only":
            reason = "held_out_robot_labels_forbidden"
            prompt_key = (row["task"], row["human_video_path"])
            eval_prompts.setdefault(prompt_key, {
                "schema_version": "humangen_eval_prompt_v1", "task": row["task"],
                "split": "eval_prompt_only", "run": row["run"], "sample_id": row["sample_id"],
                "human_source_id": row["human_source_id"],
                "human_video_path": row["human_video_path"], "published_qc": row["published_qc"],
                "role": "candidate_prompt_not_official_fixed_prompt_selection",
                "robot_labels_allowed": False,
            })
        elif protocol == "strict_source_disjoint" and (
                row["human_source_id"] in overlapping_ids or row["human_video_path"] in overlapping_paths):
            reason = "human_source_overlaps_eval"
        elif robot["filename_interval"] or robot["interval"]["enabled"] or robot["interval"]["use_interval_clip"]:
            reason = "interval_mapping_requires_review"
        elif converted is not None and key not in converted:
            reason = "robot_episode_missing_from_converted_manifest"
        row["robot_labels_allowed"] = row["split"] == "train"
        row["exported_as_train_pair"] = reason is None
        row["exclusion_reason"] = reason
        by_task[row["task"]]["pairs"] += 1
        by_task[row["task"]]["train_exported" if reason is None else "excluded"] += 1
        qc_histogram[f"semantic={row['published_qc']['semantic_score']},physics={row['published_qc']['physics_score']}"] += 1
        if reason:
            reasons[reason] += 1
            excluded.append(row)
        else:
            train.append(row)
    source_counts = collections.Counter(row["source_dataset"] for row in rows)
    human_counts = collections.Counter(row["human_source_id"] for row in rows)
    tasks = {row["task"] for row in rows}
    warnings = []
    declared = payload.get("stats", {}).get("total_samples")
    if declared is not None and declared != len(rows):
        warnings.append(f"declared total_samples={declared}; actual samples={len(rows)}")
    if any(overlap_report.values()):
        warnings.append("Human/robot source overlap across task split; inspect cross_split_source_overlap")
    summary = {
        "schema_version": "humangen_pair_audit_v1", "protocol": protocol,
        "actual_pair_count": len(rows), "declared_total_samples": declared,
        "unique_human_source_ids": len(human_ids),
        "unique_human_videos": len({row["human_video_path"] for row in rows}),
        "unique_robot_source_episodes": len({row["robot"]["source_episode_id"] for row in rows}),
        "human_pair_multiplicity_histogram": dict(sorted(collections.Counter(human_counts.values()).items())),
        "max_pairs_per_human_source": max(human_counts.values()),
        "task_count": len(tasks), "train_task_count": len(tasks - HELD_OUT),
        "eval_task_count": len(tasks & HELD_OUT),
        "missing_canonical_tasks": sorted(ROBOTWIN_TASKS - tasks),
        "task_split_pair_counts": dict(collections.Counter(row["split"] for row in rows)),
        "train_exported_pairs": len(train), "excluded_pairs": len(excluded),
        "exclusion_reasons": dict(sorted(reasons.items())),
        "eval_candidate_prompt_count": len(eval_prompts),
        "per_task": {task: dict(counts) for task, counts in sorted(by_task.items())},
        "per_source": dict(source_counts), "published_qc_joint_histogram": dict(qc_histogram),
        "cross_split_source_overlap": overlap_report,
        "converted_manifest_provided": converted is not None,
        "converted_robot_episode_count": len(converted) if converted is not None else None,
        "warnings": warnings, "training_authorized_by_this_tool": False,
        "media_content_verified": False,
        "interval_policy": "Keep original annotations; exclude enabled or filename intervals until semantics are verified",
        "eval_prompt_policy": "Candidate human prompts only; official fixed task prompts must be selected separately",
    }
    return rows, train, list(eval_prompts.values()), excluded, summary


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Official ICL_config_robotwin.json")
    parser.add_argument("--train-manifest", type=Path, help="Existing converted VLA-JEPA train_manifest.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--protocol", choices=PROTOCOLS, default=PROTOCOLS[0])
    parser.add_argument("--require-complete-task-set", action="store_true")
    args = parser.parse_args()
    rows, train, prompts, excluded, summary = build(
        read_json(args.input), read_json(args.train_manifest) if args.train_manifest else None, args.protocol)
    if args.require_complete_task_set and summary["missing_canonical_tasks"]:
        parser.error(f"Incomplete task set: {summary['missing_canonical_tasks']}")
    summary["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    summary["train_manifest_sha256"] = (hashlib.sha256(args.train_manifest.read_bytes()).hexdigest()
                                        if args.train_manifest else None)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for filename, records in (("all_pairs.jsonl", rows), ("train_pairs.jsonl", train),
                              ("eval_candidate_prompts.jsonl", prompts), ("excluded_pairs.jsonl", excluded)):
        write_jsonl(output / filename, records)
    (output / "pair_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output.resolve()), **{key: summary[key] for key in (
        "actual_pair_count", "unique_human_videos", "train_exported_pairs", "excluded_pairs",
        "exclusion_reasons", "warnings")}}, ensure_ascii=True))


if __name__ == "__main__":
    main()
