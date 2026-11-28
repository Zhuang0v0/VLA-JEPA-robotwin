"""CPU contract tests; set VLAJEPA_QWEN_PROCESSOR_PATH for native CPU smoke."""

import ast
from functools import partial
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robotwin_adapt.human_inputs import (HUMAN_DEMONSTRATION_LABEL, ROBOT_OBSERVATION_LABEL,
                                         human_demo_prefix, process_human_inputs, validate_human_demos)


def demo(count=5, **changes):
    indices = np.floor(np.arange(count) * 30 / 12).astype(np.int64)
    result = dict(frames=np.zeros((count, 64, 64, 3), dtype=np.uint8),
                  timestamps=indices / 30, frame_indices=indices, source_fps=30,
                  sampling_fps=12, source_frame_count=math.ceil(count * 30 / 12),
                  human_id="human-1", video_path="/example/human.mp4")
    result.update(changes)
    return result


class FakeBatch(dict):
    def to(self, device):
        self.device = device
        return self


class FakeProcessor:
    video_token_id = 151656
    image_token_id = 151655
    video_processor = SimpleNamespace(temporal_patch_size=2, merge_size=2)

    def __init__(self, *, drop=False, reorder=False, bad_tokens=False):
        self.drop, self.reorder, self.bad_tokens = drop, reorder, bad_tokens
        self.processing_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.template_kwargs = messages, kwargs
        if kwargs.get("tokenize"):
            return FakeBatch(input_ids=np.array([[9, self.image_token_id, 987]]),
                             attention_mask=np.ones((1, 3), dtype=np.int64))
        return ["native video placeholder" for _ in messages]

    def __call__(self, **kwargs):
        self.processing_kwargs = kwargs
        grids, rows = [], []
        for index, video in enumerate(kwargs["videos"]):
            metadata = kwargs["video_metadata"][index]
            indices = list(metadata.frames_indices)
            if self.drop:
                indices, video = indices[:2], video[:2]
            if self.reorder:
                indices = indices[::-1]
            if len(indices) % 2:
                indices.append(indices[-1])
            metadata.frames_indices = indices
            grid = [math.ceil(len(video) / 2), 4, 4]
            grids.append(grid)
            image_count = sum(x["type"] == "image" for x in self.messages[index][0]["content"])
            video_count = math.prod(grid) // 4 - int(self.bad_tokens)
            rows.append([9] + [self.video_token_id] * video_count +
                        [self.image_token_id] * image_count + [987])
        length = max(map(len, rows))
        ids = np.zeros((len(rows), length), dtype=np.int64)
        mask = np.zeros_like(ids)
        for index, row in enumerate(rows):
            ids[index, -len(row):] = row
            mask[index, -len(row):] = 1
        image_count = len(kwargs["images"] or [])
        return FakeBatch(input_ids=ids, attention_mask=mask,
                         video_grid_thw=np.array(grids),
                         pixel_values_videos=np.zeros((sum(math.prod(g) for g in grids), 1)),
                         image_grid_thw=np.array([[1, 2, 2]] * image_count),
                         pixel_values=np.zeros((4 * image_count, 1)))


def process(processor, demos, **kwargs):
    images = [[np.zeros((64, 64, 3), dtype=np.uint8)] * 3 for _ in demos]
    messages = [[dict(role="user", content=human_demo_prefix(d) +
                     [dict(type="image", image=x) for x in imgs])]
                for d, imgs in zip(demos, images)]
    return process_human_inputs(processor, messages, images, demos,
                                metadata_factory=SimpleNamespace, **kwargs)


class HumanInputContractTests(unittest.TestCase):
    def test_source_time_not_sampling_rate_drives_qwen_timestamps(self):
        processor = FakeProcessor()
        inputs, audit = process(processor, [demo()])
        self.assertIs(processor.processing_kwargs["do_sample_frames"], False)
        self.assertIs(processor.processing_kwargs["truncation"], False)
        self.assertEqual(processor.processing_kwargs["video_metadata"][0].fps, 30)
        self.assertEqual(processor.processing_kwargs["video_metadata"][0].frames_indices, [0, 2, 5, 7, 10, 10])
        self.assertEqual(audit["examples"][0]["sampled_frames"], 5)
        self.assertEqual(audit["examples"][0]["processor_frames"], 6)
        self.assertEqual(audit["examples"][0]["temporal_padding_frames"], 1)
        np.testing.assert_allclose(audit["examples"][0]["qwen_time_token_seconds"], [1/30, 6/30, 10/30])
        self.assertEqual(audit["examples"][0]["robot_image_visual_tokens"], 3)
        self.assertNotIn("human_input_audit", inputs)
        self.assertNotIn("video_metadata", inputs)

    def test_human_precedes_robot_with_distinct_roles(self):
        processor = FakeProcessor()
        process(processor, [demo()])
        content = processor.messages[0][0]["content"]
        self.assertEqual(content[0]["text"], HUMAN_DEMONSTRATION_LABEL)
        self.assertEqual(content[1]["type"], "video")
        self.assertEqual(content[2]["text"], ROBOT_OBSERVATION_LABEL)
        self.assertEqual([x["type"] for x in content[3:]], ["image"] * 3)

    def test_variable_length_batch_preserves_each_video(self):
        _, audit = process(FakeProcessor(), [demo(4), demo(7)])
        self.assertEqual([x["sampled_frames"] for x in audit["examples"]], [4, 7])
        self.assertEqual([x["processor_frames"] for x in audit["examples"]], [4, 8])

    def test_resampling_reordering_and_placeholder_loss_are_rejected(self):
        for processor, error in [(FakeProcessor(drop=True), "frame count"),
                                 (FakeProcessor(reorder=True), "reordered"),
                                 (FakeProcessor(bad_tokens=True), "placeholder")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                process(processor, [demo()])

    def test_budget_failure_does_not_silently_truncate(self):
        with self.assertRaisesRegex(ValueError, "max_input_tokens"):
            process(FakeProcessor(), [demo()], max_input_tokens=5)

    def test_missing_identity_vfr_bad_frames_and_incomplete_span_rejected(self):
        invalid = [demo(human_id="", video_path=""),
                   demo(timestamps=np.arange(5) / 12),
                   demo(frames=np.zeros((5, 64, 64, 3), dtype=np.float32)),
                   demo(source_frame_count=300), demo(sampling_fps=2),
                   demo(frame_indices=[0, 2, 2, 7, 10]),
                   demo(frame_indices=[0, 1, 2, 3, 30], timestamps=np.array([0, 1, 2, 3, 30])/30,
                        source_frame_count=33)]
        for item in invalid:
            with self.subTest(item=list(item)), self.assertRaises(ValueError):
                validate_human_demos([item], 1)

    def test_builder_uses_same_native_path_and_baseline_is_unchanged(self):
        # Load only the builder to test its interface without torch/model weights.
        source = Path(__file__).resolve().parents[1] / "starVLA/model/modules/vlm/QWen3.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "_QWen3_VL_Interface")
        method = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "build_qwenvl_inputs")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        builder = namespace["build_qwenvl_inputs"]
        config = SimpleNamespace(framework={}, datasets=SimpleNamespace(vla_data={}))
        interface = SimpleNamespace(processor=FakeProcessor(), config=config,
                                    model=SimpleNamespace(device="cpu"))
        images = [[np.zeros((64, 64, 3), dtype=np.uint8)] * 3]
        baseline = builder(interface, images, ["task"])
        self.assertIsNone(interface.last_human_input_audit)
        self.assertEqual(interface.processor.template_kwargs, dict(tokenize=True, padding=True,
                         add_generation_prompt=True, return_dict=True, return_tensors="pt"))
        self.assertIsNone(interface.processor.processing_kwargs)
        native = partial(process_human_inputs, metadata_factory=SimpleNamespace)
        with patch("robotwin_adapt.human_inputs.process_human_inputs", native):
            conditioned = builder(interface, images, ["task"], human_demos=[demo()])
        self.assertEqual(np.count_nonzero(conditioned["input_ids"] == 987), 1)
        self.assertEqual(np.count_nonzero(baseline["input_ids"] == 987), 1)
        self.assertIsNotNone(interface.last_human_input_audit)


@unittest.skipUnless(os.environ.get("VLAJEPA_QWEN_PROCESSOR_PATH"),
                     "Set VLAJEPA_QWEN_PROCESSOR_PATH for the real native-processor CPU smoke")
class NativeProcessorSmokeTests(unittest.TestCase):
    def test_local_qwen_processor_preserves_frames_time_and_robot_images(self):
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(os.environ["VLAJEPA_QWEN_PROCESSOR_PATH"],
                                                   local_files_only=True)
        item = demo()
        images = [[np.zeros((64, 64, 3), dtype=np.uint8)] * 3]
        messages = [[dict(role="user", content=human_demo_prefix(item) +
                         [dict(type="image", image=x) for x in images[0]] +
                         [dict(type="text", text="Perform the demonstrated task.")])]]
        inputs, audit = process_human_inputs(processor, messages, images, [item])
        self.assertEqual(audit["examples"][0]["sampled_frames"], 5)
        self.assertEqual(audit["examples"][0]["processor_frames"], 6)
        self.assertEqual(len(inputs["image_grid_thw"]), 3)
        decoded = processor.tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False)
        for time in audit["examples"][0]["qwen_time_token_seconds"]:
            self.assertIn(f"<{time:.1f} seconds>", decoded)


if __name__ == "__main__":
    unittest.main()
