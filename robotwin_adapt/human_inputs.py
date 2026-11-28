"""Native Qwen3-VL inputs for already sampled human demonstration videos.

Sampling/decoding belongs to the dataset. This module never samples frames or
converts them to another model's latents. Source frame indices and source FPS
must describe the same timestamps: Qwen3-VL 4.57 uses those two fields to build
its video time tokens.
"""

from collections.abc import Mapping
import math

import numpy as np


HUMAN_DEMONSTRATION_LABEL = "Human demonstration (task reference):"
ROBOT_OBSERVATION_LABEL = "Current robot observations:"


def _positive_float(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def validate_human_demos(human_demos, batch_size):
    """Validate one complete, pre-sampled RGB demonstration per example.

    CFR timestamps are required by the native source-index/FPS time interface.
    VFR input must not silently acquire invented constant-rate timestamps.
    """
    if not isinstance(human_demos, (list, tuple)) or len(human_demos) != batch_size:
        raise ValueError("human_demos must contain one demonstration per example")
    normalized = []
    for sample_index, demo in enumerate(human_demos):
        if not isinstance(demo, Mapping):
            raise ValueError(f"Human demonstration {sample_index} must be a dict")
        required = ("frames", "timestamps", "frame_indices", "source_fps",
                    "sampling_fps", "source_frame_count")
        missing = [key for key in required if key not in demo]
        if missing:
            raise ValueError(f"Human demonstration is missing fields: {missing}")
        if not (demo.get("human_id") or demo.get("video_path")):
            raise ValueError("Human demonstration needs human_id or video_path")
        if demo.get('source_is_cfr') is False:
            raise ValueError('Variable-frame-rate human videos need an explicit timestamp-capable input path')
        frames = demo["frames"]
        if not isinstance(frames, np.ndarray) or frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError("Human frames must be a NumPy RGB array [T,H,W,3]")
        if frames.dtype != np.uint8 or min(frames.shape[1:3]) < 32:
            raise ValueError("Human RGB frames must be uint8 and at least 32x32")
        if len(frames) < 2:
            raise ValueError("Native Qwen video input needs at least two real sampled frames")
        source_fps = _positive_float(demo["source_fps"], "source_fps")
        sampling_fps = _positive_float(demo["sampling_fps"], "sampling_fps")
        if not math.isclose(sampling_fps, 12.0, rel_tol=0, abs_tol=1e-6):
            raise ValueError("Human demonstrations must use the agreed 12 FPS sampling")
        source_count = demo["source_frame_count"]
        if isinstance(source_count, (bool, np.bool_)) or not isinstance(source_count, (int, np.integer)) or source_count < 2:
            raise ValueError("source_frame_count must be an integer of at least two")
        indices = np.asarray(demo["frame_indices"])
        timestamps = np.asarray(demo["timestamps"], dtype=np.float64)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or indices.shape != (len(frames),):
            raise ValueError("frame_indices must have one integer per sampled frame")
        if timestamps.shape != indices.shape or not np.isfinite(timestamps).all():
            raise ValueError("timestamps must have one finite value per sampled frame")
        if (indices[0] != 0 or indices[-1] >= source_count or
                np.any(np.diff(indices.astype(np.int64)) <= 0)):
            raise ValueError("Human frame indices must start at zero and be ordered, unique, and in range")
        if not np.allclose(timestamps, indices / source_fps, rtol=0, atol=1e-4):
            raise ValueError("Human timestamps must match source frame_indices/source_fps; VFR is unsupported")
        if np.any(np.diff(timestamps) > 1 / sampling_fps + 1 / source_fps + 1e-4):
            raise ValueError("Human sampling contains a temporal gap beyond the agreed sampling interval")
        if (source_count - 1 - int(indices[-1])) / source_fps > 1 / sampling_fps + 1 / source_fps + 1e-4:
            raise ValueError("Human sampled frames do not cover the complete demonstration")
        normalized.append(dict(demo, frames=frames, source_fps=source_fps,
                               sampling_fps=sampling_fps, source_frame_count=int(source_count),
                               frame_indices=indices.astype(np.int64).tolist(),
                               timestamps=timestamps.tolist()))
    return normalized


def human_demo_prefix(demo):
    """Put the task-reference video before, and distinguish it from, robot RGB."""
    return [{"type": "text", "text": HUMAN_DEMONSTRATION_LABEL},
            {"type": "video", "video": demo["frames"]},
            {"type": "text", "text": ROBOT_OBSERVATION_LABEL}]


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def video_pixel_limits(video_min_pixels=None, video_max_pixels=None):
    """An absent pair keeps the native processor defaults unchanged."""
    if video_min_pixels is None and video_max_pixels is None:
        return None
    if any(type(value) is not int or value <= 0 for value in (video_min_pixels, video_max_pixels)):
        raise ValueError('Explicit human video_min_pixels/video_max_pixels must both be positive integers')
    if video_min_pixels > video_max_pixels:
        raise ValueError('Human video_min_pixels must not exceed video_max_pixels')
    return dict(min_pixels=video_min_pixels, max_pixels=video_max_pixels)


def resolve_video_resize_budget(video_processor, *, video_min_pixels=None, video_max_pixels=None):
    """Describe the effective video-only native resize policy, without mutation."""
    explicit = video_pixel_limits(video_min_pixels, video_max_pixels)
    size = getattr(video_processor, 'size', None)
    def field(name):
        value = size.get(name) if isinstance(size, Mapping) else getattr(size, name, None)
        return int(value) if value is not None else None
    def attribute(name):
        value = getattr(video_processor, name, None)
        return int(value) if value is not None else None
    return dict(mode='explicit' if explicit is not None else 'processor_default',
        min_pixels=explicit['min_pixels'] if explicit else field('shortest_edge'),
        max_pixels=explicit['max_pixels'] if explicit else field('longest_edge'),
        patch_size=attribute('patch_size'), merge_size=attribute('merge_size'),
        temporal_patch_size=attribute('temporal_patch_size'))


def video_grid_pixel_budget(grid, sampled_frames, budget):
    """Check a native grid against its clip pixel cap, allowing temporal padding.

    Qwen 4.57 smart_resize uses round(T/temporal)*temporal while its patchifier
    pads odd T upward afterwards. The lower of T and the resize reference is a
    conservative cap check that cannot reject native temporal-rounding output.
    It still rejects an old roughly-12k-token grid under the new quarter cap.
    """
    patch = budget.get('patch_size')
    temporal = budget.get('temporal_patch_size')
    if patch is None or temporal is None:
        if budget.get('mode') == 'explicit':
            raise ValueError('Explicit human video budget needs the native patch/temporal configuration')
        return dict(video_pixel_volume=None, budget_reference_pixels=None)
    if patch < 1 or temporal < 1:
        raise ValueError('Invalid native human video patch configuration')
    rounded_frames = round(sampled_frames / temporal) * temporal
    spatial_pixels = int(grid[1]) * int(grid[2]) * patch**2
    reference_pixels = min(sampled_frames, rounded_frames) * spatial_pixels
    maximum = budget.get('max_pixels')
    if maximum is not None and reference_pixels > maximum:
        raise ValueError('Human video grid exceeds its effective video_max_pixels budget')
    return dict(video_pixel_volume=int(grid[0]) * temporal * spatial_pixels,
                budget_reference_pixels=reference_pixels)


def process_human_inputs(processor, messages, images, human_demos, *, max_input_tokens=32768,
                         metadata_factory=None, video_min_pixels=None, video_max_pixels=None):
    """Render native messages, process RGB once, and return inputs plus audit.

    ``metadata_factory`` permits CPU unit tests without importing Transformers.
    Actual model use always creates the installed native ``VideoMetadata``.
    The audit stays outside BatchFeature so it is never forwarded to the model.
    """
    demos = validate_human_demos(human_demos, len(images))
    if isinstance(max_input_tokens, bool) or not isinstance(max_input_tokens, (int, np.integer)) or max_input_tokens <= 0:
        raise ValueError("max_input_tokens must be a positive integer")
    if len(messages) != len(images):
        raise ValueError("Messages, images, and human demonstrations must have equal batch size")
    video_processor = getattr(processor, "video_processor", None)
    if video_processor is None:
        raise ValueError("Human conditioning requires a native Qwen video processor")
    temporal_patch = int(video_processor.temporal_patch_size)
    merge_size = int(video_processor.merge_size)
    if temporal_patch != 2 or merge_size != 2:
        raise ValueError("Human video time validation currently requires Qwen temporal_patch_size=merge_size=2")
    pixel_limits = video_pixel_limits(video_min_pixels, video_max_pixels)
    resize_budget = resolve_video_resize_budget(video_processor,
        video_min_pixels=video_min_pixels, video_max_pixels=video_max_pixels)
    if metadata_factory is None:
        from transformers.video_utils import VideoMetadata
        metadata_factory = VideoMetadata
    # Passing native objects keeps their identity in make_batched_metadata. This
    # lets us audit any mutation, while the processor normally removes metadata
    # before converting BatchFeature to torch tensors.
    metadata = [metadata_factory(total_num_frames=d["source_frame_count"],
                                 fps=d["source_fps"],
                                 width=int(d["frames"].shape[2]),
                                 height=int(d["frames"].shape[1]),
                                 duration=d["source_frame_count"] / d["source_fps"],
                                 frames_indices=list(d["frame_indices"])) for d in demos]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    flat_images = [image for example in images for image in example]
    if pixel_limits is None:
        processor_kwargs = dict(video_metadata=metadata, do_sample_frames=False,
                                padding=True, truncation=False, return_tensors='pt')
    else:
        # Transformers 4.57 ignores flat modality keys once that modality has
        # a structured kwargs dictionary. Keep the complete video/text/common
        # controls structured, rather than mixing a nested size with flat
        # metadata or sampling flags and silently reverting to 2 FPS.
        processor_kwargs = dict(
            videos_kwargs=dict(size={'shortest_edge': pixel_limits['min_pixels'],
                                     'longest_edge': pixel_limits['max_pixels']},
                               video_metadata=metadata, do_sample_frames=False),
            text_kwargs=dict(padding=True, truncation=False),
            common_kwargs=dict(return_tensors='pt'))
    inputs = processor(text=text, images=flat_images or None,
                       videos=[np.array(d["frames"], copy=True) for d in demos], **processor_kwargs)
    # A future processor must not accidentally send Python metadata to the model.
    returned_metadata = inputs.pop("video_metadata", None)
    if returned_metadata is not None:
        metadata = returned_metadata
    if "video_grid_thw" not in inputs or "pixel_values_videos" not in inputs:
        raise ValueError("Native processor did not produce human video inputs")
    grids = _array(inputs["video_grid_thw"])
    if grids.shape != (len(demos), 3) or grids.dtype.kind not in "iu" or np.any(grids <= 0):
        raise ValueError("Native video_grid_thw must contain one positive integer grid per demonstration")
    ids = _array(inputs["input_ids"])
    if ids.ndim != 2 or len(ids) != len(demos):
        raise ValueError("Native processor returned an unexpected text batch")
    if ids.shape[1] > max_input_tokens:
        raise ValueError(f"Human-conditioned input has {ids.shape[1]} tokens, exceeding max_input_tokens={max_input_tokens}; "
                         "frames were not truncated or resampled")
    if len(metadata) != len(demos):
        raise ValueError("Native processor changed the number of human video metadata records")
    video_token = getattr(processor, "video_token_id", None)
    image_token = getattr(processor, "image_token_id", None)
    if video_token is None:
        raise ValueError("Native processor must expose video_token_id")
    if flat_images and ("pixel_values" not in inputs or "image_grid_thw" not in inputs):
        raise ValueError("Native processor lost the current robot images")
    if flat_images and len(_array(inputs["image_grid_thw"])) != len(flat_images):
        raise ValueError("Native processor changed the number of current robot images")
    expected_patch_rows = int(np.prod(grids, axis=1).sum())
    if len(inputs["pixel_values_videos"]) != expected_patch_rows:
        raise ValueError("Human video patch rows do not match video_grid_thw")
    audits = []
    for index, (demo, grid, actual_metadata) in enumerate(zip(demos, grids, metadata)):
        frame_count = len(demo["frames"])
        padded_count = math.ceil(frame_count / temporal_patch) * temporal_patch
        if int(grid[0]) * temporal_patch != padded_count:
            raise ValueError("Native processor changed human frame count beyond temporal patch padding")
        actual_indices = list(actual_metadata.frames_indices)
        expected_indices = list(demo["frame_indices"])
        valid_padded_indices = expected_indices + [expected_indices[-1]] * (padded_count - frame_count)
        if actual_indices not in (expected_indices, valid_padded_indices):
            raise ValueError("Native processor sampled or reordered human frames")
        if not math.isclose(float(actual_metadata.fps), demo["source_fps"], rel_tol=0, abs_tol=1e-6):
            raise ValueError("Native processor changed the human source FPS")
        if any(int(size) % merge_size for size in grid[1:]):
            raise ValueError("Native video spatial grid is incompatible with token merging")
        visual_tokens = int(np.prod(grid)) // merge_size**2
        if int(np.count_nonzero(ids[index] == video_token)) != visual_tokens:
            raise ValueError("Human video placeholder token count does not match the visual grid")
        pair_indices = np.asarray(valid_padded_indices, dtype=np.float64).reshape(-1, temporal_patch)
        time_tokens = ((pair_indices[:, 0] + pair_indices[:, -1]) / (2 * demo["source_fps"])).tolist()
        pixels = video_grid_pixel_budget(grid, frame_count, resize_budget)
        audits.append(dict(human_id=str(demo.get("human_id", "")),
                           video_path=str(demo.get("video_path", "")),
                           source_fps=demo["source_fps"], sampling_fps=demo["sampling_fps"],
                           source_start_time=float(demo.get("source_start_time", 0.0)),
                           source_frame_count=demo["source_frame_count"],
                           sampled_frames=frame_count, processor_frames=padded_count,
                           temporal_padding_frames=padded_count - frame_count,
                           frame_indices=demo["frame_indices"], timestamps=demo["timestamps"],
                           qwen_time_token_seconds=time_tokens,
                           video_grid_thw=grid.astype(int).tolist(),
                           **pixels,
                           input_tokens=int(np.count_nonzero(_array(inputs["attention_mask"])[index]))
                           if "attention_mask" in inputs else int(ids.shape[1]),
                           video_visual_tokens=visual_tokens,
                           robot_image_visual_tokens=int(np.count_nonzero(ids[index] == image_token))
                           if image_token is not None else None))
    return inputs, {"schema_version": 1, "examples": audits,
                    "video_resize_budget": resize_budget,
                    "video_max_pixels": resize_budget['max_pixels'],
                    "video_min_pixels": resize_budget['min_pixels'],
                    "max_input_tokens": int(max_input_tokens), "padded_input_tokens": int(ids.shape[1]),
                    "total_video_visual_tokens": sum(d["video_visual_tokens"] for d in audits)}
