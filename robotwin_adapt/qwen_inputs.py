"""Shared CPU-only Qwen message construction for workers and model inference.

This module imports no model class and never moves tensors to CUDA. Only the
native processor's deterministic preprocessing is moved ahead of GPU compute;
trainable visual features are still computed by Qwen in the training process.
"""
from collections.abc import Mapping
import hashlib
import json
import math

import numpy as np


def _get(section, key, default=None):
    return section.get(key, default) if isinstance(section, Mapping) else getattr(section, key, default)


def action_prompt_values(config, tubelet_size=2):
    """Construct precisely the action/embodied query strings used by VLA_JEPA."""
    framework = _get(config, 'framework')
    world = _get(framework, 'vj2_model')
    action = _get(framework, 'action_model')
    count = _get(world, 'action_token_bank_size')
    if count is None:
        if _get(action, 'action_horizon') != 7:
            raise ValueError('Worker requires an explicit nonlegacy action token bank')
        count = 28
    if type(count) is not int or count < 1 or type(tubelet_size) is not int or tubelet_size < 1:
        raise ValueError('Invalid action token bank or tubelet size')
    frames = _get(world, 'num_frames')
    if type(frames) is not int or frames % tubelet_size or not 2 <= frames // tubelet_size <= count + 1:
        raise ValueError('Worker video/tubelet configuration does not cover its transitions')
    token = _get(world, 'special_action_token')
    embodied = _get(world, 'embodied_action_token', '<|embodied_action|>')
    action_tokens = [token.format(index) for index in range(count)]
    return {'{actions}': ''.join(each * _get(world, 'num_action_tokens_per_timestep')
                                 for each in action_tokens[:frames // tubelet_size - 1]),
            '{e_actions}': embodied * _get(world, 'num_embodied_action_tokens_per_instruction')}


def prepare_worker_processor(processor, config, tubelet_size=2):
    """Mirror expand_tokenizer's order without loading/resizing a GPU model."""
    framework = _get(config, 'framework')
    world = _get(framework, 'vj2_model')
    action = _get(framework, 'action_model')
    count = _get(world, 'action_token_bank_size')
    if count is None:
        if _get(action, 'action_horizon') != 7:
            raise ValueError('Worker requires an explicit nonlegacy action token bank')
        count = 28
    values = action_prompt_values(config, tubelet_size)
    tokenizer = processor.tokenizer
    token_format = _get(world, 'special_action_token')
    tokens = [token_format.format(index) for index in range(count)]
    embodied = _get(world, 'embodied_action_token', '<|embodied_action|>')
    for token in [*tokens, embodied]:
        if token not in tokenizer.get_vocab():
            if tokenizer.add_tokens([token], special_tokens=True) != 1:
                raise ValueError('Worker failed to register the model action token: ' + token)
    tokenizer.padding_side = 'left'
    return dict(prompt_replace_dict=values,
                action_token_ids=[tokenizer.convert_tokens_to_ids(token) for token in tokens],
                embodied_action_token_id=tokenizer.convert_tokens_to_ids(embodied))


def _sampled_frames(demo):
    if demo.get('preprocessed') is True:
        count = demo.get('sampled_frames')
        if type(count) is not int or count < 2:
            raise ValueError('Compact human metadata needs an explicit sampled_frames count')
        return count
    return len(demo['frames'])


def _image_identity(image):
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
        raise ValueError('Qwen input binding requires uint8 current robot RGB images')
    return dict(shape=list(pixels.shape), sha256=hashlib.sha256(pixels.tobytes()).hexdigest())


def input_binding(images, instructions, human_demos, *, prompt_replace_dict=None, prompt_template=None,
                  video_resize_budget=None):
    """Bind a prepared batch to its actual current robot/human/text conditions."""
    if len(images) != len(instructions) or len(images) != len(human_demos):
        raise ValueError('Prepared Qwen binding batch sizes differ')
    records = []
    for robot_images, instruction, demo in zip(images, instructions, human_demos):
        records.append(dict(instruction=instruction,
            robot_images=[_image_identity(image) for image in robot_images],
            human=dict(human_id=str(demo.get('human_id', '')), video_path=str(demo.get('video_path', '')),
                sampled_frames=_sampled_frames(demo), source_frame_count=int(demo['source_frame_count']),
                source_fps=float(demo['source_fps']), sampling_fps=float(demo['sampling_fps']),
                sampling_version=str(demo.get('sampling_version', '')))))
    data = dict(schema_version=1, examples=records, prompt_template=prompt_template,
                prompt_replace_dict=prompt_replace_dict)
    if video_resize_budget is not None:
        data['video_resize_budget'] = dict(video_resize_budget)
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def build_qwenvl_inputs_cpu(processor, config, images, instructions, solutions=None,
                           prompt_replace_dict=None, prompt_template=None, human_demos=None):
    """Return (native BatchFeature, audit) without any CUDA/model operation."""
    from .human_inputs import validate_human_demos, human_demo_prefix, process_human_inputs
    assert len(images) == len(instructions), 'Images and instructions must have the same length'
    demos = validate_human_demos(human_demos, len(images)) if human_demos is not None else None
    vla_data = _get(_get(config, 'datasets'), 'vla_data', {})
    messages = []
    for index, (imgs, instruction) in enumerate(zip(images, instructions)):
        content = [{'type': 'image', 'image': image} for image in imgs]
        if demos is not None:
            content = human_demo_prefix(demos[index]) + content
        if prompt_template is None:
            template = _get(vla_data, 'CoT_prompt')
            prompt = instruction if template is None else template.replace('{instruction}', instruction)
            # Preserve the original builder: replacements without a template do
            # not alter a plain instruction.
            if template is not None and prompt_replace_dict is not None:
                for key, value in prompt_replace_dict.items():
                    prompt = prompt.replace(key, value)
        else:
            prompt = prompt_template.replace('{instruction}', instruction)
            if prompt_replace_dict is not None:
                for key, value in prompt_replace_dict.items():
                    prompt = prompt.replace(key, value)
        content.append({'type': 'text', 'text': prompt})
        message = [{'role': 'user', 'content': content}]
        if solutions is not None:
            message.append({'role': 'assistant', 'content': [{'type': 'text', 'text': solutions[index]}]})
        messages.append(message)
    audit = None
    if demos is None:
        batch = processor.apply_chat_template(messages, tokenize=True, padding=True,
                    add_generation_prompt=True, return_dict=True, return_tensors='pt')
    else:
        human = _get(_get(config, 'framework'), 'human_condition', {})
        batch, audit = process_human_inputs(processor, messages, images, demos,
            max_input_tokens=_get(human, 'max_input_tokens', 32768),
            video_min_pixels=_get(human, 'video_min_pixels'), video_max_pixels=_get(human, 'video_max_pixels'))
        audit['input_binding'] = input_binding(images, instructions, demos,
            prompt_replace_dict=prompt_replace_dict, prompt_template=prompt_template,
            video_resize_budget=audit['video_resize_budget'])
    if solutions is not None:
        # Preserve the original action-token-label masking and full CE sequence.
        labels = batch['input_ids'].clone()
        for row in labels:
            positions = ((row >= 151936) & (row <= 153984)).nonzero(as_tuple=False)
            if positions.numel():
                row[:positions[0].item()] = -100
            else:
                row[:] = -100
        labels[labels == processor.tokenizer.pad_token_id] = -100
        batch['labels'] = labels
    return batch, audit


def hidden_only_forward_kwargs(config, kwargs):
    """Limit unused LM-head output only for native human hidden-state consumers."""
    result = dict(kwargs)
    human = _get(_get(config, 'framework'), 'human_condition', {})
    if (_get(human, 'mode', 'none') == 'native_video' and result.get('labels') is None
            and result.get('output_hidden_states') is True):
        result.setdefault('logits_to_keep', 1)
    return result


def validate_prebuilt_human_inputs(inputs, audit, examples, *, prompt_replace_dict, prompt_template,
                                  video_min_pixels=None, video_max_pixels=None, video_processor=None):
    """Reject swapped/stale prebuilt inputs before invoking the GPU backbone."""
    if not isinstance(inputs, Mapping) or not isinstance(audit, Mapping) or audit.get('schema_version') != 1:
        raise ValueError('Prebuilt human inputs require native tensors and a version-1 audit')
    demos = [example.get('human_demo') for example in examples]
    if not demos or any(not isinstance(demo, Mapping) or demo.get('preprocessed') is not True for demo in demos):
        raise ValueError('Prebuilt human inputs need explicit compact human metadata')
    from .human_inputs import resolve_video_resize_budget, video_grid_pixel_budget, video_pixel_limits, _array
    requested = video_pixel_limits(video_min_pixels, video_max_pixels)
    resize_budget = audit.get('video_resize_budget')
    if resize_budget is None:
        if requested is not None:
            raise ValueError('Prebuilt human video budget is missing for the explicit model configuration')
    else:
        if not isinstance(resize_budget, Mapping):
            raise ValueError('Prebuilt human video budget must be an audit mapping')
        mode = 'explicit' if requested is not None else 'processor_default'
        if resize_budget.get('mode') != mode:
            raise ValueError('Worker human video budget mode differs from the loaded model')
        if requested is not None and any(resize_budget.get(key) != value for key,value in requested.items()):
            raise ValueError('Worker human video pixel budget differs from the loaded model')
        if video_processor is not None:
            expected_budget = resolve_video_resize_budget(video_processor,
                video_min_pixels=video_min_pixels, video_max_pixels=video_max_pixels)
            if dict(resize_budget) != expected_budget:
                raise ValueError('Worker effective human video budget differs from the loaded processor')
        if (audit.get('video_max_pixels') != resize_budget.get('max_pixels')
                or audit.get('video_min_pixels') != resize_budget.get('min_pixels')):
            raise ValueError('Prebuilt effective video pixel budget audit is inconsistent')
    expected = input_binding([example['image'] for example in examples], [example['lang'] for example in examples],
        demos, prompt_replace_dict=prompt_replace_dict, prompt_template=prompt_template,
        video_resize_budget=resize_budget)
    if audit.get('input_binding') != expected:
        raise ValueError('Prebuilt Qwen inputs do not match the current robot/human/instruction batch')
    ids, mask = inputs.get('input_ids'), inputs.get('attention_mask')
    if (ids is None or mask is None or ids.ndim != 2 or tuple(mask.shape) != tuple(ids.shape)
            or ids.shape[0] != len(examples) or ids.shape[1] != audit.get('padded_input_tokens')):
        raise ValueError('Prebuilt text tensors do not match their audit')
    if ids.shape[1] > audit.get('max_input_tokens', 0) or 'labels' in inputs:
        raise ValueError('Prebuilt hidden-only inputs exceed their budget or contain CE labels')
    for key in ('video_grid_thw', 'pixel_values_videos', 'image_grid_thw', 'pixel_values'):
        if key not in inputs:
            raise ValueError('Prebuilt native inputs lost ' + key)
    rows = audit.get('examples', [])
    if len(rows) != len(examples):
        raise ValueError('Prebuilt audit does not cover the entire batch')
    if len(inputs['video_grid_thw']) != len(examples) or len(inputs['image_grid_thw']) != sum(len(x['image']) for x in examples):
        raise ValueError('Prebuilt native inputs lost a robot image or human video')
    grids = _array(inputs['video_grid_thw'])
    if grids.shape != (len(examples), 3) or grids.dtype.kind not in 'iu' or np.any(grids <= 0):
        raise ValueError('Prebuilt video grid must contain one valid grid per human condition')
    if len(inputs['pixel_values_videos']) != int(np.prod(grids, axis=1).sum()):
        raise ValueError('Prebuilt video pixel rows differ from the actual grids')
    for row, demo, grid in zip(rows, demos, grids):
        if (row.get('human_id') != demo.get('human_id') or row.get('sampled_frames') != _sampled_frames(demo)
                or row.get('source_frame_count') != demo.get('source_frame_count')):
            raise ValueError('Prebuilt frame/identity audit differs from the human condition')
        for key in ('source_fps', 'sampling_fps'):
            if not math.isclose(float(row.get(key, 0)), float(demo[key]), rel_tol=0, abs_tol=1e-6):
                raise ValueError('Prebuilt human timing differs: ' + key)
        if resize_budget is not None:
            if row.get('video_grid_thw') != grid.astype(int).tolist():
                raise ValueError('Prebuilt human video grid differs from its audit')
            temporal, merge = resize_budget.get('temporal_patch_size'), resize_budget.get('merge_size')
            if temporal is not None and (int(grid[0])*temporal != row.get('processor_frames')
                    or int(grid[0])*temporal != math.ceil(_sampled_frames(demo)/temporal)*temporal):
                raise ValueError('Prebuilt human grid changed the sampled frame coverage')
            if merge is not None and (any(int(x)%merge for x in grid[1:])
                    or int(np.prod(grid))//merge**2 != row.get('video_visual_tokens')):
                raise ValueError('Prebuilt human grid changed its video visual token count')
            pixels = video_grid_pixel_budget(grid, _sampled_frames(demo), resize_budget)
            if any(row.get(key) != value for key,value in pixels.items()):
                raise ValueError('Prebuilt human video pixel volume differs from its budget audit')
    return inputs
