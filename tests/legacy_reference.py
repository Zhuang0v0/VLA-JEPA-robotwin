# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025].
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""Test-only historical control. Extracts from the Dec 5 fast path used for legacy.
Registry, base class, imports and heavyweight factories are replaced for CPU tests.
The input indexing and partial transfer are from 4c9aa20. Never imported by training.
"""
from __future__ import annotations
import logging
import json
import numpy as np
from PIL import Image
import torch
from torch import nn
from robotwin_adapt.data import load_episode, window_indices, encode_relative, normalize, CAMERAS
from starVLA.model.modules.vlm.QWen3 import _QWen3_VL_Interface as get_vlm_model
from starVLA.model.modules.action_model.GR00T_ActionHeader import get_action_model

logger = logging.getLogger(__name__)
AutoModel = AutoVideoProcessor = VisionTransformerPredictorAC = None

def resolve_action_token_bank_size(config):
    """Decouple world-model token identities from the actuator prediction horizon."""
    horizon = config.framework.action_model.action_horizon
    count = config.framework.vj2_model.get("action_token_bank_size", None)
    if count is None:
        if horizon != 7:
            raise ValueError("Non-legacy action horizons require an explicit world-model action_token_bank_size")
        count = horizon * 4
    if type(count) is not int or count < 1:
        raise ValueError("action_token_bank_size must be a positive integer")
    return count


class VLA_JEPA(nn.Module):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen VL interface for fused language/vision token embeddings
      - DiT diffusion head for future action sequence modeling
      - JEPA world model for future frame prediction

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        action_token_bank_size = resolve_action_token_bank_size(self.config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        embodied_action_token = self.config.framework.vj2_model.get("embodied_action_token", "<|embodied_action|>")
        action_tokens, self.action_token_ids, self.embodied_action_token_id = self.expand_tokenizer(
            tokenizer=self.qwen_vl_interface.processor.tokenizer,
            special_action_token=self.config.framework.vj2_model.special_action_token,
            max_action_tokens=action_token_bank_size,
            embodied_action_token=embodied_action_token
        )

        # TODO speical tokens

        # align dims --> we should put them to config or no?
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.qwen_vl_interface.model.config.hidden_size

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)  # 修复后续引用

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

        self.vj_encoder = AutoModel.from_pretrained(self.config.framework.vj2_model.base_encoder)
        self.vj_processor = AutoVideoProcessor.from_pretrained(self.config.framework.vj2_model.base_encoder)
        self.vj_encoder.requires_grad_(False)
        self.vj_encoder.eval()

        tubelet_size = self.vj_encoder.config.tubelet_size
        if len(action_tokens) < self.config.framework.vj2_model.num_frames // tubelet_size - 1:
            raise ValueError("The world-model token bank cannot cover the configured video transitions")
        self.vj_predictor = VisionTransformerPredictorAC(
            num_frames=self.config.framework.vj2_model.num_frames//tubelet_size,
            img_size=((self.vj_encoder.config.image_size, self.vj_encoder.config.image_size)),
            tubelet_size=1,
            depth=self.config.framework.vj2_model.depth,
            num_heads=self.config.framework.vj2_model.num_heads,
            embed_dim=self.vj_encoder.config.hidden_size * self.config.framework.vj2_model.get("num_views", 2), # configured multi-view width
            action_embed_dim=self.qwen_vl_interface.model.config.hidden_size,
            num_add_tokens=self.config.framework.vj2_model.num_action_tokens_per_timestep,
        )
        self.replace_prompt = "".join(
            [each * self.config.framework.vj2_model.num_action_tokens_per_timestep for each in
             action_tokens[:self.config.framework.vj2_model.num_frames//tubelet_size - 1]]
        )

        self.embodied_replace_prompt = "".join([embodied_action_token * self.config.framework.vj2_model.num_embodied_action_tokens_per_instruction])

    def expand_tokenizer(self,
                         tokenizer: AutoTokenizer,
                         special_action_token: str = "<|action_{}|>",
                         max_action_tokens: int = 32,
                         embodied_action_token: str = "<|embodied_action|>"):
        action_tokens, action_token_ids = [], []
        for i in range(0, max_action_tokens):
            action_token_i = special_action_token.format(i)
            action_tokens.append(action_token_i)
            if action_token_i not in tokenizer.get_vocab():
                added = tokenizer.add_tokens([action_token_i], special_tokens=True)
                if added == 0:
                    logger.warning(f"Warning: 0 tokens added (they may already exist) action_token_i: {action_token_i}.")
            action_token_id = tokenizer.convert_tokens_to_ids(action_token_i)
            action_token_ids.append(action_token_id)

        if embodied_action_token not in tokenizer.get_vocab():
            added = tokenizer.add_tokens([embodied_action_token], special_tokens=True)
            if added == 0:
                logger.warning(f"Warning: 0 tokens added (they may already exist) embodied_action_token: {embodied_action_token}.")
        embodied_action_token_id = tokenizer.convert_tokens_to_ids(embodied_action_token)

        vla_embedding_size = self.qwen_vl_interface.model.get_input_embeddings().weight.size(0)
        if vla_embedding_size < len(tokenizer):
            # 2) resize embeddings of vla
            self.qwen_vl_interface.model.resize_token_embeddings(len(tokenizer))
        logger.info(f"Model embedding size: {vla_embedding_size} ;tokenizer.vocab_size: {len(tokenizer)}")
        return action_tokens, action_token_ids, embodied_action_token_id

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """

        """
        batch_images = [example["image"] for example in examples]  # [B, [PIL.Image]]
        prepared_pixels = kwargs.get("prepared_world_pixels")
        instructions = [example["lang"] for example in examples]  # [B, str]
        actions = [example["action"]for example in examples] if "action" in examples[0] else None # label [B， len, 7]

        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        views = self.config.framework.vj2_model.get("num_views", 2)
        if prepared_pixels is None:
            batch_videos = np.stack([example["video"] for example in examples]).transpose(0,1,2,5,3,4)
            frames = batch_videos.shape[2]
        else:
            frames = self.config.framework.vj2_model.num_frames
            if (prepared_pixels.ndim != 5 or tuple(prepared_pixels.shape[:3]) != (len(examples)*views,frames,3)
                    or prepared_pixels.dtype != torch.float32
                    or prepared_pixels.device.type not in ("cpu", "cuda")
                    or (prepared_pixels.is_cuda and prepared_pixels.device != self.vj_encoder.device)):
                raise ValueError(f"Invalid V-JEPA pixels {prepared_pixels.shape}, {prepared_pixels.dtype}, {prepared_pixels.device}")
        video_padding_masks = None
        if any('video_padding_mask' in example for example in examples):
            video_padding_masks = np.stack([example.get('video_padding_mask',
                np.zeros(frames,dtype=bool)) for example in examples])
            if video_padding_masks.shape != (len(examples),frames):
                raise ValueError("Video padding masks must cover every frame of each clip")

        prepared_qwen = kwargs.get("prepared_qwen")
        if prepared_qwen is not None:
            qwen_inputs = prepared_qwen
            action_indices, embodied_action_indices = kwargs["prepared_positions"]
        else:
            # Step 1: QWenVL input format
            if actions is not None:
                qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                    images=batch_images,
                    instructions=instructions,
                    prompt_replace_dict={"{actions}":self.replace_prompt, "{e_actions}":self.embodied_replace_prompt},
                    prompt_template=self.config.datasets.vla_data.get("CoT_prompt", ""))
            else:
                qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                    images=batch_images,
                    instructions=instructions,
                    prompt_replace_dict={"{actions}":self.replace_prompt},
                    prompt_template=self.config.datasets.video_data.get("CoT_prompt", ""))

            action_indices = torch.isin(qwen_inputs['input_ids'], torch.tensor(self.action_token_ids, device=qwen_inputs['input_ids'].device))
            action_indices = action_indices.nonzero(as_tuple=True)

            embodied_action_indices = torch.isin(qwen_inputs['input_ids'], torch.tensor([self.embodied_action_token_id], device=qwen_inputs['input_ids'].device))
            embodied_action_indices = embodied_action_indices.nonzero(as_tuple=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            if kwargs.get("last_vocab_position", False):
                qwen_inputs["logits_to_keep"] = 1
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # last_hidden_state: [B, seq_len, H]
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]
            B, _, H = last_hidden.shape
            action_tokens = last_hidden[action_indices[0], action_indices[1], :].view(B, -1, H)  # [B, action_len, H]
            embodied_action_tokens = last_hidden[embodied_action_indices[0], embodied_action_indices[1], :].view(B, -1, H)  # [B, action_len, H]

            # Robotwin: frozen encoding, explicit views, optional causal prefixes.
            self.vj_encoder.eval()
            context_mode = self.config.framework.vj2_model.get("context_mode", "legacy")
            if prepared_pixels is None:
                input_states, gt_states = encode_world_states(
                    self.vj_encoder, self.vj_processor, batch_videos, views, context_mode)
            else:
                input_states, gt_states = world_states_from_pixels(
                    self.vj_encoder, prepared_pixels.to(self.vj_encoder.device), len(examples), views, context_mode)
            predicted_states = self.vj_predictor(
                input_states,
                action_tokens
            )

            teacher_forcing_wm_loss = world_prediction_loss(
                predicted_states, gt_states, video_padding_masks)

        if "action" not in examples[0]:
            return {"wm_loss": teacher_forcing_wm_loss}

        # Step 4: Action Expert Forward and Loss
        with torch.autocast("cuda", enabled=False):

            actions = torch.tensor(
                np.array(actions), device=last_hidden.device, dtype=torch.float32
            )  # [B, T_full, action_dim]
            if (actions.ndim != 3 or actions.shape[1] < self.future_action_window_size + 1
                    or actions.shape[2] != self.config.framework.action_model.action_dim):
                raise ValueError("Action supervision does not cover the configured prediction horizon and dimensions")
            actions_target = actions[:, -(self.future_action_window_size+1):, :]  # (B, chunk_len, action_dim)
            # Repeated tail actions are explicit hold targets and stay supervised;
            # action_padding_mask is audit metadata, unlike the WM video mask.

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            embodied_action_repeated = embodied_action_tokens.float().repeat(repeated_diffusion_steps, 1, 1)

            state_repeated = None
            if state is not None:
                state = torch.tensor(
                    np.array(state), device=last_hidden.device, dtype=torch.float32
                )
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(embodied_action_repeated, actions_target_repeated, state_repeated)  # (B, chunk_len, action_dim)

        return {"action_loss": action_loss, "wm_loss": teacher_forcing_wm_loss * self.config.framework.vj2_model.get("loss_weight", 0.1)}

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images: List[List[Image.Image]],  # Batch of PIL Image list as [view1, view2]
        instructions: List[str],
        state: Optional[np.ndarray] = None,
        **kwargs: str,
    ) -> np.ndarray:
        """
        推理：单次前向直接回归未来动作（无扩散采样）。

        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory

        Args:
            batch_images: List of samples; each sample is List[PIL.Image] (multi-view).
            instructions: List[str] natural language task instructions.
            cfg_scale: >1 enables classifier-free guidance (scales conditional vs unconditional).
            use_ddim: Whether to use DDIM deterministic sampling.
            num_ddim_steps: Number of DDIM steps if enabled.
            **kwargs: Reserved.

        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        # Step 1: QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions,
            prompt_replace_dict={"{actions}":self.replace_prompt, "{e_actions}":self.embodied_replace_prompt})

        embodied_action_indices = torch.isin(qwen_inputs['input_ids'], torch.tensor([self.embodied_action_token_id], device=qwen_inputs['input_ids'].device))
        #embodied_action_indices = ~torch.isin(qwen_inputs['input_ids'], torch.tensor(self.action_token_ids, device=qwen_inputs['input_ids'].device))
        embodied_action_indices = embodied_action_indices.nonzero(as_tuple=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # last_hidden_state: [B, seq_len, H]
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]
            B, _, H = last_hidden.shape
            embodied_action_tokens = last_hidden[embodied_action_indices[0], embodied_action_indices[1], :].view(B, -1, H)

        state = torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype) if state is not None else None
        # Step 4: Action Expert Forward and Loss
        with torch.autocast("cuda", enabled=False):
            pred_actions = self.action_model.predict_action(embodied_action_tokens.float(), state.float() if state is not None else None)  # (B, chunk_len, action_dim)
        if pred_actions.ndim != 3 or pred_actions.shape[1] != self.future_action_window_size + 1:
            raise RuntimeError("The action head returned a different prediction horizon than the saved model configuration")

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions, "embodied_action_tokens": embodied_action_tokens.to(dtype=torch.float32).detach().cpu().numpy()}




def resize_images(images, target_size=(224, 224)):
    """
    recursively resize all images in the nested list.

    :param images: nested list of images or single image.
    :param target_size: target size (width, height) after resizing.
    :return: resized images list, keeping the original nested structure.
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size)
    if isinstance(images, Image.Image):  # if it is a single PIL image
        return images.resize(target_size)
    elif isinstance(images, list):  # if it is a list, recursively process each element
        return [resize_images(img, target_size) for img in images]
    else:
        raise ValueError("Unsupported image type or structure.")



"""Multi-view aggregation with raw-frame-prefix causal context."""
import torch
import torch.nn.functional as F


def world_prediction_loss(prediction, target, video_padding_masks=None):
    """Mean sample loss; any synthetic video frame disables that sample's WM loss.

    The target encoder attends across its complete clip, so even an apparently
    real tubelet can contain information from repeated padding frames. A clip
    with any padding therefore contributes graph-connected zero. Other clips
    keep their original L1 loss; the batch denominator remains the sample count.
    """
    if video_padding_masks is None:
        return F.l1_loss(prediction, target, reduction='mean')
    padding = torch.as_tensor(video_padding_masks, device=prediction.device)
    if (padding.dtype != torch.bool or padding.ndim != 2 or padding.shape[1] < 1
            or prediction.ndim < 2 or prediction.shape != target.shape
            or prediction.shape[0] != padding.shape[0] or prediction.shape[0] < 1):
        raise ValueError('Require matching prediction/target tensors and boolean video padding mask [B,T]')
    real = (~padding.any(dim=1)).reshape(prediction.shape[0], *([1] * (prediction.ndim - 1)))
    # Select before computing L1 so invalid padded entries cannot cause 0*NaN.
    valid_prediction = torch.where(real, prediction, torch.zeros_like(prediction))
    valid_target = torch.where(real, target, torch.zeros_like(target))
    errors = F.l1_loss(valid_prediction, valid_target, reduction='none')
    return errors.reshape(prediction.shape[0], -1).mean(dim=1).mean()

def merge_views(encoded, batch, views, temporal):
    if encoded.ndim != 3 or encoded.shape[0] != batch * views or encoded.shape[1] % temporal:
        raise ValueError('Invalid encoder output or temporal/token count')
    _, count, dim = encoded.shape
    return (encoded.reshape(batch, views, temporal, count // temporal, dim)
            .permute(0, 2, 3, 1, 4).contiguous()
            .reshape(batch, count, views * dim))

@torch.no_grad()
def world_states_from_pixels(encoder, pixels, batch, views, context_mode):
    """pixels=[B*V,T,C,H,W]; causal at tubelet boundaries, not individual frames."""
    tubelet = encoder.config.tubelet_size
    frames = pixels.shape[1]
    if frames % tubelet or frames // tubelet < 2:
        raise ValueError('Need at least two complete tubelets')
    if context_mode not in ('legacy', 'causal_prefix'):
        raise ValueError('Unknown context mode')
    temporal = frames // tubelet
    full = encoder.get_vision_features(pixel_values_videos=pixels)
    merged = merge_views(full, batch, views, temporal)
    per_step = merged.shape[1] // temporal
    target = merged[:, per_step:]
    if context_mode == 'legacy':
        return merged[:, :-per_step], target
    contexts = []
    for position in range(temporal - 1):
        prefix = pixels[:, :(position + 1) * tubelet]
        encoded = encoder.get_vision_features(pixel_values_videos=prefix)
        prefix_merged = merge_views(encoded, batch, views, position + 1)
        if prefix_merged.shape[1] // (position + 1) != per_step:
            raise ValueError('Encoder changed spatial token count for prefix')
        contexts.append(prefix_merged[:, -per_step:])
    return torch.cat(contexts, dim=1), target

def encode_world_states(encoder, processor, videos, num_views, context_mode):
    # Upstream forward has already converted [B,V,T,H,W,C] to channel-first.
    batch, views, frames, channels, height, width = videos.shape
    if views != num_views or channels != 3:
        raise ValueError(f'Expected {num_views} RGB views, got {videos.shape}')
    flattened = videos.reshape(batch * views, frames, channels, height, width)
    pixels = torch.cat([processor(videos=video, return_tensors='pt')['pixel_values_videos']
                        for video in flattened], dim=0).to(encoder.device)
    return world_states_from_pixels(encoder, pixels, batch, views, context_mode)

INTERFACES = (
    'action_model.action_encoder.', 'action_model.action_decoder.',
    'action_model.state_encoder.', 'vj_predictor.predictor_embed.',
    'vj_predictor.predictor_proj.',
)

def transfer_state(model, state, policy='partial'):
    """Model must be freshly constructed: excluded tensors keep constructor init."""
    if policy not in ('partial', 'reset_heads'):
        raise ValueError('policy must be partial or reset_heads')
    excluded = INTERFACES if policy == 'partial' else ('action_model.', 'vj_predictor.')
    destination = model.state_dict()
    loaded, reset, unexpected, mismatch = {}, {}, [], {}
    for key, value in state.items():
        if key not in destination:
            unexpected.append(key)
        elif key.startswith(excluded):
            reset[key] = 'semantic_interface_reset'
        elif value.shape != destination[key].shape:
            mismatch[key] = {'source': list(value.shape), 'target': list(destination[key].shape)}
        else:
            loaded[key] = value
    # Fail closed: token embeddings or backbone changes must not be silently lost.
    missing = [key for key in destination if key not in loaded and not key.startswith(excluded)]
    if mismatch or missing or unexpected:
        raise ValueError(json.dumps({'unplanned_shape_mismatch': mismatch, 'unplanned_missing': missing, 'unexpected': unexpected}))
    model.load_state_dict(loaded, strict=False)
    for key in destination:
        if key not in loaded:
            reset.setdefault(key, 'policy_reset')
    return {'policy': policy, 'loaded': sorted(loaded), 'reset': reset,
            'loaded_tensor_elements': sum(x.numel() for x in loaded.values()),
            'note': 'Loading is initialization only; transferred behavior is not guaranteed.'}


def legacy_sample(self, index):
    episode, start = self.index[index]
    if episode['path'] != self.cached_path:
        self.cached_data = load_episode(episode['path'])
        self.validate_timestamps(self.cached_data)
        if len(self.cached_data['state']) != self.episode_lengths[(episode['task'], episode['episode_id'])]:
            raise ValueError('Episode length changed after preflight')
        self.cached_path = episode['path']
    data = self.cached_data
    length = len(data['state'])
    video_indices, video_padding_mask = window_indices(length, start, self.frames, self.tail_padding)
    action_indices, action_padding_mask = window_indices(length, start, self.horizon, self.tail_padding)
    images, videos = [], []
    for camera in CAMERAS:
        frames = data[camera][video_indices]
        images.append(Image.fromarray(frames[0]).resize((self.image_size, self.image_size)))
        videos.append(np.stack([np.asarray(Image.fromarray(frame).resize((self.video_size, self.video_size))) for frame in frames]))
    anchor = data['state'][start]
    # Repeat the final absolute EEF target before relative encoding, preserving rotation and grippers.
    target = encode_relative(data['action'][action_indices], anchor)
    return {'image': images, 'video': np.stack(videos), 'lang': episode['instruction'],
            'state': normalize(anchor[None], self.statistics['state']),
            'action': normalize(target, self.statistics['action']),
            'action_padding_mask': action_padding_mask, 'video_padding_mask': video_padding_mask}
