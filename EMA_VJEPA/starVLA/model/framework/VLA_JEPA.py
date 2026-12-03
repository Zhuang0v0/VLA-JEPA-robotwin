# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025]. 
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""
Qwen-GR00T Framework
A lightweight implementation that Qwen-VL + Flow-matching head to directly predict continuous actions
Flow-matching header is copyright from GR00T N1.5,
"""
from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from transformers import AutoVideoProcessor, AutoModel, AutoTokenizer, VJEPA2VideoProcessor

from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.action_model.GR00T_ActionHeader import get_action_model, FlowmatchingActionHead
from starVLA.model.modules.world_model.vj2_predictor import VisionTransformerPredictorAC
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.model.tools import FRAMEWORK_REGISTRY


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


@FRAMEWORK_REGISTRY.register("VLA_JEPA")
class VLA_JEPA(baseframework):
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
        if self.config.framework.vj2_model.get("train_context", False):
            self.vj_encoder.encoder.requires_grad_(True)
        else:
            self.vj_encoder.eval()

        self.world_ema_target = None
        if self.config.framework.vj2_model.get("ema_momentum") is not None:
            from robotwin_adapt.world_model import EMAVisionTarget
            self.world_ema_target = EMAVisionTarget(self.vj_encoder.encoder)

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
        if self.config.framework.vj2_model.get("cache_predictor_positions", False):
            for block in self.vj_predictor.predictor_blocks:
                block.attn.cache_rotary_positions = True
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

    def _human_inputs(self, demos, batch_size):
        mode = self.config.framework.get('human_condition', {}).get('mode', 'none')
        if mode == 'none':
            if demos is not None:
                raise ValueError('Human demonstrations were supplied to a model configured without human conditions')
            return {}
        if mode != 'native_video':
            raise ValueError('Unsupported human condition mode: ' + str(mode))
        if demos is None or len(demos) != batch_size or any(demo is None for demo in demos):
            raise ValueError('Every sample requires an explicit human demonstration in native_video mode')
        return {'human_demos': demos}

    def forward(
        self,
        examples: List[dict] = None,
        prebuilt_qwen_inputs=None,
        human_input_audit=None,
        world_pixels=None,
        **kwargs,
    ) -> Tuple:
        """

        """
        batch_images = [example["image"] for example in examples]  # [B, [PIL.Image]]
        demos = [example.get('human_demo') for example in examples] if any('human_demo' in example for example in examples) else None
        human_inputs = self._human_inputs(demos, len(examples))
        instructions = [example["lang"] for example in examples]  # [B, str]
        actions = [example["action"]for example in examples] if "action" in examples[0] else None # label [B， len, 7]
        
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        batch_videos = None
        if world_pixels is None:
            batch_videos = np.stack([example["video"] for example in examples]).transpose(0,1,2,5,3,4)
            frames = batch_videos.shape[2]
        else:
            world = self.config.framework.vj2_model
            if (world_pixels.ndim != 5 or world_pixels.shape[:3] !=
                    (len(examples) * world.get("num_views", 2), world.num_frames, 3)):
                raise ValueError("Prepared world pixels must cover every sample, view and frame")
            frames = world_pixels.shape[1]
        video_padding_masks = None
        if any('video_padding_mask' in example for example in examples):
            video_padding_masks = np.stack([example.get('video_padding_mask',
                np.zeros(frames, dtype=bool)) for example in examples])
            if video_padding_masks.shape != (len(examples), frames):
                raise ValueError('Video padding masks must cover every frame of each clip')

        # Step 1: QWenVL input format
        if prebuilt_qwen_inputs is not None:
            if not human_inputs or human_input_audit is None:
                raise ValueError('Prebuilt Qwen inputs require an explicit native human condition and audit')
            from robotwin_adapt.qwen_inputs import validate_prebuilt_human_inputs
            replacements = {"{actions}": self.replace_prompt}
            if actions is not None:
                replacements["{e_actions}"] = self.embodied_replace_prompt
            prompt_data = self.config.datasets.vla_data if actions is not None else self.config.datasets.video_data
            validate_prebuilt_human_inputs(prebuilt_qwen_inputs, human_input_audit, examples,
                prompt_replace_dict=replacements, prompt_template=prompt_data.get("CoT_prompt", ""),
                video_min_pixels=self.config.framework.get('human_condition', {}).get('video_min_pixels'),
                video_max_pixels=self.config.framework.get('human_condition', {}).get('video_max_pixels'),
                video_processor=self.qwen_vl_interface.processor.video_processor)
            expected_tokens = {'action': self.action_token_ids, 'embodied': self.embodied_action_token_id}
            if human_input_audit.get('worker_special_token_ids') != expected_tokens:
                raise ValueError('Worker tokenizer action/embodied token IDs differ from the loaded model')
            budget = self.config.framework.get('human_condition', {}).get('max_input_tokens', 32768)
            if human_input_audit.get('max_input_tokens') != budget:
                raise ValueError('Worker input budget differs from the loaded model')
            self.qwen_vl_interface.last_human_input_audit = human_input_audit
            qwen_inputs = self.qwen_vl_interface.move_prebuilt_inputs(prebuilt_qwen_inputs)
        elif human_input_audit is not None:
            raise ValueError('A prebuilt audit without Qwen inputs is invalid')
        elif actions is not None:
            qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=batch_images,
                **human_inputs,
                instructions=instructions,
                prompt_replace_dict={"{actions}":self.replace_prompt, "{e_actions}":self.embodied_replace_prompt},
                prompt_template=self.config.datasets.vla_data.get("CoT_prompt", "")) 
        else:
            qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=batch_images,
                **human_inputs,
                instructions=instructions,
                prompt_replace_dict={"{actions}":self.replace_prompt},
                prompt_template=self.config.datasets.video_data.get("CoT_prompt", ""))
        
        ids = prebuilt_qwen_inputs['input_ids'] if prebuilt_qwen_inputs is not None else qwen_inputs['input_ids']
        target_device = qwen_inputs['input_ids'].device
        action_indices = tuple(i.to(target_device, non_blocking=True) for i in
            torch.isin(ids, ids.new_tensor(self.action_token_ids)).nonzero(as_tuple=True))
        embodied_action_indices = tuple(i.to(target_device, non_blocking=True) for i in
            ids.eq(self.embodied_action_token_id).nonzero(as_tuple=True))
        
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
            action_tokens = last_hidden[action_indices[0], action_indices[1], :].view(B, -1, H)  # [B, action_len, H]
            embodied_action_tokens = last_hidden[embodied_action_indices[0], embodied_action_indices[1], :].view(B, -1, H)  # [B, action_len, H]
        
            # Full-clip targets and causal prefixes share the same view layout.
            from robotwin_adapt.world_model import encode_world_states, world_prediction_loss
            train_context = self.config.framework.vj2_model.get("train_context", False)
            if not train_context:
                self.vj_encoder.eval()
            input_states, gt_states = encode_world_states(
                self.vj_encoder, self.vj_processor, batch_videos,
                num_views=self.config.framework.vj2_model.get("num_views", 2),
                context_mode=self.config.framework.vj2_model.get("context_mode", "legacy"),
                cuda_graph=self.config.framework.vj2_model.get("cuda_graph", False),
                prepared_pixels=world_pixels, train_context=train_context,
                target_encoder=getattr(self, "world_ema_target", None),
            )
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
        human_demos=None,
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
            **self._human_inputs(human_demos, len(batch_images)),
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



if __name__ == "__main__":
    from omegaconf import OmegaConf
    import debugpy
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./starVLA/config/training/starvla_cotrain_oxe.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Rank 0 waiting for debugger attach on port 10092...")
    debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)
    # try get model
    cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"
     
    model: Qwen_GR00T = Qwen_GR00T(cfg)
    print(model)



    # fake sample 
    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    # Create a sample
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image, image], # two views
        "lang": "This is a fake for testing.",
        "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }

    batch  = [sample, sample]  # batch size 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output['action_loss']
    print(f"Action Loss: {action_loss.item()}")

    # test predict action
    predict_output = model.predict_action(batch_images=[batch[0]["image"]], instructions=[batch[0]["lang"]], state=[batch[0]["state"]])
    normalized_actions = predict_output['normalized_actions']
    print(f"Unnormalized Action: {normalized_actions}")

    # # Advance: try forward model with dataloader
    # # can be fake sample， but here get from dataloader for simpler
    # from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

    # vla_dataset_cfg = cfg.datasets.vla_data
    # dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    # from torch.utils.data import DataLoader

    # train_dataloader = DataLoader(
    #     dataset,
    #     batch_size=2,
    #     num_workers=1,  # For Debug
    #     collate_fn=collate_fn,
    # )
    # # 
    # for batch in tqdm(train_dataloader, desc="Processing Batches"):
    #     batch
    #     break

    # # try get model
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = model.to(device)
    # model(batch)

    # action = model.predict_action(batch_images=[batch[0]["image"]], instructions=[batch[0]["lang"]])

    # # fake state
    # for ba in batch:
    #     ba["state"] = ba["action"][0][None]

    # model(batch)
    # action = model.predict_action(batch_images=[batch[0]["image"]], instructions=[batch[0]["lang"]], state=[batch[0]["state"]])
