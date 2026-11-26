"""Warm-start the native LeRobot VLA-JEPA policy for two-arm RoboTwin demonstrations."""

from pathlib import Path
from tempfile import TemporaryDirectory


def _transfer_shapes(action_dim, state_dim):
    # The published checkpoint uses a 768-wide DiT and a 1024-wide projection MLP.
    return {
        "model.action_model.action_encoder.layer1.weight": ((768, 7), (768, action_dim)),
        "model.action_model.action_decoder.layer2.weight": ((7, 1024), (action_dim, 1024)),
        "model.action_model.action_decoder.layer2.bias": ((7,), (action_dim,)),
        "model.action_model.state_encoder.layer1.weight": ((1024, 8), (1024, state_dim)),
    }


# These projections existed in the published predictor, but never ran in its forward.
# The pinned LeRobot revision removed them. Limit the exception to their actual shapes.
OBSOLETE_PROJECTIONS = {
    "model.video_predictor.state_encoder.weight": (1024, 2048),
    "model.video_predictor.state_encoder.bias": (1024,),
    "model.video_predictor.extrinsics_encoder.weight": (1024, 2047),
    "model.video_predictor.extrinsics_encoder.bias": (1024,),
}


def _audit_state(source_shapes, state, action_dim, state_dim):
    """Check every key and shape. A missing tied alias must share the actual loaded Parameter."""
    transfer = _transfer_shapes(action_dim, state_dim)
    for name, (source, target) in transfer.items():
        if source_shapes.get(name) != source or name not in state or tuple(state[name].shape) != target:
            raise ValueError(f"Unexpected pretrained or target interface for {name}; expected {source} → {target}")

    loaded = set(source_shapes) & set(state)
    mismatches = {key for key in loaded if source_shapes[key] != tuple(state[key].shape)}
    if mismatches != set(transfer):
        raise ValueError(f"Unexpected mismatched tensors: {sorted(mismatches.symmetric_difference(transfer))}")
    available_ids = {id(state[name]): name for name in loaded - mismatches}
    aliases = {}
    for name in sorted(set(state) - loaded):
        if id(state[name]) not in available_ids:
            raise ValueError(f"Checkpoint is missing {name} and has no shared-parameter alias")
        aliases[name] = available_ids[id(state[name])]
    removed = set(source_shapes) - loaded
    for name in sorted(removed):
        if OBSOLETE_PROJECTIONS.get(name) != source_shapes[name]:
            raise ValueError(f"Unexpected checkpoint-only tensor {name} {source_shapes[name]}")
    return {
        "source_tensors": len(source_shapes),
        "shape_matched_tensors": len(loaded - mismatches),
        "reinitialized_parameters": sorted(mismatches),
        "omitted_tied_aliases": aliases,
        "obsolete_source_tensors": sorted(removed),
    }


def _verify_duplicate_aliases(weights, source_shapes, state):
    """Reject conflicting serialized copies destined for the same live parameter."""
    import torch
    from safetensors import safe_open

    canonical = {}
    duplicates = {}
    for name in sorted(set(source_shapes) & set(state)):
        first = canonical.setdefault(id(state[name]), name)
        if first != name:
            duplicates[name] = first
    if duplicates:
        with safe_open(weights, framework="pt", device="cpu") as tensors:
            for alias, first in duplicates.items():
                if not torch.equal(tensors.get_tensor(alias), tensors.get_tensor(first)):
                    raise ValueError(f"Conflicting checkpoint tensors for tied names {alias} and {first}")
    return duplicates


def _float_action_head_inputs(module, args):
    # The native training path casts state to Qwen's hidden dtype, then enters an
    # FP32 DiT with autocast disabled. Cast only its floating inputs, keeping the
    # pad mask boolean and the copy differentiable. Inference already casts natively.
    condition, action, state, *rest = args
    return (condition.float(), action.float(), state.float() if state is not None else None, *rest)


def _training_stats(stats, action_dim, state_dim):
    import torch

    required = {"action": (action_dim, ("min", "max")), "observation.state": (state_dim, ("mean", "std"))}
    result = {}
    for feature, (width, names) in required.items():
        result[feature] = {}
        for name in names:
            value = torch.as_tensor(stats[feature][name], dtype=torch.float32).detach().cpu()
            if tuple(value.shape) != (width,) or not torch.isfinite(value).all():
                raise ValueError(f"{feature}.{name} must contain {width} finite values")
            result[feature][name] = value
    if (result["action"]["max"] < result["action"]["min"]).any() or (result["observation.state"]["std"] < 0).any():
        raise ValueError("Training statistics contain an inverted action range or negative state std")
    return result


def build_policy(checkpoint, qwen, jepa, camera_keys, stats, *, action_dim=16, state_dim=16, device="cuda", seed=42):
    """Return native policy, fresh pre/postprocessors, and an exact weight-transfer audit.

    camera_keys specifies Qwen view order; its first two entries also condition JEPA.
    stats must be computed exclusively from the selected training episodes.
    """
    import torch
    from safetensors import safe_open
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.vla_jepa import VLAJEPAConfig, VLAJEPAPolicy, make_vla_jepa_pre_post_processors

    checkpoint, qwen, jepa = (Path(p).resolve(strict=True) for p in (checkpoint, qwen, jepa))
    camera_keys = tuple(camera_keys)
    if len(set(camera_keys)) != 3 or len(camera_keys) != 3 or not all(
        key.startswith("observation.images.") for key in camera_keys
    ):
        raise ValueError("Supply three distinct camera feature names in the desired JEPA/Qwen order")
    if action_dim not in (14, 16) or state_dim not in (14, 16):
        raise ValueError("Expected native RoboTwin joint14 or EEF16 dimensions")
    feature_stats = _training_stats(stats, action_dim, state_dim)
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if not isinstance(cfg, VLAJEPAConfig) or (cfg.action_dim, cfg.state_dim, cfg.chunk_size) != (7, 8, 7):
        raise ValueError("Expected the source VLA-JEPA pretraining policy (7 actions, 8 states, horizon 7)")
    cfg.qwen_model_name, cfg.jepa_encoder_name = str(qwen), str(jepa)
    cfg.push_to_hub = False
    cfg.input_features = {key: PolicyFeature(FeatureType.VISUAL, (3, 256, 256)) for key in camera_keys}
    cfg.input_features["observation.state"] = PolicyFeature(FeatureType.STATE, (state_dim,))
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (action_dim,))}
    cfg.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY, "STATE": NormalizationMode.MEAN_STD,
        "ACTION": NormalizationMode.MIN_MAX,
    }
    cfg.freeze_qwen, cfg.enable_world_model = False, True
    cfg.world_model_num_views = 2
    cfg.causal_world_model_context = True
    cfg.world_model_rope_legacy = True  # preserve the published predictor's frequency-block expansion
    cfg.pre_snap_gripper_action = cfg.binarize_gripper_action = cfg.use_relative_actions = False
    cfg.reinit_modules = list(_transfer_shapes(action_dim, state_dim))  # exact tensors, not entire MLPs
    cfg.dtype = torch.float32  # FP32 parameters and AdamW moments; Qwen forward uses autocast
    # Map the source on CPU to avoid allocating both the checkpoint and the FP32 policy on each GPU.
    cfg.device = "cpu"
    cfg.validate_features()
    weights = checkpoint / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as header:
        source_shapes = {key: tuple(header.get_slice(key).get_shape()) for key in header.keys()}
    # Only initialise the new heads deterministically. Training and DDP sampler RNG remain caller-owned.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        policy = VLAJEPAPolicy.from_pretrained(checkpoint, config=cfg, local_files_only=True, strict=False)
    state = policy.state_dict(keep_vars=True)
    audit = _audit_state(source_shapes, state, action_dim, state_dim)
    audit["identical_tied_source_tensors"] = _verify_duplicate_aliases(weights, source_shapes, state)
    del state
    # Subsequent reloads use native strict shape expectations, without an adaptation allowlist.
    cfg.reinit_modules = None
    cfg.device = str(device)
    with TemporaryDirectory() as directory:
        cfg.save_pretrained(directory)
        restored = PreTrainedConfig.from_pretrained(directory, local_files_only=True)
        if tuple(restored.image_features) != camera_keys:
            raise ValueError("LeRobot config serialization changed the JEPA camera selection")
    policy.to(device).train()
    policy.model.video_encoder.requires_grad_(False).eval()
    policy.model.action_model.register_forward_pre_hook(_float_action_head_inputs)
    pre, post = make_vla_jepa_pre_post_processors(cfg, dataset_stats=feature_stats)
    audit.update(
        checkpoint=str(checkpoint), qwen_camera_keys=list(camera_keys), jepa_camera_keys=list(camera_keys[:2]),
        action_dim=cfg.action_dim, state_dim=cfg.state_dim, chunk_size=cfg.chunk_size,
        num_video_frames=cfg.num_video_frames, world_model_loss_weight=cfg.world_model_loss_weight,
        causal_world_model_context=cfg.causal_world_model_context, world_model_rope_legacy=cfg.world_model_rope_legacy,
        trainable_parameter_dtypes=sorted({str(p.dtype) for p in policy.parameters() if p.requires_grad}),
    )
    return policy, pre, post, audit
