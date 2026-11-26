"""Single-device transfer pilot on the 43 seen RoboTwin tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import CAMERA_KEYS, prepare_data

ROOT = Path(os.environ.get("ROBOTWIN_ROOT", "."))
REVISION = "e946c3e5b538d760f4b4ff239d1b1c12090c041d"
SOURCE_COMMIT = "b07adcc5e3ce42c26a248236dbb3571f84c28c43"
# The upstream world predictor uses the first two views. Give each arm one.
MODEL_VIEWS = (CAMERA_KEYS[1], CAMERA_KEYS[2], CAMERA_KEYS[0])


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "pilot"])
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/robotwin_eef/train_manifest.json")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data/icl_pair_rgb_20261125/train_pairs.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/lerobot-VLA-JEPA-Pretrain" / REVISION)
    parser.add_argument("--interfaces", type=Path, help="Reuse the four saved RoboTwin initialization tensors")
    parser.add_argument("--qwen", type=Path, default=ROOT / "models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--jepa", type=Path, default=ROOT / "models/vjepa2-vitl-fpc64-256")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda",
                        help="CPU supports a bounded smoke test; the pilot targets CUDA")
    parser.add_argument("--steps", type=int, default=500, help="Optimizer updates in the pilot")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=8, help="Micro-batches per pilot update")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--new-lr", type=float, default=1e-4)
    parser.add_argument("--loaded-lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42, help="Independent of optimizer and validation noise")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.accumulate, args.validate_every) < 1 or min(args.workers, args.warmup) < 0:
        parser.error("steps, batch-size, accumulate, validate-every must be positive; workers and warmup nonnegative")
    if not 0 < args.loaded_lr <= args.new_lr or not math.isfinite(args.new_lr):
        parser.error("Expected finite 0 < loaded-lr <= new-lr")
    if args.device == "cpu" and args.mode == "pilot":
        parser.error("Use smoke for CPU verification or cuda for a training pilot")
    return args


def save_json(path, document):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as out:
        json.dump(document, out, ensure_ascii=False, indent=2, allow_nan=False)
    temp.replace(path)


def report(path, event, **metrics):
    line = json.dumps(dict(event=event, **metrics), allow_nan=False)
    with path.open("a", encoding="utf-8") as out:
        out.write(line + "\n")
    print(line, flush=True)


def parameter_groups(policy, new_names, new_lr, loaded_lr):
    trainable = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    fresh = set(new_names)
    if not fresh or not fresh < trainable.keys():
        raise ValueError("The transfer audit must identify the new trainable parameters exactly")
    groups = []
    for name, is_new, rate in (("new", True, new_lr), ("loaded", False, loaded_lr)):
        params = [p for k, p in trainable.items() if (k in fresh) == is_new]
        groups.append({"params": params, "lr": rate, "peak_lr": rate, "name": name})
    return groups


def set_rates(optimizer, step, warmup):
    factor = min(1.0, step / max(1, warmup))
    for group in optimizer.param_groups:
        group["lr"] = group["peak_lr"] * factor


@torch.no_grad()
def load_interfaces(policy, keys, path):
    from safetensors.torch import load_file

    restored = load_file(str(path), device="cpu")
    target = dict(policy.named_parameters())
    if set(restored) != set(keys):
        raise ValueError("Saved interface keys differ from the pretrained transfer audit")
    for name, value in restored.items():
        if (value.shape != target[name].shape or value.dtype != target[name].dtype
                or not torch.isfinite(value).all()):
            raise ValueError(f"Incompatible initialization tensor: {name}")
    for name, value in restored.items():
        target[name].copy_(value)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def autocast_for(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def loss_for(policy, pre, raw):
    with autocast_for(policy.config.device):
        loss, logs = policy(pre(raw))
    if not all(math.isfinite(logs[name]) for name in ("action_loss", "wm_loss", "loss")):
        raise FloatingPointError(f"Nonfinite VLA-JEPA losses: {logs}")
    return loss, logs


@torch.no_grad()
def validate(policy, pre, loader, seed):
    policy.eval()
    totals = {"action_loss": 0.0, "wm_loss": 0.0}
    count = 0
    # Flow matching samples time and noise on CPU/GPU. Reuse both draws across
    # validations without consuming the training RNG sequence.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        for raw in loader:
            _, logs = loss_for(policy, pre, raw)
            n = len(raw["task"])
            count += n
            for key in totals:
                totals[key] += n * logs[key]
    policy.train()
    policy.model.video_encoder.eval()
    return {k: v / count for k, v in totals.items()}


def run(args):
    from .policy_setup import build_policy

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("The pilot supports one process. Start it directly with Python.")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("The pilot requires a CUDA device with BF16 support")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    log = args.output / "metrics.jsonl"

    data = prepare_data(args.manifest, args.pairs, split_seed=args.split_seed)
    save_json(args.output / "split.json", data.split)
    stats = {k: {n: t.tolist() for n, t in s.items()} for k, s in data.stats.items()}
    save_json(args.output / "statistics.json", stats)
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_config.update(reference_source_commit=SOURCE_COMMIT, reference_model_revision=REVISION,
                      action_representation="absolute_dual_arm_eef_xyzw", camera_order=MODEL_VIEWS,
                      human_video_conditioning=False, train_windows=len(data.train),
                      validation_windows=len(data.validation), validation_indices=data.validation_indices)
    save_json(args.output / "run.json", run_config)

    policy, pre, post, audit = build_policy(
        args.checkpoint, args.qwen, args.jepa, MODEL_VIEWS, data.stats, device=args.device, seed=args.seed,
    )
    if args.interfaces is not None:
        audit["interface_file_sha256"] = load_interfaces(policy, audit["reinitialized_parameters"], args.interfaces)
    save_json(args.output / "weight_transfer.json", audit)
    train_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(data.train, batch_size=args.batch_size, shuffle=True, generator=train_gen,
                              num_workers=args.workers, drop_last=True)
    if not len(train_loader):
        raise ValueError("batch-size exceeds number of training windows")
    validation = DataLoader(Subset(data.validation, data.validation_indices), batch_size=1)
    policy.train()
    policy.model.video_encoder.eval()
    new_names = set(audit["reinitialized_parameters"])
    groups = parameter_groups(policy, new_names, args.new_lr, args.loaded_lr)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    smoke = args.mode == "smoke"
    steps, accumulation = (1, 1) if smoke else (args.steps, args.accumulate)
    if not smoke:
        report(log, "seen_validation", step=0, **validate(policy, pre, validation, args.split_seed + 1))

    iterator = iter(train_loader)
    for step in range(1, steps + 1):
        set_rates(optimizer, step, args.warmup)
        optimizer.zero_grad(set_to_none=True)
        sums = {"action_loss": 0.0, "wm_loss": 0.0}
        for _ in range(accumulation):
            try:
                raw = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                raw = next(iterator)
            loss, logs = loss_for(policy, pre, raw)
            (loss / accumulation).backward()
            for key in sums:
                sums[key] += logs[key] / accumulation
        if step == 1:
            new_grads = {k: p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().max() > 0)
                         for k, p in policy.named_parameters() if k in new_names}
            if not all(new_grads.values()):
                raise RuntimeError(f"Disconnected or invalid gradients at transferred interface: {new_grads}")
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step == steps or step % 25 == 0:
            report(log, "update", step=step, **sums, grad_norm=float(norm),
                   new_lr=groups[0]["lr"], loaded_lr=groups[1]["lr"])
        if smoke:
            policy.eval()
            current = {k: raw[k][:, 0] for k in MODEL_VIEWS}
            current.update({k: raw[k] for k in ("task", "observation.state")})
            with torch.inference_mode(), autocast_for(args.device):
                actions = post(policy.predict_action_chunk(pre(current)))
            if actions.shape != (len(raw["task"]), 7, 16) or not torch.isfinite(actions).all():
                raise RuntimeError("Invalid denormalized current-observation prediction")
            peak = torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else None
            report(log, "smoke_complete", predicted_shape=list(actions.shape),
                   reinitialized_gradients=new_grads, peak_gpu_gib=peak)
        elif step == steps or step % args.validate_every == 0:
            report(log, "seen_validation", step=step, **validate(policy, pre, validation, args.split_seed + 1))

    if not smoke:
        temp = args.output / ".pretrained_model.partial"
        policy.save_pretrained(temp)
        pre.save_pretrained(temp)
        post.save_pretrained(temp)
        temp.rename(args.output / "pretrained_model")
        report(log, "pilot_complete", step=steps)


if __name__ == "__main__":
    run(arguments())
