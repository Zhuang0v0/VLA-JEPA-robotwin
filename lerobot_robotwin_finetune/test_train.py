import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lerobot_robotwin_finetune import train


class TinyPolicy(torch.nn.Module):
    """Fixture testing update/inference orchestration independently of native model weights."""
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(16, 16)
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.config = SimpleNamespace(device="cpu")
        self.model = SimpleNamespace(video_encoder=torch.nn.Identity())

    def forward(self, batch):
        outputs = self.scale * self.projection(batch["observation.state"])
        action_loss = (outputs - batch["action"][:, 0]).square().mean()
        world_loss = self.scale.square() * 0.1
        loss = action_loss + world_loss
        return loss, dict(action_loss=action_loss.item(), wm_loss=world_loss.item(), loss=loss.item())

    def predict_action_chunk(self, batch):
        if "action" in batch or any(batch[k].ndim != 4 for k in train.MODEL_VIEWS):
            raise AssertionError("Inference received targets or a future image")
        return self.projection(batch["observation.state"]).unsqueeze(1).repeat(1, 7, 1)


class TrainingTests(unittest.TestCase):
    def test_saved_interfaces_only_replace_allowed_parameters(self):
        from safetensors.torch import save_file

        policy = TinyPolicy()
        wanted = {"projection.weight": torch.ones_like(policy.projection.weight),
                  "projection.bias": torch.zeros_like(policy.projection.bias)}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "interfaces.safetensors"
            save_file(wanted, str(path))
            self.assertEqual(len(train.load_interfaces(policy, wanted, path)), 64)
            self.assertTrue(torch.equal(policy.projection.weight, wanted["projection.weight"]))
            saved = policy.projection.weight.clone()
            save_file({**wanted, "scale": torch.ones(())}, str(path))
            with self.assertRaisesRegex(ValueError, "keys differ"):
                train.load_interfaces(policy, wanted, path)
            self.assertTrue(torch.equal(policy.projection.weight, saved))

    def test_cpu_smoke_updates_new_head_and_predicts_from_current_frame(self):
        policy = TinyPolicy()
        before = policy.projection.weight.detach().clone()
        sample = {"task": "click the bell", "observation.state": torch.ones(16), "action": torch.zeros(7, 16)}
        sample.update({k: torch.zeros(8, 3, 4, 4) for k in train.MODEL_VIEWS})
        data = SimpleNamespace(train=[sample], validation=[sample], split={}, stats={}, validation_indices=[0])
        audit = {"reinitialized_parameters": ["projection.weight", "projection.bias"]}
        identity = torch.nn.Identity()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "smoke"
            with patch("sys.argv", ["train", "smoke", "--device", "cpu", "--output", str(out)]):
                args = train.arguments()
            with patch.object(train, "prepare_data", return_value=data), patch(
                "lerobot_robotwin_finetune.policy_setup.build_policy", return_value=(policy, identity, identity, audit)
            ):
                train.run(args)
            metrics = [json.loads(s) for s in (out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(metrics[-1]["predicted_shape"], [1, 7, 16])
            self.assertAlmostEqual(metrics[0]["new_lr"], 1e-4 / 50, places=13)
            self.assertAlmostEqual(metrics[0]["loaded_lr"], 1e-5 / 50, places=13)
        self.assertFalse(torch.equal(before, policy.projection.weight))
