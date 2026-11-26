import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from lerobot_robotwin_finetune.policy_setup import (
    OBSOLETE_PROJECTIONS,
    _audit_state,
    _float_action_head_inputs,
    _training_stats,
    _transfer_shapes,
    _verify_duplicate_aliases,
)

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None


class TransferAuditTests(unittest.TestCase):
    def setUp(self):
        shapes = _transfer_shapes(16, 16)
        self.source = {key: old for key, (old, new) in shapes.items()}
        self.source.update(OBSOLETE_PROJECTIONS, keep=(3,))
        self.state = {key: SimpleNamespace(shape=new) for key, (old, new) in shapes.items()}
        self.state["keep"] = SimpleNamespace(shape=(3,))

    def test_transfer_and_alias(self):
        self.state["tied"] = self.state["keep"]
        audit = _audit_state(self.source, self.state, 16, 16)
        self.assertEqual(audit["omitted_tied_aliases"], {"tied": "keep"})
        self.assertEqual(len(audit["reinitialized_parameters"]), 4)
        self.assertEqual(audit["shape_matched_tensors"], 1)

    def test_unexpected_weights_or_shape_rejected(self):
        for extras in ({"typo": (1,)}, {"model.video_predictor.state_encoder.bias": (2,)}, {"keep": (2,)}):
            with self.subTest(extra=extras), self.assertRaises(ValueError):
                _audit_state(dict(self.source, **extras), self.state, 16, 16)

    def test_missing_untied_or_wrong_transfer_rejected(self):
        self.state["tied"] = SimpleNamespace(shape=(3,))
        with self.assertRaisesRegex(ValueError, "no shared-parameter alias"):
            _audit_state(self.source, self.state, 16, 16)
        with self.assertRaisesRegex(ValueError, "interface"):
            _audit_state(self.source, self.state, 14, 14)


@unittest.skipIf(torch is None, "requires PyTorch and safetensors")
class RuntimeGuardsTests(unittest.TestCase):
    def test_alias_content_checked(self):
        state = {"first": torch.zeros(2)}
        state["second"] = state["first"]
        path = Path.cwd() / f"test-tied-params-{uuid4().hex}.safetensors"
        try:
            save_file({name: value.clone() for name, value in state.items()}, path)
            self.assertEqual(_verify_duplicate_aliases(path, state, state), {"second": "first"})
            save_file({"first": torch.zeros(2), "second": torch.ones(2)}, path)
            with self.assertRaisesRegex(ValueError, "Conflicting checkpoint"):
                _verify_duplicate_aliases(path, state, state)
        finally:
            path.unlink(missing_ok=True)

    def test_pre_hook_preserves_gradient_and_pad(self):
        condition = torch.ones(1, dtype=torch.bfloat16, requires_grad=True)
        state = torch.ones(1, dtype=torch.bfloat16)
        action, pad = torch.ones(1), torch.zeros(1, dtype=torch.bool)
        out = _float_action_head_inputs(None, (condition, action, state, pad))
        self.assertEqual([x.dtype for x in out], [torch.float32] * 3 + [torch.bool])
        out[0].sum().backward()
        self.assertEqual(condition.grad.item(), 1.0)
        self.assertIs(out[3], pad)

    def test_training_stats_reject_source_width_and_nonfinite(self):
        stats = {"action": {"min": [0.] * 16, "max": [1.] * 16},
                 "observation.state": {"mean": [0.] * 16, "std": [0.] * 16}}
        self.assertEqual(_training_stats(stats, 16, 16)["action"]["min"].shape, (16,))
        with self.assertRaises(ValueError):
            _training_stats(stats, 7, 16)
        stats["observation.state"]["std"][0] = float("nan")
        with self.assertRaises(ValueError):
            _training_stats(stats, 16, 16)


if __name__ == "__main__":
    unittest.main()
