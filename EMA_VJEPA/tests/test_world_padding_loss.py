"""Tensor checks for repeat-last video masking and retained H50 hold supervision."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if torch is not None:
    from robotwin_adapt.world_model import world_prediction_loss


@unittest.skipIf(torch is None, 'CPU PyTorch is required for tensor loss checks')
class WorldPaddingLossTests(unittest.TestCase):
    def test_complete_clips_match_original_l1_and_gradients(self):
        prediction = torch.arange(1, 37, dtype=torch.float64).reshape(2, 3, 6).requires_grad_()
        reference = prediction.detach().clone().requires_grad_()
        target = torch.zeros_like(prediction)
        loss = world_prediction_loss(prediction, target, np.zeros((2, 8), dtype=bool))
        expected = torch.nn.functional.l1_loss(reference, target)
        torch.testing.assert_close(loss, expected)
        loss.backward(); expected.backward()
        torch.testing.assert_close(prediction.grad, reference.grad)
        torch.testing.assert_close(world_prediction_loss(prediction, target), expected)

    def test_one_padded_frame_disables_whole_sample_and_keeps_batch_denominator(self):
        prediction = torch.ones(2, 3, 4, 2, requires_grad=True)
        target = torch.zeros_like(prediction)
        mask = torch.zeros(2, 8, dtype=torch.bool)
        mask[1, -1] = True
        loss = world_prediction_loss(prediction, target, mask)
        self.assertEqual(loss.item(), .5)
        loss.backward()
        self.assertTrue((prediction.grad[0] > 0).all())
        self.assertTrue((prediction.grad[1] == 0).all())

    def test_all_padded_samples_have_finite_graph_connected_zero(self):
        prediction = torch.full((2, 3, 8), float('nan'), requires_grad=True)
        target = torch.full_like(prediction, float('nan'))
        mask = torch.tensor([[False] * 7 + [True], [False] + [True] * 7])
        loss = world_prediction_loss(prediction, target, mask)
        self.assertTrue(loss.requires_grad)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue((prediction.grad == 0).all())

    def test_mask_shape_and_boolean_semantics_are_checked(self):
        prediction = torch.ones(2, 3, 4, requires_grad=True)
        for invalid in [np.zeros((2, 8), dtype=float), np.zeros((1, 8), dtype=bool),
                        np.zeros((2, 0), dtype=bool), np.zeros((2, 3, 8), dtype=bool)]:
            with self.assertRaises(ValueError):
                world_prediction_loss(prediction, torch.zeros_like(prediction), invalid)

    def test_actual_framework_zeros_short_video_loss_but_supervises_all_fifty_hold_actions(self):
        if __package__:
            from .test_horizon50_model_flow import HorizonTensorFlowTests
        else:
            from test_horizon50_model_flow import HorizonTensorFlowTests
        model, methods = HorizonTensorFlowTests().framework()
        labels = np.repeat(np.arange(16, dtype=np.float32)[None] / 100, 50, axis=0)
        labels[1:] += .2
        complete = dict(image=[None] * 3, video=np.zeros((3, 8, 2, 2, 3), dtype=np.uint8),
                        lang='fixed instruction', state=np.zeros((1, 16), dtype=np.float32),
                        action=labels, action_padding_mask=np.array([False]*2 + [True]*48),
                        video_padding_mask=np.zeros(8, dtype=bool))
        short = dict(complete, video_padding_mask=np.array([False]*3 + [True]*5))
        predicted_states = torch.zeros(2, 3, 8, requires_grad=True)
        with patch.object(torch, 'autocast', side_effect=lambda *a, **k: nullcontext()), \
             patch('robotwin_adapt.world_model.encode_world_states',
                   return_value=(predicted_states, torch.ones(2, 3, 8))):
            result = methods['forward'](model, [complete, short])
        self.assertAlmostEqual(result['wm_loss'].item(), .05)
        self.assertEqual(tuple(model.action_model.received_actions.shape), (2, 50, 16))
        for row in model.action_model.received_actions:
            torch.testing.assert_close(row, torch.from_numpy(labels))
        (result['wm_loss'] + result['action_loss']).backward()
        self.assertTrue((predicted_states.grad[0] != 0).all())
        self.assertTrue((predicted_states.grad[1] == 0).all())
        self.assertTrue(torch.isfinite(model.action_model.scale.grad))
        self.assertGreater(abs(model.action_model.scale.grad.item()), 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
