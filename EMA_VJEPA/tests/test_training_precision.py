"""Actual low-LR optimizer updates and checkpoint precision preservation."""
import unittest
import torch
from robotwin_adapt.precision import prepare_training_precision, assert_optimizer_precision


class PrecisionTests(unittest.TestCase):
    def test_fp32_checkpoint_values_and_low_lr_updates_survive(self):
        model = torch.nn.Linear(3, 1, bias=False).to(torch.bfloat16)
        original_parameter = model.weight
        report = prepare_training_precision(model)
        self.assertIs(original_parameter, model.weight)
        self.assertEqual(report['converted_parameter_tensors'], 1)
        checkpoint = torch.tensor([[.020003, .100003, 1.000003]], dtype=torch.float32)
        model.load_state_dict({'weight': checkpoint})
        torch.testing.assert_close(model.weight, checkpoint, rtol=0, atol=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(.9,.95), weight_decay=.01)
        before = model.weight.detach().clone()
        model.weight.grad = torch.ones_like(model.weight)
        assert_optimizer_precision(optimizer)
        optimizer.step()
        assert_optimizer_precision(optimizer)
        self.assertTrue(torch.all(model.weight != before))
        self.assertEqual(optimizer.state[model.weight]['exp_avg'].dtype, torch.float32)
        self.assertEqual(optimizer.state[model.weight]['exp_avg_sq'].dtype, torch.float32)

    def test_frozen_parameters_and_tied_parameter_identity_are_preserved(self):
        model = torch.nn.Module()
        model.left = torch.nn.Linear(2,2,bias=False).to(torch.bfloat16)
        model.right = torch.nn.Linear(2,2,bias=False).to(torch.bfloat16)
        model.right.weight = model.left.weight
        model.frozen = torch.nn.Linear(2,2,bias=False).to(torch.bfloat16).requires_grad_(False)
        before = model.left.weight
        prepare_training_precision(model)
        self.assertIs(model.left.weight, before)
        self.assertIs(model.left.weight, model.right.weight)
        self.assertEqual(model.frozen.weight.dtype, torch.bfloat16)

    def test_low_precision_optimizer_is_rejected(self):
        parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        optimizer = torch.optim.AdamW([parameter])
        with self.assertRaisesRegex(RuntimeError, 'parameter is not FP32'):
            assert_optimizer_precision(optimizer)

    def test_existing_gradients_are_rejected(self):
        model = torch.nn.Linear(1,1)
        model.weight.grad = torch.ones_like(model.weight)
        with self.assertRaisesRegex(RuntimeError, 'before backward'):
            prepare_training_precision(model)


if __name__ == '__main__':
    unittest.main()
