import unittest
from unittest.mock import Mock

import numpy as np
import torch

from lerobot_robotwin_finetune.data import ACTION_STEPS, CAMERA_KEYS
from lerobot_robotwin_finetune.rollout import native_action_chunk, observation_batch, predict_native_chunk


# First native command, click_bell/primary/900000/oracle_action_native_wxyz.npy.
ORACLE = np.array([
    -0.297924697, -0.313804120, 0.941995442, 0.699997457, 0.000014426, -0.000014940, 0.714145335, 1.0,
    0.306433052, -0.312799871, 0.940998435, 0.703562553, -0.000007070, -0.000003853, 0.710633333, 1.0,
])


def raw_observation():
    pose = {"left_endpose": ORACLE[:7].copy(), "left_gripper": 0.25,
            "right_endpose": ORACLE[8:15].copy(), "right_gripper": 0.75}
    pose["right_endpose"][3:] *= -1
    cameras = {}
    for channel, camera in enumerate(("head_camera", "left_camera", "right_camera")):
        rgb = np.zeros((8, 12, 3), np.uint8)
        rgb[..., channel] = 255
        cameras[camera] = {"rgb": rgb}
    return {"endpose": pose, "observation": cameras}


class RolloutTests(unittest.TestCase):
    def test_current_frame_pre_predict_post_and_native_oracle(self):
        policy = Mock()
        pre, post = Mock(side_effect=lambda x: x), Mock(side_effect=lambda x: x / 2)
        target = ORACLE[[0, 1, 2, 4, 5, 6, 3, 7, 8, 9, 10, 12, 13, 14, 11, 15]].copy()
        target[3:7] *= 1.3
        target[11:15] *= 0.8
        target[[7, 15]] = [-0.1, 1.1]
        pred = 2 * torch.tensor(target, dtype=torch.float32).expand(1, ACTION_STEPS, 16)
        policy.predict_action_chunk.return_value = pred
        commands = predict_native_chunk(policy, pre, post, raw_observation(), "Click the bell")
        pre.assert_called_once()
        post.assert_called_once_with(pred)
        policy.predict_action_chunk.assert_called_once()
        batch = pre.call_args.args[0]
        self.assertEqual(set(batch), {"observation.state", "task", *CAMERA_KEYS})
        self.assertEqual(batch["task"], ["Click the bell"])
        for i, key in enumerate(CAMERA_KEYS):
            self.assertEqual(tuple(batch[key].shape), (1, 3, 256, 256))
            self.assertTrue(torch.equal(batch[key][0, :, 0, 0], torch.eye(3)[i]))
        state = batch["observation.state"][0]
        expected = ORACLE[[0, 1, 2, 4, 5, 6, 3, 7, 8, 9, 10, 12, 13, 14, 11, 15]].copy()
        expected[[7, 15]] = [0.25, 0.75]
        np.testing.assert_allclose(state, expected, atol=1e-7)
        native = ORACLE.copy()
        native[7] = 0
        np.testing.assert_allclose(commands, np.broadcast_to(native, (7, 16)), atol=1e-7)

    def test_invalid_rotation_and_missing_image(self):
        bad = np.zeros((1, 7, 16), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            native_action_chunk(bad)
        obs = raw_observation()
        obs["observation"]["left_camera"]["rgb"] = np.zeros((8, 12), np.uint8)
        with self.assertRaisesRegex(ValueError, "left_camera"):
            observation_batch(obs, "Click the bell")

    def test_half_turn_signs_agree_for_native_observation_and_action(self):
        obs = raw_observation()
        for sign in (-1., 1.):
            obs["endpose"]["left_endpose"][3:] = [0, 0, 0, sign]  # native wxyz
            obs["endpose"]["right_endpose"][3:] = [0, sign, 0, 0]
            state = observation_batch(obs, "Click the bell")["observation.state"][0].numpy()
            np.testing.assert_array_equal(state[3:7], [0, 0, 1, 0])
            np.testing.assert_array_equal(state[11:15], [1, 0, 0, 0])
            action = np.tile(state, (1, ACTION_STEPS, 1))
            for start in (3, 11):
                action[..., start:start + 4] *= sign
            command = native_action_chunk(action)[0]
            np.testing.assert_array_equal(command[3:7], [0, 0, 0, 1])
            np.testing.assert_array_equal(command[11:15], [0, 1, 0, 0])
