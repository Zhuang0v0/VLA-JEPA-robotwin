"""Bridge the absolute EEF16 baseline to raw RoboTwin TASK_ENV observations and actions."""
from __future__ import annotations

import numpy as np
from PIL import Image
import torch

from .data import ACTION_STEPS, CAMERA_KEYS, canonical_eef_xyzw


def observation_batch(observation, instruction):
    """Create one unnormalized LeRobot sample using the current simulator observation."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("A nonempty task instruction is required")
    robot = observation["endpose"]
    arms = []
    for side in ("left", "right"):
        pose = np.asarray(robot[f"{side}_endpose"], dtype=np.float32)
        grip = float(robot[f"{side}_gripper"])
        if (pose.shape != (7,) or not np.isfinite(pose).all() or not np.isfinite(grip)
                or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-3, rtol=0)):
            raise ValueError(f"Invalid simulator {side} gripper or absolute EEF pose")
        arms.append(np.concatenate((pose[:3], pose[[4, 5, 6, 3]], [grip])))
    state = canonical_eef_xyzw(np.concatenate(arms).astype(np.float32))
    batch = {"observation.state": torch.from_numpy(state[None]), "task": [instruction]}
    for camera, feature in zip(("head_camera", "left_camera", "right_camera"), CAMERA_KEYS, strict=True):
        rgb = np.asarray(observation["observation"][camera]["rgb"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"{camera} must provide uint8 RGB [H,W,3]")
        # Reproduce the converted shards' PIL resize before the policy processor's resize to 224.
        image = np.array(Image.fromarray(rgb).resize((256, 256)))
        batch[feature] = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    return batch


def native_action_chunk(actions):
    """Convert postprocessed absolute xyzw actions to RoboTwin absolute wxyz commands."""
    if isinstance(actions, torch.Tensor):
        actions = actions.detach().float().cpu().numpy()
    actions = np.asarray(actions, dtype=np.float64)
    if actions.shape != (1, ACTION_STEPS, 16) or not np.isfinite(actions).all():
        raise ValueError(f"Expected a finite physical action chunk [1,{ACTION_STEPS},16]")
    commands = canonical_eef_xyzw(actions[0])
    for start in (0, 8):
        quat = commands[:, start + 3:start + 7]
        norm = np.linalg.norm(quat, axis=1, keepdims=True)
        if np.any(norm < 1e-6):
            raise ValueError("Cannot execute a degenerate quaternion")
        commands[:, start + 3:start + 7] = quat[:, [3, 0, 1, 2]] / norm
        commands[:, start + 7] = commands[:, start + 7].clip(0, 1)
    return commands


@torch.no_grad()
def predict_native_chunk(policy, preprocessor, postprocessor, observation, instruction):
    """Return [7,16] targets for raw env.take_action(row, action_type="ee")."""
    batch = preprocessor(observation_batch(observation, instruction))
    normalized = policy.predict_action_chunk(batch)
    return native_action_chunk(postprocessor(normalized))
