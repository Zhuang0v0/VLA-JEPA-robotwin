"""In-process adapter for RoboTwin's TASK_ENV; no simulator modification."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .actions import normalize, denormalize, decode_relative, reorder_quaternions
from .precision import prepare_training_precision
from .checkpoint import REMOVED
from .runtime import build_model, read_saved_config

def observation_state(observation):
    pose = observation['endpose']
    native = np.concatenate((np.asarray(pose['left_endpose']), [pose['left_gripper']],
                           np.asarray(pose['right_endpose']), [pose['right_gripper']])).astype(np.float32)
    return reorder_quaternions(native, 'wxyz', 'xyzw')

def observation_images(observation):
    cameras = observation['observation']
    return [Image.fromarray(np.asarray(cameras[name]['rgb'], dtype=np.uint8)).resize((224, 224))
            for name in ('head_camera', 'left_camera', 'right_camera')]

class RobotwinPolicy:
    """Returns absolute xyz+xyzw+gripper targets. No future robot inputs."""
    def __init__(self, run, checkpoint, device='cuda:0', legacy_reference=False):
        torch.cuda.set_device(torch.device(device))
        self.statistics = json.loads((Path(run) / 'statistics.json').read_text())
        cfg = read_saved_config(run, legacy_reference)
        self.model = build_model(cfg).cpu()
        torch.cuda.empty_cache()
        precision = prepare_training_precision(self.model, 'float32')
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        if legacy_reference:
            if not all(any(k.startswith(prefix) for k in weights) for prefix in REMOVED):
                raise ValueError('Expected a complete legacy reference checkpoint')
            weights = {k: v for k, v in weights.items() if not k.startswith(REMOVED)}
        self.model.load_state_dict(weights, strict=True)
        loaded = self.model.state_dict()
        if any(t.is_floating_point() and t.dtype != loaded[k].dtype for k, t in weights.items()):
            raise ValueError('Checkpoint dtype mismatch')
        del weights, loaded
        self.model.requires_grad_(False).eval().to(device)
        self.load_receipt = dict(checkpoint=str(checkpoint), strict_load=True,
                                 saved_floating_dtypes_preserved=True, precision=precision,
                                 predicted_horizon=cfg.framework.action_model.action_horizon)

    @torch.inference_mode()
    def predict(self, observation, instruction, execute_steps=1):
        horizon = self.model.config.framework.action_model.action_horizon
        if not 1 <= execute_steps <= horizon:
            raise ValueError('execute_steps must be within action horizon')
        anchor = observation_state(observation)
        state = normalize(anchor[None, None], self.statistics['state'])
        result = self.model.predict_action(batch_images=[observation_images(observation)],
            instructions=[instruction], state=state)['normalized_actions'][0]
        relative = denormalize(result[:execute_steps], self.statistics['action'])
        return decode_relative(relative, anchor)

def execute_prediction(task_env, policy, instruction, execute_steps=1):
    """Call from an expert-valid-seed evaluation loop, after setup_demo."""
    targets = policy.predict(task_env.get_obs(), instruction, execute_steps)
    for target in targets:
        if task_env.take_action_cnt >= task_env.step_lim:
            break
        task_env.take_action(reorder_quaternions(target, 'xyzw', 'wxyz'), action_type='ee')
        if getattr(task_env, 'eval_success', False) or task_env.check_success():
            return True
    return False
