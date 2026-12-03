"""In-process adapter for RoboTwin's TASK_ENV; no simulator modification."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .actions import normalize, denormalize, decode_relative, reorder_quaternions
from .data import CAMERAS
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
    def __init__(self, run, checkpoint, device='cuda:0', human_demo=None):
        torch.cuda.set_device(torch.device(device))
        self.statistics = json.loads((Path(run) / 'statistics.json').read_text())
        self.model = build_model(read_saved_config(run)).to(device)
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True), strict=True)
        self.model.eval()
        self.human_demo = None
        if human_demo is not None:
            self.set_demo(human_demo)

    def set_demo(self, video_path=None, *, demo=None, human_id=None):
        """Bind a completed human demonstration; replace it explicitly between goals."""
        mode = self.model.config.framework.get('human_condition', {}).get('mode', 'none')
        if mode != 'native_video':
            raise ValueError('This saved model is not configured for human-video conditions')
        if (video_path is None) == (demo is None):
            raise ValueError('Supply exactly one human video path or decoded demonstration')
        if demo is None:
            from .human_demo import read_video
            demo = read_video(video_path, human_id=human_id, fps=12)
        self.human_demo = demo
        return demo['human_id']

    def clear_demo(self):
        """Discard the old task's demonstration; prediction then requires a new one."""
        self.human_demo = None

    @torch.inference_mode()
    def predict(self, observation, instruction, execute_steps=1):
        horizon = self.model.config.framework.action_model.action_horizon
        if not 1 <= execute_steps <= horizon:
            raise ValueError('execute_steps must be within action horizon')
        anchor = observation_state(observation)
        state = normalize(anchor[None, None], self.statistics['state'])
        mode = self.model.config.framework.get('human_condition', {}).get('mode', 'none')
        human_inputs = {}
        if mode == 'native_video':
            if self.human_demo is None:
                raise RuntimeError('Bind a human demonstration with set_demo before predicting this task')
            human_inputs['human_demos'] = [self.human_demo]
        result = self.model.predict_action(batch_images=[observation_images(observation)],
            instructions=[instruction], state=state, **human_inputs)['normalized_actions'][0]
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
