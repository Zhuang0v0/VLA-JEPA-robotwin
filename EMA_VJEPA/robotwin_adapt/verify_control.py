"""Replay newly generated expert EEF traces through native and adapted control.

Published HumanGen episodes do not provide original simulator seeds/object poses.
This checks their native EEF convention using reproducible fresh expert traces;
it does not claim to reconstruct the published episodes' original scenes.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
from .actions import encode_relative, decode_relative, reorder_quaternions
from .expert_validation import EXPERT_SEED_FILTER, ExpertPlanningFailure, guard_expert_planning

def native_state(environment):
    robot = environment.robot
    return np.array(robot.get_left_ee_pose()+[robot.get_left_gripper_val()]+
                    robot.get_right_ee_pose()+[robot.get_right_gripper_val()], dtype=np.float32)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--robotwin-root',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=Path(args.robotwin_root).resolve()
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root))
    os.chdir(root)
    from .eval_robotwin import environment_config, make_env
    from envs.utils.create_actor import UnStableError
    config=environment_config(root)
    config.update(save_data=False,save_freq=15,collect_data=False,render_freq=0)
    results=[]
    for task in ('click_bell','press_stapler'):
        accepted=None
        rejected_seeds=[]
        for seed in range(5):
            environment=make_env(task)
            states=[]
            try:
                environment.setup_demo(now_ep_num=0,seed=seed,is_test=True,**dict(config,task_name=task))
                # Exercise actual camera rendering as well as physics.
                observation=environment.get_obs()
                image_shapes={camera:list(observation['observation'][camera]['rgb'].shape)
                              for camera in ('head_camera','left_camera','right_camera')}
                states.append(native_state(environment))
                environment._take_picture=lambda: states.append(native_state(environment))
                guard_expert_planning(environment)
                environment.play_once()
                success=bool(environment.plan_success and environment.check_success())
            except (UnStableError, ExpertPlanningFailure) as error:
                rejected_seeds.append({'seed':seed,'reason':repr(error),
                                       'planner_evidence':getattr(error,'diagnostics',[])})
                continue
            finally:
                environment.close_env()
            if success and len(states)>8:
                accepted=(seed,np.stack(states),image_shapes)
                break
        if accepted is None:
            raise RuntimeError(f'No successful expert trajectory for {task}')
        seed,states,image_shapes=accepted
        np.save(output/(task+'-expert-native.npy'),states)
        replay_results={}
        for mode in ('native','relative_roundtrip'):
            environment=make_env(task)
            try:
                environment.setup_demo(now_ep_num=0,seed=seed,is_test=True,**dict(config,task_name=task))
                initial_error=float(np.max(np.abs(native_state(environment)-states[0])))
                if initial_error>1e-3:
                    raise RuntimeError(f'Initial robot state differs on reset: {initial_error}')
                success=False
                for target in states[1:]:
                    command=target
                    if mode=='relative_roundtrip':
                        anchor=reorder_quaternions(native_state(environment),'wxyz','xyzw')
                        internal=reorder_quaternions(target,'wxyz','xyzw')
                        reconstructed=decode_relative(encode_relative(internal[None],anchor),anchor)[0]
                        command=reorder_quaternions(reconstructed,'xyzw','wxyz')
                    environment.take_action(command,action_type='ee')
                    if environment.eval_success or environment.check_success():
                        success=True
                        break
                replay_results[mode]={'success':success,'initial_error':initial_error,
                                      'control_steps':environment.take_action_cnt}
                if not success:
                    raise RuntimeError(f'{mode} expert replay failed for {task}')
            finally:
                environment.close_env()
        results.append({'task':task,'seed':seed,'captured_states':len(states),
                        'rgb_shapes':image_shapes,'replays':replay_results,
                        'rejected_expert_seeds':rejected_seeds})
        (output/'progress.json').write_text(json.dumps(results,indent=2))
    (output/'PASS.json').write_text(json.dumps({'success':True,'scope':'fresh_expert_native_vs_relative_roundtrip',
        'published_scene_reconstruction':False,'native_quaternion_order':'wxyz',
        'internal_quaternion_order':'xyzw','expert_seed_filter':EXPERT_SEED_FILTER,'results':results},indent=2))

if __name__=='__main__': main()
