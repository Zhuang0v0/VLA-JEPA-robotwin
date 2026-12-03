"""Classify terminal expert grasp failures while preserving contact search."""
from collections import Counter

EXPERT_SEED_FILTER = 'unstable_scene_or_terminal_all_contact_plans_failure_v2'


class ExpertPlanningFailure(RuntimeError):
    def __init__(self, diagnostics):
        super().__init__('No feasible expert grasp: every candidate plan returned Failure')
        self.diagnostics = diagnostics


def guard_expert_planning(environment):
    """Observe the pinned simulator's planner results; preserve successful poses.

    choose_grasp_pose continues to another contact when choose_best_pose returns
    None. Keep that intermediate result and classify failure only after the
    contact search ends. Standalone pose selection is itself a terminal search.
    """
    calls = []
    grasp_depth = 0
    robot = environment.robot
    originals = getattr(robot, '_expert_original_plan_methods', {})
    for side in ('left', 'right'):
        name = side + '_plan_multi_path'
        if name not in originals:
            originals[name] = getattr(robot, name)
        original = originals[name]

        def observe(target_lst, *args, _original=original, _side=side, **kwargs):
            planner = getattr(robot, _side + '_planner', None)
            engine = getattr(planner, 'motion_gen_batch', None)
            engine_errors = []
            original_batch = getattr(engine, 'plan_batch', None)
            if original_batch is not None:
                def batch(*batch_args, **batch_kwargs):
                    try:
                        return original_batch(*batch_args, **batch_kwargs)
                    except Exception as error:
                        engine_errors.append(error)
                        raise
                engine.plan_batch = batch
            try:
                result = _original(target_lst, *args, **kwargs)
            finally:
                if original_batch is not None:
                    engine.plan_batch = original_batch
            # The local Curobo adapter catches engine exceptions and returns
            # Failure statuses. Restore the original exception at this boundary.
            if engine_errors:
                raise engine_errors[0]
            status = [str(value) for value in result['status']]
            if (len(target_lst) == 0 or len(status) != len(target_lst)
                    or any(value not in ('Success', 'Failure') for value in status)):
                raise RuntimeError('Missing or unknown expert planner candidate status')
            calls.append({'arm': _side, 'candidates': len(target_lst),
                          'status_counts': dict(Counter(status))})
            return result

        setattr(robot, name, observe)
    robot._expert_original_plan_methods = originals
    original_choose = getattr(environment, '_expert_original_choose_best_pose',
                              environment.choose_best_pose)
    environment._expert_original_choose_best_pose = original_choose

    def terminal_failure(evidence):
        if evidence and all(row['candidates'] > 0 and
                            row['status_counts'] == {'Failure': row['candidates']}
                            for row in evidence):
            raise ExpertPlanningFailure(evidence)
        raise RuntimeError('Missing expert grasp pose without confirmed candidate-plan rejection')

    def choose(*args, **kwargs):
        start = len(calls)
        pose = original_choose(*args, **kwargs)
        if pose is not None or grasp_depth:
            return pose
        terminal_failure(calls[start:])

    environment.choose_best_pose = choose
    if hasattr(environment, 'choose_grasp_pose'):
        original_grasp = getattr(environment, '_expert_original_choose_grasp_pose',
                                 environment.choose_grasp_pose)
        environment._expert_original_choose_grasp_pose = original_grasp

        def choose_grasp(*args, **kwargs):
            nonlocal grasp_depth
            start = len(calls)
            planning = getattr(environment, 'plan_success', True)
            grasp_depth += 1
            try:
                poses = original_grasp(*args, **kwargs)
            finally:
                grasp_depth -= 1
            missing = poses is None or (isinstance(poses, tuple) and len(poses) == 2
                                        and all(pose is None for pose in poses))
            if missing and planning and grasp_depth == 0:
                terminal_failure(calls[start:])
            return poses

        environment.choose_grasp_pose = choose_grasp
    return calls
