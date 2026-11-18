"""Reject confirmed infeasible expert grasps without hiding runtime failures."""
from collections import Counter

EXPERT_SEED_FILTER = 'unstable_scene_or_confirmed_all_candidate_plans_failure_v1'


class ExpertPlanningFailure(RuntimeError):
    def __init__(self, diagnostics):
        super().__init__('No feasible expert grasp: every candidate plan returned Failure')
        self.diagnostics = diagnostics


def guard_expert_planning(environment):
    """Observe the pinned simulator's planner results; preserve successful poses.

    RoboTwin choose_best_pose returns None when every candidate fails. Its
    caller then asserts instead of returning plan_success=False. Classify only
    that observed case as an invalid expert seed; missing assets, empty batches,
    unknown statuses and planner exceptions still abort the run.
    """
    calls = []
    robot = environment.robot
    originals = getattr(robot, '_expert_original_plan_methods', {})
    for side in ('left', 'right'):
        name = side + '_plan_multi_path'
        if name not in originals:
            originals[name] = getattr(robot, name)
        original = originals[name]

        def observe(target_lst, *args, _original=original, _side=side, **kwargs):
            result = _original(target_lst, *args, **kwargs)
            status = [str(value) for value in result['status']]
            calls.append({'arm': _side, 'candidates': len(target_lst),
                          'status_counts': dict(Counter(status))})
            return result

        setattr(robot, name, observe)
    robot._expert_original_plan_methods = originals
    original_choose = getattr(environment, '_expert_original_choose_best_pose',
                              environment.choose_best_pose)
    environment._expert_original_choose_best_pose = original_choose

    def choose(*args, **kwargs):
        start = len(calls)
        pose = original_choose(*args, **kwargs)
        if pose is not None:
            return pose
        evidence = calls[start:]
        if evidence and all(row['candidates'] > 0 and
                            row['status_counts'] == {'Failure': row['candidates']}
                            for row in evidence):
            raise ExpertPlanningFailure(evidence)
        raise RuntimeError('Missing expert grasp pose without confirmed candidate-plan rejection')

    environment.choose_best_pose = choose
    return calls
