import unittest
from types import SimpleNamespace
from robotwin_adapt.expert_validation import ExpertPlanningFailure, guard_expert_planning


class ExpertValidationTests(unittest.TestCase):
    def environment(self, statuses, pose=None, error=None, call_planner=True):
        def plan(targets):
            if error is not None:
                raise error
            return {'status': statuses}
        robot = SimpleNamespace(left_plan_multi_path=plan, right_plan_multi_path=plan)
        def choose():
            if call_planner:
                robot.left_plan_multi_path([None] * len(statuses))
            return pose
        return SimpleNamespace(robot=robot, choose_best_pose=choose)

    def test_all_explicit_failures_reject_expert_seed(self):
        env = self.environment(['Failure'] * 10)
        guard_expert_planning(env)
        with self.assertRaises(ExpertPlanningFailure) as result:
            env.choose_best_pose()
        self.assertEqual(result.exception.diagnostics[0]['status_counts'], {'Failure': 10})

    def test_missing_pose_without_planner_evidence_is_fatal(self):
        env = self.environment([], call_planner=False)
        guard_expert_planning(env)
        with self.assertRaises(RuntimeError) as result:
            env.choose_best_pose()
        self.assertNotIsInstance(result.exception, ExpertPlanningFailure)

    def test_planner_runtime_error_is_not_reclassified(self):
        error = RuntimeError('CUDA initialization failed')
        env = self.environment([], error=error)
        guard_expert_planning(env)
        with self.assertRaises(RuntimeError) as result:
            env.choose_best_pose()
        self.assertIs(result.exception, error)

    def test_valid_pose_unchanged_and_reinstallation_does_not_double_wrap(self):
        pose = [0, 0, 1, 1, 0, 0, 0]
        env = self.environment(['Success', 'Failure'], pose=pose)
        guard_expert_planning(env)
        calls = guard_expert_planning(env)
        self.assertIs(env.choose_best_pose(), pose)
        self.assertEqual(len(calls), 1)

    def test_empty_or_unknown_status_is_fatal(self):
        for statuses in ([], ['CUDAError'], ['Failure', 'Success']):
            with self.subTest(statuses=statuses):
                env = self.environment(statuses)
                guard_expert_planning(env)
                with self.assertRaises(RuntimeError) as result:
                    env.choose_best_pose()
                self.assertNotIsInstance(result.exception, ExpertPlanningFailure)


if __name__ == '__main__': unittest.main()
