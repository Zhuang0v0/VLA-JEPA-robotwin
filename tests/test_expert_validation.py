import unittest
from types import SimpleNamespace
from unittest.mock import Mock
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

    def contact_environment(self, contacts):
        robot = SimpleNamespace()
        current = [0]
        environment = SimpleNamespace(robot=robot, plan_success=True)
        def choose():
            statuses, pose = contacts[current[0]]
            robot.left_plan_multi_path([None] * len(statuses))
            current[0] += 1
            return pose
        def grasp():
            best = None
            for _ in contacts:
                pose = environment.choose_best_pose()
                if pose is not None:
                    best = pose
            return best, best
        def plan(targets):
            return {'status': contacts[current[0]][0]}
        robot.left_plan_multi_path = plan
        robot.right_plan_multi_path = plan
        environment.choose_best_pose = choose
        environment.choose_grasp_pose = grasp
        environment.get_grasp_pose = lambda: environment.choose_best_pose()
        return environment

    def test_intermediate_failed_contact_preserves_an_earlier_valid_contact(self):
        pose = [0, 0, 1, 1, 0, 0, 0]
        env = self.contact_environment([(['Success'], pose), (['Failure'], None)])
        calls = guard_expert_planning(env)
        self.assertEqual(env.choose_grasp_pose(), (pose, pose))
        self.assertEqual(len(calls), 2)

    def test_all_failed_contacts_are_classified_after_search_finishes(self):
        env = self.contact_environment([(['Failure'], None), (['Failure'], None)])
        guard_expert_planning(env)
        with self.assertRaises(ExpertPlanningFailure) as result:
            env.choose_grasp_pose()
        self.assertEqual(len(result.exception.diagnostics), 2)

    def test_direct_get_grasp_pose_failure_is_terminal(self):
        env = self.contact_environment([(['Failure'], None)])
        guard_expert_planning(env)
        with self.assertRaises(ExpertPlanningFailure):
            env.get_grasp_pose()

    def test_reinstallation_preserves_contact_search_without_duplicate_observers(self):
        pose = [0, 0, 1, 1, 0, 0, 0]
        env = self.contact_environment([(['Failure'], None), (['Success'], pose)])
        guard_expert_planning(env)
        calls = guard_expert_planning(env)
        self.assertEqual(env.choose_grasp_pose(), (pose, pose))
        self.assertEqual(len(calls), 2)

    def test_local_engine_exception_swallowed_by_adapter_is_restored(self):
        error = RuntimeError('CUDA engine failed')
        original_batch = Mock(side_effect=error)
        engine = SimpleNamespace(plan_batch=original_batch)
        env = self.environment(['Failure'] * 10)
        env.robot.left_planner = SimpleNamespace(motion_gen_batch=engine)
        def plan(targets):
            try:
                engine.plan_batch(targets)
            except Exception:
                return {'status': ['Failure'] * len(targets)}
        env.robot.left_plan_multi_path = plan
        guard_expert_planning(env)
        with self.assertRaises(RuntimeError) as result:
            env.choose_best_pose()
        self.assertIs(result.exception, error)
        self.assertIs(engine.plan_batch, original_batch)


if __name__ == '__main__': unittest.main()
