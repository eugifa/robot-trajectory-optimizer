import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robot_trajectory_optimizer.geometry import (
    GOAL_TOLERANCE,
    MARGIN,
    ROBOT_RADIUS,
    WHEEL_TOLERANCE,
)
from robot_trajectory_optimizer.planner import solve, solve_baseline
from robot_trajectory_optimizer.scenarios import SCENARIOS
from robot_trajectory_optimizer.vehicle import rollout


class PlannerTests(unittest.TestCase):
    def test_open_approach_shortens_a_feasible_drive(self):
        plan = solve(SCENARIOS["open-approach"])

        self.assertTrue(plan.initial.assessment.feasible)
        self.assertTrue(plan.final.assessment.feasible)
        self.assertLess(plan.final.assessment.distance, plan.initial.assessment.distance)

    def test_offset_gate_improves_clearance_and_stops_at_goal(self):
        scenario = SCENARIOS["offset-gate"]
        plan = solve(scenario)

        self.assertFalse(plan.initial.assessment.feasible)
        self.assertTrue(plan.final.assessment.feasible)
        self.assertGreaterEqual(plan.final.assessment.clearance, MARGIN)
        self.assertLessEqual(plan.final.assessment.goal_error, GOAL_TOLERANCE)
        self.assertLessEqual(plan.final.assessment.wheel_speed, WHEEL_TOLERANCE)
        self.assertLess(plan.final.objective, plan.initial.objective)
        self.assertTrue(any(not candidate.assessment.feasible for candidate in plan.iterations))
        np.testing.assert_array_equal(plan.final.waypoints[-1], scenario.goal)

    def test_blocked_passage_has_no_accepted_drive(self):
        plan = solve(SCENARIOS["blocked-passage"])

        self.assertFalse(plan.final.assessment.feasible)
        self.assertLess(plan.final.assessment.clearance, MARGIN)
        self.assertTrue(plan.iterations)

    def test_solver_result_is_replayed_after_a_different_callback(self):
        scenario = SCENARIOS["offset-gate"]

        def finish_after_callback(objective, initial, *, callback, **kwargs):
            trial = initial.copy()
            trial[1] += 0.1
            callback(trial)
            return SimpleNamespace(x=initial.copy(), success=True, message="test result")

        with patch("robot_trajectory_optimizer.planner.minimize", finish_after_callback):
            plan = solve(scenario)

        self.assertTrue(plan.solver_success)
        self.assertFalse(plan.final.assessment.feasible)
        self.assertEqual(len(plan.iterations), 1)
        self.assertFalse(np.array_equal(plan.iterations[0].waypoints, plan.final.waypoints))
        np.testing.assert_array_equal(plan.final.waypoints, plan.initial.waypoints)
        replay = rollout(plan.final.waypoints, scenario.start)
        np.testing.assert_array_equal(plan.final.rollout.states, replay.states)

    def test_soft_objective_uses_reference_endpoints_and_driven_proximity(self):
        scenario = SCENARIOS["offset-gate"]
        plan = solve_baseline(scenario)
        points = plan.final.waypoints
        states = plan.final.rollout.states

        start_error = np.linalg.norm(points[0] - scenario.start[:2]) ** 2
        goal_error = np.linalg.norm(points[-1] - scenario.goal) ** 2
        spacing = sum(np.linalg.norm(end - begin) ** 2 for begin, end in zip(points, points[1:]))
        exposure = sum(
            np.exp(5 * (radius + ROBOT_RADIUS + MARGIN - np.linalg.norm(state[:2] - (x, y))))
            for state in states
            for x, y, radius in scenario.obstacles
        )
        expected = 50 * goal_error + (50 * start_error + 2 * spacing) / len(points)
        expected += 9 * exposure / len(states)

        self.assertAlmostEqual(plan.final.objective, expected)
        self.assertLess(plan.final.objective, plan.initial.objective)
        self.assertGreater(np.linalg.norm(points[-1] - scenario.goal), 1e-4)


if __name__ == "__main__":
    unittest.main()
