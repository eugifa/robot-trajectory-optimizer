import unittest
from math import pi
from unittest.mock import patch

import numpy as np

from robot_trajectory_optimizer.planning.feasibility import assess
from robot_trajectory_optimizer.planning.geometry import Scenario, safety_margins
from robot_trajectory_optimizer.planning.rrt import solve
from robot_trajectory_optimizer.planning.evaluation import evaluate_reference
from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.robot.differential_drive import TORQUE_LIMIT
from robot_trajectory_optimizer.simulator.runner import rollout


class RrtTests(unittest.TestCase):
    def test_tree_can_reach_a_goal_exactly_on_the_circle_allowance(self):
        scene = Scenario("detour", (-4, 1.18, 0), (0, 1.18), (-6, 3, -4, 5),
                         ((0, 0.2, 0.4),), ((-2.5, -2, 0.4, 1.5),))
        route = solve(scene, seed=7, wall_reserve=0.6).points
        self.assertIsNotNone(route)
        self.assertGreater(len(route), 2)
        np.testing.assert_array_equal(route[-1], scene.goal)

    def test_open_approach_has_an_accepted_drive(self):
        scenario = SCENARIOS["open-approach"]
        candidate = evaluate_reference("RRT", scenario, solve(scenario)).drive

        self.assertIsNotNone(candidate)
        self.assertTrue(candidate.assessment.feasible)

    def test_offset_gate_replays_with_the_same_vehicle(self):
        scenario = SCENARIOS["offset-gate"]
        direct = (scenario.start[:2], scenario.goal)
        self.assertLess(float(safety_margins(scenario, direct).min()), 0.0)

        candidate = evaluate_reference("RRT", scenario, solve(scenario)).drive

        self.assertIsNotNone(candidate)
        np.testing.assert_array_equal(candidate.waypoints[[0, -1]], direct)
        motion = rollout(candidate.waypoints, scenario.start)
        np.testing.assert_array_equal(candidate.rollout.states, motion.states)
        self.assertTrue(assess(scenario, motion).feasible)
        self.assertLessEqual(float(np.abs(motion.torques).max()), TORQUE_LIMIT)

    def test_wall_reserve_applies_to_the_direct_route_and_leaves_map_edges_usable(self):
        scenario = Scenario("wall-reserve", (0.6, 2.0, 0.0), (5.4, 2.0),
                            (0.0, 6.0, 0.0, 5.0), (), ((2.5, 3.5, 0.0, 1.4),))
        direct = [scenario.start[:2], scenario.goal]
        np.testing.assert_array_equal(solve(scenario).points, direct)

        route = solve(scenario, wall_reserve=0.6).points
        self.assertIsNotNone(route)
        np.testing.assert_array_equal(route[[0, -1]], direct)
        wall, *edges = safety_margins(scenario, route)
        self.assertGreaterEqual(wall, 0.6)
        self.assertGreaterEqual(min(edges), 0.0)
        self.assertLess(min(edges), 0.6)

    def test_fixed_seed_reproduces_the_sampled_route(self):
        scenario = SCENARIOS["offset-gate"]
        first = solve(scenario, seed=3)
        repeated = solve(scenario, seed=3)

        self.assertIsNotNone(first.points)
        self.assertIsNotNone(repeated.points)
        np.testing.assert_array_equal(first.points, repeated.points)

    def test_blocked_passage_has_no_accepted_drive(self):
        self.assertIsNone(solve(SCENARIOS["blocked-passage"]).points)

    def test_exhausted_tree_does_not_restart(self):
        scenario = SCENARIOS["blocked-passage"]
        with patch("robot_trajectory_optimizer.planning.rrt._find_route", return_value=None) as tree:
            self.assertIsNone(solve(scenario).points)
        self.assertEqual(tree.call_count, 1)

    def test_damped_follower_clears_the_offset_gate_on_seed_13(self):
        scenario = SCENARIOS["offset-gate"]
        plan = solve(scenario, seed=13, wall_reserve=0.60)
        drive = evaluate_reference("RRT", scenario, plan).drive
        self.assertTrue(drive.assessment.feasible, drive.assessment.reason)
        self.assertGreaterEqual(drive.assessment.clearance, 0.20)

    def test_geometric_clearance_alone_does_not_accept_a_drive(self):
        scenario = Scenario(
            name="narrow-start",
            start=(0.8, 0.5501, -pi / 2),
            goal=(4.2, 0.5501),
            bounds=(0.0, 5.0, 0.0, 1.1002),
            obstacles=(),
        )
        direct = (scenario.start[:2], scenario.goal)
        self.assertGreater(float(safety_margins(scenario, direct).min()), 0.0)
        self.assertFalse(assess(scenario, rollout(direct, scenario.start)).feasible)

        with patch("robot_trajectory_optimizer.planning.evaluation.rollout", wraps=rollout) as simulate:
            candidate = evaluate_reference("RRT", scenario, solve(scenario)).drive
        self.assertIsNotNone(candidate)
        self.assertFalse(candidate.assessment.feasible)
        self.assertEqual(simulate.call_count, 1)
