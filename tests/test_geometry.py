import unittest

import numpy as np

from robot_trajectory_optimizer.planning.feasibility import assess
from robot_trajectory_optimizer.planning.geometry import Scenario, obstacle_clearances, safety_margins
from robot_trajectory_optimizer.simulator.runner import Rollout


def scenario(*, obstacles=(), walls=(), bounds=(-3.0, 3.0, -3.0, 3.0), goal=(1.0, 0.0)):
    return Scenario("test", (-1.0, 0.0, 0.0), goal, bounds, obstacles, walls)


def trajectory(times, states):
    return Rollout(
        states=np.asarray(states, dtype=float),
        times=np.asarray(times, dtype=float),
        torques=np.zeros((len(times) - 1, 2)),
    )


class GeometryTests(unittest.TestCase):
    def test_swept_wall_detects_crossing_between_clear_samples(self):
        test_scenario = scenario(walls=((-0.25, 0.25, -1.0, 1.0),))
        ends = [(-1, 0), (1, 0)]
        np.testing.assert_allclose(obstacle_clearances(test_scenario, ends), [[0.40], [0.40]])
        self.assertAlmostEqual(safety_margins(test_scenario, ends)[0], -0.80)

    def test_swept_wall_uses_the_rounded_footprint_at_a_corner(self):
        test_scenario = scenario(walls=((1.0, 2.0, 1.0, 2.0),))
        ends = [(-0.5, 1.5), (1.5, -0.5)]
        self.assertAlmostEqual(safety_margins(test_scenario, ends)[0], np.sqrt(0.5) - 0.55)

    def test_stationary_and_parallel_wall_clearances(self):
        test_scenario = scenario(obstacles=((-2.0, 0.0, 0.1),), walls=((-1.0, 1.0, -0.2, 0.2),))
        np.testing.assert_allclose(obstacle_clearances(test_scenario, [(0, 0)]), [[1.55, -0.55]])
        for path in ([(0, 0)], [(0, 0), (0, 0)]):
            self.assertAlmostEqual(safety_margins(test_scenario, path)[1], -0.75)
        self.assertAlmostEqual(safety_margins(test_scenario, [(-2, 0.75), (2, 0.75)])[1], 0.0)

    def test_swept_disc_collision_between_clear_samples(self):
        test_scenario = scenario(obstacles=((0.0, 0.0, 0.25),))
        run = trajectory(
            [0.0, 0.5, 1.0],
            [
                [-1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )

        result = assess(test_scenario, run)

        self.assertFalse(result.feasible)
        self.assertAlmostEqual(result.clearance, -0.60)
        self.assertAlmostEqual(result.distance, 2.0)
        self.assertAlmostEqual(result.margins[0], -0.80)
        self.assertEqual(result.goal_error, 0.0)
        self.assertEqual(result.wheel_speed, 0.0)

    def test_static_footprint_margins_for_obstacles_and_all_world_edges(self):
        test_scenario = scenario(obstacles=((0.0, 1.0, 0.3),), bounds=(-2.0, 4.0, -3.0, 5.0))

        expected = [0.15, 1.45, 3.45, 2.45, 4.45]
        np.testing.assert_allclose(safety_margins(test_scenario, [(0, 0)]), expected)
        np.testing.assert_allclose(safety_margins(test_scenario, [(0, 0), (0, 0)]), expected)

    def test_sweep_stops_at_the_segment_endpoints(self):
        test_scenario = scenario(obstacles=((2.0, 0.0, 0.25),))

        margins = safety_margins(test_scenario, [(-1.0, 0.0), (1.0, 0.0)])

        self.assertAlmostEqual(margins[0], 0.20)

    def test_world_margin_has_no_feasibility_slack(self):
        x = 1.45000000005
        test_scenario = scenario(bounds=(-3.0, 2.0, -3.0, 3.0), goal=(x, 0.0))
        run = trajectory([0.0, 0.5], [[x, 0.0, 0.0, 0.0, 0.0], [x, 0.0, 0.0, 0.0, 0.0]])

        result = assess(test_scenario, run)

        self.assertFalse(result.feasible)
        self.assertLess(result.clearance, 0.20)
        self.assertLess(result.margins[1], 0.0)

    def test_dwell_uses_position_and_both_wheels_at_interpolated_boundary(self):
        run = trajectory(
            [0.0, 0.25, 0.75, 1.0],
            [
                [-1.0, 0.0, 0.0, 0.0, 0.0],
                [0.6, 0.0, 0.0, 0.0, -0.6],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )

        result = assess(scenario(), run)

        self.assertFalse(result.feasible)
        self.assertAlmostEqual(result.goal_error, 0.20)
        self.assertAlmostEqual(result.wheel_speed, 0.30)

    def test_dwell_accepts_a_stopped_robot_at_the_goal_with_clear_room(self):
        run = trajectory(
            [0.0, 0.25, 0.5, 1.0],
            [
                [-1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 3.0, 3.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )

        self.assertTrue(assess(scenario(), run).feasible)

    def test_short_rollout_cannot_satisfy_the_dwell(self):
        run = trajectory([0.0, 0.49], [[1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])

        self.assertFalse(assess(scenario(), run).feasible)
