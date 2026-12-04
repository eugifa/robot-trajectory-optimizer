import unittest
from math import pi

import numpy as np

from robot_trajectory_optimizer.vehicle import rollout


class VehicleTests(unittest.TestCase):
    def test_equal_wheel_torques_produce_straight_motion(self):
        run = rollout([(2.0, -1.0), (3.0, -1.0)], (2.0, -1.0, 0.0), duration=0.1)

        np.testing.assert_allclose(run.times, [0.0, 0.05, 0.1])
        np.testing.assert_allclose(run.states[0], [2.0, -1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(run.torques[0], [2.25, 2.25])
        np.testing.assert_allclose(run.states[1], [2.009, -1.0, 0.0, 3.6, 3.6])
        np.testing.assert_allclose(run.states[:, 1], -1.0)
        np.testing.assert_allclose(run.states[:, 2], 0.0)
        self.assertGreater(run.states[-1, 0], run.states[1, 0])

    def test_heading_error_crosses_the_angle_branch_cut(self):
        run = rollout([(-1.0, -0.02)], (0.0, 0.0, pi - 0.02), duration=0.05)

        self.assertGreater(run.states[-1, 2], run.states[0, 2])
        self.assertLess(run.states[-1, 2] - run.states[0, 2], 0.05)

    def test_torques_stay_within_limits_and_final_step_can_be_shorter(self):
        run = rollout([(100.0, 0.0)], (0.0, 0.0, 0.0), duration=0.075)

        np.testing.assert_allclose(run.times, [0.0, 0.05, 0.075])
        np.testing.assert_allclose(run.torques, [[6.5, 6.5], [6.5, 6.5]])
        np.testing.assert_allclose(run.states[:, 0], [0.0, 0.026, 0.0455])

    def test_waypoint_switches_at_the_capture_radius(self):
        start = (0.0, 0.0, 0.0)
        at_radius = rollout([(0.6, 0.0), (0.0, 1.0)], start, duration=0.05)
        outside_radius = rollout([(0.601, 0.0), (0.0, 1.0)], start, duration=0.05)

        self.assertGreater(at_radius.states[-1, 2], 0.0)
        self.assertEqual(outside_radius.states[-1, 2], 0.0)
