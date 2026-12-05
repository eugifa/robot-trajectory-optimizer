import unittest
from math import pi

import numpy as np

from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.planning.feasibility import assess
from robot_trajectory_optimizer.simulator.runner import Rollout, rollout
from robot_trajectory_optimizer.robot.waypoint_follower import wheel_torques


class VehicleTests(unittest.TestCase):
    def test_turning_reduces_the_forward_command(self):
        for heading, fraction in ((0.0, 1.0), (pi / 6, np.sqrt(3) / 2), (pi, 0.0)):
            with self.subTest(heading=heading):
                _, torques = wheel_torques((0, 0, heading, 0, 0), [[1.0, 0.0]], 0,
                                           wrap_heading_error=True)
                self.assertAlmostEqual(np.mean(torques), 2.25 * fraction)
                if heading:
                    self.assertLess(torques[0], torques[1])

    def test_equal_wheel_torques_produce_straight_motion(self):
        run = rollout([(2.0, -1.0), (3.0, -1.0)], (2.0, -1.0, 0.0), duration=0.1)

        np.testing.assert_allclose(run.times, [0.0, 0.05, 0.1])
        np.testing.assert_allclose(run.states[0], [2.0, -1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(run.torques[0], [2.25, 2.25])
        np.testing.assert_allclose(run.states[1], [2.0045, -1.0, 0.0, 3.6, 3.6])
        np.testing.assert_allclose(run.states[:, 1], -1.0)
        np.testing.assert_allclose(run.states[:, 2], 0.0)
        self.assertGreater(run.states[-1, 0], run.states[1, 0])

    def test_run_ends_at_first_sustained_arrival(self):
        scenario = SCENARIOS["open-approach"]
        for dt in (0.04, 0.05, 0.07):
            with self.subTest(dt=dt):
                run = rollout([scenario.start[:2], scenario.goal], scenario.start, dt=dt)
                self.assertTrue(assess(scenario, run).feasible)
                for end in range(1, len(run.times)):
                    prefix = Rollout(run.states[:end], run.times[:end], run.torques[:end-1])
                    self.assertFalse(assess(scenario, prefix).feasible)
                self.assertLess(run.times[-1], 20.0)
                self.assertEqual(len(run.torques), len(run.states) - 1)

    def test_stopped_at_start_needs_dwell_and_unreached_goal_uses_cutoff(self):
        start = (0.0, 0.0, 0.0)
        settled = rollout([(0.0, 0.0)], start)
        self.assertAlmostEqual(settled.times[-1], 0.5)
        missed = rollout([(0.0, 0.0)], start, goal=(1.0, 0.0), duration=1.575)
        self.assertAlmostEqual(missed.times[-1], 1.575)

    def test_heading_error_crosses_the_angle_branch_cut(self):
        run = rollout([(-1.0, -0.02)], (0.0, 0.0, pi - 0.02), duration=0.05)

        self.assertGreater(run.states[-1, 2], run.states[0, 2])
        self.assertLess(run.states[-1, 2] - run.states[0, 2], 0.05)

    def test_torques_stay_within_limits_and_final_step_can_be_shorter(self):
        run = rollout([(100.0, 0.0)], (0.0, 0.0, 0.0), duration=0.075)

        np.testing.assert_allclose(run.times, [0.0, 0.05, 0.075])
        np.testing.assert_allclose(run.torques, [[6.5, 6.5], [6.5, 6.5]])
        np.testing.assert_allclose(run.states[:, 0], [0.0, 0.013, 0.02925])

    def test_waypoint_switches_at_the_capture_radius(self):
        start = (0.0, 0.0, 0.0)
        at_radius = rollout([(0.10, 0.0), (0.0, 1.0)], start, duration=0.05)
        outside_radius = rollout([(0.101, 0.0), (0.0, 1.0)], start, duration=0.05)

        self.assertGreater(at_radius.states[-1, 2], 0.0)
        self.assertEqual(outside_radius.states[-1, 2], 0.0)
