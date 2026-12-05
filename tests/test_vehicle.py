import unittest
from math import cos, pi, radians, sin

import numpy as np

from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.planning.feasibility import assess
from robot_trajectory_optimizer.robot.differential_drive import (
    MASS, TORQUE_LIMIT, TRACK_WIDTH, WHEEL_RADIUS, YAW_INERTIA, advance,
)
from robot_trajectory_optimizer.simulator.runner import Rollout, rollout
from robot_trajectory_optimizer.robot.waypoint_follower import wheel_torques


class VehicleTests(unittest.TestCase):
    def test_turning_reduces_the_forward_command(self):
        forward = []
        for heading in (0.0, radians(14), pi / 6, pi):
            _, torques = wheel_torques((0, 0, heading, 0, 0), [[0.5, 0.0]], 0,
                                       wrap_heading_error=True)
            forward.append(sum(torques))
            if heading:
                self.assertLess(torques[0], torques[1])
        self.assertGreater(forward[0], forward[1])
        self.assertGreater(forward[1], 0.0)
        self.assertAlmostEqual(forward[2], 0.0)
        self.assertAlmostEqual(forward[3], 0.0)

    def test_equal_wheel_torques_produce_straight_motion(self):
        run = rollout([(2.0, -1.0), (3.0, -1.0)], (2.0, -1.0, 0.0), duration=0.1)

        np.testing.assert_allclose(run.times, [0.0, 0.05, 0.1])
        np.testing.assert_allclose(run.states[0], [2.0, -1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(run.torques[:, 0], run.torques[:, 1])
        acceleration = sum(run.torques[0]) / (MASS * WHEEL_RADIUS)
        self.assertAlmostEqual(run.states[1, 0], 2.0 + 0.5 * acceleration * 0.05**2)
        np.testing.assert_allclose(run.states[1, 3:], acceleration * 0.05 / WHEEL_RADIUS)
        np.testing.assert_allclose(run.states[:, 1], -1.0)
        np.testing.assert_allclose(run.states[:, 2], 0.0)
        self.assertGreater(run.states[-1, 0], run.states[1, 0])

    def test_held_unequal_torques_from_rest_follow_a_circular_arc(self):
        right, left = 3.0, 1.0
        step = 0.05
        acceleration = (right + left) / (MASS * WHEEL_RADIUS)
        yaw_acceleration = (right - left) * TRACK_WIDTH / (2 * YAW_INERTIA * WHEEL_RADIUS)
        radius = acceleration / yaw_acceleration
        angle = 0.5 * yaw_acceleration * step**2
        state = advance((0, 0, 0, 0, 0), (right, left), step)
        np.testing.assert_allclose(state[:3], [radius * sin(angle), radius * (1 - cos(angle)), angle],
                                   atol=1e-8)

    def test_reversal_then_right_angle_stays_on_route_without_weaving(self):
        route = [(0.0, 0.0), (-2.5, 0.0), (-2.5, 2.0)]
        for dt in (0.04, 0.05, 0.07):
            with self.subTest(dt=dt):
                run = rollout(route, (0.0, 0.0, 0.0), dt=dt)
                self.assertLess(run.times[-1], 20.0)
                self.assertLess(np.linalg.norm(run.states[-1, :2] - route[-1]), 0.10)
                # The route calls for 180 degrees at the start and 90 at the corner.
                turn = np.sum(np.abs(np.diff(run.states[:, 2])))
                self.assertLess(np.degrees(turn), 300)
                x, y = run.states[:, :2].T
                self.assertGreaterEqual(x.min(), -2.51)  # less than 1 cm past the corner
                first_leg = np.hypot(x - np.clip(x, -2.5, 0.0), y)
                second_leg = np.hypot(x + 2.5, y - np.clip(y, 0.0, 2.0))
                self.assertLess(np.minimum(first_leg, second_leg).max(), 0.12)

    def test_acceleration_ramps_through_a_waypoint_and_a_partial_step(self):
        run = rollout([(0, 0), (1.5, 0), (1.5, 3)], (0, 0, 0), duration=3.075)
        self.assertAlmostEqual(run.times[-1], 3.075)
        dt = np.diff(run.times)
        right, left = run.states[:, 3:5].T
        speed = (right + left) * WHEEL_RADIUS / 2
        yaw_rate = (right - left) * WHEEL_RADIUS / TRACK_WIDTH
        self.assertGreater(np.max(yaw_rate), 1.0)
        for signal, peak_accel, peak_jerk in ((speed, 2.4, 15.0), (yaw_rate, 9.0, 60.0)):
            acceleration = np.diff(signal) / dt
            jerk = np.diff(acceleration, prepend=0.0) / 0.05  # Time between controller commands.
            self.assertLessEqual(np.max(abs(acceleration)), peak_accel + 1e-8)
            self.assertLessEqual(np.max(abs(jerk)), peak_jerk + 1e-8)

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

    def test_brakes_a_spin_when_the_goal_is_just_behind_the_robot(self):
        goal = [[-0.01, 0.0]]
        _, stopped = wheel_torques((0, 0, 0, 0, 0), goal, 0, wrap_heading_error=True)
        self.assertEqual(stopped, (0.0, 0.0))
        _, braking = wheel_torques((0, 0, 0, 1, -1), goal, 0, wrap_heading_error=True)
        self.assertLess(braking[0], 0.0)
        self.assertGreater(braking[1], 0.0)

    def test_torques_stay_within_limits_and_final_step_can_be_shorter(self):
        run = rollout([(100.0, 0.0)], (0.0, 0.0, 0.0), duration=0.075)
        longer = rollout([(100.0, 0.0)], (0.0, 0.0, 0.0), duration=0.1)

        np.testing.assert_allclose(run.times, [0.0, 0.05, 0.075])
        np.testing.assert_array_equal(run.torques, longer.torques)
        self.assertLessEqual(np.abs(run.torques).max(), TORQUE_LIMIT)
        accelerations = run.torques.sum(axis=1) / (MASS * WHEEL_RADIUS)
        first_distance = 0.5 * accelerations[0] * 0.05**2
        last_distance = accelerations[0] * 0.05 * 0.025 + 0.5 * accelerations[1] * 0.025**2
        np.testing.assert_allclose(run.states[:, 0], [0.0, first_distance, first_distance + last_distance])

    def test_waypoint_switches_at_the_capture_radius(self):
        start = (0.0, 0.0, 0.0)
        at_radius = rollout([(0.10, 0.0), (0.0, 1.0)], start, duration=0.05)
        outside_radius = rollout([(0.101, 0.0), (0.0, 1.0)], start, duration=0.05)

        self.assertGreater(at_radius.states[-1, 2], 0.0)
        self.assertEqual(outside_radius.states[-1, 2], 0.0)
