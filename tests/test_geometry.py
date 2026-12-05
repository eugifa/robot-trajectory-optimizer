import unittest

import numpy as np

from robot_trajectory_optimizer.planning.feasibility import assess
from robot_trajectory_optimizer.planning.geometry import Scenario, obstacle_clearances, safety_margins
from robot_trajectory_optimizer.robot.differential_drive import advance
from robot_trajectory_optimizer.simulator.runner import Rollout, rollout


def scenario(*, obstacles=(), walls=(), bounds=(-3.0, 3.0, -3.0, 3.0), goal=(1.0, 0.0)):
    return Scenario("test", (-1.0, 0.0, 0.0), goal, bounds, obstacles, walls)


def trajectory(times, states):
    return Rollout(
        states=np.asarray(states, dtype=float),
        times=np.asarray(times, dtype=float),
        torques=np.zeros((len(times) - 1, 2)),
    )


class GeometryTests(unittest.TestCase):
    def test_turn_crossing_the_margin_between_controller_updates(self):
        start, goal = (2.0, 2.0, 0.25), (7.0, 2.0)
        run = rollout([goal], start)
        for top, expected in ((2.5797114, False), (2.5797314, True)):
            for kind in ("map edge", "wall"):
                with self.subTest(top=top, kind=kind):
                    walls = ((0, 9, top, 4),) if kind == "wall" else ()
                    bounds = (0, 9, 0, 5 if walls else top)
                    scene = Scenario(kind, start, goal, bounds, (), walls)
                    self.assertGreaterEqual(min(safety_margins(scene, run.states[:, :2])), 0)
                    self.assertEqual(assess(scene, run).feasible, expected)

    def test_bowed_drive_crosses_a_circle_margin_between_samples(self):
        scene = Scenario("circle", (2, 2, 0.25), (7, 2), (0, 9, 0, 5), ((2.04358, 2.76940, 0.21),))
        run = rollout([scene.goal], scene.start)
        self.assertGreater(min(safety_margins(scene, run.states[:, :2])), 0)
        self.assertLess(assess(scene, run).clearance, 0.20)

    def test_straight_reversal_can_cross_the_margin_and_return_to_its_start(self):
        state = (1.0, 0, 0, 20, 20)
        torque = (-1.25, -1.25)  # Brake from 1 m/s to -1 m/s in one second.
        motion = Rollout(np.array([state, advance(state, torque, 1)]),
                         np.array([0.0, 1.0]), np.array([torque]))
        scene = scenario(bounds=(-3, 1.79, -3, 3))
        self.assertAlmostEqual(motion.states[-1, 0], state[0])
        self.assertAlmostEqual(assess(scene, motion).clearance, 0.19, delta=1e-5)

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
