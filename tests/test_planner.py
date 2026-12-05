import unittest

import numpy as np

from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.planning.geometry import Scenario, safety_margins
from robot_trajectory_optimizer.planning.mixed_integer import solve


class WaypointPlannerTests(unittest.TestCase):
    def test_pocket_route_connects_the_endpoints_with_clearance(self):
        scenario = SCENARIOS["pocket-exit"]
        plan = solve(scenario, wall_reserve=0.60)
        np.testing.assert_allclose(plan.points[[0, -1]], [scenario.start[:2], scenario.goal])
        self.assertGreaterEqual(min(safety_margins(scenario, plan.points)), 0.0)

    def test_fixed_endpoints_can_touch_the_physical_clearance_boundary(self):
        for start, goal in (((0.55, 2, 0), (2, 2)), ((2, 2, 0), (0.55, 2))):
            scenario = Scenario("boundary", start, goal, (0, 4, 0, 4), ())
            np.testing.assert_allclose(solve(scenario).points, [start[:2], goal])
        outside = Scenario("outside", (0.54999, 2, 0), (2, 2), (0, 4, 0, 4), ())
        self.assertIsNone(solve(outside).points)

    def test_fixed_goal_can_touch_the_reserved_wall_face(self):
        scenario = Scenario("wall", (1, 2, 0), (2, 2), (0, 6, 0, 4), (), ((3.15, 4, 1, 3),))
        np.testing.assert_allclose(solve(scenario, wall_reserve=0.60).points, [[1, 2], [2, 2]])

    def test_open_map_needs_no_intermediate_waypoints(self):
        scenario = SCENARIOS["open-approach"]
        plan = solve(scenario)
        np.testing.assert_allclose(plan.points, [scenario.start[:2], scenario.goal])

    def test_wall_detour_selects_intermediate_waypoints_with_clearance(self):
        scenario = SCENARIOS["wall-detour"]
        plan = solve(scenario, wall_reserve=0.60)
        self.assertEqual(len(plan.points) - 2, 2)
        np.testing.assert_allclose(plan.points[[0, -1]], [scenario.start[:2], scenario.goal])
        wall, *edges = safety_margins(scenario, plan.points)
        self.assertGreaterEqual(wall, 0.60)
        self.assertGreaterEqual(min(edges), 0.0)

    def test_circle_map_has_a_reference_clear_of_the_actual_circles(self):
        scenario = SCENARIOS["offset-gate"]
        plan = solve(scenario)
        self.assertIsNotNone(plan.points, plan.status)
        self.assertGreaterEqual(min(safety_margins(scenario, plan.points)), 0.0)
