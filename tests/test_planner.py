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

    def test_clear_aisle_between_obstacles_has_a_one_segment_optimum(self):
        scenario = Scenario("aisle", (-3, 0, 0), (3, 0), (-4, 4, -4, 4),
                            ((0, -2, 0.6),), ((-1, 1, 1.5, 3),))
        plan = solve(scenario, wall_reserve=0.6)
        self.assertEqual(plan.status, "Optimal")
        self.assertEqual(plan.mip_gap, 0.0)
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

    def test_diagonal_past_a_wall_corner_still_requires_a_shared_safe_side(self):
        # The direct line clears the wall, but the start is left of it and the goal is below it.
        scenario = Scenario("corner", (-2, 0, 0), (0, -2), (-4, 4, -4, 4), (), ((0, 1, 0, 1),))
        plan = solve(scenario)
        self.assertEqual(plan.status, "Optimal")
        self.assertEqual(len(plan.points), 3)
        x, y = plan.points[1]
        self.assertLessEqual(max(x, y), -0.55)
        # A waypoint on the direct line attains its 2.829 m length bin.
        angles = np.arange(32) * (2 * np.pi / 32)
        projections = np.diff(plan.points, axis=0) @ np.array([np.cos(angles), np.sin(angles)])
        self.assertLessEqual(projections.max(axis=1).sum(), 2.829001)

    def test_alternating_walls_use_the_full_segment_budget(self):
        def alternating(count):
            width = 3 * count + 3
            walls = tuple((x, x + 0.3, 0, 4) if i % 2 == 0 else (x, x + 0.3, 2, 6)
                          for i, x in enumerate(range(2, 3 * count, 3)))
            goal = (width - 1, 5 if count % 2 else 1)
            return Scenario("alternating", (1, 1, 0), goal, (0, width, 0, 6), (), walls)

        scenario = alternating(3)
        plan = solve(scenario)
        self.assertEqual(plan.status, "Optimal")
        self.assertEqual(len(plan.points) - 1, 6)
        self.assertGreaterEqual(min(safety_margins(scenario, plan.points)), 0.0)
        self.assertEqual(solve(alternating(4)).status, "Infeasible")
