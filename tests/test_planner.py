import unittest
from unittest.mock import patch

import numpy as np

from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.planning.evaluation import evaluate_reference
from robot_trajectory_optimizer.planning.geometry import CIRCLE_TRACKING_RESERVE, Scenario, safety_margins
from robot_trajectory_optimizer.planning.mixed_integer import solve
from robot_trajectory_optimizer.planning.rrt import solve as solve_rrt


class WaypointPlannerTests(unittest.TestCase):
    def test_exact_decimal_clearance_is_legal_for_both_planners(self):
        for shortfall, legal in ((0.0, True), (1e-8, False)):
            scenes = (
                Scenario("circle", (-2, 1.18, 0), (0, 1.18 - shortfall),
                         (-3, 3, -2, 3), ((0, 0.2, 0.4),)),
                Scenario("edge", (0.7 - shortfall, 1.5, 0), (2, 1.5), (0.15, 4, 0, 3), ()),
            )
            for scene in scenes:
                for planner in (solve, solve_rrt):
                    with self.subTest(scene=scene.name, planner=planner.__module__, shortfall=shortfall):
                        route = planner(scene, wall_reserve=0.6).points
                        if legal:
                            np.testing.assert_allclose(route, [scene.start[:2], scene.goal])
                        else:
                            self.assertIsNone(route)

    def test_blocked_endpoints_are_rejected_before_partitioning_free_space(self):
        for start, goal in (((2.96, 2, 0), (8, 8)), ((8, 8, 0), (2.96, 2))):
            scene = Scenario("blocked endpoint", start, goal, (0, 10, 0, 10),
                             ((2, 2, 0.4), (6, 6, 0.3)))
            with patch("robot_trajectory_optimizer.planning.free_space._clip",
                       side_effect=AssertionError("partitioned an impossible map")):
                self.assertEqual(solve(scene).status, "Infeasible")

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

    def test_drives_on_circle_maps_preserve_the_required_clearance(self):
        for name in ("offset-gate", "split-island", "staggered-gates"):
            with self.subTest(name=name):
                scenario = SCENARIOS[name]
                plan = solve(scenario, wall_reserve=0.60)
                self.assertEqual(plan.status, "Optimal")
                circle_margins = safety_margins(scenario, plan.points)[:len(scenario.obstacles)]
                self.assertGreaterEqual(min(circle_margins), CIRCLE_TRACKING_RESERVE - 1e-7)
                self.assertTrue(evaluate_reference("MILP", scenario, plan).drive.assessment.feasible)

    def test_direct_diagonal_beside_a_circle_can_use_the_corner_of_its_bounding_square(self):
        scenario = Scenario("diagonal", (0, 1.56, 0), (1.56, 0), (-3, 3, -3, 3), ((0, 0, 0.5),))
        np.testing.assert_allclose(solve(scenario).points, [scenario.start[:2], scenario.goal])

    def test_both_planners_reserve_room_along_the_whole_segment(self):
        scenario = Scenario("near-tangent", (-2, 1.06, 0), (2, 1.06), (-3, 3, -3, 3),
                            ((0, 0, 0.5),), ((-1, 1, -3, -2.7),))
        direct = [scenario.start[:2], scenario.goal]
        self.assertGreater(safety_margins(scenario, direct)[0], 0)
        for planner in (solve, solve_rrt):
            with self.subTest(planner=planner.__module__):
                route = planner(scenario, wall_reserve=0.60).points
                self.assertIsNotNone(route)
                self.assertGreater(len(route), 2)
                circle, wall, *edges = safety_margins(scenario, route)
                self.assertGreaterEqual(circle, CIRCLE_TRACKING_RESERVE - 1e-7)
                self.assertGreaterEqual(wall, 0.60 - 1e-7)
                self.assertGreaterEqual(min(edges), -1e-7)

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
