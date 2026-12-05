import unittest
from itertools import combinations
from math import dist

import numpy as np
from scipy.sparse.csgraph import shortest_path

from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.planning.feasibility import assess
from robot_trajectory_optimizer.planning.geometry import MARGIN, ROBOT_RADIUS, safety_margins
from robot_trajectory_optimizer.simulator.runner import rollout


class ChallengeTests(unittest.TestCase):
    def test_pocket_has_a_drivable_escape_independent_of_either_planner(self):
        scenario = SCENARIOS["pocket-exit"]
        nodes = [scenario.start[:2], scenario.goal]
        self.assertLess(min(safety_margins(scenario, nodes)), 0.0)

        wall_reserve = 0.60
        padding = ROBOT_RADIUS + MARGIN + wall_reserve
        for xmin, xmax, ymin, ymax in scenario.walls:
            for x in (xmin - padding, xmax + padding):
                for y in (ymin - padding, ymax + padding):
                    point = (x, y)
                    if point not in nodes and min(safety_margins(scenario, [point])) >= 0:
                        nodes.append(point)

        edges = np.zeros((len(nodes), len(nodes)))
        for i, j in combinations(range(len(nodes)), 2):
            segment = [nodes[i], nodes[j]]
            if min(safety_margins(scenario, segment)) >= 0:
                edges[i, j] = edges[j, i] = dist(*segment)
        costs, previous = shortest_path(edges, directed=False, return_predecessors=True)
        self.assertTrue(np.isfinite(costs[0, 1]))
        route = [1]
        while route[-1] != 0:
            route.append(previous[0, route[-1]])

        motion = rollout([nodes[i] for i in reversed(route)], scenario.start, goal=scenario.goal)
        result = assess(scenario, motion)
        self.assertTrue(result.feasible, result.reason)
        distance_to_goal = np.linalg.norm(motion.states[:, :2] - scenario.goal, axis=1)
        self.assertGreater(distance_to_goal.max(), distance_to_goal[0])
