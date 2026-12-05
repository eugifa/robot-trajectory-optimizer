from time import perf_counter

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from .geometry import Scenario, safety_margins
from .plan import Plan

STEP_SIZE = 0.8
GOAL_BIAS = 0.15
MAX_SAMPLES = 600
TRACKING_RESERVE = 0.25
Reserve = float | NDArray[np.float64]


def solve(scenario: Scenario, seed: int = 7, *, wall_reserve: float | None = None) -> Plan:
    """Find one reference. An explicit reserve adds clearance only to walls."""
    started = perf_counter()
    direct_reserve: Reserve = 0.0
    tree_reserve: Reserve = TRACKING_RESERVE
    if wall_reserve is not None:
        if not np.isfinite(wall_reserve) or wall_reserve < 0:
            raise ValueError("Wall reserve must be finite and nonnegative.")
        # safety_margins orders its entries as circles, walls, then four map edges.
        margins = np.zeros(len(scenario.obstacles) + len(scenario.walls) + 4)
        margins[len(scenario.obstacles):-4] = wall_reserve
        direct_reserve = tree_reserve = margins

    direct = np.asarray((scenario.start[:2], scenario.goal), dtype=float)
    if _segment_is_clear(scenario, direct[0], direct[1], direct_reserve):
        points = direct
    else:
        route = _find_route(scenario, np.random.default_rng(seed), tree_reserve)
        points = None if route is None else _shortcut_route(scenario, route, tree_reserve)
    status = "Route found" if points is not None else "No route found"
    return Plan(points, status, perf_counter() - started)


def _find_route(
    scenario: Scenario, rng: Generator, reserve: Reserve
) -> NDArray[np.float64] | None:
    start = np.asarray(scenario.start[:2])
    goal = np.asarray(scenario.goal)
    if any((safety_margins(scenario, [point]) < reserve).any() for point in (start, goal)):
        return None

    xmin, xmax, ymin, ymax = scenario.bounds
    lower, upper = (xmin, ymin), (xmax, ymax)
    nodes = np.empty((MAX_SAMPLES + 1, 2))
    nodes[0] = start
    parents = [-1]

    for _ in range(MAX_SAMPLES):
        sample = goal if rng.random() < GOAL_BIAS else rng.uniform(lower, upper)
        offsets = nodes[: len(parents)] - sample
        parent = int(np.argmin(np.einsum("ij,ij->i", offsets, offsets)))
        offset = -offsets[parent]
        distance = float(np.hypot(*offset))
        if distance == 0:
            continue
        point = nodes[parent] + offset * min(1.0, STEP_SIZE / distance)
        if not _segment_is_clear(scenario, nodes[parent], point, reserve):
            continue

        node_index = len(parents)
        nodes[node_index] = point
        parents.append(parent)
        if _segment_is_clear(scenario, point, goal, reserve):
            route = [goal]
            if np.array_equal(point, goal):
                node_index = parent
            while node_index >= 0:
                route.append(nodes[node_index])
                node_index = parents[node_index]
            return np.asarray(route[::-1])
    return None


def _shortcut_route(
    scenario: Scenario, route: NDArray[np.float64], reserve: Reserve
) -> NDArray[np.float64]:
    indices = [0]
    while indices[-1] < len(route) - 1:
        current = indices[-1]
        next_index = len(route) - 1
        while next_index > current + 1:
            if _segment_is_clear(scenario, route[current], route[next_index], reserve):
                break
            next_index -= 1
        indices.append(next_index)
    return route[indices]


def _segment_is_clear(
    scenario: Scenario, start: NDArray[np.float64], end: NDArray[np.float64], reserve: Reserve
) -> bool:
    return bool((safety_margins(scenario, [start, end]) >= reserve).all())
