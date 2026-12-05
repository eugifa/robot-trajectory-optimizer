"""Choose differential-drive reference waypoints with a mixed-integer linear program.

Coordinates are continuous. Active segments must share an exterior half-plane
with respect to each padded rectangle: both endpoints stay on the same safe side.
The length model uses the largest of 32 directional projections per segment.
Within the best millimetre bin of total modelled length, prefer fewer segments.
"""

from itertools import count, islice
from math import hypot, prod
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .geometry import MARGIN, ROBOT_RADIUS, Scenario
from .plan import Plan

MAX_SEGMENTS = 6
DIRECTIONS = 32
LENGTH_BIN = 0.001
CLEARANCE_EPS = 0.0001  # 0.1 mm of room for the solver's feasibility tolerance.


def solve(scenario: Scenario, wall_reserve: float = 0.0) -> Plan:
    """Choose active segments and continuous waypoint coordinates in a single MILP."""
    if not np.isfinite(wall_reserve) or wall_reserve < 0:
        raise ValueError("Wall reserve must be finite and nonnegative.")
    started = perf_counter()
    # Enclose circular obstacles in boxes for planning; the driven footprint uses the true circles.
    boxes = list(scenario.walls) + [
        (x - radius, x + radius, y - radius, y + radius) for x, y, radius in scenario.obstacles
    ]
    n = MAX_SEGMENTS
    next_index = count()

    def variables(*shape):
        return np.fromiter(islice(next_index, prod(shape)), dtype=int).reshape(shape)

    xy = variables(n + 1, 2)
    length = variables(n)
    used = variables(n)
    side = variables(n, len(boxes), 4)
    length_bin = next(next_index)
    size = length_bin + 1
    lower, upper = np.zeros(size), np.full(size, np.inf)
    integer = np.zeros(size, dtype=int)
    integer[used] = integer[side] = integer[length_bin] = 1
    upper[used] = upper[side] = 1
    lower[used[0]] = 1

    xmin, xmax, ymin, ymax = scenario.bounds
    inset = ROBOT_RADIUS + MARGIN
    box_lo = np.array([xmin + inset, ymin + inset])
    box_hi = np.array([xmax - inset, ymax - inset])
    if np.any(box_hi < box_lo) or any(
        np.any(p < box_lo) or np.any(p > box_hi)
        for p in (np.array(scenario.start[:2]), np.array(scenario.goal))
    ):
        return Plan(None, "Endpoints outside the inset map", perf_counter() - started, None)
    lower[xy], upper[xy] = box_lo, box_hi
    lower[xy[0]] = upper[xy[0]] = scenario.start[:2]
    lower[xy[-1]] = upper[xy[-1]] = scenario.goal

    rows, limits = [], []

    def at_most(indices, coefficients, limit):
        row = np.zeros(size)
        row[indices] = coefficients
        rows.append(row)
        limits.append(limit)

    diagonal = hypot(*(box_hi - box_lo))
    angles = 2 * np.pi * np.arange(DIRECTIONS) / DIRECTIONS
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    for i in range(n):
        # Zero-length inactive segments form a suffix at the fixed goal.
        at_most([length[i], used[i]], [1, -diagonal], 0)
        if i:
            at_most([used[i], used[i - 1]], [1, -1], 0)
            # Only an active outgoing segment makes this point an interior waypoint.
            for axis in range(2):
                at_most([xy[i, axis], used[i]], [1, CLEARANCE_EPS], box_hi[axis])
                at_most([xy[i, axis], used[i]], [-1, CLEARANCE_EPS], -box_lo[axis])
        for nx, ny in normals:
            at_most([*xy[i], *xy[i + 1], length[i]], [-nx, -ny, nx, ny, -1], 0)

        for wall_index, (left, right, bottom, top) in enumerate(boxes):
            padding = inset + (wall_reserve if wall_index < len(scenario.walls) else 0.0)
            faces = ((0, 1, left - padding), (0, -1, -right - padding),
                     (1, 1, bottom - padding), (1, -1, -top - padding))
            choices = side[i, wall_index]
            at_most([used[i], *choices], [1, -1, -1, -1, -1], 0)
            for flag, (axis, sign, bound) in zip(choices, faces, strict=True):
                # If selected, this face must separate both endpoints from the wall.
                minimum, maximum = sorted((sign * box_lo[axis], sign * box_hi[axis]))
                if minimum > bound:
                    upper[flag] = 0
                    continue
                big_m = max(0.0, maximum + CLEARANCE_EPS - bound)
                for j in (i, i + 1):
                    indices, weights = [xy[j, axis], flag], [sign, big_m]
                    if 0 < j < n:
                        indices.append(used[j])
                        weights.append(CLEARANCE_EPS)
                    at_most(indices, weights, bound + big_m)

    at_most([*length, length_bin], [*np.ones(n), -LENGTH_BIN], 0)
    cost = np.zeros(size)
    cost[length_bin] = n + 1
    cost[used] = 1  # Fewest segments within the best millimetre length bin.
    result = milp(
        cost, integrality=integer, bounds=Bounds(lower, upper),
        constraints=LinearConstraint(rows, -np.inf, limits),
        options={"mip_rel_gap": 0.0, "time_limit": 60.0},
    )
    status = {0: "Optimal", 2: "Infeasible", 3: "Unbounded"}.get(result.status, result.message)
    if result.x is None:
        return Plan(None, status, perf_counter() - started, None)

    segments = int(np.rint(result.x[used]).sum())
    points = result.x[xy[:segments + 1]]
    if not np.allclose(points[-1], scenario.goal, rtol=0, atol=1e-6):
        raise RuntimeError("The active route did not terminate at the goal.")
    return Plan(points, status, perf_counter() - started, result.mip_gap)
