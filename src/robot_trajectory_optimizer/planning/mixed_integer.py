"""Choose differential-drive reference waypoints with a mixed-integer linear program.

Coordinates are continuous. Active segments must share an exterior half-plane
with respect to each padded obstacle: both endpoints stay on the same safe side.
The length model uses the largest of 32 directional projections per segment.
Within the best millimetre bin of total modelled length, prefer fewer segments.
"""

from itertools import count, islice
from math import prod
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .free_space import free_regions
from .geometry import BOUNDARY_ROUNDOFF, MARGIN, ROBOT_RADIUS, Scenario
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
    inset = ROBOT_RADIUS + MARGIN
    xmin, xmax, ymin, ymax = scenario.bounds
    bounds = (xmin + inset, xmax - inset, ymin + inset, ymax - inset)
    if any(min(x - bounds[0], bounds[1] - x, y - bounds[2], bounds[3] - y) < -BOUNDARY_ROUNDOFF
           for x, y in (scenario.start[:2], scenario.goal)):
        return Plan(None, "Endpoints outside the inset map", perf_counter() - started)

    faces, regions = free_regions(scenario, bounds, wall_reserve)
    if not len(regions):
        return Plan(None, "Infeasible", perf_counter() - started)
    n = min(MAX_SEGMENTS, len(regions))
    next_index = count()

    def variables(*shape):
        return np.fromiter(islice(next_index, prod(shape)), dtype=int).reshape(shape)

    xy = variables(n + 1, 2)
    length = variables(n)
    used = variables(n)
    selected = variables(n, len(regions))
    length_bin = next(next_index)
    size = length_bin + 1
    lower, upper = np.zeros(size), np.full(size, np.inf)
    integer = np.zeros(size, dtype=int)
    integer[used] = integer[selected] = integer[length_bin] = 1
    upper[used] = upper[selected] = 1
    lower[used[0]] = 1

    at_start = (faces @ scenario.start[:2] <= regions + 1e-10).all(axis=1)
    at_goal = (faces @ scenario.goal <= regions + 1e-10).all(axis=1)
    if not at_start.any() or not at_goal.any():
        return Plan(None, "Infeasible", perf_counter() - started)
    # Entering a second region containing the start would add a redundant segment.
    upper[selected[1:, at_start]] = 0
    # Two convex polygons intersect unless an edge normal separates them.
    opposite = np.argmin(faces @ faces.T, axis=1)
    adjacent = (regions[:, None, :] + regions[:, opposite][None, :, :] >= -1e-10).all(axis=2)
    for reachable, slots in ((at_start, selected), (at_goal, selected[::-1])):
        for choices in slots:
            upper[choices[~reachable]] = 0
            reachable = adjacent[reachable].any(axis=0)

    lower[xy] = (bounds[0], bounds[2])
    upper[xy] = (bounds[1], bounds[3])
    lower[xy[0]] = upper[xy[0]] = scenario.start[:2]
    lower[xy[-1]] = upper[xy[-1]] = scenario.goal

    rows, row_lower, row_upper = [], [], []

    def constrain(indices, coefficients, upper_bound, lower_bound=-np.inf):
        row = np.zeros(size)
        row[indices] = coefficients
        rows.append(row)
        row_lower.append(lower_bound)
        row_upper.append(upper_bound)

    angles = 2 * np.pi * np.arange(DIRECTIONS) / DIRECTIONS
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    for i in range(n):
        choices = selected[i]
        constrain([*choices, used[i]], [*np.ones(len(choices)), -1], 0, 0)
        if i + 1 < n:
            # Continue exactly when the selected region does not contain the goal.
            onward = choices[~at_goal]
            constrain([*onward, used[i + 1]], [*np.ones(len(onward)), -1], 0, 0)
        for nx, ny in normals:
            constrain([*xy[i], *xy[i + 1], length[i]], [-nx, -ny, nx, ny, -1], 0)

        # Both endpoints lie in the selected region. With no selection they equal the goal.
        for side, face in enumerate(faces):
            goal_bound = face @ scenario.goal
            offsets = goal_bound - regions[:, side]
            for j in (i, i + 1):
                indices, weights = [*xy[j], *choices], [*face, *offsets]
                if 0 < j < n:
                    indices.append(used[j])
                    weights.append(CLEARANCE_EPS)
                constrain(indices, weights, goal_bound)

        if i + 1 < n:
            for region in np.flatnonzero(~at_goal & (upper[choices] > 0)):
                neighbors = selected[i + 1, adjacent[region]]
                constrain([choices[region], *neighbors], [1, *(-np.ones(len(neighbors)))], 0)

    # A revisit can be shortcut inside the region with no greater length and fewer segments.
    for visits in selected.T:
        constrain(visits, np.ones(n), 1)
    constrain([*length, length_bin], [*np.ones(n), -LENGTH_BIN], 0)
    cost = np.zeros(size)
    cost[length_bin] = MAX_SEGMENTS + 1
    cost[used] = 1  # Fewest segments within the best millimetre length bin.
    result = milp(
        cost, integrality=integer, bounds=Bounds(lower, upper),
        constraints=LinearConstraint(rows, row_lower, row_upper),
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
