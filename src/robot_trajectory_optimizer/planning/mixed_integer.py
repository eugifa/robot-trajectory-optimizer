"""Choose differential-drive reference waypoints with a mixed-integer linear program.

Coordinates are continuous. Active segments must share an exterior half-plane
with respect to each padded rectangle: both endpoints stay on the same safe side.
The length model uses the largest of 32 directional projections per segment.
Within the best millimetre bin of total modelled length, prefer fewer segments.
"""

from itertools import count, islice
from math import prod
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .geometry import Bounds as Rectangle
from .geometry import MARGIN, ROBOT_RADIUS, Scenario
from .plan import Plan

MAX_SEGMENTS = 6
DIRECTIONS = 32
LENGTH_BIN = 0.001
CLEARANCE_EPS = 0.0001  # 0.1 mm of room for the solver's feasibility tolerance.


def _separated(first: Rectangle, second: Rectangle) -> bool:
    return (first[1] <= second[0] or first[0] >= second[1] or
            first[3] <= second[2] or first[2] >= second[3])


def _free_rectangles(bounds: Rectangle, obstacles: list[Rectangle]) -> list[Rectangle]:
    """Intersect the map with one exterior half-plane of each obstacle."""
    rectangles = [bounds]
    for obstacle in obstacles:
        left, right, bottom, top = obstacle
        pieces = set()
        for rect in rectangles:
            if _separated(rect, obstacle):
                pieces.add(rect)
                continue
            xmin, xmax, ymin, ymax = rect
            if xmin <= left:
                pieces.add((xmin, left, ymin, ymax))
            if right <= xmax:
                pieces.add((right, xmax, ymin, ymax))
            if ymin <= bottom:
                pieces.add((xmin, xmax, ymin, bottom))
            if top <= ymax:
                pieces.add((xmin, xmax, top, ymax))

        # A containing rectangle permits every segment of its subsets.
        rectangles = [
            rect for rect in sorted(pieces)
            if not any(other != rect and other[0] <= rect[0] and rect[1] <= other[1]
                       and other[2] <= rect[2] and rect[3] <= other[3] for other in pieces)
        ]
    return rectangles


def solve(scenario: Scenario, wall_reserve: float = 0.0) -> Plan:
    """Choose active segments and continuous waypoint coordinates in a single MILP."""
    if not np.isfinite(wall_reserve) or wall_reserve < 0:
        raise ValueError("Wall reserve must be finite and nonnegative.")
    started = perf_counter()
    inset = ROBOT_RADIUS + MARGIN
    xmin, xmax, ymin, ymax = scenario.bounds
    bounds = (xmin + inset, xmax - inset, ymin + inset, ymax - inset)
    if any(not (bounds[0] <= x <= bounds[1] and bounds[2] <= y <= bounds[3])
           for x, y in (scenario.start[:2], scenario.goal)):
        return Plan(None, "Endpoints outside the inset map", perf_counter() - started)

    pad = inset + wall_reserve
    boxes = [(l - pad, r + pad, b - pad, t + pad) for l, r, b, t in scenario.walls]
    for x, y, radius in scenario.obstacles:
        boxes.append((x - radius - inset, x + radius + inset, y - radius - inset, y + radius + inset))
    xlo, xhi = sorted((scenario.start[0], scenario.goal[0]))
    ylo, yhi = sorted((scenario.start[1], scenario.goal[1]))
    direct = (xlo, xhi, ylo, yhi)
    # A clear direct segment attains the length lower bound with one segment.
    rectangles = np.asarray([direct] if all(_separated(direct, box) for box in boxes)
                            else _free_rectangles(bounds, boxes))
    if not len(rectangles):
        return Plan(None, "Infeasible", perf_counter() - started)

    n = min(MAX_SEGMENTS, len(rectangles))
    next_index = count()

    def variables(*shape):
        return np.fromiter(islice(next_index, prod(shape)), dtype=int).reshape(shape)

    xy = variables(n + 1, 2)
    length = variables(n)
    used = variables(n)
    selected = variables(n, len(rectangles))
    length_bin = next(next_index)
    size = length_bin + 1
    lower, upper = np.zeros(size), np.full(size, np.inf)
    integer = np.zeros(size, dtype=int)
    integer[used] = integer[selected] = integer[length_bin] = 1
    upper[used] = upper[selected] = 1
    lower[used[0]] = 1

    left, right, bottom, top = rectangles.T

    def contains(x, y):
        return (left <= x) & (x <= right) & (bottom <= y) & (y <= top)

    at_start = contains(*scenario.start[:2])
    at_goal = contains(*scenario.goal)
    if not at_start.any() or not at_goal.any():
        return Plan(None, "Infeasible", perf_counter() - started)
    # A route that enters a start rectangle later could have started there directly.
    upper[selected[0, ~at_start]] = 0
    upper[selected[1:, at_start]] = 0
    upper[selected[-1, ~at_goal]] = 0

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
            # Continue exactly when the selected rectangle does not contain the goal.
            onward = choices[~at_goal]
            constrain([*onward, used[i + 1]], [*np.ones(len(onward)), -1], 0, 0)
        for nx, ny in normals:
            constrain([*xy[i], *xy[i + 1], length[i]], [-nx, -ny, nx, ny, -1], 0)

        # Both endpoints lie in the selected rectangle. With no selection they equal the goal.
        for side, (axis, sign) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1))):
            goal_bound = sign * scenario.goal[axis]
            offsets = goal_bound - sign * rectangles[:, side]
            for j in (i, i + 1):
                indices, weights = [xy[j, axis], *choices], [sign, *offsets]
                if 0 < j < n:
                    indices.append(used[j])
                    weights.append(CLEARANCE_EPS)
                constrain(indices, weights, goal_bound)

    # A revisit can be shortcut inside the rectangle with no greater length and fewer segments.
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
