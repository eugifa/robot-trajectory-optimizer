"""Convex regions in which a straight waypoint segment clears every obstacle."""

import numpy as np

from .geometry import BOUNDARY_ROUNDOFF, CIRCLE_TRACKING_RESERVE, MARGIN, ROBOT_RADIUS, Bounds, Scenario

_AXES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=float)
_DIAGONALS = np.array([[-1, -1], [1, 1], [-1, 1], [1, -1]]) / np.sqrt(2)
_ROUNDOFF = 1e-10


def _clip(vertices, normal, limit):
    """Clip an ordered polygon to the half-plane normal · point <= limit."""
    distances = vertices @ normal - limit
    distances[np.abs(distances) < _ROUNDOFF] = 0
    inside = distances <= 0
    if inside.all():
        return vertices
    if not inside.any():
        return None

    clipped = []
    for i, point in enumerate(vertices):
        if inside[i - 1] != inside[i]:
            fraction = distances[i - 1] / (distances[i - 1] - distances[i])
            clipped.append(vertices[i - 1] + fraction * (point - vertices[i - 1]))
        if inside[i]:
            clipped.append(point)
    return np.array(clipped)


def free_regions(scenario: Scenario, bounds: Bounds, wall_reserve: float):
    """Return shared unit normals and one vector of upper bounds per region."""
    normals = np.vstack((_AXES, _DIAGONALS)) if scenario.obstacles else _AXES
    pad = ROBOT_RADIUS + MARGIN + wall_reserve
    # Each entry lists the exterior half-planes of one forbidden polygon.
    obstacles = [np.array([-right - pad, left - pad, -top - pad, bottom - pad])
                 for left, right, bottom, top in scenario.walls]
    for x, y, radius in scenario.obstacles:
        clearance_radius = radius + ROBOT_RADIUS + MARGIN + CIRCLE_TRACKING_RESERVE
        obstacles.append(normals @ [x, y] - clearance_radius)

    left, right, bottom, top = bounds
    corners = np.array([[left, bottom], [right, bottom], [right, top], [left, top]])
    map_limits = (corners @ normals.T).max(axis=0)
    endpoints = np.array([scenario.start[:2], scenario.goal])
    projections = endpoints @ normals.T
    for limits in obstacles:
        outside = projections[:, :len(limits)] <= limits + BOUNDARY_ROUNDOFF
        if not outside.any(axis=1).all():
            return normals, np.empty((0, len(normals)))
    direct = projections.max(axis=0)
    if all((direct[:len(limits)] <= limits + _ROUNDOFF).any() for limits in obstacles):
        # The direct segment attains the length lower bound with one segment.
        return normals, direct[None, :]

    regions = [(corners, map_limits)]
    for limits in obstacles:
        candidates = []
        for vertices, support in regions:
            if (support[:len(limits)] <= limits + _ROUNDOFF).any():
                candidates.append((vertices, support))
                continue
            for normal, limit in zip(normals, limits):
                piece = _clip(vertices, normal, limit)
                if piece is not None:
                    candidates.append((piece, (piece @ normals.T).max(axis=0)))

        # A containing region permits every segment of its subsets.
        regions = []
        for piece, support in sorted(candidates, key=lambda p: p[1].sum(), reverse=True):
            if not any((support <= other + _ROUNDOFF).all() for _, other in regions):
                regions.append((piece, support))
    return normals, np.array([support for _, support in regions]).reshape(-1, len(normals))
