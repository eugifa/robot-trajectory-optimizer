from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

ROBOT_RADIUS = 0.35
MARGIN = 0.20
BOUNDARY_ROUNDOFF = 1e-14  # Metres, for equality at a geometric boundary.
CIRCLE_TRACKING_RESERVE = 0.03  # Extra clearance for the reference, in metres.
Bounds = tuple[float, float, float, float]
_FACE_PAIRS = np.triu_indices(4, k=1)


@dataclass(frozen=True)
class Scenario:
    name: str
    start: tuple[float, float, float]
    goal: tuple[float, float]
    bounds: Bounds
    obstacles: tuple[tuple[float, float, float], ...]
    walls: tuple[Bounds, ...] = ()


def _wall_distances(points: NDArray[np.float64], wall: Bounds) -> NDArray[np.float64]:
    xmin, xmax, ymin, ymax = wall
    x, y = points[..., 0], points[..., 1]
    dx = np.maximum(xmin - x, x - xmax)
    dy = np.maximum(ymin - y, y - ymax)
    outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
    return outside + np.minimum(np.maximum(dx, dy), 0)


def obstacle_clearances(scenario: Scenario, positions: ArrayLike) -> NDArray[np.float64]:
    """Signed footprint clearance at each position, for circles then walls."""
    points = np.asarray(positions, dtype=float)
    circles = np.asarray(scenario.obstacles, dtype=float).reshape(-1, 3)
    offsets = points[:, None, :] - circles[None, :, :2]
    circle_distances = np.linalg.norm(offsets, axis=-1) - circles[:, 2]
    wall_distances = [_wall_distances(points, wall) for wall in scenario.walls]
    return np.column_stack((circle_distances, *wall_distances)) - ROBOT_RADIUS


def _segment_wall_distances(starts, ends, segments, wall):
    xmin, xmax, ymin, ymax = wall
    corners = np.array(((xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax)))
    lengths_sq = np.einsum("nd,nd->n", segments, segments)[:, None]
    projections = np.einsum("ncd,nd->nc", corners - starts[:, None, :], segments)
    corner_projections = np.divide(
        projections, lengths_sq, out=np.zeros_like(projections), where=lengths_sq > 0
    )

    # Inside, signed distance is the largest of four affine face gaps. Its minimum
    # occurs at an endpoint or where two face gaps coincide.
    x, y = starts.T
    gaps = np.column_stack((xmin - x, x - xmax, ymin - y, y - ymax))
    dx, dy = segments.T
    gap_changes = np.column_stack((-dx, dx, -dy, dy))
    left, right = _FACE_PAIRS
    differences = gaps[:, left] - gaps[:, right]
    changes = gap_changes[:, left] - gap_changes[:, right]
    face_bisectors = np.divide(
        -differences, changes, out=np.zeros_like(changes), where=changes != 0
    )

    fractions = np.clip(np.column_stack((corner_projections, face_bisectors)), 0, 1)
    candidates = starts[:, None, :] + fractions[..., None] * segments[:, None, :]
    candidates = np.concatenate((starts[:, None, :], ends[:, None, :], candidates), axis=1)
    return _wall_distances(candidates, wall).min(axis=1)


def safety_margins(scenario: Scenario, positions: ArrayLike) -> NDArray[np.float64]:
    """Clearance above the required margin for circles, walls, xmin, xmax, ymin, ymax."""
    points = np.asarray(positions, dtype=float)
    return swept_clearances(scenario, points, np.diff(points, axis=0)) - MARGIN


def swept_clearances(
    scenario: Scenario, points: NDArray[np.float64], segments: NDArray[np.float64]
) -> NDArray[np.float64]:
    if not len(segments):
        return segment_clearances(scenario, points, points)[0]
    return segment_clearances(scenario, points[:-1], points[1:]).min(axis=0)


def segment_clearances(
    scenario: Scenario, starts: NDArray[np.float64], ends: NDArray[np.float64]
) -> NDArray[np.float64]:
    """One row per straight segment, with signed footprint clearance to each boundary."""
    xmin, xmax, ymin, ymax = scenario.bounds
    low_x, low_y = np.minimum(starts, ends).T
    high_x, high_y = np.maximum(starts, ends).T
    edge_clearances = (low_x - xmin, xmax - high_x, low_y - ymin, ymax - high_y)
    segments = ends - starts
    wall_clearances = [_segment_wall_distances(starts, ends, segments, wall) for wall in scenario.walls]

    circles = np.asarray(scenario.obstacles, dtype=float).reshape(-1, 3)
    offsets = circles[None, :, :2] - starts[:, None, :]
    if len(circles):
        length_squared = np.einsum("nd,nd->n", segments, segments)[:, None]
        projections = np.einsum("nod,nd->no", offsets, segments)
        fractions = np.divide(
            projections, length_squared, out=np.zeros_like(projections), where=length_squared > 0.0
        )
        offsets -= np.clip(fractions, 0.0, 1.0)[:, :, None] * segments[:, None, :]

    center_distances = np.hypot(offsets[:, :, 0], offsets[:, :, 1])
    circle_clearances = center_distances - circles[:, 2]
    return np.column_stack((circle_clearances, *wall_clearances, *edge_clearances)) - ROBOT_RADIUS
