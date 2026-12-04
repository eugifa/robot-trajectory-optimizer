from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .vehicle import Rollout

ROBOT_RADIUS = 0.35
MARGIN = 0.20
GOAL_TOLERANCE = 0.10
WHEEL_TOLERANCE = 0.10
DWELL = 0.5


@dataclass(frozen=True)
class Scenario:
    name: str
    start: tuple[float, float, float]
    goal: tuple[float, float]
    bounds: tuple[float, float, float, float]
    obstacles: tuple[tuple[float, float, float], ...]
    seed_points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Assessment:
    feasible: bool
    distance: float
    clearance: float
    goal_error: float
    wheel_speed: float
    reason: str
    margins: NDArray[np.float64]


def safety_margins(scenario: Scenario, positions: ArrayLike) -> NDArray[np.float64]:
    """Clearance above the required margin, in obstacle order then xmin, xmax, ymin, ymax."""
    points = np.asarray(positions, dtype=float)
    return _swept_clearances(scenario, points, np.diff(points, axis=0)) - MARGIN


def assess(scenario: Scenario, rollout: Rollout) -> Assessment:
    positions = rollout.states[:, :2]
    segments = np.diff(positions, axis=0)
    clearances = _swept_clearances(scenario, positions, segments)
    dwell_start = rollout.times[-1] - DWELL
    first_sample = int(np.searchsorted(rollout.times, dwell_start))
    dwell_states = rollout.states[first_sample:]
    if first_sample and rollout.times[first_sample] > dwell_start:
        before = rollout.times[first_sample - 1]
        after = rollout.times[first_sample]
        first_state = rollout.states[first_sample - 1]
        boundary_state = first_state + (dwell_states[0] - first_state) * (
            (dwell_start - before) / (after - before)
        )
        dwell_states = np.vstack((boundary_state, dwell_states))

    goal_offsets = dwell_states[:, :2] - scenario.goal
    goal_error = float(np.max(np.hypot(goal_offsets[:, 0], goal_offsets[:, 1])))
    wheel_speed = float(np.max(np.abs(dwell_states[:, 3:5])))
    clearance = float(np.min(clearances))
    margins = np.append(
        clearances - MARGIN, [GOAL_TOLERANCE - goal_error, WHEEL_TOLERANCE - wheel_speed]
    )
    reason = "feasible"
    if not np.isfinite(margins).all():
        reason = "rollout produced nonfinite values"
    elif dwell_start < rollout.times[0]:
        reason = "rollout is shorter than the terminal dwell"
    elif clearance < MARGIN:
        reason = "swept clearance below the required margin"
    elif goal_error > GOAL_TOLERANCE:
        reason = "goal tolerance exceeded during terminal dwell"
    elif wheel_speed > WHEEL_TOLERANCE:
        reason = "wheel speed tolerance exceeded during terminal dwell"

    return Assessment(
        feasible=reason == "feasible",
        distance=float(np.sum(np.hypot(segments[:, 0], segments[:, 1]))),
        clearance=clearance,
        goal_error=goal_error,
        wheel_speed=wheel_speed,
        reason=reason,
        margins=margins,
    )


def _swept_clearances(
    scenario: Scenario, points: NDArray[np.float64], segments: NDArray[np.float64]
) -> NDArray[np.float64]:
    xmin, xmax, ymin, ymax = scenario.bounds
    low_x, low_y = points.min(axis=0)
    high_x, high_y = points.max(axis=0)
    edge_clearances = (low_x - xmin, xmax - high_x, low_y - ymin, ymax - high_y)
    if not scenario.obstacles:
        return np.asarray(edge_clearances) - ROBOT_RADIUS

    obstacles = np.asarray(scenario.obstacles)
    starts = points[:-1] if len(segments) else points
    offsets = obstacles[None, :, :2] - starts[:, None, :]
    if len(segments):
        length_squared = np.einsum("nd,nd->n", segments, segments)[:, None]
        projections = np.einsum("nod,nd->no", offsets, segments)
        fractions = np.divide(
            projections, length_squared, out=np.zeros_like(projections), where=length_squared > 0.0
        )
        offsets -= np.clip(fractions, 0.0, 1.0)[:, :, None] * segments[:, None, :]

    center_distances = np.hypot(offsets[:, :, 0], offsets[:, :, 1]).min(axis=0)
    obstacle_clearances = center_distances - obstacles[:, 2]
    return np.append(obstacle_clearances, edge_clearances) - ROBOT_RADIUS
