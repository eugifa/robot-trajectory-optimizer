from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..planning.feasibility import terminal_dwell
from ..robot.differential_drive import advance
from ..robot.waypoint_follower import wheel_torques


@dataclass(frozen=True)
class Rollout:
    """States contain x, y, yaw, and right and left wheel speeds.

    Time is in seconds, position in meters, angles in radians, and torque in newton-meters.
    """

    states: NDArray[np.float64]
    times: NDArray[np.float64]
    torques: NDArray[np.float64]


def rollout(
    waypoints: ArrayLike,
    start: tuple[float, float, float],
    *,
    goal: tuple[float, float] | None = None,
    duration: float = 20.0,
    dt: float = 0.05,
    wrap_heading_error: bool = True,
) -> Rollout:
    """Follow the waypoints until the robot settles at the goal or reaches the time limit."""
    targets = np.asarray(waypoints, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 2 or not len(targets):
        raise ValueError("Waypoints must be a nonempty sequence of XY pairs.")
    if not np.isfinite(targets).all() or len(start) != 3 or not all(map(isfinite, start)):
        raise ValueError("Waypoints and the starting pose must be finite.")
    if not isfinite(duration) or not isfinite(dt) or min(duration, dt) <= 0.0:
        raise ValueError("Duration and time step must be positive and finite.")

    gx, gy = targets[-1] if goal is None else goal
    if not (isfinite(gx) and isfinite(gy)):
        raise ValueError("The goal coordinates must be finite.")

    whole_steps = round(duration / dt)
    if whole_steps > 0 and isclose(whole_steps * dt, duration, rel_tol=1e-14):
        step_count = whole_steps
        last_step = dt
    else:
        step_count = int(duration / dt) + 1
        last_step = duration - (step_count - 1) * dt
    times = np.arange(step_count + 1, dtype=float) * dt
    times[-1] = duration

    states = np.empty((len(times), 5), dtype=float)
    torques = np.empty((step_count, 2), dtype=float)
    state = (*start, 0.0, 0.0)
    states[0] = state

    points = targets.tolist()
    target_index = 0
    command = (0.0, 0.0)
    for step in range(step_count):
        step_time = last_step if step == step_count - 1 else dt
        target_index, command = wheel_torques(state, points, target_index, wrap_heading_error=wrap_heading_error,
                                              previous_torques=command, dt=step_time)
        torques[step] = command
        state = advance(state, command, step_time)
        states[step + 1] = state
        end = step + 2
        if terminal_dwell(times[:end], states[:end], (gx, gy)).failure is None:
            return Rollout(states[:end], times[:end], torques[:end - 1])

    return Rollout(states=states, times=times, torques=torques)
