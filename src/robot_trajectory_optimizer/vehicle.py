from dataclasses import dataclass
from math import atan2, cos, hypot, isclose, isfinite, remainder, sin, tau

import numpy as np
from numpy.typing import ArrayLike, NDArray

MASS = 25.0
YAW_INERTIA = 1.53
TRACK_WIDTH = 0.6
WHEEL_RADIUS = 0.05
WAYPOINT_RADIUS = 0.6
LINEAR_GAIN = 0.9
YAW_GAIN = 10.5
YAW_DISTANCE_SCALE = 0.01
WHEEL_GAIN = 2.5
TORQUE_LIMIT = 6.5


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
    duration: float = 20.0,
    dt: float = 0.05,
    wrap_heading_error: bool = True,
) -> Rollout:
    """Drive toward the XY waypoints from a stationary starting pose."""
    targets = np.asarray(waypoints, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 2 or not len(targets):
        raise ValueError("Waypoints must be a nonempty sequence of XY pairs.")
    if not np.isfinite(targets).all() or len(start) != 3 or not all(map(isfinite, start)):
        raise ValueError("Waypoints and the starting pose must be finite.")
    if not isfinite(duration) or not isfinite(dt) or min(duration, dt) <= 0.0:
        raise ValueError("Duration and time step must be positive and finite.")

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
    x, y, heading = start
    right_speed = left_speed = 0.0
    states[0] = (x, y, heading, right_speed, left_speed)

    points = targets.tolist()
    target_index = 0
    target_x, target_y = points[target_index]
    half_track = TRACK_WIDTH / 2.0
    for step in range(step_count):
        dx, dy = target_x - x, target_y - y
        distance = hypot(dx, dy)
        if distance <= WAYPOINT_RADIUS and target_index + 1 < len(points):
            target_index += 1
            target_x, target_y = points[target_index]
            dx, dy = target_x - x, target_y - y
            distance = hypot(dx, dy)

        heading_error = atan2(dy, dx) - heading
        if wrap_heading_error:
            heading_error = remainder(heading_error, tau)
        target_speed = LINEAR_GAIN * distance
        target_yaw_rate = YAW_GAIN * distance / (distance + YAW_DISTANCE_SCALE) * heading_error
        target_turn_speed = half_track * target_yaw_rate
        right_torque = WHEEL_GAIN * (target_speed + target_turn_speed - WHEEL_RADIUS * right_speed)
        left_torque = WHEEL_GAIN * (target_speed - target_turn_speed - WHEEL_RADIUS * left_speed)
        right_torque = min(TORQUE_LIMIT, max(-TORQUE_LIMIT, right_torque))
        left_torque = min(TORQUE_LIMIT, max(-TORQUE_LIMIT, left_torque))
        torques[step] = (right_torque, left_torque)

        step_time = last_step if step == step_count - 1 else dt
        forward_force = (right_torque + left_torque) / WHEEL_RADIUS
        yaw_torque = half_track * (right_torque - left_torque) / WHEEL_RADIUS
        speed = WHEEL_RADIUS * (right_speed + left_speed) / 2.0
        yaw_rate = WHEEL_RADIUS * (right_speed - left_speed) / TRACK_WIDTH
        speed += step_time * forward_force / MASS
        yaw_rate += step_time * yaw_torque / YAW_INERTIA

        angle_change = step_time * yaw_rate
        midpoint_heading = heading + angle_change / 2.0
        travel = step_time * speed
        x += travel * cos(midpoint_heading)
        y += travel * sin(midpoint_heading)
        heading += angle_change
        right_speed = (speed + half_track * yaw_rate) / WHEEL_RADIUS
        left_speed = (speed - half_track * yaw_rate) / WHEEL_RADIUS
        states[step + 1] = (x, y, heading, right_speed, left_speed)

    return Rollout(states=states, times=times, torques=torques)
