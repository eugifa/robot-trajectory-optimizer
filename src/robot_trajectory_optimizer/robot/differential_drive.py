from math import ceil, cos, pi, sin, sqrt

import numpy as np

MASS = 25.0
YAW_INERTIA = 1.53
TRACK_WIDTH = 0.6
WHEEL_RADIUS = 0.05
TORQUE_LIMIT = 6.5
_GAUSS_NODES = ((-sqrt(3 / 5), 5 / 9), (0.0, 8 / 9), (sqrt(3 / 5), 5 / 9))

State = tuple[float, float, float, float, float]


def chord_error_bounds(states, times):
    """Bound the distance from each held-torque arc to its straight chord, in metres."""
    right, left = states[:, 3:5].T
    speed = WHEEL_RADIUS * (right + left) / 2
    yaw_rate = WHEEL_RADIUS * (right - left) / TRACK_WIDTH
    dt = np.diff(times)
    # Speed and yaw rate are linear over a step. Position interpolation error is
    # bounded by dt²/8 times the maximum norm of its second derivative.
    peak_speed = np.maximum(abs(speed[:-1]), abs(speed[1:]))
    peak_yaw = np.maximum(abs(yaw_rate[:-1]), abs(yaw_rate[1:]))
    acceleration = np.diff(speed) / dt
    error = dt**2 / 8 * np.hypot(acceleration, peak_speed * peak_yaw)
    # Without a reversal, compare points at the same fraction of arc length.
    # The deviation is at most (arc length / 4) times the spread of unit tangents.
    no_reversal = speed[:-1] * speed[1:] >= 0
    turning_error = dt**2 / 4 * peak_speed * peak_yaw
    return np.where(no_reversal, np.minimum(error, turning_error), error)


def body_accelerations(torques: tuple[float, float]) -> tuple[float, float]:
    right, left = torques
    forward_force = (right + left) / WHEEL_RADIUS
    yaw_torque = (TRACK_WIDTH / 2.0) * (right - left) / WHEEL_RADIUS
    return forward_force / MASS, yaw_torque / YAW_INERTIA


def advance(state: State, torques: tuple[float, float], step_time: float) -> State:
    """Advance the pose and right/left wheel speeds by one integration step."""
    x, y, heading, right_speed, left_speed = state
    half_track = TRACK_WIDTH / 2.0
    speed = WHEEL_RADIUS * (right_speed + left_speed) / 2.0
    yaw_rate = WHEEL_RADIUS * (right_speed - left_speed) / TRACK_WIDTH
    acceleration, yaw_acceleration = body_accelerations(torques)
    final_yaw_rate = yaw_rate + step_time * yaw_acceleration

    # Held torque gives linear speed and quadratic heading. Integrate their XY projection.
    turn_bound = step_time * max(abs(yaw_rate), abs(final_yaw_rate))
    panels = max(1, ceil(turn_bound / (pi / 2)))
    half_step = step_time / (2 * panels)
    for panel in range(panels):
        for node, weight in _GAUSS_NODES:
            t = half_step * (2 * panel + 1 + node)
            angle = heading + t * (yaw_rate + 0.5 * yaw_acceleration * t)
            travel = weight * half_step * (speed + acceleration * t)
            x += travel * cos(angle)
            y += travel * sin(angle)

    heading += 0.5 * step_time * (yaw_rate + final_yaw_rate)
    speed += step_time * acceleration
    yaw_rate = final_yaw_rate
    right_speed = (speed + half_track * yaw_rate) / WHEEL_RADIUS
    left_speed = (speed - half_track * yaw_rate) / WHEEL_RADIUS
    return x, y, heading, right_speed, left_speed
