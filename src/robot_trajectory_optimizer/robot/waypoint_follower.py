from math import atan2, hypot, radians, remainder, sqrt, tau

from .differential_drive import (
    MASS, TORQUE_LIMIT, TRACK_WIDTH, WHEEL_RADIUS, YAW_INERTIA, State, body_accelerations,
)

WAYPOINT_RADIUS = 0.10
GOAL_BRAKE_RADIUS = 0.02
CRUISE_SPEED = 1.8  # m/s
MAX_YAW_RATE = 2.5  # rad/s
DRIVE_ANGLE = radians(15)
POSITION_GAIN = 2.0  # (m/s)/m
HEADING_GAIN = 3.0  # (rad/s)/rad
MAX_ACCELERATION = 2.4  # m/s²
MAX_YAW_ACCELERATION = 9.0  # rad/s²
MAX_JERK = 15.0  # m/s³
MAX_YAW_JERK = 60.0  # rad/s³


def _next_acceleration(speed_error: float, previous: float, dt: float,
                       max_acceleration: float, max_jerk: float) -> float:
    # Holding acceleration a for dt, then easing it to zero, changes speed by
    # |a| dt + a² / (2 j). Reserve that much speed error to brake the acceleration.
    target = 2.0 * speed_error / (dt + sqrt(dt * dt + 2.0 * abs(speed_error) / max_jerk))
    target = max(-max_acceleration, min(max_acceleration, target))
    change = max_jerk * dt
    return previous + max(-change, min(change, target - previous))


def wheel_torques(
    state: State, points: list[list[float]], target_index: int, *, wrap_heading_error: bool,
    previous_torques: tuple[float, float] = (0.0, 0.0), dt: float = 0.05,
) -> tuple[int, tuple[float, float]]:
    x, y, heading, right_speed, left_speed = state
    target_x, target_y = points[target_index]
    dx, dy = target_x - x, target_y - y
    distance = hypot(dx, dy)
    if distance <= WAYPOINT_RADIUS and target_index + 1 < len(points):
        target_index += 1
        target_x, target_y = points[target_index]
        dx, dy = target_x - x, target_y - y
        distance = hypot(dx, dy)

    target_speed = target_yaw_rate = 0.0
    if target_index < len(points) - 1 or distance > GOAL_BRAKE_RADIUS:
        heading_error = atan2(dy, dx) - heading
        if wrap_heading_error:
            heading_error = remainder(heading_error, tau)
        alignment = max(0.0, 1.0 - (heading_error / DRIVE_ANGLE)**2)
        target_speed = min(CRUISE_SPEED, POSITION_GAIN * distance) * alignment**2
        target_yaw_rate = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, HEADING_GAIN * heading_error))

    speed = WHEEL_RADIUS * (right_speed + left_speed) / 2.0
    yaw_rate = WHEEL_RADIUS * (right_speed - left_speed) / TRACK_WIDTH
    last_acceleration, last_yaw_acceleration = body_accelerations(previous_torques)
    acceleration = _next_acceleration(target_speed - speed, last_acceleration, dt, MAX_ACCELERATION, MAX_JERK)
    yaw_acceleration = _next_acceleration(target_yaw_rate - yaw_rate, last_yaw_acceleration, dt,
                                          MAX_YAW_ACCELERATION, MAX_YAW_JERK)
    forward_torque = WHEEL_RADIUS * MASS * acceleration / 2.0
    turn_torque = WHEEL_RADIUS * YAW_INERTIA * yaw_acceleration / TRACK_WIDTH
    right, left = forward_torque + turn_torque, forward_torque - turn_torque
    scale = max(1.0, abs(right) / TORQUE_LIMIT, abs(left) / TORQUE_LIMIT)
    return target_index, (right / scale, left / scale)
