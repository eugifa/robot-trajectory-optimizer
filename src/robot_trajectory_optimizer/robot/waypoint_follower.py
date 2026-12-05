from math import atan2, cos, hypot, remainder, tau

from .differential_drive import State, TORQUE_LIMIT, TRACK_WIDTH, WHEEL_RADIUS

WAYPOINT_RADIUS = 0.10
LINEAR_GAIN = 0.9
YAW_GAIN = 10.5
YAW_DISTANCE_SCALE = 0.01
WHEEL_GAIN = 2.5


def wheel_torques(
    state: State, points: list[list[float]], target_index: int, *, wrap_heading_error: bool
) -> tuple[int, tuple[float, float]]:
    x, y, heading, right_speed, left_speed = state
    target_x, target_y = points[target_index]
    half_track = TRACK_WIDTH / 2.0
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
    target_speed = LINEAR_GAIN * distance * max(0.0, cos(heading_error))
    target_yaw_rate = YAW_GAIN * distance / (distance + YAW_DISTANCE_SCALE) * heading_error
    target_turn_speed = half_track * target_yaw_rate
    right_torque = WHEEL_GAIN * (target_speed + target_turn_speed - WHEEL_RADIUS * right_speed)
    left_torque = WHEEL_GAIN * (target_speed - target_turn_speed - WHEEL_RADIUS * left_speed)
    right_torque = min(TORQUE_LIMIT, max(-TORQUE_LIMIT, right_torque))
    left_torque = min(TORQUE_LIMIT, max(-TORQUE_LIMIT, left_torque))
    return target_index, (right_torque, left_torque)
