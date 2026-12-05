from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .geometry import MARGIN, Scenario, swept_clearances

if TYPE_CHECKING:
    from ..simulator.runner import Rollout

GOAL_TOLERANCE = 0.10
WHEEL_TOLERANCE = 0.10
DWELL = 0.5


@dataclass(frozen=True)
class Assessment:
    feasible: bool
    distance: float
    clearance: float
    goal_error: float
    wheel_speed: float
    reason: str
    margins: NDArray[np.float64]


@dataclass(frozen=True)
class TerminalDwell:
    full_window: bool
    goal_error: float
    wheel_speed: float

    @property
    def failure(self) -> str | None:
        if not self.full_window:
            return "rollout is shorter than the terminal dwell"
        if not self.goal_error <= GOAL_TOLERANCE:
            return "goal tolerance exceeded during terminal dwell"
        if not self.wheel_speed <= WHEEL_TOLERANCE:
            return "wheel speed tolerance exceeded during terminal dwell"
        return None


def terminal_dwell(times: NDArray[np.float64], states: NDArray[np.float64],
                   goal: tuple[float, float]) -> TerminalDwell:
    """Evaluate the last half-second, including the interpolated start of the window."""
    dwell_start = times[-1] - DWELL
    first_sample = int(np.searchsorted(times, dwell_start))
    dwell_states = states[first_sample:]
    if first_sample and times[first_sample] > dwell_start:
        before = times[first_sample - 1]
        after = times[first_sample]
        first_state = states[first_sample - 1]
        boundary_state = first_state + (dwell_states[0] - first_state) * (
            (dwell_start - before) / (after - before)
        )
        dwell_states = np.vstack((boundary_state, dwell_states))

    goal_offsets = dwell_states[:, :2] - goal
    goal_error = float(np.max(np.hypot(goal_offsets[:, 0], goal_offsets[:, 1])))
    wheel_speed = float(np.max(np.abs(dwell_states[:, 3:5])))
    return TerminalDwell(dwell_start >= times[0], goal_error, wheel_speed)


def assess(scenario: Scenario, rollout: Rollout) -> Assessment:
    positions = rollout.states[:, :2]
    segments = np.diff(positions, axis=0)
    clearances = swept_clearances(scenario, positions, segments)
    dwell = terminal_dwell(rollout.times, rollout.states, scenario.goal)
    clearance = float(np.min(clearances))
    margins = np.append(
        clearances - MARGIN, [GOAL_TOLERANCE - dwell.goal_error, WHEEL_TOLERANCE - dwell.wheel_speed]
    )
    reason = dwell.failure or "feasible"
    if not np.isfinite(margins).all():
        reason = "rollout produced nonfinite values"
    elif clearance < MARGIN:
        reason = "swept clearance below the required margin"

    return Assessment(
        feasible=reason == "feasible",
        distance=float(np.sum(np.hypot(segments[:, 0], segments[:, 1]))),
        clearance=clearance,
        goal_error=dwell.goal_error,
        wheel_speed=dwell.wheel_speed,
        reason=reason,
        margins=margins,
    )
