import json
from importlib.resources import files
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ...planning.geometry import CIRCLE_TRACKING_RESERVE, MARGIN, ROBOT_RADIUS, Scenario
from ...planning.evaluation import Attempt
from .figures import telemetry_signals, telemetry_svg


def _solution_data(solution: Attempt, scenario: Scenario) -> dict[str, object]:
    record = {"name": solution.name, "planning_seconds": solution.planning_seconds, "status": solution.status}
    candidate = solution.drive
    if candidate is None:
        return {**record, "drive": None}
    motion = candidate.rollout
    states, times = motion.states, motion.times
    assessment = candidate.assessment
    signals = telemetry_signals(states, times, scenario.goal)
    return {
        **record,
        "drive": {
            "waypoints": candidate.waypoints.tolist(),
            "states": states.tolist(),
            "times": times.tolist(),
            "feasible": bool(assessment.feasible),
            "reason": assessment.reason,
            "clearance": float(assessment.clearance),
            "distance": float(assessment.distance) if assessment.feasible else None,
            "goal_error": float(assessment.goal_error),
            "wheel_speed": float(assessment.wheel_speed),
            "completion": float(times[-1]) if assessment.feasible else None,
            "telemetry": [values.tolist() for values in signals],
            "figure": telemetry_svg(states, times, scenario.goal),
        },
    }


def write_simulator(path: Path, scenario: Scenario, seed: int, solutions: tuple[Attempt, ...],
                    *, wall_reserve: float, direct_xy: NDArray[np.float64]) -> None:
    data = {
        "name": scenario.name,
        "bounds": scenario.bounds,
        "start": scenario.start,
        "goal": scenario.goal,
        "obstacles": scenario.obstacles,
        "walls": scenario.walls,
        "robot_radius": ROBOT_RADIUS,
        "margin": MARGIN,
        "seed": seed,
        "wall_reserve": wall_reserve,
        "circle_tracking_reserve": CIRCLE_TRACKING_RESERVE,
        "direct_xy": direct_xy.tolist(),
        "solutions": [_solution_data(solution, scenario) for solution in solutions],
    }
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    resources = files(__package__)
    template = resources.joinpath("simulator.html").read_text(encoding="utf-8")
    script = resources.joinpath("simulator.js").read_text(encoding="utf-8")
    page = template.replace("/* SIMULATOR */", script).replace("<!-- RUN_DATA -->", payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
