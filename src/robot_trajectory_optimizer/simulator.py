import json
from importlib.resources import files
from pathlib import Path

from .geometry import DWELL, GOAL_TOLERANCE, MARGIN, ROBOT_RADIUS, WHEEL_TOLERANCE, Scenario
from .planner import Candidate, Plan


def _candidate_data(candidate: Candidate) -> dict[str, object]:
    assessment = candidate.assessment
    return {
        "waypoints": candidate.waypoints.tolist(),
        "states": candidate.rollout.states.tolist(),
        "times": candidate.rollout.times.tolist(),
        "feasible": bool(assessment.feasible),
        "reason": assessment.reason,
        "clearance": float(assessment.clearance),
        "distance": float(assessment.distance),
        "goal_error": float(assessment.goal_error),
        "wheel_speed": float(assessment.wheel_speed),
        "objective": float(candidate.objective),
    }


def write_simulator(path: Path, scenario: Scenario, plan: Plan, seed: int) -> None:
    data = {
        "name": scenario.name,
        "bounds": scenario.bounds,
        "start": scenario.start,
        "goal": scenario.goal,
        "obstacles": scenario.obstacles,
        "robot_radius": ROBOT_RADIUS,
        "margin": MARGIN,
        "dwell": DWELL,
        "goal_tolerance": GOAL_TOLERANCE,
        "wheel_tolerance": WHEEL_TOLERANCE,
        "seed": seed,
        "solver_success": bool(plan.solver_success),
        "solver_message": plan.solver_message,
        "candidates": [
            _candidate_data(candidate)
            for candidate in (plan.initial, *plan.iterations, plan.final)
        ],
    }
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = files(__package__).joinpath("simulator.html").read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("<!-- RUN_DATA -->", payload), encoding="utf-8")
