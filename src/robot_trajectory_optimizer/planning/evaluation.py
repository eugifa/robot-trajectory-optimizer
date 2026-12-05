from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..simulator.runner import Rollout, rollout
from .feasibility import Assessment, assess
from .geometry import Scenario
from .plan import Plan


@dataclass(frozen=True)
class Drive:
    waypoints: NDArray[np.float64]
    rollout: Rollout
    assessment: Assessment


@dataclass(frozen=True)
class Attempt:
    name: str
    plan: Plan
    drive: Drive | None
    planning_seconds: float

    @property
    def status(self) -> str:
        if self.drive is not None and self.drive.assessment.feasible:
            return "Feasible"
        return f"{self.name} did not find a feasible solution in this run."


def evaluate_reference(name: str, scenario: Scenario, plan: Plan) -> Attempt:
    """Drive the final reference once. Timing includes planning and validation."""
    started = perf_counter()
    drive = None
    if plan.points is not None:
        motion = rollout(plan.points, scenario.start, goal=scenario.goal)
        drive = Drive(plan.points, motion, assess(scenario, motion))
    return Attempt(name, plan, drive, plan.seconds + (perf_counter() - started))
