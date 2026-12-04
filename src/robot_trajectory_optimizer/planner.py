from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from .geometry import MARGIN, ROBOT_RADIUS, Assessment, Scenario, assess
from .vehicle import Rollout, rollout


@dataclass(frozen=True, slots=True)
class Candidate:
    waypoints: NDArray[np.float64]
    rollout: Rollout
    assessment: Assessment
    objective: float


@dataclass(frozen=True, slots=True)
class Plan:
    initial: Candidate
    final: Candidate
    iterations: list[Candidate]
    solver_success: bool
    solver_message: str


def solve(scenario: Scenario, seed: int = 7) -> Plan:
    return _solve(scenario, seed, soft_endpoints=False)


def solve_baseline(scenario: Scenario, seed: int = 7) -> Plan:
    return _solve(scenario, seed, soft_endpoints=True)


def _solve(scenario: Scenario, seed: int, *, soft_endpoints: bool) -> Plan:
    seeded = np.array(scenario.seed_points, dtype=float)
    seeded[0] = scenario.start[:2]
    seeded[-1] = scenario.goal
    rng = np.random.default_rng(seed)
    seeded[1:-1] += rng.uniform(-0.09, 0.09, seeded[1:-1].shape)

    obstacles = np.asarray(scenario.obstacles, dtype=float).reshape(-1, 3)
    thresholds = ROBOT_RADIUS + MARGIN + obstacles[:, 2]
    constraint_reserve = np.array([0.005] * (len(obstacles) + 4) + [1e-4, 1e-4])
    iterations: list[Candidate] = []

    def evaluate(values: tuple[float, ...]) -> Candidate:
        variables = np.asarray(values).reshape(-1, 2)
        if soft_endpoints:
            waypoints = variables
        else:
            waypoints = np.vstack((variables, seeded[-1]))
        motion = rollout(waypoints, scenario.start)
        center_distances = np.linalg.norm(
            motion.states[:, None, :2] - obstacles[None, :, :2], axis=2
        )
        proximity = np.exp(5.0 * (thresholds - center_distances)).sum()
        proximity /= len(motion.states)
        spacing = np.square(np.diff(waypoints, axis=0)).sum()
        start_error = np.square(waypoints[0] - seeded[0]).sum()
        if soft_endpoints:
            goal_error = np.square(waypoints[-1] - seeded[-1]).sum()
            cost = (
                50.0 * goal_error
                + (50.0 * start_error + 2.0 * spacing) / len(waypoints)
                + 9.0 * proximity
            )
        else:
            cost = (50.0 * start_error + 1.5 * spacing) / len(waypoints)
            cost += 2.0 * proximity
        return Candidate(waypoints, motion, assess(scenario, motion), float(cost))

    cached = lru_cache(maxsize=32)(evaluate)

    def objective(values: NDArray[np.float64]) -> float:
        return cached(tuple(values)).objective

    def constraints(values: NDArray[np.float64]) -> NDArray[np.float64]:
        # A small reserve keeps the solver's numerical tolerance inside acceptance.
        return cached(tuple(values)).assessment.margins - constraint_reserve

    def record(values: NDArray[np.float64]) -> None:
        iterations.append(cached(tuple(values)))

    initial_values = seeded.ravel() if soft_endpoints else seeded[:-1].ravel()
    initial = cached(tuple(initial_values))
    if soft_endpoints:
        result = minimize(
            objective,
            initial_values,
            method="BFGS",
            callback=record,
            options={"maxiter": 36, "eps": 1e-5, "gtol": 1e-4},
        )
    else:
        xmin, xmax, ymin, ymax = scenario.bounds
        result = minimize(
            objective,
            initial_values,
            method="SLSQP",
            bounds=[(xmin, xmax), (ymin, ymax)] * len(seeded[:-1]),
            constraints={"type": "ineq", "fun": constraints},
            callback=record,
            options={"maxiter": 28, "ftol": 1e-6, "eps": 1e-5},
        )
    final = evaluate(tuple(result.x))
    return Plan(initial, final, iterations, bool(result.success), str(result.message))
