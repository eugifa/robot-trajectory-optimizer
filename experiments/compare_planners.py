"""Measure reference planning and closed-loop validation across the demo maps."""

import argparse
import csv
from pathlib import Path

import numpy as np

from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.planning.evaluation import evaluate_reference
from robot_trajectory_optimizer.planning.mixed_integer import solve
from robot_trajectory_optimizer.planning.rrt import solve as solve_rrt

DEFAULT_MAPS = ("open-approach", "wall-detour", "pocket-exit")
SEEDS = range(20)
# None keeps each planner's native clearance policy.
CASES = (("MILP", None), ("RRT", None), ("MILP", 0.60), ("RRT", 0.60))


def attempt(scenario, method, reserve, seed):
    if method == "MILP":
        plan = solve(scenario, 0.0 if reserve is None else reserve)
    else:
        plan = solve_rrt(scenario, seed, wall_reserve=reserve)
    attempt = evaluate_reference(method, scenario, plan)
    drive = attempt.drive
    assessment = drive.assessment if drive is not None else None
    return dict(
        scenario=scenario.name, method=method, policy="default" if reserve is None else "wall+0.60",
        trial=seed, rrt_seed=seed if method == "RRT" else None, planner_status=plan.status,
        plan_ms=1000 * plan.seconds, total_ms=1000 * attempt.planning_seconds,
        outcome=assessment.reason if assessment is not None else "no route",
        waypoints=len(plan.points) - 2 if plan.points is not None else None,
        clearance_m=assessment.clearance if assessment is not None else None,
        driven_m=assessment.distance if assessment is not None and assessment.feasible else None,
        time_to_rest_s=drive.rollout.times[-1] if drive is not None and assessment.feasible else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-maps", action="store_true", help="Benchmark every map in the demo catalog")
    maps = SCENARIOS if parser.parse_args().all_maps else DEFAULT_MAPS
    rows = []
    for name in maps:
        scenario = SCENARIOS[name]
        for method, reserve in CASES:
            attempt(scenario, method, reserve, len(SEEDS))  # Untimed warm-up for this case.
        for seed in SEEDS:
            offset = seed % len(CASES)
            for method, reserve in CASES[offset:] + CASES[:offset]:
                rows.append(attempt(scenario, method, reserve, seed))

    output = Path("runs/planner-runtime.csv")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("map            method policy     feasible   plan ms   total ms   p95 ms   max ms")
    for name, method, policy in dict.fromkeys((r["scenario"], r["method"], r["policy"]) for r in rows):
        group = [r for r in rows if (r["scenario"], r["method"], r["policy"]) == (name, method, policy)]
        times = [r["total_ms"] for r in group]
        plan_ms = np.median([r["plan_ms"] for r in group])
        passed = sum(r["outcome"] == "feasible" for r in group)
        print(f"{name:14} {method:6} {policy:10} {passed:2}/{len(group):<2}"
              f" {plan_ms:9.1f} {np.median(times):10.1f} {np.percentile(times, 95):8.1f} {max(times):8.1f}")
    print(output)


if __name__ == "__main__":
    main()
