"""Solve the three rectangular-wall examples and drive each reference."""

import argparse

import numpy as np

from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.planning.evaluation import evaluate_reference
from robot_trajectory_optimizer.planning.geometry import MARGIN, safety_margins
from robot_trajectory_optimizer.planning.mixed_integer import solve

MAPS = ("open-approach", "wall-detour", "pocket-exit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wall-reserve", type=float, default=0.0,
                        help="additional reference stand-off from walls in metres")
    args = parser.parse_args()
    for name in MAPS:
        scenario = SCENARIOS[name]
        plan = solve(scenario, args.wall_reserve)
        print(f"{name} | {plan.status} | {plan.seconds:.3f} s | MIP gap {plan.mip_gap}", flush=True)
        drive = evaluate_reference("MILP", scenario, plan).drive
        if drive is None:
            continue
        reference_length = np.linalg.norm(np.diff(plan.points, axis=0), axis=1).sum()
        reference_clearance = safety_margins(scenario, plan.points).min() + MARGIN
        motion, assessment = drive.rollout, drive.assessment
        print(f"  {len(plan.points) - 2} intermediate waypoints | reference {reference_length:.3f} m"
              f" | reference clearance {reference_clearance:.4f} m")
        print(f"  {np.round(plan.points, 4).tolist()}")
        print(f"  {assessment.reason} | driven {assessment.distance:.3f} m | clearance {assessment.clearance:.4f} m"
              f" | elapsed {motion.times[-1]:.2f} s | dwell error {assessment.goal_error:.4f} m"
              f" | dwell wheel speed {assessment.wheel_speed:.4f} rad/s", flush=True)


if __name__ == "__main__":
    main()
