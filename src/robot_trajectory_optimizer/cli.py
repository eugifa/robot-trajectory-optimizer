import argparse
from math import isfinite
import sys
import webbrowser
from pathlib import Path

from .demos.catalog import SCENARIOS
from .planning.geometry import Scenario
from .planning.mixed_integer import solve as solve_milp
from .planning.evaluation import Attempt, evaluate_reference
from .planning.rrt import solve as solve_rrt
from .simulator.runner import rollout
from .simulator.viewer.replay import write_simulator


DEFAULT_WALL_RESERVE = 0.60


def compare(scenario: Scenario, seed: int, wall_reserve: float) -> tuple[Attempt, Attempt]:
    milp = evaluate_reference("MILP", scenario, solve_milp(scenario, wall_reserve))
    rrt = evaluate_reference("RRT", scenario, solve_rrt(scenario, seed, wall_reserve=wall_reserve))
    return milp, rrt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan a drive and open the interactive 2D simulator."
    )
    parser.add_argument("--map", choices=SCENARIOS, default="wall-detour", dest="map_name")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for the RRT tree")
    parser.add_argument("--wall-reserve", type=float, default=DEFAULT_WALL_RESERVE, metavar="METRES",
                        help="Extra reference clearance at walls for both planners (default: 0.60 m)")
    parser.add_argument("--output", type=Path, help="Simulator HTML destination (default: runs/)")
    parser.add_argument("--no-open", action="store_true", help="Write the simulator without opening a browser")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    if not isfinite(args.wall_reserve) or args.wall_reserve < 0:
        parser.error("--wall-reserve must be finite and nonnegative")

    scenario = SCENARIOS[args.map_name]
    print(f"Comparing planners on {scenario.name} (seed {args.seed}, {args.wall_reserve:g} m wall reserve)…", flush=True)
    solutions = compare(scenario, args.seed, args.wall_reserve)
    direct = rollout((scenario.start[:2], scenario.goal), scenario.start, goal=scenario.goal)
    suffix = "" if args.wall_reserve == DEFAULT_WALL_RESERVE else f"-reserve-{abs(args.wall_reserve)}m"
    destination = args.output or Path("runs") / f"{scenario.name}-milp-rrt-{args.seed}{suffix}.html"
    try:
        write_simulator(destination, scenario, args.seed, solutions, wall_reserve=args.wall_reserve,
                        direct_xy=direct.states[:, :2])
    except OSError as error:
        parser.exit(2, f"Could not write simulator: {error}\n")

    for solution in solutions:
        drive = solution.drive
        outcome = solution.status
        if drive is not None and drive.assessment.feasible:
            arrival = drive.rollout.times[-1]
            outcome = f"{arrival:.2f} s to rest, {drive.assessment.distance:.3f} m driven"
        elif drive is not None:
            outcome += f" ({drive.assessment.reason})"
        print(f"{solution.name}: {solution.planning_seconds:.4f} s planning | {outcome}")
    print(f"MILP solver: {solutions[0].plan.status}")
    print(f"Simulator: {destination.resolve()}", flush=True)
    if not args.no_open and not webbrowser.open(destination.resolve().as_uri()):
        print("Open the simulator file in your browser.", file=sys.stderr)
    optimized = solutions[0].drive
    return 0 if optimized is not None and optimized.assessment.feasible else 1
