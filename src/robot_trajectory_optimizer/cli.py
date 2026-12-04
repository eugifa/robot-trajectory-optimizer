import argparse
import sys
import webbrowser
from pathlib import Path

from .planner import solve, solve_baseline
from .scenarios import SCENARIOS
from .simulator import write_simulator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan a drive and open the interactive 2D simulator."
    )
    parser.add_argument("--map", choices=SCENARIOS, default="offset-gate", dest="map_name")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for the initial waypoints")
    parser.add_argument(
        "--formulation", choices=["constrained", "soft"], default="constrained",
        help="Constrained planning (default) or the soft-penalty comparison",
    )
    parser.add_argument("--output", type=Path, help="Simulator HTML destination (default: runs/)")
    parser.add_argument("--no-open", action="store_true", help="Write the simulator without opening a browser")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    scenario = SCENARIOS[args.map_name]
    optimizer = solve if args.formulation == "constrained" else solve_baseline
    print(f"Planning {scenario.name} ({args.formulation}, seed {args.seed})…", flush=True)
    plan = optimizer(scenario, seed=args.seed)
    destination = args.output or Path("runs") / f"{scenario.name}-{args.formulation}-{args.seed}.html"
    try:
        write_simulator(destination, scenario, plan, args.seed)
    except OSError as error:
        parser.exit(2, f"Could not write simulator: {error}\n")

    result = plan.final.assessment
    print("Feasible drive" if result.feasible else f"No feasible drive found: {result.reason}")
    initial = plan.initial.assessment
    print(f"Driven distance: {initial.distance:.3f} → {result.distance:.3f} m")
    print(f"Minimum surface clearance: {initial.clearance:.3f} → {result.clearance:.3f} m")
    print(f"Final dwell: max goal error {result.goal_error:.4f} m | max wheel speed {result.wheel_speed:.4f} rad/s")
    print(f"Solver: {plan.solver_message} ({len(plan.iterations)} recorded iterations)")
    print(f"Simulator: {destination.resolve()}", flush=True)
    if not args.no_open and not webbrowser.open(destination.resolve().as_uri()):
        print("Open the simulator file in your browser.", file=sys.stderr)
    return 0 if result.feasible else 1
