"""Time the previous and current waypoint formulations on the same maps and controller."""

import csv
import json
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter
from types import ModuleType

import numpy as np

from robot_trajectory_optimizer.planning import mixed_integer
from robot_trajectory_optimizer.planning.evaluation import evaluate_reference
from robot_trajectory_optimizer.planning.geometry import Scenario

BASELINE = "c8e32ed398a6c3146f6a50ab90f3753adbc5aaed"
MODEL_PATH = "src/robot_trajectory_optimizer/planning/mixed_integer.py"
MAPS = Path(__file__).with_name("milp_maps.json")
REPEATS = 7


def load_baseline():
    revision = f"{BASELINE}:{MODEL_PATH}"
    source = subprocess.check_output(["git", "show", revision], cwd=MAPS.parent, text=True)
    module = ModuleType("robot_trajectory_optimizer.planning.baseline")
    module.__package__ = mixed_integer.__package__
    exec(compile(source, revision, "exec"), module.__dict__)
    return module


def trial(model, scene, reserve):
    start = perf_counter()
    plan = model.solve(scene, reserve)
    planned = perf_counter()
    attempt = evaluate_reference("MILP", scene, plan)
    checked = perf_counter()
    row = dict(plan_ms=1000 * (planned - start), checked_ms=1000 * (checked - start),
               status=plan.status, gap=plan.mip_gap, length_bin=None, segments=None,
               drive="no reference", clearance_m=None, drive_distance_m=None, time_to_rest_s=None)
    if attempt.drive is not None:
        angles = np.arange(32) * 2 * np.pi / 32
        projections = np.diff(plan.points, axis=0) @ np.array([np.cos(angles), np.sin(angles)])
        # Allow 1e-8 m of numerical residual on a millimetre bin boundary.
        length_bin = int(np.ceil(projections.max(axis=1).sum() * 1000 - 1e-5))
        assessment = attempt.drive.assessment
        row.update(length_bin=length_bin, segments=len(plan.points) - 1, drive=assessment.reason,
                   clearance_m=assessment.clearance,
                   drive_distance_m=assessment.distance if assessment.feasible else None,
                   time_to_rest_s=attempt.drive.rollout.times[-1] if assessment.feasible else None)
    return row


def summarize(rows):
    by_version = {v: [r for r in rows if r["version"] == v] for v in ("before", "after")}
    keys = ("status", "gap", "length_bin", "segments", "drive")
    outcomes = [{tuple(r[k] for k in keys) for r in group} for group in by_version.values()]
    summary = {k: rows[0][k] for k in ("map", "group", "wall_reserve_m")}
    summary.update(matched=outcomes[0] == outcomes[1], before_drive=by_version["before"][0]["drive"],
                   after_drive=by_version["after"][0]["drive"])
    for metric in ("plan_ms", "checked_ms"):
        for label, group in by_version.items():
            samples = [r[metric] for r in group]
            name = f"{label}_{metric}"
            summary.update({name: median(samples), f"{name}_min": min(samples), f"{name}_max": max(samples)})
        summary[f"{metric}_speedup"] = summary[f"before_{metric}"] / summary[f"after_{metric}"]
    return summary


def main():
    versions = [("before", load_baseline()), ("after", mixed_integer)]
    trials, summaries = [], []
    for data in json.loads(MAPS.read_text()):
        group = data.pop("group")
        scene = Scenario(**data)
        reserves = (0.6, 0.0) if scene.name in ("wall-detour", "pocket-exit") else (0.6,)
        for reserve in reserves:
            rows = []
            for i in range(-1, REPEATS):
                order = versions if i % 2 == 0 else reversed(versions)
                for label, model in order:
                    sample = trial(model, scene, reserve)
                    if i >= 0:
                        rows.append(dict(version=label, **sample, map=scene.name, group=group,
                                         wall_reserve_m=reserve, trial=i))
            summary = summarize(rows)
            print(f"{scene.name:20} reserve {reserve:.2f} m   {summary['plan_ms_speedup']:.2f}x"
                  f"   {summary['after_drive']}   matched={summary['matched']}", flush=True)
            trials.extend(rows)
            summaries.append(summary)

    output = Path("runs/milp-formulations")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("milp-trials.csv", trials), ("milp-by-map.csv", summaries)):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
