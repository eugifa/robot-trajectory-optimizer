import json
import re
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from robot_trajectory_optimizer.cli import main
from robot_trajectory_optimizer.planning.feasibility import assess
from robot_trajectory_optimizer.planning.plan import Plan
from robot_trajectory_optimizer.planning.evaluation import Drive, Attempt
from robot_trajectory_optimizer.demos.catalog import SCENARIOS
from robot_trajectory_optimizer.simulator.viewer.replay import write_simulator
from robot_trajectory_optimizer.simulator.runner import Rollout


class SimulatorTests(unittest.TestCase):
    def test_default_command_exports_both_timed_drives_in_one_html_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.html"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["--output", str(path), "--no-open"]), 0)
            page = path.read_text()
            payload = re.search(r'id="run-data">(.*?)</script>', page).group(1)
            data = json.loads(payload)
            self.assertEqual(data["name"], "wall-detour")
            self.assertTrue(data["walls"])
            np.testing.assert_array_equal(data["walls"], SCENARIOS["wall-detour"].walls)
            self.assertEqual([method["name"] for method in data["solutions"]], ["MILP", "RRT"])
            for method in data["solutions"]:
                self.assertGreater(method["planning_seconds"], 0)
                drive = method["drive"]
                self.assertTrue(drive["feasible"])
                self.assertEqual(drive["completion"], drive["times"][-1])
                self.assertIn('id="acceleration-left"', drive["figure"])
                self.assertIn('id="acceleration-right"', drive["figure"])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_wall_reserves_produce_distinct_identifiable_replays(self):
        with tempfile.TemporaryDirectory() as directory, chdir(directory), redirect_stdout(StringIO()):
            for reserve in ("0.6", "0", "0.60000001"):
                self.assertEqual(main(["--map", "open-approach", "--wall-reserve", reserve, "--no-open"]), 0)
            paths = sorted(Path("runs").glob("*.html"))
            self.assertEqual(len(paths), 3)
            self.assertIn(Path("runs/open-approach-milp-rrt-7.html"), paths)
            reserves = {json.loads(re.search(r'id="run-data">(.*?)</script>', p.read_text()).group(1))["wall_reserve"]
                        for p in paths}
            self.assertEqual(reserves, {0.60, 0, 0.60000001})

    def test_blocked_map_exports_both_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blocked.html"
            with redirect_stdout(StringIO()):
                code = main(["--map", "blocked-passage", "--output", str(path), "--no-open"])
            self.assertEqual(code, 1)
            data = json.loads(re.search(r'id="run-data">(.*?)</script>', path.read_text()).group(1))
            self.assertEqual([solution["drive"] for solution in data["solutions"]], [None, None])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_replay_preserves_all_recorded_samples_and_reports_each_outcome(self):
        scenario = SCENARIOS["offset-gate"]
        times = np.arange(0, 3.25, 0.25)
        states = np.zeros((len(times), 5))
        states[:, :2] = scenario.goal
        states[4, 3] = 0.2
        states[6, 0] += 0.2
        for leaves_goal in (False, True):
            with self.subTest(leaves_goal=leaves_goal), tempfile.TemporaryDirectory() as directory:
                states[-1, 4] = -0.2 if leaves_goal else 0.0
                motion = Rollout(states, times, np.zeros((len(times) - 1, 2)))
                drive = Drive(np.array([scenario.goal]), motion, assess(scenario, motion))
                path = Path(directory) / "run.html"
                write_simulator(
                    path, scenario, seed=7,
                    solutions=(Attempt("MILP", Plan(drive.waypoints, "Optimal", 0.2), drive, 0.25),
                               Attempt("RRT", Plan(None, "No route found", 0.16), None, 0.16)),
                    wall_reserve=0.60, direct_xy=states[:, :2],
                )
                payload = re.search(r'id="run-data">(.*?)</script>', path.read_text()).group(1)
                milp, rrt = json.loads(payload)["solutions"]
                np.testing.assert_array_equal(json.loads(payload)["direct_xy"], states[:, :2])
                replay = milp["drive"]
                np.testing.assert_array_equal(replay["times"], times)
                np.testing.assert_array_equal(replay["states"], states)
                self.assertEqual(milp["planning_seconds"], 0.25)
                self.assertEqual(rrt["planning_seconds"], 0.16)
                self.assertIsNone(rrt["drive"])
                if leaves_goal:
                    self.assertEqual(milp["status"], "MILP did not find a feasible solution in this run.")
                    self.assertIsNone(replay["distance"])
                    self.assertIsNone(replay["completion"])
                else:
                    self.assertIsNotNone(replay["distance"])
                    self.assertEqual(replay["completion"], times[-1])
