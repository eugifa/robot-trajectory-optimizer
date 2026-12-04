# Robot trajectory optimizer

Plan a route that a differential-drive robot can follow under a wheel-torque limit. SciPy adjusts reference waypoints, and a controller drives the robot through them. The simulator overlays the initial and optimized drives so you can see where the robot cuts a corner or needs more clearance.

![Offset-gate simulation showing the initial drive intersecting an obstacle, the optimized drive around it, and the robot during playback.](docs/offset-gate.png)

## Run locally

Use Python 3.11–3.13 and a modern browser. These macOS and Linux commands use Python 3.12. Run them from the repository directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
robot-trajectory-optimizer --map offset-gate --seed 7
```

The command opens a self-contained HTML simulator and saves it in `runs/`. Use **Solver stage** to inspect the initial guess, each recorded iteration, and the final waypoints. **Play** drives the robot along the selected trajectory. Drag **Drive playback** to inspect a particular turn.

## Interpret a run

The dotted lines join the reference waypoints. The driven paths show where the torque-limited robot actually goes. On the offset gate, the initial drive overlaps an obstacle. The optimized drive takes a longer route to clear it.

A feasible drive keeps the robot’s footprint at least **0.20 m** from every obstacle and map edge, including between simulation samples. Throughout the final **0.5 s**, it must stay within **0.10 m** of the goal with both wheel speeds at or below **0.10 rad/s** in magnitude.

The simulator reports solver convergence separately. A solver can reach its iteration limit and still return a drive that satisfies the physical checks.

Choose `--map open-approach` for an unobstructed route or `--map blocked-passage` to inspect a failed attempt. The CLI writes the simulator for both outcomes and exits with status 1 when the final drive is infeasible. Use `--no-open` to save a run without launching the browser. The default formulation uses constrained SLSQP. Use `--formulation soft` to compare a BFGS run with endpoint and obstacle penalties.
