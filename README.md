# Robot trajectory optimizer

In the pocket-exit experiment, a differential-drive robot starts inside a U-shaped wall. The goal is just 3.5 m away, on the other side of the back wall. The robot has to drive away from the goal to reach it.

How many waypoints does each planner need to escape, how far does the robot drive, and how long does it take to produce a checked route? A mixed-integer linear program (MILP) chooses a short waypoint path. A rapidly-exploring random tree (RRT) gives a second route for comparison. Each planner gets one attempt. The same controller drives both references from rest.

[![Complete pocket-exit replay. The MILP drive passes below the pocket, followed by the RRT drive above it.](docs/pocket-exit.gif)](docs/pocket-exit.mp4)

[Watch the full-resolution recording (MP4)](docs/pocket-exit.mp4). The markers are the selected planner’s waypoints. The solid teal and dashed orange lines show where the simulated robot drove.

## Run the experiment

From the repository root on macOS or Linux, use Python 3.11–3.13 and a desktop browser. These commands use Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
robot-trajectory-optimizer --map pocket-exit
```

Select **MILP** or **RRT**, then press **Play**. Turn on **Direct drive** to see where the robot would go if it aimed straight at the goal. The command saves an HTML replay under `runs/`. Add `--no-open` to skip opening the browser. RRT uses seed 7 by default. Change it with `--seed`, or try `--map open-approach` and `--map wall-detour`.

## What the planners solve

The MILP fixes the start and goal. It chooses the interior waypoint coordinates and the number of segments, $1 \le N \le 6$. For a displacement $d$, it approximates Euclidean length by the largest projection onto 32 evenly spaced unit directions $u_k$.

$$
\hat\ell(d)=\max_{0\le k<32} u_k^\top d, \qquad
\sum_{i=1}^{N}\hat\ell(p_i-p_{i-1}) \le (0.001\,\mathrm{m})\,b.
$$

HiGHS minimizes $7b+N$ with integer $b$. Saving a millimetre of modelled length takes priority over any possible reduction in segment count. Within the same millimetre bin, fewer waypoints win. At the 60 s solver limit, the MILP can return its best route with an optimality gap.

Each segment must keep both endpoints on the same exterior side of every expanded obstacle box. The robot radius is 0.35 m and the required footprint clearance is 0.20 m. The demo gives both planners another 0.60 m of room at walls by default. Set `--wall-reserve 0` to try the same map without that extra room. This setting is saved in the replay, and nondefault values get distinct filenames. The MILP encloses circles in squares, so it can exclude a diagonal that would clear a round obstacle.

RRT first checks the direct segment. If it is blocked, RRT grows one tree, connects it to the goal when there is room, and shortcuts the resulting route.

## From waypoints to a drive

The controller updates wheel torques every 50 ms, limited to ±6.5 N·m per wheel. It switches to the next waypoint within 0.10 m and reduces forward speed when the robot has to turn. For wheel radius $r$, track width $L$, mass $m$ and yaw inertia $I$, the right and left torques change the forward speed $v$ and yaw rate $\omega$ according to

$$
\dot v=\frac{\tau_R+\tau_L}{mr},\qquad
\dot\omega=\frac{L(\tau_R-\tau_L)}{2Ir}.
$$

The simulator holds those torques over the step and integrates the pose using the changing speed and heading. The evaluator sweeps the circular footprint along the segments between recorded positions, using the original obstacle shapes and the map edges. A drive passes if it keeps at least 0.20 m of clearance throughout and spends the final 0.5 s within 0.10 m of the goal with both wheel speeds within ±0.10 rad/s. An unsettled drive stops at 20 s.

## Results

In the recorded pocket run, MILP chose three interior waypoints below the pocket. RRT chose four above it. Both drives passed. Elapsed time includes finding the waypoints, simulating the drive and checking it. Time to rest is the simulated time through the end of the half-second dwell.

| Planner | Elapsed time | Reference length | Distance driven | Time to rest | Minimum clearance |
| --- | ---: | ---: | ---: | ---: | ---: |
| MILP | 0.578 s | 13.686 m | 14.137 m | 17.25 s | 0.306 m |
| RRT | 0.201 s | 13.934 m | 14.330 m | 19.15 s | 0.457 m |

With the same 0.60 m wall reserve, RRT was faster on all three maps. It found a route for every pocket seed, but only nine drives settled in time. At the 20 s cutoff, five missed the goal-position tolerance during the final half-second and six reached that tolerance with the wheels still moving too fast. MILP reproduced the same feasible route. The times below are medians over all attempts, including failures.

| Map | MILP time | RRT time | MILP passed | RRT passed |
| --- | ---: | ---: | ---: | ---: |
| Open approach | 14 ms | 6 ms | 20/20 | 20/20 |
| Wall detour | 180 ms | 24 ms | 20/20 | 20/20 |
| Pocket exit | 449 ms | 199 ms | 20/20 | 9/20 |

With the extra wall reserve set to zero, MILP still found reference routes for wall-detour and pocket-exit. While tracking those waypoints, the robot came within 0.129 m of the wall on wall-detour and its footprint intersected the lower pocket wall on pocket-exit. Both drives failed the clearance check.

To print the MILP waypoints or repeat the timing experiment, run the corresponding command from the repository root.

```sh
python experiments/mixed_integer_waypoints.py --wall-reserve 0.60
python experiments/compare_planners.py
```

The benchmark writes each attempt to `runs/planner-runtime.csv`. It times planning through drive validation in a warm Python process, excluding imports and rendering. RRT uses seeds 0–19. The deterministic MILP repeats the same problem 20 times to measure timing variation.
