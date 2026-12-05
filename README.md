# Robot trajectory optimizer

In the pocket-exit experiment, a differential-drive robot starts inside a U-shaped wall. The goal is just 3.5 m away, on the other side of the back wall. The robot has to drive away from the goal to reach it.

A mixed-integer linear program (MILP) chooses the waypoints and how many to use. A rapidly-exploring random tree (RRT) solves the same map. Each planner gets one attempt. The same torque-limited robot drives both routes so we can compare the distance it travels and the time it takes to find a route it can follow.

[![Complete pocket-exit replay. The MILP drive passes below the pocket, followed by the RRT drive above it.](docs/pocket-exit.gif)](docs/pocket-exit.mp4)

[Watch the full-resolution recording (MP4)](docs/pocket-exit.mp4). The solid teal line shows the MILP drive below the pocket. The dashed orange line shows the RRT drive above it. Markers show the reference waypoints.

In this run (RRT seed 7), the MILP route used one fewer interior waypoint and the robot drove 0.32 m less. Both drives met the stopping criterion. Simulated time to rest includes the final 0.5 s dwell.

| Planner | Interior waypoints | Reference length | Distance driven | Simulated time to rest | Minimum clearance |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MILP | 3 | 13.686 m | 13.499 m | 15.05 s | 0.300 m |
| RRT | 4 | 13.934 m | 13.821 m | 15.75 s | 0.453 m |

## Run the experiment

From the repository root on macOS or Linux, use Python 3.11–3.13 and a desktop browser. These commands use Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
robot-trajectory-optimizer --map pocket-exit
```

Select **MILP** or **RRT**, then press **Play**. Turn on **Direct drive** to see where the robot would go if it aimed straight at the goal. The command saves an HTML replay under `runs/`. Add `--no-open` to skip opening the browser. RRT uses seed 7 by default. Change it with `--seed`, or try `--map open-approach` and `--map wall-detour`.

## Benchmark results

### MILP speedup with rectangular obstacle bounds

**The median per-map speedup was 4.01×** in the benchmark recorded before the circle model changed. Both versions enclosed circles in squares. The original MILP chose a side of every obstacle for each segment. The revision chose one obstacle-free rectangle per segment. In the recorded benchmark it reduced median planning time on all 38 maps, by at least half on 26. On pocket exit, building and solving the MILP took 14.6 ms, down from 785 ms. The smallest gain was on a held-out layout, from 157 ms to 146 ms.

![Previous and revised MILP planning times on 38 maps. All points fall below the equal-time line.](docs/milp-planning-times.png)

Each point is one map. The clock starts before geometry processing and stops when the planner returns, before simulation. Points below the dashed line took less than half the previous planning time. The comparison used seven timed runs per formulation and map after warm-up, alternating their order. Eight layouts were held back until the final check. The benchmark ran on x86-64 macOS with Python 3.12.8 and SciPy 1.15.3.

Both formulations chose the same segment count and modelled length bin wherever they found a route. With the default 0.60 m wall reserve, both produced 30 feasible drives. On five maps neither found a reference path, and on three the simulated robot fell below the required clearance. [Results for every map](experiments/results/milp-by-map.csv) · [Paired runs](experiments/results/milp-trials.csv) · [Benchmark maps](experiments/milp_maps.json)

Starting the whole pocket demo also loads Python, runs RRT and renders the replay. Across seven paired launches with the browser closed, the median fell from 2.49 s to 2.27 s. The two timing ranges overlapped. [Launch timings](experiments/results/pocket-cli-and-warm-runs.csv)

### How does MILP compare with RRT?

The replay’s planning time includes finding the waypoints, simulating the robot and checking the drive. RRT was faster on all three circle maps that the earlier MILP failed. MILP was faster on the wall detour and pocket exit. The demo plans once before the robot starts moving.

| Demo map | MILP attempt time | RRT attempt time | MILP drives passed | RRT drives passed |
| :--- | ---: | ---: | ---: | ---: |
| Pocket exit | 29.0 ms | 207.4 ms | 20/20 | 20/20 |
| Wall detour | 13.3 ms | 26.0 ms | 20/20 | 20/20 |
| Open approach | 9.7 ms | 6.7 ms | 20/20 | 20/20 |
| Offset chicane | 1252.8 ms | 18.2 ms | 20/20 | 20/20 |
| Offset gate | 733.6 ms | 20.1 ms | 20/20 | 20/20 |
| Split island | 876.0 ms | 24.8 ms | 20/20 | 20/20 |
| Staggered gates | 423.1 ms | 21.1 ms | 20/20 | 20/20 |
| Blocked passage | 5.7 ms | 94.3 ms | 0/20 | 0/20 |

Both planners produced feasible drives on seven of the eight maps. The blocked passage is too narrow for the robot to maintain its clearance. On offset gate, the seed-7 MILP drive now clears the nearest circle by 23.1 cm. On split island and staggered gates the octagonal bounds leave diagonal passages open, and both MILP drives reach the goal within the six-segment limit.

Times are medians over all attempts, including failures. When a planner finds no path, its time ends at that point. RRT used seeds 0–19. The deterministic MILP ran 20 times per map with the same 0.60 m wall reserve as RRT. [Planner trials](experiments/results/milp-vs-rrt.csv)

To compare the current MILP and RRT on all eight demos, run the command below from the repository root. It writes each attempt to `runs/planner-runtime.csv`.

```sh
python experiments/compare_planners.py --all-maps
```

## What the planners solve

The MILP fixes the start and goal. It chooses the interior waypoint coordinates and the number of segments, $1 \le N \le 6$. For a displacement $d$, it approximates Euclidean length by the largest projection onto 32 evenly spaced unit directions $u_k$.

$$
\hat\ell(d)=\max_{0\le k<32} u_k^\top d, \qquad
\sum_{i=1}^{N}\hat\ell(p_i-p_{i-1}) \le (0.001\,\mathrm{m})\,b.
$$

HiGHS minimizes $7b+N$ with integer $b$. Saving a millimetre of modelled length takes priority over any possible reduction in segment count. Within the same millimetre bin, fewer waypoints win. At the 60 s solver limit, the MILP can return its best route with an optimality gap.

For walls, the MILP expands the rectangle by the robot radius, required clearance and wall reserve. For each circle, it draws eight tangents around the circle expanded by the robot radius, required clearance and tracking allowance. The tangents form a circumscribed octagon. It leaves space open near the old square corners while keeping the entire expanded circle out of the route.

Both endpoints of a segment must lie beyond the same face of each expanded obstacle. The planner intersects these half-planes to get convex regions. The MILP selects one region per segment and places each interior waypoint where consecutive regions overlap. This protects the full segment between waypoints.

The robot radius is 0.35 m. In the demo, both planners require at least 0.23 m between the reference footprint and circular obstacles. This gives the controller 0.03 m of tracking room beyond the required 0.20 m. At walls the demo uses a separate 0.60 m reserve by default. Set `--wall-reserve 0` to remove that wall reserve. The simulator checks the actual drive against the 0.20 m requirement at circles, walls and map edges.

RRT first checks the direct segment. If it is blocked, RRT grows one tree, connects it to the goal when there is room, and shortcuts the resulting route.

## From waypoints to a drive

The controller updates wheel torques every 50 ms. It switches waypoints within 0.10 m and asks for forward motion only when the robot points within 15° of its target. The requested speed rises as the robot aligns, up to 1.8 m/s, and falls with the remaining distance. Within 0.02 m of the goal the controller requests zero forward and yaw speed.

The controller uses measured wheel speeds and the last applied torques to ramp acceleration up and back down at each turn. Forward acceleration is limited to 2.4 m/s² and yaw acceleration to 9 rad/s². Per 50 ms update, those commands can change by at most 0.75 m/s² and 3 rad/s² respectively. Each wheel has a 6.5 N·m torque limit. For wheel radius $r$, track width $L$, mass $m$ and yaw inertia $I$, the torques change the forward speed $v$ and yaw rate $\omega$ according to

$$
\dot v=\frac{\tau_R+\tau_L}{mr},\qquad
\dot\omega=\frac{L(\tau_R-\tau_L)}{2Ir}.
$$

The simulator holds those torques over the step and integrates the pose using the changing speed and heading. The evaluator sweeps the circular footprint along the segments between recorded positions, using the original obstacle shapes and the map edges. A drive passes if it keeps at least 0.20 m of clearance throughout and spends the final 0.5 s within 0.10 m of the goal with both wheel speeds within ±0.10 rad/s. An unsettled drive stops at 20 s.

The robot rounds the turns. In the recorded pocket run, the greatest distance its centre travelled past the outgoing waypoint line on the outside of a turn was 0.24 mm for MILP and 7.7 mm for RRT. The largest deviations from the reference paths, including the inside of the turns, were 6.0 cm and 4.1 cm. With the extra wall reserve set to zero, the MILP drives on wall-detour and pocket-exit cleared obstacles by only 0.1992 m and 0.1878 m. Both failed the 0.20 m requirement.
