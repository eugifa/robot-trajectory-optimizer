# Differential-drive trajectory planning

The goal is 3.5 m to the right of the robot. The robot starts inside a U-shaped wall, and the opening is on its left. To reach the goal, it first has to drive away from it.

How do two planners get the same robot out? A mixed-integer linear program (MILP) chooses where to put the waypoints. A rapidly-exploring random tree (RRT) grows branches toward random points on the map. The robot drives each route with the same controller. In the replay, dots mark the waypoints and the coloured trails show the actual drives.

[![Full pocket-exit replay. The MILP drive goes below the pocket in teal and the RRT drive goes above it in orange.](media/pocket-exit.gif)](media/pocket-exit.mp4)

## Run the replay

You'll need Python 3.11–3.13 and a desktop browser. These commands use Python 3.12 on macOS or Linux. Run them from the project folder.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
robot-trajectory-optimizer --map pocket-exit
```

Choose **MILP** or **RRT** and press **Play**. Turn on **Direct drive** to see the robot head straight for the wall. The replay is saved in `runs/`. For a map with round obstacles, run `robot-trajectory-optimizer --map split-island`.

## How the robot finds its way

The MILP joins the start and goal with up to six straight segments. It estimates each segment's length from its largest projection onto 32 evenly spaced directions. Call the total length rounded up to millimetres $b$, and the segment count $N$. The objective is $7b + N$. With at most six segments, saving one millimetre in $b$ is always worth an extra waypoint. When two routes tie on length, the objective favours fewer waypoints.

The robot has a radius of 35 cm. The MILP expands the obstacles to leave room for the robot, wraps each expanded circle in an octagon and keeps each route segment inside a convex patch of free space. RRT tests its branches against the circles and walls directly. If it finds a route, it skips waypoints wherever a straight shortcut is clear.

Every 50 ms the controller sets the right and left wheel torques, each limited to 6.5 N·m. Their sum sets the forward acceleration and their difference sets the turning acceleration. With wheel radius $r$, track width $w$, mass $m$ and yaw inertia $I$, these are

$$
\dot v = \frac{\tau_R+\tau_L}{mr}, \qquad \dot\omega = \frac{w(\tau_R-\tau_L)}{2Ir}.
$$

The controller switches waypoints from 10 cm away, so the robot can cut a corner. Both planners leave 3 cm of extra room at circles and 60 cm at walls in the demo. On a turn, the robot follows a curve between controller updates. We bound how far that curve can stray from the straight segment and check shorter intervals where it could affect the closest clearance. A drive passes if the footprint clears obstacles and map edges by at least 20 cm, then stays within 10 cm of the goal for half a second with both wheel speeds within ±0.10 rad/s.

## Results

In the recording, MILP sent the robot around the lower wall with three interior waypoints. RRT took it around the upper wall with four (seed 7).

| Pocket exit | Distance driven | Simulated time to rest | Closest clearance |
| --- | ---: | ---: | ---: |
| MILP | 13.50 m | 15.05 s | 0.30 m |
| RRT | 13.82 m | 15.75 s | 0.45 m |

With the demo's 60 cm wall reserve, both planners passed all 20 trials on seven of the eight maps. Neither got through the blocked passage. On pocket exit, the median wall-clock time to plan, simulate and check a drive was 34 ms for MILP and 245 ms for RRT. On split island, RRT took 31 ms and MILP took 988 ms.

Run `python experiments/compare_planners.py --all-maps` to repeat the comparison. It tests the shared wall reserve and each planner's own settings, using RRT seeds 0–19 and 20 repeats of the deterministic MILP for each map and setting. Your results go to `runs/planner-runtime.csv`. [Recorded trials on all eight maps](experiments/milp-vs-rrt.csv)
