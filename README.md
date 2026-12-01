# intersection-orca

A 2D simulator of autonomous mobile robots (AMRs) in a shelf warehouse. Every robot drives to a
random goal, gets a new goal as soon as it arrives, and avoids walls and the other robots with
ORCA. There is no central coordination: each robot plans its own path and reacts only to what its
LiDAR sees. The robots are differential drives; by default they execute ORCA's velocity with ORCA-DD
(see [Motor](#motor)).

![viewer](docs/viewer.png)

## Quick start

```
git clone https://github.com/MinGyuSUH/intersection-orca.git
cd intersection-orca
pip install -r requirements.txt
```

Then:

```
python main.py                                  # viewer
python main.py run 20 0 300                     # headless: 20 robots, seed 0, 300 s
python main.py run 20 0 300 LiDAR-ORCA          # same with the other algorithm
```

To keep the packages separate from other projects, create a virtual environment first
(`python -m venv .venv`, then `.venv\Scripts\activate` on Windows or `source .venv/bin/activate`
on macOS/Linux) and run `pip install` inside it.

Tested with Python 3.12. The numba kernels compile on the first run (about 15 s) and are cached
afterwards.

A headless run prints the number of arrivals and how many time steps had a robot-robot or
robot-wall overlap, and with the ORCA-DD motor how often ORCA had to relax its constraints:

```
LiDAR-ORCA-HybFF [dd]  n=20 seed=0  300s simulated in 32.4s
  arrivals=41  (8.20/min)
  steps with car-car overlap=0  steps with wall overlap=0
  ORCA-DD: car lines relaxed 3.55%, wall lines relaxed 1.30%, arc steps 14.26%, turning while the effective center stands still: 0
```

## Viewer

| Input | Action |
|---|---|
| Space | play / pause |
| R | reset (same seed) |
| N / P | add / remove a robot |
| + / - | simulation speed (x1 = 5 simulated seconds per real second) |
| T | show planned paths |
| S | show the braking-distance outline |
| I | show robot ids |
| Algo button | switch between the two algorithms |
| Dev button, then B / F | record history and step 1 s back / forward |
| mouse drag, wheel | pan, zoom |
| Q / Esc | quit |

Each robot's goal is drawn as an x in the robot's color. The viewer pauses by itself when a body
overlaps a wall or another body and shows the reason under "STOPPED".

## The two algorithms

| | Global path | Path following | Avoidance |
|---|---|---|---|
| `LiDAR-ORCA-HybFF` (default) | Hybrid-A* (heading, curvature, acceleration aware) | feed-forward steering + curvature speed limit | ORCA + braking guard |
| `LiDAR-ORCA` | Lazy Theta* (straight segments) | pure pursuit | ORCA |

Both plan a path once per goal. Every step, ORCA takes the direction toward the path as the
preferred velocity and returns the velocity closest to it that does not collide with the walls or
the visible neighbors within 3 s. How the robot executes that velocity depends on the motor.

Results for 20 robots, seed 0, 300 s:

| | Motor | Arrivals | Steps with robot-robot overlap | Steps with wall overlap |
|---|---|---|---|---|
| LiDAR-ORCA-HybFF | dd | 41 | 0 | 0 |
| LiDAR-ORCA | dd | 22 | 0 | 0 |
| LiDAR-ORCA-HybFF | hybff | 71 | 0 | 0 |
| LiDAR-ORCA | hybff | 40 | 0 | 83 |

With the hybff motor, LiDAR-ORCA touches walls because pure pursuit cuts corners of the polyline
paths between shelves; HybFF's smooth paths and its braking guard ("can I still stop before the wall
or the car ahead if I turn this way?") avoid that.

## Motor

`"motor"` in `config.json` selects how a robot executes ORCA's velocity. Both motors drive the same
differential-drive robot. They differ in how ORCA's answer becomes wheel commands, and that is why
hybff robots spin and dd robots do not:

| | `hybff` | `dd` |
|---|---|---|
| ORCA's velocity | only its direction is used, as a steering target; its magnitude only caps the speed | executed exactly, as the velocity of the effective center |
| Turn rate | from the heading error to that direction, whatever the speed | sideways part of ORCA's velocity divided by D, so it scales with the speed |
| Robot standing still | turns in place at full rate toward that direction | does not turn: zero velocity means zero turn rate |
| ORCA's velocity points backward | cannot reverse, so it turns around | reverses; a backward velocity has no sideways part |

A stopped robot's ORCA velocity is tiny and its direction keeps changing: small pushes from
neighbors, the symmetry-breaking noise, and, when it is exactly zero, the hybff robot turns back
toward its path. hybff turns at full rate after every change, so it spins. dd turns by at most
(sideways motion of the effective center) / D, so it barely turns. In the code: hybff
`Simulation._orca_step` (steering target), `AMR._ff_omega` and `AMR.plan_step` (turn rate, turning
in place), `AMR.motor_step` (no reverse); dd `Simulation._dd_move`.

**`dd` (default): ORCA-DD with acceleration limits.** Snape, van den Berg, Guy, Manocha, "Smooth and Collision-Free
Navigation for Multiple Robots Under Differential-Drive Constraints", IROS 2010. ORCA plans the
velocity `u` of an *effective center* `p = axle + D * heading`. A differential drive can move that
point in any direction (forward speed `v = u . heading`, turn rate `omega = u . heading_perp / D`),
so the robot executes `u` exactly instead of approximating it.

- `D` = 1.77 px, so the effective radius 7.07 + 1.77 = 8.84 px is half the 17.68 px that two robots
  keep apart with either motor.
- The paper assumes the wheel speeds change instantly and limits only the wheel speeds. Here the
  limits are the datasheet's (forward and reverse speed, turn rate), and the acceleration limits are
  our addition: only velocities reachable within one step are offered. In heading coordinates
  `u = f heading + l heading_perp`, the linear program gets four extra lines `max(-v_rev, v - a dt) <= f <= min(v_max, v + a dt)` and
  `D max(-w_max, omega - alpha dt) <= l <= D min(w_max, omega + alpha dt)`. Reverse driving is
  allowed up to `max_reverse_speed`.
- Priority when the lines conflict: this box is never violated; neighbor lines are relaxed first
  (RVO2 linearProgram3); if the box and the walls alone conflict, the wall lines are relaxed.
- One step follows the ORCA-DD continuous model: the wheel commands follow the turning body so
  that `p` moves exactly along `p + u t`. When the speeds at the end of that step would leave the
  acceleration limits, the speeds from the start of the step are held instead (an arc; counted as
  "arc steps").
- The preferred velocity has the same direction as with the hybff motor. The speed limits the
  hybff motor applies after ORCA (path curvature, stopping at the path end) scale the
  preferred velocity instead. The braking guard, the wall speed cap, the brake-before-contact rule
  and turning in place are not used.
- The LiDAR sees a neighbor's body, not its heading, so ORCA uses the neighbor's body center (with
  the same combined radius; the body fits inside with 1.77 px to spare) and its velocity estimated
  from positions, as with the hybff motor.
- The robot turns only while its effective center moves: an effective center that stands still means
  `omega = 0`. Turning by `x` rad takes at least `D x` px of sideways motion of `p`, so a robot
  dodging sideways visibly turns about its axle.

`sim.dd_stats` counts, per robot and step: `relax_cars`, `relax_walls`, `arc_steps`, and
`still_spin` (turning while the effective center stands still; always 0). `amr.lp_status` says
what was relaxed this step (`ok`, `cars`, `walls`).

**`hybff`: the original execution.** ORCA's velocity becomes a steering target and a speed cap; the
robot steers toward it (pure pursuit or feed-forward), with a braking guard in HybFF. This setting
reproduces the earlier results bit for bit.

## hybff vs dd

Why hybff spins and dd does not: see the table under [Motor](#motor).

**Why dd freezes in dense clusters.** In the frozen clusters below, ORCA's answer is zero for every
stopped robot, and it stays zero without the acceleration box and for a holonomic robot: it is ORCA's
own equilibrium, not the motor. Most of these robots could move, often at full speed, but only
backward or sideways-back, 100 to 180 deg away from the preferred velocity, and ORCA picks the allowed
velocity closest to the preferred one, which is zero. dd executes ORCA exactly, so the gaps shrink to
exactly the 17.68 px ORCA distance and stop there. ORCA's rule that pushes robots apart acts only
inside that distance, so nothing ever pushes them back. hybff executes ORCA loosely: stopped robots
end slightly inside the distance or with slack left by its brakes, ORCA answers with a small push or a
sideways slide, and the robot turns and creeps out. That wiggle is the same motion that shows up as
spinning. The 10 s off-path replanning is not what frees them: after a replan the path's first
direction changed by a median of 15 deg.

Stopped robots (|v| < 0.5 px/s), 20 robots, seed 0, 30 to 300 s:

| | dd | hybff |
|---|---|---|
| gap beyond the 17.68 px ORCA distance, median | 0.00 px | -0.08 px (inside) |
| gap larger than 1 px | 0% | 26% |
| speed of ORCA's answer, median | 0.01 px/s | 0.27 px/s |

v0 (no controller) and v1 (centralized PIBT controller) from the decentralized-planner repository,
validation seeds 100 to 119, 20 robots, 300 s, its `compare_versions.py`:

| | Throughput [/min] | Deadlock time (of 300 s) | Steps with robot-robot overlap | Steps with wall overlap |
|---|---|---|---|---|
| v0 hybff | 16.98 | 247 s | 15 | 0 |
| v0 dd | 5.69 | 284 s | 0 | 0 |
| v1 hybff | 22.91 | 122 s | 0 | 0 |
| v1 dd | 14.77 | 252 s | 75 | 13865 |

In the dd runs the controller hooks `adjust_v_pref` and `get_pair_share` were used as with hybff;
`post_orca_adjust` was not called, so v1's hold acts only through the preferred velocity.

**What it means.** With dd, some robot has to be told to yield; ORCA alone does not do it
(Alonso-Mora, Beardsley, Siegwart, "Cooperative Collision Avoidance for Nonholonomic Robots", IEEE
T-RO 2018, Remark 6). The centralized PIBT controller (v1) raises dd's throughput from 5.69 to
14.77/min. dd v1 also overlaps walls at shelf corners: a fast robot passing a corner sees it only when
it becomes the nearest wall, and the acceleration box cannot slow the robot down in time. hybff's
braking guard checks all wall segments; it is not used with dd.

## How one step works

`Simulation.step()` in `sim/simulation.py`, every `dt` = 0.1 s:

1. **Sense.** Each robot's LiDAR sees the neighbors within 141 px (20 body radii) that are not
   hidden behind walls or other robots (`sim/lidar.py`). It observes positions only; a neighbor's
   velocity is estimated from its position one step earlier.
2. **Avoid.** ORCA (`sim/orca.py`) turns each visible neighbor and up to three walls (the nearest
   one, the one opposite to it, the one ahead) into half-plane constraints on the velocity and
   solves a 2D linear program.
3. **Move.** Each robot computes its next state from the same snapshot. Motor `dd`
   (`Simulation._dd_move`): execute ORCA's effective-center velocity, which already respects the
   vehicle limits. Motor `hybff` (`AMR.plan_step` in `sim/vehicle.py`): steer toward ORCA's
   direction, drive at ORCA's speed (also limited by the wall braking distance, the path end and the
   robot ahead), then clamp to the vehicle limits (acceleration, angular acceleration, max speed,
   max turn rate) and integrate the unicycle model.
4. **Arrive.** A robot whose whole body is inside its goal cell counts as arrived and gets a new
   random goal and a new path.
5. **Check.** Any overlap is recorded in `collision_stop` / `collision_stop_reason`. Nothing is
   pushed apart; overlaps are reported, not hidden.

## Code

| File | Contents |
|---|---|
| `main.py` | entry point: viewer, headless run |
| `config.json`, `sim/config.py` | settings |
| `sim/simulation.py` | `Simulation` (LiDAR-ORCA) and `HybFFSimulation` (LiDAR-ORCA-HybFF): goals, step loop, ORCA step, ORCA-DD motor, speed limits, braking guard, collision check |
| `sim/vehicle.py` | `AMR`: robot state, unicycle model, path following, motor limits. `Path` |
| `sim/orca.py` | ORCA half-planes and the linear programs (port of RVO2) |
| `sim/lidar.py` | LiDAR visibility (occlusion by walls and robots) |
| `sim/theta_star.py` | Lazy Theta* grid planner |
| `sim/hybrid_astar.py`, `sim/_hybrid_astar_nb.py` | Hybrid-A* planner (search in numba) |
| `sim/walls.py` | map loading, wall distances, ray casts, inflated map for planning |
| `sim/viewer.py` | pygame viewer |
| `maps/cmpp_shelf.json` | the map |

To read the simulation state, e.g. for logging:

| | |
|---|---|
| `sim.t`, `sim.dt`, `sim.agents`, `sim.arrivals` | time, step, robots, arrival count |
| `amr.id`, `amr.pos`, `amr.theta`, `amr.v`, `amr.omega` | robot state |
| `amr.goal.x`, `amr.goal.y` | current goal |
| `amr.path.waypoints` | planned global path |
| `amr.visible_ids` | ids of the neighbors the LiDAR sees this step |
| `amr.vel_eff`, `amr.lp_status`, `sim.dd_stats` | motor `dd`: effective-center velocity, what ORCA relaxed, counters |
| `sim.map.obstacles`, `sim.walls.nearest_wall(p)` | wall polygons, gap and normal at a point |

```python
from main import make_sim
sim = make_sim("LiDAR-ORCA-HybFF", n=20, seed=0)
for _ in range(3000):          # 300 s
    sim.step()
    for a in sim.agents:
        print(sim.t, a.id, a.pos[0], a.pos[1], a.goal.x, a.goal.y)
```

## Configuration

`config.json`:

| Key | Default | Meaning |
|---|---|---|
| `map` | `cmpp_shelf` | file `maps/<map>.json` |
| `num_amrs` | 20 | number of robots |
| `seed` | 0 | random seed (spawn positions, goals) |
| `dt` | 0.1 | time step [s] |
| `amr_length`, `amr_width` | 10, 10 | body size [px] |
| `max_speed` | 14.37 | [px/s] |
| `accel` | 5.39 | acceleration and braking [px/s^2] |
| `max_angular_velocity` | 0.7854 | [rad/s] |
| `max_angular_accel` | 0.7854 | [rad/s^2] |
| `max_reverse_speed` | 5.39 | reverse speed limit [px/s], motor `dd` only |
| `motor` | `dd` | `dd` (ORCA-DD) or `hybff` (the original execution) |

Units are pixels and seconds; 1 px = 55.7 mm. The vehicle values come from a real AMR datasheet
(0.8 m/s forward, 0.3 m/s reverse, 0.3 m/s^2, 45 deg/s, 740 x 545 mm body; the 10 x 10 px body has
the same 787 mm rotating diameter). Runs are deterministic: the same seed gives the same result.

## Map format

`maps/cmpp_shelf.json`: `workspace_bounds` [minx, miny, maxx, maxy], `obstacles` (polygons, px)
and `grid` (cell size and counts). Goals are the centers of the grid cells whose center is free; a
robot arrives when its whole body is inside the cell.
