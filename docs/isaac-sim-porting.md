# Linux / Isaac Sim porting notes

## Existing source map

The frozen archive contains the reference implementation and should remain unchanged for provenance.

| Responsibility | Existing source inside the archive |
| --- | --- |
| Online reference lifecycle, sensing cadence, pending plans, release checks, and event logs | `old106/runner1019_r1.py` |
| Numerical plant loop, scene setup, state feedback, and reference updates | `old106/online_runner.py`, `old106/core_online.py`, and `old106/adaptive_city.py` |
| Local obstacle profile and configuration search | `old106/auto_planner.py`, `old106/motion_v10.py`, and `old106/sensor_v10.py` |
| Multi-stage prefix generation and rolling schedule | `old106/rolling1018_r1.py` |
| Trajectory parameterization and whole-prefix checks | `old106/moving_trajectory.py`, `old106/continuous1017.py`, and `old106/run_integration.py` |
| R1-D smoothing / planner entry | `old106/smooth1019_r1.py` |
| Independent comparison mechanisms | repository `comparison/mechanisms.py` |
| Earlier 6-DoF controller and vehicle model reference | `old106/original/python_sim/` |

The current online experiment uses a Python numerical plant. The presence of the earlier 6-DoF model does not mean that the online runner is already connected to Isaac Sim.

## Adapter responsibilities

The Isaac Sim implementation should isolate simulator-specific code from the planner:

1. **Scene and geometry:** create the corridor and five UAV bodies from USD assets; expose obstacle geometry to the planner in the same world frame and with explicit body/clearance margins.
2. **State interface:** at each simulation step, provide simulation time and per-UAV position and velocity arrays to the reference manager. Keep units, frame conventions, agent ordering, and update timing explicit.
3. **Finite-range sensing:** implement the observation contract used by `Sensor.sense()` and `Sensor.snapshot()`. The reference experiments assume ideal, static AABBs and a 24 m query radius; any Isaac sensor model or map uncertainty changes that assumption and must be reported.
4. **Reference execution:** convert each committed position/velocity/acceleration reference into the chosen Isaac Sim vehicle/controller interface. Preserve old-prefix execution, release-time checks, and safe fallback semantics.
5. **Logging and acceptance:** record actual state, planner events, observed obstacles, trajectory checks, passage counts, coverage, tracking error, and simulation-step time so the existing metrics can be compared on matching definitions.

Do not infer safety from the graph search alone. Preserve the final whole-trajectory checks and clearly distinguish sampled numerical certification from a formal continuous-time guarantee.

## Suggested integration sequence

1. Reproduce the Python CPU reference on Linux and retain its run directory as the migration baseline.
2. Add the Isaac Sim adapter in a separate package; avoid edits inside the frozen archive.
3. First compare one-step state, frame, units, and sensor outputs against the reference interface.
4. Run a stationary and a short corridor smoke scenario before enabling online replanning.
5. Compare complete task metrics and failure cases using the same task gates; label Isaac-specific sensing, physics, and controller changes as separate conditions.

The current repository has not yet run in a Linux Isaac Sim installation. Isaac Sim version, GPU/driver, physics settings, controller mapping, and sensor configuration must be recorded when that port is implemented.
