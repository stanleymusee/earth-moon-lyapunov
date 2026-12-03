# Earth–Moon Lyapunov Orbits

If you start a spacecraft near Earth–Moon L1 with the right sideways speed, it can trace a loop and return to the same position **and** velocity. A small change in that starting speed can send it away from the loop. This project finds those starting speeds for eight orbits around L1 and L2 and measures how sensitive each orbit is to small disturbances.

> **Mission design study:** [From Earth–Moon L1 to L2](MISSION_DESIGN.md) builds a transfer with manifold arcs, three burns, 1,000 dispersion runs and a JPL DE441 replay.

![Eight computed Lyapunov orbits, shown relative to Earth–Moon L1 and L2](results/orbits.svg)

## What I set out to check

Can a simple starting guess from the linearized equations be corrected into a closed orbit? The script starts at a specified distance to the left of L1 or L2, on the line through Earth and the Moon. It starts the spacecraft moving upward and adjusts that initial speed until the next crossing of the line has zero horizontal velocity. In the circular restricted three-body problem, symmetry then gives the second half of the orbit.

The correction uses the state transition matrix to account for two effects of changing the starting speed. It changes the velocity at the crossing, and it changes when the crossing happens. After doubling the crossing time, the script integrates a full orbit independently of the half-period event and checks position closure, velocity closure and drift in the Jacobi constant.

## What the runs showed

| Family | Starting offsets | Period | Largest planar multiplier magnitude |
| --- | --- | --- | --- |
| L1 | 350, 700, 1,400 and 2,800 km | 11.687–11.742 days | 2,592–2,674 |
| L2 | 350, 700, 1,400 and 2,800 km | 14.646–14.655 days | 1,440–1,453 |

The largest position mismatch after one period was about **0.42 mm within the model**, and the largest change in the nondimensional Jacobi constant was below **4 × 10⁻¹⁴**. The full-period state transition matrix also has an eigenvalue with magnitude above 1 for every orbit. The loop closes numerically, but a small disturbance along the corresponding unstable direction grows from one orbit to the next.

The model puts Earth and the Moon on circular orbits and treats the spacecraft as massless. The closure figures measure numerical consistency in that idealized system. A mission trajectory would require an ephemeris model and an analysis of navigation errors and station keeping.

## Run it

From the repository directory, using Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python lyapunov.py
```

The script regenerates [the plot](results/orbits.svg) and [the results CSV](results/orbits.csv). The CSV reports normalized initial conditions in the rotating frame, with initial y and horizontal velocity equal to zero. Periods and closure errors use physical units.

The Earth–Moon mass ratio and the rotating-frame convention come from the [NASA/JPL Three-Body Periodic Orbits API](https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html). The length and time scales follow the [NASA technical paper on transfers between libration point orbits](https://ntrs.nasa.gov/api/citations/20210021654/downloads/Multi_Objective_Reinforcement_Learning_for_Low_Thrust_Transfer_Design_between_Libration_Point_Orbits.pdf#page=3). The initial conditions and results in this repository were computed by the script.
