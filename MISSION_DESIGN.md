# From Earth–Moon L1 to L2

What happens if you use the natural departure and arrival paths of two unstable orbits to plan a transfer? This study follows those paths, joins them with a burn and checks how the resulting trajectory holds up when the assumptions change.

## How the transfer was built

The design uses the planar circular restricted three-body problem. Earth and the Moon move on circular orbits, and the spacecraft does not affect their motion. Positions are normalized by the Earth–Moon distance. The work starts with a 4,700 km L1 orbit offset and a 2,800 km L2 orbit offset. Here an offset is the horizontal distance from the libration point to the initial point of the periodic orbit, not the orbit's maximum width.

1. Propagate two published JPL catalog states for one period and independently recover their periods with the existing differential corrector.
2. Use the stable and unstable eigenvectors of the full-period state transition matrices to trace manifold arcs. Start with a 10 km position perturbation and sample 36 phases on each side of each orbit.
3. Compare crossings on the surface of section at normalized `x = 0.965`. Use the 24 most promising sampled pairs to seed local searches. Match crossing position before computing the velocity jump. Repeat the section search using orbit energy matched through the Jacobi constant to test for a connection without a burn.
4. Starting from the manifold guesses, solve a fixed-time boundary-value problem on each coast. This places departure and arrival on the actual periodic orbits instead of on their perturbed copies. Count all three burns, including departure and insertion. Reject candidates with a position residual above 20 m or minimum nominal lunar altitude below 100 km.
5. Attempt a same-time two-burn transfer between the same endpoints using seven initial velocity guesses. The comparison covers only the branches these searches find.
6. Replay the selected burns without midcourse targeting in 1,000 circular-model trials. Each position component has an independent Gaussian error with 100 m standard deviation. Each component of each burn has an independent Gaussian error with 0.1 m/s standard deviation. The seed is fixed and Earth and lunar surface incursions are screened on a dense sample grid.
7. Replay the same burns in an inertial circular model, then with an elliptic lunar orbit and with a three-dimensional lunar trajectory from JPL Horizons DE441. For the DE441 case, the departure epoch is 1 January 2026 at 00:00 TDB. The spacecraft acceleration includes Earth and lunar point-mass gravity and the lunar acceleration of the geocentric origin. The replay holds the coast times and burn components fixed in Moon-aligned frames. No retargeting or solar gravity is included.

## What the simulations showed

![Rotating-frame transfer trajectory and histogram of arrival position misses](results/transfer.svg)

| Check | Result |
| --- | ---: |
| Candidate crossings matched in position | 5 |
| Refined candidates that passed closure and clearance checks | 3 |
| Selected transfer coast time | 34.77 days |
| Selected transfer total delta-v | 145.52 m/s |
| Minimum nominal lunar altitude | 5,813 km |
| Tighter independent replay position miss in the circular model | 4.68 m |
| Tighter independent replay velocity miss in the circular model | 0.000029 m/s |
| Sampled Earth or Moon impacts with uncorrected dispersions | 42 of 1,000 |
| Median arrival position miss among non-impact trials | 105,143 km |
| 95th-percentile position miss among non-impact trials | 1,462,535 km |
| DE441 lunar-motion replay at the selected epoch | Lunar impact after 13.39 days |

The two catalog orbits closed to within 2.2 mm in the circular model, and the recovered periods agreed with the tabulated periods within 0.1 microseconds. The matched-energy search still left a velocity gap of 98.34 m/s at its best position match. The seven starting guesses for the same-time two-burn problem produced no baseline that passed the constraints. Those outcomes apply to this search and do not rule out other connections.

The 145.52 m/s result is the sum of three impulses in the circular model. The section burn accounts for about 145.12 m/s. The independent replay integrates through both coasts using those three burns and never resets the position at the patch. Using a different frame and tighter tolerances gives a small terminal miss within that model, but the open-loop simulations show how quickly errors grow. Halving the maximum integration step in the DE441 replay reproduced the impact time. The 42 sampled impacts describe these stated assumptions and this seed. A real navigation system would use state estimates and correction maneuvers during the coast.

This is a numerical design study. An ephemeris-targeted solution would require a new optimization, solar perturbations and planned state updates and correction maneuvers.

## Reproduce

From the repository root:

```bash
python -m pip install -r requirements.txt
python lyapunov.py
OPENBLAS_NUM_THREADS=1 python transfer.py
python ephemeris_replay.py data/horizons-moon-de441.txt
```

The [transfer inputs](results/transfer-input.json) give the normalized initial and target states, burns and coast times. The [summary](results/transfer-summary.json), [catalog comparison](results/catalog-benchmark.csv) and [1,000 dispersion cases](results/dispersion.csv) preserve the numerical evidence. See [the DE441 result](results/ephemeris-replay.json) for the sourced lunar-motion check.

The [JPL periodic orbit catalog](https://ssd.jpl.nasa.gov/tools/periodic_orbits.html) provides the benchmark states, as reproduced in the [Epicycle example](https://genastro.github.io/Epicycle/Epicycle/dev/examples/Ex_LyapunovTransfer/). The section method follows the approach described in [JPL's Low-Energy Lunar Trajectory Design monograph](https://descanso.jpl.nasa.gov/monograph/series12/LunarTraj--03Chapter2Methodology.pdf). The [Horizons API documentation](https://ssd-api.jpl.nasa.gov/doc/horizons.html) explains the vector format. For the included Moon (301) vectors relative to Earth (399), [rerun the exact Horizons query](https://ssd.jpl.nasa.gov/api/horizons.api?format=text&COMMAND=%27301%27&CENTER=%27500%40399%27&EPHEM_TYPE=VECTORS&START_TIME=%272026-01-01%27&STOP_TIME=%272026-02-08%27&STEP_SIZE=%273%20h%27&CSV_FORMAT=YES&VEC_TABLE=2&OUT_UNITS=KM-S&REF_PLANE=FRAME).
