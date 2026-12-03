"""Compute planar Earth–Moon Lyapunov orbits with differential correction."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

MU = 0.01215058560962404
LENGTH_KM = 384_400.0
TIME_S = 375_132.0
RTOL = 2e-12
ATOL = 2e-14


def potential_terms(x, y):
    """Return the effective potential, gradient and Hessian."""
    offsets = np.array([[x + MU, y], [x - 1 + MU, y]])
    radius = np.linalg.norm(offsets, axis=1)
    masses = np.array([1 - MU, MU])
    position = np.array([x, y])
    potential = (position @ position) / 2 + np.sum(masses / radius)
    gradient = position - (masses / radius**3) @ offsets
    hessian = (1 - np.sum(masses / radius**3)) * np.eye(2)
    hessian += 3 * offsets.T @ ((masses / radius**5)[:, None] * offsets)
    return potential, gradient, hessian


def dynamics(_, augmented):
    x, y, vx, vy = augmented[:4]
    _, grad, hess = potential_terms(x, y)
    rate = np.array([vx, vy, grad[0] + 2 * vy, grad[1] - 2 * vx])
    jacobian = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [hess[0, 0], hess[0, 1], 0, 2],
        [hess[1, 0], hess[1, 1], -2, 0],
    ])
    transition = augmented[4:].reshape(4, 4)
    return np.concatenate((rate, (jacobian @ transition).ravel()))


def axis_crossing(_, augmented):
    return augmented[1]


axis_crossing.direction = -1
axis_crossing.terminal = True


def propagate(state, duration, *, crossing=False, sample_times=None):
    augmented = np.concatenate((state, np.eye(4).ravel()))
    result = solve_ivp(
        dynamics, (0, duration), augmented, method="DOP853",
        rtol=RTOL, atol=ATOL, max_step=0.08,
        events=axis_crossing if crossing else None, t_eval=sample_times,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result


def equilibrium(name):
    moon_x = 1 - MU
    bounds = (0.5, moon_x - 0.001) if name == "L1" else (moon_x + 0.001, 1.5)
    return brentq(lambda x: potential_terms(x, 0)[1][0], *bounds, xtol=1e-14)


def linear_seed(center, dx):
    # The imaginary eigenvalue gives the frequency of the planar center mode.
    _, _, hess = potential_terms(center, 0)
    a, b = hess[0, 0], hess[1, 1]
    coefficient = 4 - a - b
    omega_squared = (coefficient + np.sqrt(coefficient**2 - 4 * a * b)) / 2
    return -(omega_squared + a) * dx / 2


def correct_orbit(center, offset_km, vy_guess=None):
    dx = -offset_km / LENGTH_KM
    state = np.array([center + dx, 0.0, 0.0,
                      linear_seed(center, dx) if vy_guess is None else vy_guess])
    for _ in range(15):
        if state[3] <= 0:
            raise RuntimeError("Correction left the upward-crossing branch.")
        half = propagate(state, 4, crossing=True)
        if not half.t_events[0].size:
            raise RuntimeError("No downward crossing found.")
        crossing_state = half.y_events[0][0]
        vx_residual = crossing_state[2]
        if abs(vx_residual) < 3e-13:
            return state, 2 * half.t_events[0][0]
        phi = crossing_state[4:].reshape(4, 4)
        rate = dynamics(0, crossing_state)
        # The crossing time moves when the initial velocity changes.
        slope = phi[2, 3] - rate[2] * phi[1, 3] / crossing_state[3]
        state[3] -= vx_residual / slope
    raise RuntimeError("Half-period correction did not converge.")


def jacobi(state):
    x, y, vx, vy = state
    return 2 * potential_terms(x, y)[0] - vx**2 - vy**2


def run_study(output):
    rows = []
    plt.rcParams["svg.hashsalt"] = "earth-moon-lyapunov"
    plt.rcParams["svg.fonttype"] = "none"
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for name, ax in zip(("L1", "L2"), axes):
        center = equilibrium(name)
        previous_speed = None
        for offset in (350, 700, 1400, 2800):
            seed = None if previous_speed is None else previous_speed * 2
            state, period = correct_orbit(center, offset, seed)
            previous_speed = state[3]
            orbit = propagate(state, period, sample_times=np.linspace(0, period, 401))
            final = orbit.y[:, -1]
            position_error = np.linalg.norm(final[:2] - state[:2]) * LENGTH_KM
            velocity_error = np.linalg.norm(final[2:4] - state[2:]) * LENGTH_KM / TIME_S
            invariant_drift = max(abs(jacobi(s) - jacobi(state)) for s in orbit.y[:4].T)
            multipliers = np.linalg.eigvals(final[4:].reshape(4, 4))
            spectral_radius = float(max(abs(multipliers)))
            if position_error > 0.01 or velocity_error > 1e-7 or invariant_drift > 1e-10:
                raise RuntimeError(f"Verification failed for {name}, offset {offset} km")
            rows.append({
                "point": name, "offset_km": offset, "x0": f"{state[0]:.16g}",
                "vy0": f"{state[3]:.16g}", "period_days": f"{period * TIME_S / 86400:.8f}",
                "jacobi": f"{jacobi(state):.12f}", "closure_km": f"{position_error:.6e}",
                "closure_km_s": f"{velocity_error:.6e}", "jacobi_drift": f"{invariant_drift:.6e}",
                "planar_spectral_radius": f"{spectral_radius:.6f}",
            })
            ax.plot((orbit.y[0] - center) * LENGTH_KM, orbit.y[1] * LENGTH_KM,
                    label=f"{offset:,} km")
        ax.scatter(0, 0, marker="+", color="black", label=name)
        ax.set(title=f"Earth–Moon {name}", xlabel=f"x relative to {name} (km)",
               ylabel="y (km)", aspect="equal")
        ax.grid(alpha=0.2)
        ax.legend(title="Initial offset", fontsize=8, loc="upper right")
    output.mkdir(parents=True, exist_ok=True)
    figure.suptitle("Planar Lyapunov orbits in the rotating frame", weight="bold")
    figure.savefig(output / "orbits.svg", metadata={"Date": None})
    plt.close(figure)
    with (output / "orbits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['point']}  {row['offset_km']:4d} km  {row['period_days']} days  "
              f"closure {row['closure_km']} km  multiplier {row['planar_spectral_radius']}")


if __name__ == "__main__":
    run_study(Path("results"))
