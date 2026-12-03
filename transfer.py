"""Find and verify impulsive transfers between planar Earth–Moon Lyapunov orbits."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, brentq

from lyapunov import MU, LENGTH_KM, TIME_S, dynamics, equilibrium, correct_orbit, jacobi

MOON = np.array([1 - MU, 0.0])
EARTH = np.array([-MU, 0.0])
VU = LENGTH_KM / TIME_S
MOON_RADIUS = 1737.4 / LENGTH_KM
IDENTITY = np.eye(4).ravel()
SECTION = 0.965  # x between L1 and Moon; all intersections use the same section.


def flow(state, time, *, variational=False, dense=False, events=None, tight=False):
    initial = np.r_[state, IDENTITY] if variational else state
    rhs = dynamics if variational else planar_rhs
    tol = 2e-12 if tight else 2e-10
    result = solve_ivp(rhs, (0, time), initial, rtol=tol, atol=tol / 100,
                       method="DOP853", dense_output=dense, events=events, max_step=0.1)
    if not result.success:
        raise RuntimeError(result.message)
    return result


def planar_rhs(_, state):
    x, y, vx, vy = state
    d1, d2 = x + MU, x - 1 + MU
    earth = (1 - MU) / (d1 * d1 + y * y)**1.5
    moon = MU / (d2 * d2 + y * y)**1.5
    return np.array([vx, vy, x + 2 * vy - earth * d1 - moon * d2,
                     y - 2 * vx - (earth + moon) * y])


def surface(_, s):
    return np.linalg.norm(s[:2] - MOON) - MOON_RADIUS


surface.terminal = True


def earth_surface(_, s):
    return np.linalg.norm(s[:2] - EARTH) - EARTH_RADIUS


EARTH_RADIUS = 6378.137 / LENGTH_KM
earth_surface.terminal = True


def section(_, s):
    return s[0] - SECTION


section.terminal = True


def orbit(name, offset, vy_guess=None):
    state, period = correct_orbit(equilibrium(name), offset, vy_guess)
    trajectory = flow(state, period, variational=True, dense=True, tight=True)
    return state, period, trajectory


def arc(orbit_data, phase, sign, stable):
    _, period, trajectory = orbit_data
    values, vectors = np.linalg.eig(trajectory.y[4:, -1].reshape(4, 4))
    index = np.argmin(abs(values)) if stable else np.argmax(abs(values))
    direction = vectors[:, index].real
    if direction[0] < 0:
        direction = -direction
    current = trajectory.sol((phase % 1) * period)
    perturbation = current[4:].reshape(4, 4) @ direction
    seed = current[:4] + sign * (10 / LENGTH_KM) * perturbation / np.linalg.norm(perturbation[:2])
    flight = flow(seed, -6 if stable else 6, events=(section, surface))
    if flight.t_events[0].size:
        return flight.y_events[0][0], abs(flight.t_events[0][0])


def assess_sections(orbits):
    tables = []
    for stable, orbit_data in enumerate(orbits):
        records = []
        for sign in (-1, 1):
            for phase in np.linspace(0, 1, 36, endpoint=False):
                crossing = arc(orbit_data, phase, sign, stable)
                if crossing is not None:
                    records.append((phase, sign, *crossing))
        tables.append(records)
    return tables


def trimmed_patch(orbits, tables):
    pairs = sorted(
        ((abs(a[2][1] - b[2][1]) + 0.2 * np.linalg.norm(a[2][2:] - b[2][2:]), a, b)
         for a in tables[0] for b in tables[1]), key=lambda row: row[0],
    )
    candidates = []
    for _, first, second in pairs[:24]:
        def states(p):
            return arc(orbits[0], p[0], first[1], False), arc(orbits[1], p[1], second[1], True)

        def residual(p):
            a, b = states(p)
            if a is None or b is None:
                return np.array([10.0, 0.0])
            return np.array([a[0][1] - b[0][1], 0.03 * (p[0] - first[0])])

        p0 = np.array([first[0], second[0]])
        fit = least_squares(residual, p0, bounds=(p0 - .06, p0 + .06),
                            diff_step=1e-5, max_nfev=25, gtol=1e-12)
        a, b = states(fit.x)
        if a is None or b is None:
            continue
        # Trim the remaining position mismatch by solving for the arrival phase.
        def gap(phase):
            crossing = arc(orbits[1], phase, second[1], True)
            if crossing is None:
                raise ValueError("Section crossing lost")
            return a[0][1] - crossing[0][1]

        try:
            phase = brentq(gap, fit.x[1] - .012, fit.x[1] + .012, xtol=2e-12)
        except ValueError:
            continue
        b = arc(orbits[1], phase, second[1], True)
        if np.linalg.norm(a[0][:2] - b[0][:2]) > 1e-8:
            continue
        candidates.append((np.linalg.norm(a[0][2:] - b[0][2:]), fit.x[0], phase,
                           first[1], second[1], a, b))
    return sorted(candidates, key=lambda row: row[0])


def shooting(initial, goal_position, duration, guess):
    """Solve for the two initial velocity components at a fixed coast time."""
    def evaluate(velocity):
        result = flow(np.r_[initial, velocity], duration, variational=True,
                      events=(surface, earth_surface), tight=True)
        if result.t[-1] < duration:
            raise ValueError("Shooting trial intersected a primary.")
        final = result.y[:, -1]
        return final[:2] - goal_position, final[4:].reshape(4, 4)[:2, 2:]

    fit = least_squares(lambda v: evaluate(v)[0], guess, jac=lambda v: evaluate(v)[1],
                        max_nfev=30, gtol=2e-13, xtol=2e-13, ftol=2e-13)
    if np.linalg.norm(fit.fun) > 2e-8:
        raise ValueError("Position shooting did not converge")
    leg = flow(np.r_[initial, fit.x], duration, dense=True, tight=True)
    return leg


def variant_rhs(eccentricity):
    """Planar elliptic restricted model in inertial barycentric coordinates."""
    def rhs(t, state):
        eccentric_anomaly = t
        for _ in range(7):
            eccentric_anomaly -= (
                eccentric_anomaly - eccentricity * np.sin(eccentric_anomaly) - t
            ) / (1 - eccentricity * np.cos(eccentric_anomaly))
        relative = np.array([np.cos(eccentric_anomaly) - eccentricity,
                             np.sqrt(1 - eccentricity**2) * np.sin(eccentric_anomaly)])
        near_earth = state[:2] + MU * relative
        near_moon = state[:2] - (1 - MU) * relative
        acceleration = -(1 - MU) * near_earth / np.linalg.norm(near_earth)**3
        acceleration -= MU * near_moon / np.linalg.norm(near_moon)**3
        return np.r_[state[2:], acceleration]
    return rhs


def rotation(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def benchmark():
    # JPL catalog states reproduced in Epicycle.jl's Lyapunov transfer example.
    cases = (
        ("L1", 0.81596252146384562, 0.20722124749217649, 2.8447547942812985),
        ("L2", 1.1182825695532028, 0.18601928389638619, 3.4205694071950448),
    )
    rows = []
    for name, x, vy, period in cases:
        state = np.array([x, 0, 0, vy])
        reference_end = flow(state, period, tight=True).y[:, -1]
        corrected, computed_period = correct_orbit(
            equilibrium(name), (equilibrium(name) - x) * LENGTH_KM, vy
        )
        rows.append({
            "point": name, "catalog_jacobi": jacobi(state),
            "catalog_closure_km": np.linalg.norm(reference_end[:2] - state[:2]) * LENGTH_KM,
            "period_difference_seconds": abs(computed_period - period) * TIME_S,
            "vy_difference_m_s": abs(corrected[3] - vy) * VU * 1000,
        })
    return rows


def clearance(leg, duration):
    from scipy.optimize import minimize_scalar

    times = np.linspace(0, duration, 350)
    distance = lambda t: np.linalg.norm(leg.sol(t)[:2].T - MOON, axis=-1)
    distances = distance(times)
    candidates = [distances[0], distances[-1]]
    for i in np.flatnonzero((distances[1:-1] < distances[:-2])
                            & (distances[1:-1] < distances[2:])) + 1:
        result = minimize_scalar(distance, bounds=(times[i - 1], times[i + 1]),
                                 method="bounded", options={"xatol": 1e-12})
        candidates.append(result.fun)
    return (min(candidates) - MOON_RADIUS) * LENGTH_KM


def refine(orbits, candidates):
    solutions = []
    for candidate in candidates:
        _, p1, p2, _, _, a, b = candidate
        departure = orbits[0][2].sol((p1 % 1) * orbits[0][1])[:4]
        arrival = orbits[1][2].sol((p2 % 1) * orbits[1][1])[:4]
        try:
            outbound = shooting(departure[:2], a[0][:2], a[1], departure[2:])
            inbound = shooting(a[0][:2], arrival[:2], b[1], b[0][2:])
        except (ValueError, RuntimeError):
            continue
        burns = np.array([outbound.y[2:4, 0] - departure[2:],
                          inbound.y[2:4, 0] - outbound.y[2:4, -1],
                          arrival[2:] - inbound.y[2:4, -1]])
        altitude = min(clearance(outbound, a[1]), clearance(inbound, b[1]))
        error = max(np.linalg.norm(outbound.y[:2, -1] - a[0][:2]),
                    np.linalg.norm(inbound.y[:2, -1] - arrival[:2])) * LENGTH_KM
        if error < 0.02 and altitude > 100:
            cost = np.sum(np.linalg.norm(burns, axis=1))
            solutions.append((cost, departure, arrival, burns, a[1], b[1], altitude,
                              error, outbound, inbound))
    return sorted(solutions, key=lambda row: row[0])


def batch_flight(initial, duration):
    """Propagate an ensemble with a common clock, retaining each minimum altitude."""
    count = len(initial)

    def rhs(_, flat):
        x, y, vx, vy = flat.reshape(count, 4).T
        d1, d2 = x + MU, x - 1 + MU
        g1 = (1 - MU) / np.maximum(d1 * d1 + y * y, EARTH_RADIUS**2)**1.5
        # Freeze the force at the lunar surface for impact cases only.
        g2 = MU / np.maximum(d2 * d2 + y * y, MOON_RADIUS**2)**1.5
        return np.column_stack((vx, vy, x + 2 * vy - g1 * d1 - g2 * d2,
                                y - 2 * vx - (g1 + g2) * y)).ravel()

    result = solve_ivp(rhs, (0, duration), initial.ravel(),
                       t_eval=np.linspace(0, duration, 2501), method="DOP853",
                       rtol=2e-9, atol=2e-11, max_step=.035)
    if not result.success:
        raise RuntimeError(result.message)
    positions = result.y.reshape(count, 4, -1)[:, :2, :]
    moon_distance = np.linalg.norm(positions - MOON[None, :, None], axis=1)
    earth_distance = np.linalg.norm(positions - EARTH[None, :, None], axis=1)
    sampled_hit = np.any((moon_distance <= MOON_RADIUS) | (earth_distance <= EARTH_RADIUS), axis=1)
    return result.y[:, -1].reshape(count, 4).copy(), sampled_hit


def dispersion(departure, arrival, burns, t1, t2):
    rng = np.random.default_rng(20261203)
    count = 1000
    position_error = rng.normal(0, 0.1 / LENGTH_KM, (count, 2))
    velocity_error = rng.normal(0, 0.0001 / VU, (3, count, 2))
    state = np.tile(departure, (count, 1))
    state[:, :2] += position_error
    state[:, 2:] += burns[0] + velocity_error[0]
    state, first_min = batch_flight(state, t1)
    state[:, 2:] += burns[1] + velocity_error[1]
    state, second_min = batch_flight(state, t2)
    state[:, 2:] += burns[2] + velocity_error[2]
    missed = np.linalg.norm(state[:, :2] - arrival[:2], axis=1) * LENGTH_KM
    speed = np.linalg.norm(state[:, 2:] - arrival[2:], axis=1) * VU * 1000
    hit = first_min | second_min
    return missed, speed, hit


def inertial_state(t, state):
    r = rotation(t)
    position = r @ state[:2]
    velocity = r @ (state[2:] + np.array([-state[1], state[0]]))
    return np.r_[position, velocity]


def model_sensitivity(departure, arrival, burns, t1, t2, eccentricity):
    current = inertial_state(0, departure)
    rhs = variant_rhs(eccentricity)
    for begin, end, burn in ((0, t1, burns[0]), (t1, t1 + t2, burns[1])):
        current[2:] += rotation(begin) @ burn
        result = solve_ivp(rhs, (begin, end), current, method="DOP853",
                           rtol=2e-12, atol=2e-14, max_step=.06)
        if not result.success:
            raise RuntimeError(result.message)
        current = result.y[:, -1].copy()
    current[2:] += rotation(t1 + t2) @ burns[2]
    target = inertial_state(t1 + t2, arrival)
    return np.linalg.norm(current[:2] - target[:2]) * LENGTH_KM


def direct_baseline(departure, arrival, duration):
    guesses = (departure[2:], (arrival[:2] - departure[:2]) / duration,
               np.array([.15, -.15]), np.array([.05, .15]),
               np.array([-.10, -.25]), np.array([.30, -.10]), np.array([.25, .20]))
    costs = []
    for guess in guesses:
        try:
            leg = shooting(departure[:2], arrival[:2], duration, guess)
            error = np.linalg.norm(leg.y[:2, -1] - arrival[:2]) * LENGTH_KM
            if clearance(leg, duration) >= 100 and error < 0.02:
                cost = (np.linalg.norm(leg.y[2:4, 0] - departure[2:])
                        + np.linalg.norm(arrival[2:] - leg.y[2:4, -1]))
                costs.append(cost)
        except (ValueError, RuntimeError):
            continue
    return min(costs) * VU * 1000 if costs else None


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    benchmark_rows = benchmark()
    print("Catalog benchmark", benchmark_rows, flush=True)
    if any(row["catalog_closure_km"] > 0.02 or abs(row["period_difference_seconds"]) > .1
           for row in benchmark_rows):
        raise RuntimeError("Catalog benchmark failed")
    first = orbit("L1", 4700)
    second = orbit("L2", 2800)
    matched_offset = brentq(lambda dx: jacobi(orbit("L1", dx, .14)[0]) - jacobi(second[0]), 5600, 5750)
    matched_first = orbit("L1", matched_offset, .14)
    nominal = (first, second)
    tables = assess_sections(nominal)
    equal_tables = assess_sections((matched_first, second))
    equal_candidates = trimmed_patch((matched_first, second), equal_tables)
    candidates = trimmed_patch(nominal, tables)
    solutions = refine(nominal, candidates)
    if not solutions:
        raise RuntimeError("No matching manifold patches survived exact-endpoint shooting.")
    cost, departure, arrival, burns, t1, t2, altitude, error, outbound, inbound = solutions[0]
    print("Selected", cost * VU * 1000, (t1 + t2) * TIME_S / 86400, altitude, error, flush=True)
    circular_miss = model_sensitivity(departure, arrival, burns, t1, t2, 0)
    if circular_miss > .10:
        raise RuntimeError(f"Rotating and inertial circular solutions disagree: {circular_miss:.6g} km.")
    print("Running 1,000 dispersion cases", flush=True)
    missed, speed, hit = dispersion(departure, arrival, burns, t1, t2)
    print("Solving same-time baseline", flush=True)
    baseline = direct_baseline(departure, arrival, t1 + t2)
    print("Baseline", baseline, "dispersion", np.percentile(missed[~hit], [50, 95]), flush=True)
    summary = {
        "crossings": [len(table) for table in tables],
        "position_matched_seeds": len(candidates),
        "verified_candidates": len(solutions),
        "departure_jacobi": jacobi(first[0]), "arrival_jacobi": jacobi(second[0]),
        "matched_energy_l1_offset_km": matched_offset,
        "matched_energy_crossings": [len(table) for table in equal_tables],
        "matched_energy_best_section_velocity_gap_m_s":
            equal_candidates[0][0] * VU * 1000 if equal_candidates else None,
        "total_delta_v_m_s": cost * VU * 1000,
        "burns_m_s": np.linalg.norm(burns, axis=1).tolist(),
        "coast_days": (t1 + t2) * TIME_S / 86400,
        "minimum_lunar_altitude_km": altitude,
        "max_position_shooting_error_km": error,
        "two_burn_same_time_delta_v_m_s": baseline,
        "inertial_circular_replay_miss_km": circular_miss,
        "elliptic_e_0_055_replay_miss_km":
            model_sensitivity(departure, arrival, burns, t1, t2, .055),
        "dispersion_cases": len(missed),
        "sampled_impact_cases": int(hit.sum()),
        "median_error_km": float(np.median(missed[~hit])),
        "p95_error_km": float(np.percentile(missed[~hit], 95)),
        "p95_velocity_error_m_s": float(np.percentile(speed[~hit], 95)),
    }
    summary["burns_m_s"] = [value * VU * 1000 for value in summary["burns_m_s"]]
    output = Path("results")
    output.mkdir(exist_ok=True)
    (output / "transfer-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    replay_input = {
        "departure": departure.tolist(), "arrival": arrival.tolist(),
        "burns": burns.tolist(), "coast_times": [t1, t2],
        "length_km": LENGTH_KM, "time_s": TIME_S,
    }
    (output / "transfer-input.json").write_text(json.dumps(replay_input, indent=2) + "\n")
    write_csv(output / "catalog-benchmark.csv", benchmark_rows)
    write_csv(output / "dispersion.csv", [
        {"case": i + 1, "position_miss_km": miss, "velocity_miss_m_s": v,
         "sampled_impact": int(impact)}
        for i, (miss, v, impact) in enumerate(zip(missed, speed, hit))
    ])
    plots(output, first, second, outbound, inbound, t1, t2, missed[~hit])
    print(json.dumps(summary, indent=2))


def plots(output, first, second, outbound, inbound, t1, t2, missed):
    plt.rcParams.update({"svg.hashsalt": "earth-moon-transfer", "svg.fonttype": "none"})
    figure, (ax, stats) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for item, name in ((first, "L1 family member"), (second, "L2 family member")):
        path = item[2].sol(np.linspace(0, item[1], 350))
        ax.plot((path[0] - MOON[0]) * LENGTH_KM, path[1] * LENGTH_KM, label=name)
    for leg, duration, name in ((outbound, t1, "Outbound leg"), (inbound, t2, "Inbound leg")):
        points = leg.sol(np.linspace(0, duration, 700))
        ax.plot((points[0] - MOON[0]) * LENGTH_KM, points[1] * LENGTH_KM, label=name)
    impulse_position = inbound.y[:2, 0] - MOON
    ax.scatter(*(impulse_position * LENGTH_KM), color="black", marker="x", label="Patch burn")
    ax.add_patch(plt.Circle((0, 0), 1737.4, color="#a6abb6", label="Moon"))
    ax.set(title="Transfer in the rotating frame", xlabel="x from Moon (km)",
           ylabel="y from Moon (km)", aspect="equal")
    ax.legend(fontsize=7)
    stats.hist(missed, bins=32, color="#28749b")
    stats.axvline(np.percentile(missed, 95), color="#c24828", linestyle="--", label="95th percentile")
    stats.set(title="Open-loop dispersion", xlabel="Arrival position miss (km)", ylabel="Cases")
    stats.legend(fontsize=8)
    figure.savefig(output / "transfer.svg", metadata={"Date": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
