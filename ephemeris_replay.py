"""Replay the three burns using Earth-centered JPL Horizons lunar vectors."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline

from lyapunov import MU


def load_vectors(path):
    """Read Horizons CSV vectors between its SOE and EOE markers."""
    lines = path.read_text().splitlines()
    start, stop = lines.index("$$SOE"), lines.index("$$EOE")
    values = np.array([[float(row[0]), *map(float, row[2:8])]
                       for row in csv.reader(lines[start + 1:stop]) if row])
    if len(values) < 4 or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("Provide at least four increasing TDB vector epochs.")
    check_radius = np.linalg.norm(values[:, 1:4], axis=1)
    if np.any((check_radius < 300_000) | (check_radius > 450_000)):
        raise ValueError("Expected Earth-centered lunar positions in kilometers.")
    return values


def unit(vector):
    return vector / np.linalg.norm(vector)


def orientation(position, velocity):
    x = unit(position)
    z = unit(np.cross(position, velocity))
    return np.column_stack((x, np.cross(z, x), z))


def replay(values, recipe, step_hours=0.25):
    """Integrate Earth and lunar gravity using externally supplied lunar motion."""
    length, time = recipe["length_km"], recipe["time_s"]
    t1, t2 = recipe["coast_times"]
    times = (values[:, 0] - values[0, 0]) * 86400 / time
    if times[-1] < t1 + t2:
        raise ValueError("Lunar vectors must cover both coasts.")
    if max(np.diff(times) * time / 3600) > 3.001:
        raise ValueError("Use lunar vector spacing of three hours or less.")
    moon = CubicHermiteSpline(times, values[:, 1:4] / length,
                              values[:, 4:] * time / length, axis=0)
    moon_velocity = moon.derivative()

    def frame(t):
        rotation = orientation(moon(t), moon_velocity(t))
        # One-second centered difference, or an inward difference at the first epoch.
        delta = 1 / time
        left, right = max(0, t - delta), min(times[-1], t + delta)
        derivative = (orientation(moon(right), moon_velocity(right))
                      - orientation(moon(left), moon_velocity(left))) / (right - left)
        return rotation, derivative

    def translate(t, state):
        rotation, derivative = frame(t)
        rotating_position = np.r_[state[:2], 0] + np.array([MU, 0, 0])
        return np.r_[rotation @ rotating_position,
                     rotation @ np.r_[state[2:], 0] + derivative @ rotating_position]

    def rhs(t, state):
        r = state[:3]
        moon_position = moon(t)
        relative = moon_position - r
        acceleration = -(1 - MU) * r / np.linalg.norm(r)**3
        acceleration += MU * (relative / np.linalg.norm(relative)**3
                              - moon_position / np.linalg.norm(moon_position)**3)
        return np.r_[state[3:], acceleration]

    def impact(t, s):
        return np.linalg.norm(s[:3] - moon(t)) * length - 1737.4

    impact.terminal = True
    burns = np.asarray(recipe["burns"])
    state = translate(0, recipe["departure"])
    for index, (start, stop) in enumerate(((0, t1), (t1, t1 + t2))):
        state[3:] += frame(start)[0] @ np.r_[burns[index], 0]
        result = solve_ivp(rhs, (start, stop), state, events=impact, method="DOP853",
                           rtol=2e-11, atol=2e-13, max_step=step_hours * 3600 / time)
        if not result.success:
            raise RuntimeError(result.message)
        if result.t_events[0].size:
            return {"lunar_impact_days_after_start": float(result.t[-1] * time / 86400)}
        state = result.y[:, -1].copy()
    final_time = t1 + t2
    state[3:] += frame(final_time)[0] @ np.r_[burns[2], 0]
    target = translate(final_time, recipe["arrival"])
    return {
        "start_jd_tdb": float(values[0, 0]),
        "arrival_position_miss_km": float(np.linalg.norm(state[:3] - target[:3]) * length),
        "arrival_velocity_miss_m_s":
            float(np.linalg.norm(state[3:] - target[3:]) * length / time * 1000),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path, help="Horizons Moon-relative-to-Earth vector file")
    parser.add_argument("--recipe", type=Path, default=Path("results/transfer-input.json"))
    args = parser.parse_args()
    print(json.dumps(replay(load_vectors(args.vectors), json.loads(args.recipe.read_text())),
                     indent=2))
