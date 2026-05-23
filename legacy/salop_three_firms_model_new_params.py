
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPS = 1e-10
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "salop_config.json"


def load_model_parameters(path: str | Path = DEFAULT_CONFIG_PATH):
    with Path(path).open("r", encoding="utf-8") as f:
        config = json.load(f)

    return {
        "tau": np.asarray(config["tau"], dtype=float),
        "mu": np.asarray(config["mu"], dtype=float),
        "beta": float(config["beta"]),
        "S": np.asarray(config["S"], dtype=float),
        "x0": np.asarray(config["x0"], dtype=float),
        "T": int(config["T"]),
    }


def wrap01(x: float) -> float:
    x = float(x) % 1.0
    return 0.0 if abs(x - 1.0) < 1e-12 else x


def circle_dist(x: float, y: float) -> float:
    z = abs(x - y)
    return min(z, 1.0 - z)


def merge_intervals(intervals, eps: float = 1e-10):
    cleaned = [(max(0.0, a), min(1.0, b)) for a, b in intervals if b - a > eps]
    if not cleaned:
        return []
    cleaned.sort()
    merged = [list(cleaned[0])]
    for a, b in cleaned[1:]:
        if a <= merged[-1][1] + eps:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a > eps]


def interval_length(intervals):
    return float(sum(b - a for a, b in intervals))


def intersect_intervals(intervals_a, intervals_b):
    out = []
    for a1, b1 in intervals_a:
        for a2, b2 in intervals_b:
            L, R = max(a1, a2), min(b1, b2)
            if R - L > EPS:
                out.append((L, R))
    return merge_intervals(out)


def build_affine_pieces(positions: np.ndarray):
    points = [0.0, 1.0]
    for x in positions:
        points.extend([wrap01(x), wrap01(x + 0.5)])

    points = sorted(points)
    bounds = []
    for p in points:
        if not bounds or abs(p - bounds[-1]) > 1e-10:
            bounds.append(p)

    bounds[0] = 0.0
    bounds[-1] = 1.0

    pieces = []
    for L, R in zip(bounds[:-1], bounds[1:]):
        if R - L <= EPS:
            continue

        p1 = L + (R - L) / 3.0
        p2 = L + 2.0 * (R - L) / 3.0

        coeffs = []
        for xi in positions:
            d1 = circle_dist(p1, xi)
            d2 = circle_dist(p2, xi)
            a = 1.0 if (d2 - d1) / (p2 - p1) > 0 else -1.0
            b = d1 - a * p1
            coeffs.append((a, b))

        pieces.append((L, R, coeffs))

    return pieces


def winner_subsegments(L: float, R: float, coeffs, tau: np.ndarray, extras: np.ndarray):
    m = np.zeros(3)
    c = np.zeros(3)

    for i, (a, b) in enumerate(coeffs):
        m[i] = tau[i] * a
        c[i] = tau[i] * b + extras[i]

    pts = [L, R]
    for i in range(3):
        for j in range(i + 1, 3):
            den = m[i] - m[j]
            if abs(den) <= 1e-12:
                continue
            x = (c[j] - c[i]) / den
            if L + EPS < x < R - EPS:
                pts.append(float(x))

    pts = sorted(pts)

    out = {0: [], 1: [], 2: []}
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= EPS:
            continue
        mid = 0.5 * (a + b)
        costs = np.array([m[i] * mid + c[i] for i in range(3)])
        winner = int(np.argmin(costs))
        out[winner].append((a, b))

    return out


def compute_attraction(positions: np.ndarray, tau: np.ndarray):
    A = {0: [], 1: [], 2: []}
    for L, R, coeffs in build_affine_pieces(positions):
        segs = winner_subsegments(L, R, coeffs, tau, np.zeros(3))
        for i in range(3):
            A[i].extend(segs[i])

    A = {i: merge_intervals(A[i]) for i in range(3)}
    q = np.array([interval_length(A[i]) for i in range(3)])
    return A, q


def compute_retention(positions: np.ndarray, tau: np.ndarray, S: np.ndarray, A_prev):
    pieces = build_affine_pieces(positions)
    R = {0: [], 1: [], 2: []}
    r = np.zeros(3)

    for incumbent in range(3):
        extras = np.zeros(3)
        for k in range(3):
            if k != incumbent:
                extras[k] = S[k, incumbent]

        retained = []
        for Lp, Rp, coeffs in pieces:
            allowed_piece = intersect_intervals([(Lp, Rp)], A_prev[incumbent])
            for L, R_ in allowed_piece:
                segs = winner_subsegments(L, R_, coeffs, tau, extras)
                retained.extend(segs[incumbent])

        R[incumbent] = merge_intervals(retained)
        prev_len = interval_length(A_prev[incumbent])
        r[incumbent] = interval_length(R[incumbent]) / prev_len if prev_len > 0 else 0.0

    return R, r


def compute_metrics(positions: np.ndarray, tau: np.ndarray, mu: np.ndarray, beta: float, S: np.ndarray, A_prev):
    A, q = compute_attraction(positions, tau)
    R, r = compute_retention(positions, tau, S, A_prev)
    ltv = mu / (1.0 - beta * r)
    Pi = q * ltv
    return {"A": A, "R": R, "q": q, "r": r, "ltv": ltv, "Pi": Pi}


def argmax_grid(func, grid_size: int):
    ys = np.linspace(0.0, 1.0, grid_size, endpoint=False)
    vals = np.array([func(y) for y in ys])
    best = vals.max()
    y_best = float(ys[np.where(vals >= best - 1e-12)[0][0]])
    return y_best, best


def firm_profit(y: float, idx: int, x_fixed: np.ndarray, tau: np.ndarray, mu: np.ndarray, beta: float, S: np.ndarray, A_prev):
    x = np.array(x_fixed, dtype=float)
    x[idx] = wrap01(y)
    return compute_metrics(x, tau, mu, beta, S, A_prev)["Pi"][idx]


def best_response(idx: int, x: np.ndarray, tau: np.ndarray, mu: np.ndarray, beta: float, S: np.ndarray, A_prev, grid_size: int):
    return argmax_grid(lambda y: firm_profit(y, idx, x, tau, mu, beta, S, A_prev), grid_size)


def solve_nash(x_init: np.ndarray, tau: np.ndarray, mu: np.ndarray, beta: float, S: np.ndarray, A_prev, max_outer: int = 8, tol: float = 1e-6, grid_size: int = 31):
    x = np.array(x_init, dtype=float)

    for _ in range(max_outer):
        x_new = np.zeros(3)
        for i in range(3):
            x_new[i], _ = best_response(i, x, tau, mu, beta, S, A_prev, grid_size)

        if np.max(np.abs(x_new - x)) < tol:
            return x_new

        x = x_new

    return x


def solve_followers(leader_idx: int, g: float, x_anchor: np.ndarray, tau: np.ndarray, mu: np.ndarray, beta: float, S: np.ndarray, A_prev, max_outer: int = 6, tol: float = 1e-6, grid_size: int = 21):
    followers = [i for i in range(3) if i != leader_idx]
    j, k = followers

    x = np.array(x_anchor, dtype=float)
    x[leader_idx] = wrap01(g)

    for _ in range(max_outer):
        yj, _ = best_response(j, x, tau, mu, beta, S, A_prev, grid_size)

        x_tmp = x.copy()
        x_tmp[j] = yj
        yk, _ = best_response(k, x_tmp, tau, mu, beta, S, A_prev, grid_size)

        x_new = x.copy()
        x_new[j] = yj
        x_new[k] = yk

        if max(abs(x_new[j] - x[j]), abs(x_new[k] - x[k])) < tol:
            return x_new

        x = x_new

    return x


def solve_stackelberg(leader_idx: int, x_init: np.ndarray, tau: np.ndarray, mu: np.ndarray, beta: float, S: np.ndarray, A_prev, leader_grid: int = 11, follower_grid: int = 21):
    gs = np.linspace(0.0, 1.0, leader_grid, endpoint=False)

    best_g = None
    best_val = -np.inf
    best_x = None

    for g in gs:
        x_candidate = solve_followers(leader_idx, g, x_init, tau, mu, beta, S, A_prev, grid_size=follower_grid)
        val = compute_metrics(x_candidate, tau, mu, beta, S, A_prev)["Pi"][leader_idx]

        if val > best_val + 1e-12 or (abs(val - best_val) <= 1e-12 and (best_g is None or g < best_g)):
            best_g = g
            best_val = val
            best_x = x_candidate

    return best_x


def run_dynamics(x0: np.ndarray, tau: np.ndarray, mu: np.ndarray, beta: float, S: np.ndarray, T: int = 5):
    regimes = {"N": None, "S1": 0, "S2": 1, "S3": 2}
    A0, _ = compute_attraction(x0, tau)
    history = {}

    for regime, leader in regimes.items():
        x_prev = np.array(x0, dtype=float)
        A_prev = {i: list(A0[i]) for i in range(3)}

        metric_rows = []
        position_rows = [{"t": 0, "firm": i + 1, "x": x_prev[i], "regime": regime} for i in range(3)]

        for t in range(1, T + 1):
            if regime == "N":
                x_t = solve_nash(x_prev, tau, mu, beta, S, A_prev)
            else:
                x_t = solve_stackelberg(leader, x_prev, tau, mu, beta, S, A_prev)

            metrics = compute_metrics(x_t, tau, mu, beta, S, A_prev)

            for i in range(3):
                metric_rows.append(
                    {
                        "t": t,
                        "firm": i + 1,
                        "regime": regime,
                        "x": x_t[i],
                        "q": metrics["q"][i],
                        "r": metrics["r"][i],
                        "ltv": metrics["ltv"][i],
                        "Pi": metrics["Pi"][i],
                        "W": metrics["Pi"].sum(),
                    }
                )
                position_rows.append({"t": t, "firm": i + 1, "x": x_t[i], "regime": regime})

            x_prev = x_t
            A_prev = metrics["A"]

        history[regime] = {
            "metrics": pd.DataFrame(metric_rows),
            "positions": pd.DataFrame(position_rows),
        }

    return history


params = load_model_parameters()
tau = params["tau"]
mu = params["mu"]
beta = params["beta"]
S = params["S"]
x0 = params["x0"]
T = params["T"]

history = run_dynamics(x0=x0, tau=tau, mu=mu, beta=beta, S=S, T=T)
all_metrics = pd.concat([v["metrics"] for v in history.values()], ignore_index=True)
all_positions = pd.concat([v["positions"] for v in history.values()], ignore_index=True)

print(all_metrics.groupby("regime").agg(mean_W=("W", "mean"), final_W=("W", lambda s: s.iloc[-1])))
print(all_metrics[all_metrics["t"] == T].sort_values(["regime", "firm"]))
