from typing import Dict, Optional, Tuple

import numpy as np

from .arcs import build_affine_pieces, winner_subsegments
from .geometry import EPS, Intervals, circular_delta, interval_length, intersect_intervals, merge_intervals, wrap01, wrap_array

_LOGIT_GRID_CACHE: Dict[int, np.ndarray] = {}


def compute_attraction(
    positions: np.ndarray,
    tau: np.ndarray,
    pieces: Optional[list] = None,
) -> Tuple[Dict[int, Intervals], np.ndarray]:
    """
    Compute attraction areas A_i and market shares q_i = |A_i|.
    """
    x = wrap_array(positions)
    tau = np.asarray(tau, dtype=float)
    n = len(x)

    A = {i: [] for i in range(n)}

    if pieces is None:
        pieces = build_affine_pieces(x)

    for L, R, coeffs in pieces:
        extras = np.zeros(n)
        segs = winner_subsegments(L, R, coeffs, tau, extras)

        for i in range(n):
            A[i].extend(segs[i])

    A = {i: merge_intervals(A[i]) for i in range(n)}
    q = np.array([interval_length(A[i]) for i in range(n)])

    return A, q


def _logit_grid(grid_size: int) -> np.ndarray:
    if grid_size not in _LOGIT_GRID_CACHE:
        _LOGIT_GRID_CACHE[grid_size] = (np.arange(grid_size, dtype=float) + 0.5) / grid_size

    return _LOGIT_GRID_CACHE[grid_size]


def _logit_probabilities(
    positions: np.ndarray,
    tau: np.ndarray,
    sigma: float,
    z: np.ndarray,
    extras: Optional[np.ndarray] = None,
) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("logit_sigma must be positive")

    x = wrap_array(positions)
    tau = np.asarray(tau, dtype=float)

    if extras is None:
        extras = np.zeros(len(x))
    else:
        extras = np.asarray(extras, dtype=float)

    distances = np.abs(circular_delta(z[:, None], x[None, :]))
    costs = distances * tau[None, :] + extras[None, :]
    utilities = -costs / sigma
    utilities -= np.max(utilities, axis=1, keepdims=True)
    weights = np.exp(utilities)

    return weights / np.sum(weights, axis=1, keepdims=True)


def compute_attraction_logit(
    positions: np.ndarray,
    tau: np.ndarray,
    sigma: float,
    grid_size: int = 1001,
) -> Tuple[Dict[object, object], np.ndarray]:
    """
    Compute probabilistic attraction shares under logit consumer choice.

    A["_logit_prob"][k, i] is the probability that grid consumer k chooses
    firm i. The grid is used for numerical integration over the circle.
    """
    z = _logit_grid(grid_size)
    P = _logit_probabilities(positions, tau, sigma=sigma, z=z)
    q = np.mean(P, axis=0)

    A: Dict[object, object] = {
        "_mode": "logit",
        "_z": z,
        "_prob": P,
        "_sigma": float(sigma),
    }

    return A, q


def compute_retention(
    positions: np.ndarray,
    tau: np.ndarray,
    S: np.ndarray,
    A_prev: Dict[int, Intervals],
    pieces: Optional[list] = None,
) -> Tuple[Dict[int, Intervals], np.ndarray]:
    """
    Compute retention areas R_i and retention rates r_i.

    Convention:
        S[origin, target] = switching cost when consumer moves
                            from origin firm to target firm.
        S[i, i] = 0.
    """
    transition = compute_transition_flows(
        positions,
        tau,
        S,
        A_prev,
        pieces=pieces,
    )

    return transition["R"], transition["r"]


def compute_transition_flows(
    positions: np.ndarray,
    tau: np.ndarray,
    S: np.ndarray,
    A_prev: Dict[int, Intervals],
    pieces: Optional[list] = None,
) -> Dict[str, object]:
    """
    Compute period-t demand by moving previous-period areas through flows.

    flows[origin, target] is the measure of consumers who belonged to
    previous area origin and choose target in the current period by minimizing

        tau[target] * distance_on_circle(z, positions[target])
        + S[origin, target].
    """
    x = wrap_array(positions)
    tau = np.asarray(tau, dtype=float)
    S = np.asarray(S, dtype=float)

    n = len(x)
    if pieces is None:
        pieces = build_affine_pieces(x)

    A = {i: [] for i in range(n)}
    R = {i: [] for i in range(n)}
    flows = np.zeros((n, n), dtype=float)

    for origin in range(n):
        extras = S[origin, :].copy()

        for Lp, Rp, coeffs in pieces:
            allowed = intersect_intervals([(Lp, Rp)], A_prev[origin])

            for L, R_interval in allowed:
                segs = winner_subsegments(L, R_interval, coeffs, tau, extras)

                for target in range(n):
                    target_segments = segs[target]
                    if not target_segments:
                        continue

                    A[target].extend(target_segments)
                    flows[origin, target] += interval_length(target_segments)

                R[origin].extend(segs[origin])

    A = {i: merge_intervals(A[i]) for i in range(n)}
    R = {i: merge_intervals(R[i]) for i in range(n)}

    q = flows.sum(axis=0)
    previous_q = flows.sum(axis=1)
    retained = np.diag(flows)
    r = np.divide(
        retained,
        previous_q,
        out=np.zeros_like(retained),
        where=previous_q > EPS,
    )
    inflow = q - retained
    outflow = previous_q - retained

    return {
        "A": A,
        "R": R,
        "q": q,
        "previous_q": previous_q,
        "flows": flows,
        "r": r,
        "inflow": inflow,
        "outflow": outflow,
    }


def compute_retention_logit(
    positions: np.ndarray,
    tau: np.ndarray,
    S: np.ndarray,
    A_prev: Dict[object, object],
    sigma: float,
    grid_size: int = 1001,
) -> Tuple[Dict[object, object], np.ndarray]:
    """
    Compute retention under logit choice.

    Previous-period customers of firm h are represented by probabilities
    P_prev[z, h]. Retention is the weighted probability that those customers
    choose h again after switching costs are applied.
    """
    transition = compute_transition_flows_logit(
        positions,
        tau,
        S,
        A_prev,
        sigma=sigma,
        grid_size=grid_size,
    )

    return transition["R"], transition["r"]


def compute_transition_flows_logit(
    positions: np.ndarray,
    tau: np.ndarray,
    S: np.ndarray,
    A_prev: Dict[object, object],
    sigma: float,
    grid_size: int = 1001,
) -> Dict[str, object]:
    """
    Compute transition flows under logit choice.

    For each origin, switching costs enter as S[origin, target].
    flows[origin, target] is integrated over the consumer grid.
    """
    if A_prev.get("_mode") == "logit":
        z = np.asarray(A_prev["_z"], dtype=float)
        P_prev = np.asarray(A_prev["_prob"], dtype=float)
    else:
        z = _logit_grid(grid_size)
        n = len(positions)
        P_prev = np.zeros((len(z), n))

        for i in range(n):
            for left, right in A_prev[i]:
                P_prev[(z >= left) & (z < right), i] = 1.0

    S = np.asarray(S, dtype=float)
    n = len(positions)
    P_next = np.zeros((len(z), n), dtype=float)
    retention_prob = np.zeros((len(z), n), dtype=float)
    flows = np.zeros((n, n), dtype=float)

    for origin in range(n):
        extras = S[origin, :].copy()
        P_new = _logit_probabilities(positions, tau, sigma=sigma, z=z, extras=extras)
        origin_weight = P_prev[:, origin][:, None]
        P_next += origin_weight * P_new
        flows[origin, :] = np.mean(origin_weight * P_new, axis=0)
        retention_prob[:, origin] = P_new[:, origin]

    q = flows.sum(axis=0)
    previous_q = flows.sum(axis=1)
    retained = np.diag(flows)
    r = np.divide(
        retained,
        previous_q,
        out=np.zeros_like(retained),
        where=previous_q > EPS,
    )
    inflow = q - retained
    outflow = previous_q - retained

    R: Dict[object, object] = {
        "_mode": "logit_retention",
        "_z": z,
        "_prob": retention_prob,
    }
    A: Dict[object, object] = {
        "_mode": "logit",
        "_z": z,
        "_prob": P_next,
        "_sigma": float(sigma),
    }

    return {
        "A": A,
        "R": R,
        "q": q,
        "previous_q": previous_q,
        "flows": flows,
        "r": r,
        "inflow": inflow,
        "outflow": outflow,
    }


def compute_metrics(
    positions: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    A_prev: Dict[object, object],
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
) -> Dict[str, object]:
    """
    Evaluate q_i, r_i, LTV_i and Pi_i for fixed positions.
    """
    x = wrap_array(positions)
    tau = np.asarray(tau, dtype=float)
    mu = np.asarray(mu, dtype=float)

    if choice_model == "deterministic":
        pieces = build_affine_pieces(x)
        transition = compute_transition_flows(x, tau, S, A_prev, pieces=pieces)
    elif choice_model == "logit":
        transition = compute_transition_flows_logit(
            x,
            tau,
            S,
            A_prev,
            sigma=logit_sigma,
            grid_size=logit_grid_size,
        )
    else:
        raise ValueError(f"Unknown choice_model: {choice_model}")

    A = transition["A"]
    R = transition["R"]
    q = transition["q"]
    r = transition["r"]
    denom = 1.0 - beta * r

    if np.any(denom <= 0):
        ltv = np.full_like(r, np.inf, dtype=float)
    else:
        ltv = mu / denom

    Pi = q * ltv

    return {
        "x": x,
        "A": A,
        "R": R,
        "q": q,
        "previous_q": transition["previous_q"],
        "flows": transition["flows"],
        "inflow": transition["inflow"],
        "outflow": transition["outflow"],
        "r": r,
        "LTV": ltv,
        "Pi": Pi,
        "W": float(np.sum(Pi)),
        "choice_model": choice_model,
    }


def firm_profit(
    y: float,
    idx: int,
    x_fixed: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    A_prev: Dict[object, object],
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
) -> float:
    """
    Profit of firm idx if it chooses position y while others stay fixed.
    """
    x = wrap_array(x_fixed)
    x[idx] = wrap01(y)

    metrics = compute_metrics(
        x,
        tau,
        mu,
        beta,
        S,
        A_prev,
        choice_model=choice_model,
        logit_sigma=logit_sigma,
        logit_grid_size=logit_grid_size,
    )
    val = float(metrics["Pi"][idx])

    return val if np.isfinite(val) else -np.inf
