from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from .geometry import Intervals, circle_dist, wrap01, wrap_array
from .metrics import compute_metrics, firm_profit


@dataclass
class OptimizerConfig:
    """
    n_probe and refine_top are parameters of the numerical optimizer.
    They do not define a discrete strategy set for firms.
    """
    n_probe: int = 61
    refine_top: int = 8
    local_radius_mult: float = 2.5
    xatol: float = 1e-7
    seed: Optional[int] = 42
    maxiter: int = 100


def maximize_on_circle(
    objective,
    config: OptimizerConfig,
) -> Tuple[float, float]:
    """
    Maximize objective(y) over the continuous circle y in [0,1).

    The function first probes the circle to locate promising zones,
    then refines several local neighborhoods by bounded continuous
    optimization.
    """
    rng = np.random.default_rng(config.seed)
    cache = {}

    def eval_objective(y: float) -> float:
        y = wrap01(y)
        key = round(y, 12)

        if key not in cache:
            val = float(objective(y))
            cache[key] = val if np.isfinite(val) else -np.inf

        return cache[key]

    # Shifted quasi-grid probes: numerical search aid, not feasible strategy set.
    shift = rng.random()
    probes = ((np.arange(config.n_probe) + shift) / config.n_probe) % 1.0

    vals = np.array([eval_objective(float(y)) for y in probes])

    best_idx = int(np.argmax(vals))
    best_y = float(probes[best_idx])
    best_val = float(vals[best_idx])

    top_k = max(0, min(config.refine_top, len(probes)))
    candidate_indices = np.argsort(vals)[-top_k:] if top_k else []

    base_radius = config.local_radius_mult / config.n_probe

    for idx in candidate_indices:
        center = float(probes[idx])
        left = center - base_radius
        right = center + base_radius

        def neg_unwrapped(u):
            y = wrap01(u)
            val = eval_objective(y)

            if val == -np.inf:
                return 1e100

            return -val

        res = minimize_scalar(
            neg_unwrapped,
            bounds=(left, right),
            method="bounded",
            options={"xatol": config.xatol, "maxiter": config.maxiter},
        )

        y_loc = wrap01(float(res.x))
        val_loc = -float(res.fun)

        if val_loc > best_val + 1e-12:
            best_y = y_loc
            best_val = val_loc

    return best_y, best_val


def best_response_continuous(
    idx: int,
    x: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    A_prev: Dict[int, Intervals],
    config: OptimizerConfig,
    move_cost: float = 0.0,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
) -> Tuple[float, float]:
    """
    Continuous best response:
        BR_i(x_-i) = argmax_{y in [0,1)} Pi_i(y, x_-i).
    """
    current_y = wrap01(float(x[idx]))

    def objective(y: float) -> float:
        profit = firm_profit(
            y=y,
            idx=idx,
            x_fixed=x,
            tau=tau,
            mu=mu,
            beta=beta,
            S=S,
            A_prev=A_prev,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )

        if move_cost <= 0:
            return profit

        return profit - move_cost * circle_dist(y, current_y) ** 2

    return maximize_on_circle(
        objective,
        config=config,
    )


def nash_gap(
    x: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    A_prev: Dict[int, Intervals],
    config: OptimizerConfig,
    move_cost: float = 0.0,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
) -> Tuple[float, np.ndarray]:
    """
    Diagnostic:
        gap_i = max_y Pi_i(y, x_-i) - Pi_i(x).
    """
    x = wrap_array(x)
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
    current = metrics["Pi"]

    gains = np.zeros(len(x))

    for i in range(len(x)):
        _, best_val = best_response_continuous(
            idx=i,
            x=x,
            tau=tau,
            mu=mu,
            beta=beta,
            S=S,
            A_prev=A_prev,
            config=config,
            move_cost=move_cost,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )
        gains[i] = max(0.0, best_val - current[i])

    return float(np.max(gains)), gains
