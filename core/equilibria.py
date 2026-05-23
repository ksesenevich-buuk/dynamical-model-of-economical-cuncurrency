from typing import Dict, Optional

import numpy as np
import pandas as pd

from .geometry import Intervals, circular_delta, circular_maxdiff, wrap01, wrap_array
from .metrics import compute_metrics
from .optimization import OptimizerConfig, best_response_continuous, maximize_on_circle, nash_gap


def solve_nash_continuous(
    x_init: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    A_prev: Dict[int, Intervals],
    max_outer: int = 20,
    tol: float = 1e-6,
    profit_tol: Optional[float] = None,
    damping: float = 0.75,
    move_cost: float = 0.0,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
    config: Optional[OptimizerConfig] = None,
    verbose: bool = False,
    compute_gap: bool = True,
) -> Dict[str, object]:
    """
    Iterated continuous best responses.

    Returns:
        x       - equilibrium candidate;
        metrics - q, r, LTV, Pi at x;
        gap     - estimated Nash gap;
        gains   - estimated gains from unilateral deviation;
        history - iteration table.

    Set compute_gap=False to skip the final unilateral-deviation diagnostic.
    """
    if config is None:
        config = OptimizerConfig(seed=42)
    if profit_tol is None:
        profit_tol = tol

    x = wrap_array(x_init)
    n = len(x)
    history = []
    converged = False
    stop_reason = "max_outer"

    for it in range(max_outer):
        current_metrics = compute_metrics(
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
        current_pi = current_metrics["Pi"]

        x_br = x.copy()
        br_values = np.zeros(n)

        for i in range(n):
            x_br[i], br_values[i] = best_response_continuous(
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

        diff = circular_maxdiff(x_br, x)
        gains = np.maximum(0.0, br_values - current_pi)
        max_gain = float(np.max(gains))

        history.append({
            "iteration": it,
            "diff": diff,
            "max_gain": max_gain,
            **{f"x_{i+1}": x[i] for i in range(n)},
            **{f"br_{i+1}": x_br[i] for i in range(n)},
            **{f"br_value_{i+1}": br_values[i] for i in range(n)},
            **{f"gain_{i+1}": gains[i] for i in range(n)},
        })

        if verbose:
            print(
                f"Nash iter={it:02d}, diff={diff:.3e}, max_gain={max_gain:.3e}, "
                f"x={np.round(x, 5)}, BR={np.round(x_br, 5)}"
            )

        if max_gain < profit_tol:
            converged = True
            stop_reason = "profit_tol"
            break

        if diff < tol:
            x = x_br
            converged = True
            stop_reason = "position_tol"
            break

        # Damping on the circle helps avoid two-cycle behavior.
        step = circular_delta(x_br, x)
        x = wrap_array(x + damping * step)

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

    if compute_gap:
        gap_config = OptimizerConfig(
            n_probe=max(41, config.n_probe),
            refine_top=config.refine_top,
            local_radius_mult=config.local_radius_mult,
            xatol=config.xatol,
            seed=config.seed,
            maxiter=config.maxiter,
        )
        gap, gains = nash_gap(
            x,
            tau,
            mu,
            beta,
            S,
            A_prev,
            gap_config,
            move_cost=move_cost,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )
    else:
        gap = np.nan
        gains = np.full(n, np.nan)

    return {
        "x": x,
        "metrics": metrics,
        "gap": gap,
        "gains": gains,
        "history": pd.DataFrame(history),
        "converged": converged,
        "stop_reason": stop_reason,
        "iterations": len(history),
        "last_max_gain": float(history[-1]["max_gain"]) if history else np.nan,
    }


def solve_followers_nash_continuous(
    leader_idx: int,
    leader_position: float,
    x_init: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    A_prev: Dict[int, Intervals],
    max_outer: int = 10,
    tol: float = 1e-6,
    profit_tol: Optional[float] = None,
    damping: float = 0.75,
    move_cost: float = 0.0,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
    config: Optional[OptimizerConfig] = None,
    verbose: bool = False,
    return_info: bool = False,
) -> np.ndarray | Dict[str, object]:
    """
    Follower Nash equilibrium for fixed leader position.
    """
    if config is None:
        config = OptimizerConfig(seed=123)
    if profit_tol is None:
        profit_tol = tol

    x = wrap_array(x_init)
    x[leader_idx] = wrap01(leader_position)

    followers = [i for i in range(len(x)) if i != leader_idx]
    history = []
    converged = False
    stop_reason = "max_outer"

    for it in range(max_outer):
        current_metrics = compute_metrics(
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
        current_pi = current_metrics["Pi"]

        x_br = x.copy()
        br_values = np.zeros(len(x))

        for i in followers:
            x_br[i], br_values[i] = best_response_continuous(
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

        x_br[leader_idx] = wrap01(leader_position)
        diff = circular_maxdiff(x_br[followers], x[followers])
        gains = np.zeros(len(x))
        gains[followers] = np.maximum(0.0, br_values[followers] - current_pi[followers])
        max_gain = float(np.max(gains[followers])) if followers else 0.0

        history.append({
            "iteration": it,
            "diff": diff,
            "max_gain": max_gain,
            **{f"x_{i+1}": x[i] for i in range(len(x))},
            **{f"br_{i+1}": x_br[i] for i in range(len(x))},
            **{f"gain_{i+1}": gains[i] for i in range(len(x))},
        })

        if verbose:
            print(
                f"Followers iter={it:02d}, diff={diff:.3e}, max_gain={max_gain:.3e}, "
                f"x={np.round(x, 5)}, BR={np.round(x_br, 5)}"
            )

        if max_gain < profit_tol:
            converged = True
            stop_reason = "profit_tol"
            break

        if diff < tol:
            x = x_br
            converged = True
            stop_reason = "position_tol"
            break

        step = circular_delta(x_br, x)
        step[leader_idx] = 0.0
        x = wrap_array(x + damping * step)
        x[leader_idx] = wrap01(leader_position)

    result = {
        "x": x,
        "history": pd.DataFrame(history),
        "converged": converged,
        "stop_reason": stop_reason,
        "iterations": len(history),
        "last_max_gain": float(history[-1]["max_gain"]) if history else np.nan,
    }

    return result if return_info else x


def solve_stackelberg_continuous(
    leader_idx: int,
    x_init: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    A_prev: Dict[int, Intervals],
    leader_config: Optional[OptimizerConfig] = None,
    follower_config: Optional[OptimizerConfig] = None,
    follower_max_outer: int = 10,
    follower_tol: float = 1e-6,
    follower_profit_tol: Optional[float] = None,
    follower_damping: float = 0.75,
    follower_move_cost: float = 0.0,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
    verbose: bool = False,
) -> Dict[str, object]:
    """
    Stackelberg equilibrium:
        leader chooses g;
        followers play Nash equilibrium conditional on g;
        leader maximizes Pi_leader(g, x_followers(g)).
    """
    if leader_config is None:
        leader_config = OptimizerConfig(n_probe=41, refine_top=6, seed=202)
    if follower_config is None:
        follower_config = OptimizerConfig(n_probe=41, refine_top=6, seed=303)

    evaluations = []
    evaluation_cache = {}

    def follower_warm_start(g_wrapped: float) -> np.ndarray:
        if not evaluation_cache:
            return x_init

        nearest = min(
            evaluation_cache.values(),
            key=lambda item: float(abs(circular_delta(g_wrapped, item["g"]))),
        )
        return nearest["x"]

    def leader_payoff(g: float) -> float:
        g_wrapped = wrap01(g)
        cache_key = round(g_wrapped, 12)

        if cache_key in evaluation_cache:
            return evaluation_cache[cache_key]["leader_profit"]

        follower_result = solve_followers_nash_continuous(
            leader_idx=leader_idx,
            leader_position=g_wrapped,
            x_init=follower_warm_start(g_wrapped),
            tau=tau,
            mu=mu,
            beta=beta,
            S=S,
            A_prev=A_prev,
            max_outer=follower_max_outer,
            tol=follower_tol,
            profit_tol=follower_profit_tol,
            damping=follower_damping,
            config=follower_config,
            move_cost=follower_move_cost,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
            verbose=False,
            return_info=True,
        )
        x_candidate = follower_result["x"]

        metrics = compute_metrics(
            x_candidate,
            tau,
            mu,
            beta,
            S,
            A_prev,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )
        val = float(metrics["Pi"][leader_idx])

        row = {
            "g": g_wrapped,
            "leader_profit": val,
            "followers_converged": follower_result["converged"],
            "followers_iterations": follower_result["iterations"],
            "followers_last_max_gain": follower_result["last_max_gain"],
            "followers_stop_reason": follower_result["stop_reason"],
            **{f"x_{i+1}": x_candidate[i] for i in range(len(x_candidate))},
        }
        evaluations.append(row)
        evaluation_cache[cache_key] = {
            "g": g_wrapped,
            "x": x_candidate,
            "metrics": metrics,
            "leader_profit": val,
            "followers_converged": follower_result["converged"],
            "followers_iterations": follower_result["iterations"],
            "followers_last_max_gain": follower_result["last_max_gain"],
            "followers_stop_reason": follower_result["stop_reason"],
            "row": row,
        }

        return val

    g_best, _ = maximize_on_circle(leader_payoff, leader_config)
    best_key = round(wrap01(g_best), 12)

    if best_key in evaluation_cache:
        x_best = evaluation_cache[best_key]["x"]
        metrics = evaluation_cache[best_key]["metrics"]
        followers_converged = evaluation_cache[best_key]["followers_converged"]
        followers_iterations = evaluation_cache[best_key]["followers_iterations"]
        followers_last_max_gain = evaluation_cache[best_key]["followers_last_max_gain"]
        followers_stop_reason = evaluation_cache[best_key]["followers_stop_reason"]
    else:
        follower_result = solve_followers_nash_continuous(
            leader_idx=leader_idx,
            leader_position=g_best,
            x_init=follower_warm_start(wrap01(g_best)),
            tau=tau,
            mu=mu,
            beta=beta,
            S=S,
            A_prev=A_prev,
            max_outer=follower_max_outer,
            tol=follower_tol,
            profit_tol=follower_profit_tol,
            damping=follower_damping,
            config=follower_config,
            move_cost=follower_move_cost,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
            verbose=verbose,
            return_info=True,
        )
        x_best = follower_result["x"]
        metrics = compute_metrics(
            x_best,
            tau,
            mu,
            beta,
            S,
            A_prev,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )
        followers_converged = follower_result["converged"]
        followers_iterations = follower_result["iterations"]
        followers_last_max_gain = follower_result["last_max_gain"]
        followers_stop_reason = follower_result["stop_reason"]

    return {
        "leader_idx": leader_idx,
        "leader_position": g_best,
        "x": x_best,
        "metrics": metrics,
        "leader_profit": float(metrics["Pi"][leader_idx]),
        "followers_converged": followers_converged,
        "followers_iterations": followers_iterations,
        "followers_last_max_gain": followers_last_max_gain,
        "followers_stop_reason": followers_stop_reason,
        "evaluations": pd.DataFrame(evaluations),
    }
