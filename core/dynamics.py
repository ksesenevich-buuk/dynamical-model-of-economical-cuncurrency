from typing import Dict, Optional

import numpy as np
import pandas as pd

from .equilibria import solve_nash_continuous, solve_stackelberg_continuous
from .geometry import wrap_array
from .metrics import compute_attraction, compute_attraction_logit
from .optimization import OptimizerConfig

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional outside the main script environment
    tqdm = None


def run_dynamics_continuous(
    x0: np.ndarray,
    tau: np.ndarray,
    mu: np.ndarray,
    beta: float,
    S: np.ndarray,
    T: int = 5,
    regimes: Optional[Dict[str, Optional[int]]] = None,
    nash_config: Optional[OptimizerConfig] = None,
    leader_config: Optional[OptimizerConfig] = None,
    follower_config: Optional[OptimizerConfig] = None,
    nash_max_outer: int = 20,
    nash_tol: float = 1e-6,
    nash_profit_tol: Optional[float] = None,
    nash_damping: float = 0.75,
    nash_move_cost: float = 0.0,
    follower_max_outer: int = 10,
    follower_tol: float = 1e-6,
    follower_profit_tol: Optional[float] = None,
    follower_damping: float = 0.75,
    follower_move_cost: float = 0.0,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
    verbose: bool = False,
    compute_nash_gap: bool = True,
    show_progress: bool = False,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Run model dynamics.

    regimes:
        {"N": None, "S1": 0, "S2": 1, "S3": 2}

    compute_nash_gap:
        If False, skip the expensive unilateral-deviation diagnostic for
        Nash regimes and fill nash_gap with NaN.

    nash_max_outer, nash_tol, nash_profit_tol, nash_damping:
        Parameters of the within-period Nash solver.

    nash_move_cost, follower_move_cost:
        Optional quadratic inertia penalty for moving on the circle. A positive
        value makes best-response dynamics smoother and usually easier to
        converge, but it changes the game being solved.

    follower_max_outer, follower_tol, follower_profit_tol, follower_damping:
        Parameters of the followers' within-Stackelberg Nash solver.

    choice_model:
        "deterministic" uses exact winner-takes-all intervals. "logit" uses
        smoothed probabilistic consumer choice on a numerical grid.
    """
    x0 = wrap_array(x0)
    n = len(x0)

    if regimes is None:
        regimes = {"N": None}
        for i in range(n):
            regimes[f"S{i+1}"] = i

    if nash_config is None:
        nash_config = OptimizerConfig(n_probe=51, refine_top=6, seed=42)
    if leader_config is None:
        leader_config = OptimizerConfig(n_probe=41, refine_top=6, seed=202)
    if follower_config is None:
        follower_config = OptimizerConfig(n_probe=41, refine_top=6, seed=303)

    if choice_model == "deterministic":
        A0, _ = compute_attraction(x0, tau)
    elif choice_model == "logit":
        A0, _ = compute_attraction_logit(
            x0,
            tau,
            sigma=logit_sigma,
            grid_size=logit_grid_size,
        )
    else:
        raise ValueError(f"Unknown choice_model: {choice_model}")

    history = {}
    progress_bar = None

    if show_progress and tqdm is not None:
        progress_bar = tqdm(
            total=len(regimes) * T,
            desc="Расчет периодов",
            unit="шаг",
            dynamic_ncols=True,
        )

    try:
        for regime, leader in regimes.items():
            x_prev = x0.copy()

            if choice_model == "logit":
                A_prev = {
                    key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
                    for key, value in A0.items()
                }
            else:
                A_prev = {i: list(A0[i]) for i in range(n)}

            area_history = {0: A_prev}
            metric_rows = []
            flow_rows = []
            position_rows = [
                {"t": 0, "firm": i + 1, "x": x_prev[i], "regime": regime}
                for i in range(n)
            ]

            for t in range(1, T + 1):
                if verbose:
                    print(f"\nregime={regime}, t={t}")

                if leader is None:
                    result = solve_nash_continuous(
                        x_init=x_prev,
                        tau=tau,
                        mu=mu,
                        beta=beta,
                        S=S,
                        A_prev=A_prev,
                        max_outer=nash_max_outer,
                        tol=nash_tol,
                        profit_tol=nash_profit_tol,
                        damping=nash_damping,
                        move_cost=nash_move_cost,
                        choice_model=choice_model,
                        logit_sigma=logit_sigma,
                        logit_grid_size=logit_grid_size,
                        config=nash_config,
                        verbose=False,
                        compute_gap=compute_nash_gap,
                    )
                    x_t = result["x"]
                    metrics = result["metrics"]
                    gap = result["gap"]
                    nash_converged = result["converged"]
                    nash_iterations = result["iterations"]
                    nash_last_max_gain = result["last_max_gain"]
                    nash_stop_reason = result["stop_reason"]
                else:
                    result = solve_stackelberg_continuous(
                        leader_idx=leader,
                        x_init=x_prev,
                        tau=tau,
                        mu=mu,
                        beta=beta,
                        S=S,
                        A_prev=A_prev,
                        leader_config=leader_config,
                        follower_config=follower_config,
                        follower_max_outer=follower_max_outer,
                        follower_tol=follower_tol,
                        follower_profit_tol=follower_profit_tol,
                        follower_damping=follower_damping,
                        follower_move_cost=follower_move_cost,
                        choice_model=choice_model,
                        logit_sigma=logit_sigma,
                        logit_grid_size=logit_grid_size,
                        verbose=False,
                    )
                    x_t = result["x"]
                    metrics = result["metrics"]
                    gap = np.nan
                    nash_converged = result["followers_converged"]
                    nash_iterations = result["followers_iterations"]
                    nash_last_max_gain = result["followers_last_max_gain"]
                    nash_stop_reason = result["followers_stop_reason"]

                flows = np.asarray(metrics["flows"], dtype=float)
                inflow = np.asarray(metrics["inflow"], dtype=float)
                outflow = np.asarray(metrics["outflow"], dtype=float)

                if verbose:
                    print("flows[origin, target]=")
                    print(np.round(flows, 6))
                    print(f"inflow={np.round(inflow, 6)}")
                    print(f"outflow={np.round(outflow, 6)}")
                    print(f"retention={np.round(metrics['r'], 6)}")

                for origin in range(n):
                    for target in range(n):
                        flow_rows.append({
                            "t": t,
                            "origin": origin + 1,
                            "target": target + 1,
                            "regime": regime,
                            "flow": flows[origin, target],
                        })

                for i in range(n):
                    metric_rows.append({
                        "t": t,
                        "firm": i + 1,
                        "regime": regime,
                        "x": x_t[i],
                        "q": metrics["q"][i],
                        "r": metrics["r"][i],
                        "retention": metrics["r"][i],
                        "inflow": inflow[i],
                        "outflow": outflow[i],
                        "LTV": metrics["LTV"][i],
                        "Pi": metrics["Pi"][i],
                        "W": metrics["W"],
                        "nash_gap": gap,
                        "nash_converged": nash_converged,
                        "nash_iterations": nash_iterations,
                        "nash_last_max_gain": nash_last_max_gain,
                        "nash_stop_reason": nash_stop_reason,
                    })

                    position_rows.append({
                        "t": t,
                        "firm": i + 1,
                        "x": x_t[i],
                        "regime": regime,
                    })

                x_prev = x_t
                A_prev = metrics["A"]
                area_history[t] = A_prev

                if progress_bar is not None:
                    progress_bar.set_postfix({"режим": regime, "t": t})
                    progress_bar.update(1)

            history[regime] = {
                "metrics": pd.DataFrame(metric_rows),
                "flows": pd.DataFrame(flow_rows),
                "positions": pd.DataFrame(position_rows),
                "areas": area_history,
            }
    finally:
        if progress_bar is not None:
            progress_bar.close()

    return history
