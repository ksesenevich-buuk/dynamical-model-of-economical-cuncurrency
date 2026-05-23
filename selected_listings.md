# Выбранные листинги базового функционала

Файл предназначен для быстрого копирования фрагментов кода в диплом. Листинги ниже сокращены: из них убраны построение графиков, экспорт CSV, подробная диагностика и вспомогательные параметры, не влияющие на понимание базового алгоритма модели.

## Листинг 1. Точка запуска сценария

Источник: `main.py`.

```python
from core.scenario import run_scenario_from_config, load_scenario_config, CONFIG_DIR


if __name__ == "__main__":
    config_path = CONFIG_DIR / "salop_config_switching_demo.json"
    config = load_scenario_config(config_path)
    run_scenario_from_config(config)
```

## Листинг 2. Загрузка конфигурации и запуск расчета

Источник: `core/scenario.py`. В листинге оставлена только расчетная часть без построения графиков и сохранения таблиц.

```python
import json
from pathlib import Path
from typing import Any

import numpy as np

from .dynamics import run_dynamics_continuous
from .optimization import OptimizerConfig


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "salop_config_switching_demo.json"


def load_scenario_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)

    if not config_path.exists() and config_path.parent == Path("."):
        config_path = CONFIG_DIR / config_path

    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_scenario_from_config(config: dict[str, Any]):
    tau = np.asarray(config["tau"], dtype=float)
    mu = np.asarray(config["mu"], dtype=float)
    switching_costs = np.asarray(config["S"], dtype=float)
    initial_positions = np.asarray(config["x0"], dtype=float)

    beta = float(config["beta"])
    periods = int(config["T"])
    dynamics_config = config.get("dynamics", {})

    history = run_dynamics_continuous(
        x0=initial_positions,
        tau=tau,
        mu=mu,
        beta=beta,
        S=switching_costs,
        T=periods,
        regimes=config.get("regimes"),
        nash_config=OptimizerConfig(**config.get("optimizer", {}).get("nash", {})),
        leader_config=OptimizerConfig(**config.get("optimizer", {}).get("leader", {})),
        follower_config=OptimizerConfig(**config.get("optimizer", {}).get("follower", {})),
        nash_max_outer=int(dynamics_config.get("nash_max_outer", 30)),
        nash_damping=float(dynamics_config.get("nash_damping", 1.0)),
        follower_max_outer=int(dynamics_config.get("follower_max_outer", 20)),
        follower_profit_tol=float(dynamics_config.get("follower_profit_tol", 1e-7)),
        follower_damping=float(dynamics_config.get("follower_damping", 1.0)),
        choice_model=config.get("choice_model", "deterministic"),
        logit_sigma=float(config.get("logit_sigma", 0.03)),
        logit_grid_size=int(config.get("logit_grid_size", 1001)),
    )

    return history
```

## Листинг 3. Основной цикл динамики модели

Источник: `core/dynamics.py`. Листинг показывает переход по периодам и выбор решателя в зависимости от режима: Нэш или Штакельберг.

```python
import numpy as np
import pandas as pd

from .equilibria import solve_nash_continuous, solve_stackelberg_continuous
from .geometry import wrap_array
from .metrics import compute_attraction, compute_attraction_logit
from .optimization import OptimizerConfig


def run_dynamics_continuous(
    x0,
    tau,
    mu,
    beta,
    S,
    T=5,
    regimes=None,
    nash_config=None,
    leader_config=None,
    follower_config=None,
    nash_max_outer=20,
    nash_damping=0.75,
    follower_max_outer=10,
    follower_profit_tol=None,
    follower_damping=0.75,
    choice_model="deterministic",
    logit_sigma=0.03,
    logit_grid_size=1001,
):
    x0 = wrap_array(x0)
    n = len(x0)

    if regimes is None:
        regimes = {"N": None}
        for i in range(n):
            regimes[f"S{i + 1}"] = i

    nash_config = nash_config or OptimizerConfig(seed=42)
    leader_config = leader_config or OptimizerConfig(seed=202)
    follower_config = follower_config or OptimizerConfig(seed=303)

    if choice_model == "logit":
        A0, _ = compute_attraction_logit(
            x0,
            tau,
            sigma=logit_sigma,
            grid_size=logit_grid_size,
        )
    else:
        A0, _ = compute_attraction(x0, tau)

    history = {}

    for regime, leader in regimes.items():
        x_prev = x0.copy()
        A_prev = A0.copy()
        metric_rows = []
        position_rows = [
            {"t": 0, "firm": i + 1, "x": x_prev[i], "regime": regime}
            for i in range(n)
        ]

        for t in range(1, T + 1):
            if leader is None:
                result = solve_nash_continuous(
                    x_init=x_prev,
                    tau=tau,
                    mu=mu,
                    beta=beta,
                    S=S,
                    A_prev=A_prev,
                    max_outer=nash_max_outer,
                    damping=nash_damping,
                    config=nash_config,
                    choice_model=choice_model,
                    logit_sigma=logit_sigma,
                    logit_grid_size=logit_grid_size,
                )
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
                    follower_profit_tol=follower_profit_tol,
                    follower_damping=follower_damping,
                    choice_model=choice_model,
                    logit_sigma=logit_sigma,
                    logit_grid_size=logit_grid_size,
                )

            x_t = result["x"]
            metrics = result["metrics"]

            for i in range(n):
                metric_rows.append({
                    "t": t,
                    "firm": i + 1,
                    "regime": regime,
                    "x": x_t[i],
                    "q": metrics["q"][i],
                    "r": metrics["r"][i],
                    "LTV": metrics["LTV"][i],
                    "Pi": metrics["Pi"][i],
                    "W": metrics["W"],
                })
                position_rows.append({
                    "t": t,
                    "firm": i + 1,
                    "x": x_t[i],
                    "regime": regime,
                })

            x_prev = x_t
            A_prev = metrics["A"]

        history[regime] = {
            "metrics": pd.DataFrame(metric_rows),
            "positions": pd.DataFrame(position_rows),
        }

    return history
```

## Листинг 4. Расчет вероятностей выбора и переходов потребителей

Источник: `core/metrics.py`. Это базовый блок для логит-модели выбора потребителя.

```python
import numpy as np

from .geometry import EPS, circular_delta, wrap_array


def _logit_probabilities(positions, tau, sigma, z, extras=None):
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


def compute_attraction_logit(positions, tau, sigma, grid_size=1001):
    z = (np.arange(grid_size, dtype=float) + 0.5) / grid_size
    P = _logit_probabilities(positions, tau, sigma=sigma, z=z)
    q = np.mean(P, axis=0)

    return {
        "_mode": "logit",
        "_z": z,
        "_prob": P,
        "_sigma": float(sigma),
    }, q


def compute_transition_flows_logit(
    positions,
    tau,
    S,
    A_prev,
    sigma,
    grid_size=1001,
):
    z = np.asarray(A_prev["_z"], dtype=float)
    P_prev = np.asarray(A_prev["_prob"], dtype=float)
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

    return {
        "A": {"_mode": "logit", "_z": z, "_prob": P_next, "_sigma": float(sigma)},
        "R": {"_mode": "logit_retention", "_z": z, "_prob": retention_prob},
        "q": q,
        "previous_q": previous_q,
        "flows": flows,
        "r": r,
        "inflow": q - retained,
        "outflow": previous_q - retained,
    }
```

## Листинг 5. Расчет метрик фирмы

Источник: `core/metrics.py`.

```python
import numpy as np

from .geometry import wrap01, wrap_array


def compute_metrics(
    positions,
    tau,
    mu,
    beta,
    S,
    A_prev,
    choice_model="logit",
    logit_sigma=0.03,
    logit_grid_size=1001,
):
    x = wrap_array(positions)
    tau = np.asarray(tau, dtype=float)
    mu = np.asarray(mu, dtype=float)

    transition = compute_transition_flows_logit(
        x,
        tau,
        S,
        A_prev,
        sigma=logit_sigma,
        grid_size=logit_grid_size,
    )

    q = transition["q"]
    r = transition["r"]
    denom = 1.0 - beta * r
    ltv = np.full_like(r, np.inf, dtype=float) if np.any(denom <= 0) else mu / denom
    Pi = q * ltv

    return {
        "x": x,
        "A": transition["A"],
        "R": transition["R"],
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
    y,
    idx,
    x_fixed,
    tau,
    mu,
    beta,
    S,
    A_prev,
    choice_model="logit",
    logit_sigma=0.03,
    logit_grid_size=1001,
):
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

    value = float(metrics["Pi"][idx])
    return value if np.isfinite(value) else -np.inf
```

## Листинг 6. Непрерывная оптимизация позиции фирмы

Источник: `core/optimization.py`.

```python
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .geometry import circle_dist, wrap01, wrap_array
from .metrics import firm_profit


@dataclass
class OptimizerConfig:
    n_probe: int = 61
    refine_top: int = 8
    local_radius_mult: float = 2.5
    xatol: float = 1e-7
    seed: int | None = 42
    maxiter: int = 100


def maximize_on_circle(objective, config):
    rng = np.random.default_rng(config.seed)
    cache = {}

    def eval_objective(y):
        y = wrap01(y)
        key = round(y, 12)

        if key not in cache:
            value = float(objective(y))
            cache[key] = value if np.isfinite(value) else -np.inf

        return cache[key]

    shift = rng.random()
    probes = ((np.arange(config.n_probe) + shift) / config.n_probe) % 1.0
    values = np.array([eval_objective(float(y)) for y in probes])

    best_idx = int(np.argmax(values))
    best_y = float(probes[best_idx])
    best_value = float(values[best_idx])

    candidate_indices = np.argsort(values)[-config.refine_top:]
    base_radius = config.local_radius_mult / config.n_probe

    for idx in candidate_indices:
        center = float(probes[idx])

        def negative_profit(u):
            value = eval_objective(wrap01(u))
            return 1e100 if value == -np.inf else -value

        result = minimize_scalar(
            negative_profit,
            bounds=(center - base_radius, center + base_radius),
            method="bounded",
            options={"xatol": config.xatol, "maxiter": config.maxiter},
        )

        y_local = wrap01(float(result.x))
        value_local = -float(result.fun)

        if value_local > best_value:
            best_y = y_local
            best_value = value_local

    return best_y, best_value


def best_response_continuous(
    idx,
    x,
    tau,
    mu,
    beta,
    S,
    A_prev,
    config,
    move_cost=0.0,
    choice_model="logit",
    logit_sigma=0.03,
    logit_grid_size=1001,
):
    current_y = wrap01(float(x[idx]))

    def objective(y):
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

    return maximize_on_circle(objective, config=config)
```

## Листинг 7. Решение равновесия Нэша

Источник: `core/equilibria.py`. Фрагмент показывает итерационный поиск равновесия через непрерывные лучшие ответы фирм.

```python
import numpy as np

from .geometry import circular_delta, circular_maxdiff, wrap_array
from .metrics import compute_metrics
from .optimization import OptimizerConfig, best_response_continuous


def solve_nash_continuous(
    x_init,
    tau,
    mu,
    beta,
    S,
    A_prev,
    max_outer=20,
    tol=1e-6,
    profit_tol=None,
    damping=0.75,
    config=None,
    choice_model="logit",
    logit_sigma=0.03,
    logit_grid_size=1001,
):
    config = config or OptimizerConfig(seed=42)
    profit_tol = tol if profit_tol is None else profit_tol

    x = wrap_array(x_init)
    n = len(x)
    converged = False
    stop_reason = "max_outer"

    for iteration in range(max_outer):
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
        current_profit = current_metrics["Pi"]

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
                choice_model=choice_model,
                logit_sigma=logit_sigma,
                logit_grid_size=logit_grid_size,
            )

        gains = np.maximum(0.0, br_values - current_profit)
        max_gain = float(np.max(gains))

        if max_gain < profit_tol:
            converged = True
            stop_reason = "profit_tol"
            break

        if circular_maxdiff(x_br, x) < tol:
            x = x_br
            converged = True
            stop_reason = "position_tol"
            break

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

    return {
        "x": x,
        "metrics": metrics,
        "converged": converged,
        "stop_reason": stop_reason,
        "iterations": iteration + 1,
        "last_max_gain": max_gain,
    }
```

## Листинг 8. Решение равновесия Штакельберга

Источник: `core/equilibria.py`. Этот фрагмент особенно важен для текущего демонстрационного конфига, где задан режим `"S": 2`.

```python
import numpy as np

from .geometry import circular_delta, circular_maxdiff, wrap01, wrap_array
from .metrics import compute_metrics
from .optimization import OptimizerConfig, best_response_continuous, maximize_on_circle


def solve_followers_nash_continuous(
    leader_idx,
    leader_position,
    x_init,
    tau,
    mu,
    beta,
    S,
    A_prev,
    max_outer=10,
    tol=1e-6,
    profit_tol=None,
    damping=0.75,
    config=None,
    choice_model="logit",
    logit_sigma=0.03,
    logit_grid_size=1001,
):
    config = config or OptimizerConfig(seed=123)
    profit_tol = tol if profit_tol is None else profit_tol

    x = wrap_array(x_init)
    x[leader_idx] = wrap01(leader_position)
    followers = [i for i in range(len(x)) if i != leader_idx]

    for _ in range(max_outer):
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
        current_profit = current_metrics["Pi"]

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
                choice_model=choice_model,
                logit_sigma=logit_sigma,
                logit_grid_size=logit_grid_size,
            )

        x_br[leader_idx] = wrap01(leader_position)
        gains = np.maximum(0.0, br_values[followers] - current_profit[followers])

        if float(np.max(gains)) < profit_tol:
            break

        if circular_maxdiff(x_br[followers], x[followers]) < tol:
            x = x_br
            break

        step = circular_delta(x_br, x)
        step[leader_idx] = 0.0
        x = wrap_array(x + damping * step)
        x[leader_idx] = wrap01(leader_position)

    return x


def solve_stackelberg_continuous(
    leader_idx,
    x_init,
    tau,
    mu,
    beta,
    S,
    A_prev,
    leader_config=None,
    follower_config=None,
    follower_max_outer=10,
    follower_profit_tol=None,
    follower_damping=0.75,
    choice_model="logit",
    logit_sigma=0.03,
    logit_grid_size=1001,
):
    leader_config = leader_config or OptimizerConfig(seed=202)
    follower_config = follower_config or OptimizerConfig(seed=303)
    evaluation_cache = {}

    def leader_payoff(g):
        g = wrap01(g)
        key = round(g, 12)

        if key in evaluation_cache:
            return evaluation_cache[key]["leader_profit"]

        x_candidate = solve_followers_nash_continuous(
            leader_idx=leader_idx,
            leader_position=g,
            x_init=x_init,
            tau=tau,
            mu=mu,
            beta=beta,
            S=S,
            A_prev=A_prev,
            max_outer=follower_max_outer,
            profit_tol=follower_profit_tol,
            damping=follower_damping,
            config=follower_config,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )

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
        leader_profit = float(metrics["Pi"][leader_idx])

        evaluation_cache[key] = {
            "x": x_candidate,
            "metrics": metrics,
            "leader_profit": leader_profit,
        }

        return leader_profit

    g_best, _ = maximize_on_circle(leader_payoff, leader_config)
    best_key = round(wrap01(g_best), 12)

    x_best = evaluation_cache[best_key]["x"]
    metrics = evaluation_cache[best_key]["metrics"]

    return {
        "leader_idx": leader_idx,
        "leader_position": g_best,
        "x": x_best,
        "metrics": metrics,
        "leader_profit": float(metrics["Pi"][leader_idx]),
    }
```

## Листинг 9. Геометрия единичной окружности

Источник: `core/geometry.py`. Эти функции используются для корректной работы с позициями фирм на окружности Салопа.

```python
import numpy as np


def wrap01(x: float) -> float:
    x = float(x) % 1.0
    return 0.0 if abs(x - 1.0) < 1e-12 else x


def wrap_array(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float) % 1.0


def circle_dist(z: float, x: float) -> float:
    d = abs(float(z) - float(x))
    return min(d, 1.0 - d)


def circular_delta(a, b):
    return (np.asarray(a) - np.asarray(b) + 0.5) % 1.0 - 0.5


def circular_maxdiff(a, b) -> float:
    return float(np.max(np.abs(circular_delta(a, b))))
```
