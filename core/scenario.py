import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .dynamics import run_dynamics_continuous
from .optimization import OptimizerConfig
from .plots import (
    plot_initial_final_salop_circles,
    plot_ltv_dynamics,
    plot_market_share_dynamics,
    plot_metrics,
    plot_positions,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "salop_config_switching_demo.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "plots" / "salop_plots"
ACTIVE_CONFIG_PATH = DEFAULT_CONFIG_PATH


def load_scenario_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)

    if not config_path.exists() and config_path.parent == Path("."):
        config_path = CONFIG_DIR / config_path

    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_scenario_from_config(config: dict[str, Any]):
    tau = _array_from_config(config, "tau")
    mu = _array_from_config(config, "mu")
    switching_costs = _array_from_config(config, "S")
    initial_positions = _array_from_config(config, "x0")

    beta = float(config["beta"])
    periods = int(config["T"])

    choice_model = config.get("choice_model", "deterministic")
    logit_sigma = float(config.get("logit_sigma", 0.03))
    logit_grid_size = int(config.get("logit_grid_size", 1001))
    dynamics_config = config.get("dynamics", {})

    history = run_dynamics_continuous(
        x0=initial_positions,
        tau=tau,
        mu=mu,
        beta=beta,
        S=switching_costs,
        T=periods,
        regimes=config.get("regimes"),
        nash_config=_optimizer_config(config, "nash"),
        leader_config=_optimizer_config(config, "leader"),
        follower_config=_optimizer_config(config, "follower"),
        nash_max_outer=int(dynamics_config.get("nash_max_outer", 30)),
        nash_damping=float(dynamics_config.get("nash_damping", 1.0)),
        follower_max_outer=int(dynamics_config.get("follower_max_outer", 20)),
        follower_profit_tol=float(dynamics_config.get("follower_profit_tol", 1e-7)),
        follower_damping=float(dynamics_config.get("follower_damping", 1.0)),
        choice_model=choice_model,
        logit_sigma=logit_sigma,
        logit_grid_size=logit_grid_size,
        verbose=bool(dynamics_config.get("verbose", False)),
        show_progress=bool(dynamics_config.get("progress", True)),
    )

    all_metrics = pd.concat(
        [regime_history["metrics"] for regime_history in history.values()],
        ignore_index=True,
    )
    all_positions = pd.concat(
        [regime_history["positions"] for regime_history in history.values()],
        ignore_index=True,
    )

    plot_config = config.get("plots", {})
    output_dir = _resolve_output_dir(plot_config.get("output_dir"))
    show_plots = bool(plot_config.get("show", True))
    csv_row_step = int(plot_config.get("csv_row_step", 1))

    plot_initial_final_salop_circles(
        history=history,
        x0=initial_positions,
        tau=tau,
        output_dir=output_dir,
        choice_model=choice_model,
        logit_sigma=logit_sigma,
        logit_grid_size=logit_grid_size,
        show=show_plots,
    )

    _, market_share_df = plot_market_share_dynamics(
        history=history,
        x0=initial_positions,
        tau=tau,
        output_dir=output_dir,
        choice_model=choice_model,
        logit_sigma=logit_sigma,
        logit_grid_size=logit_grid_size,
        show=show_plots,
    )

    _plot_configured_diagnostics(
        diagnostics=plot_config.get("diagnostics", ["LTV"]),
        all_metrics=all_metrics,
        all_positions=all_positions,
        output_dir=output_dir,
        show=show_plots,
    )
    _save_scenario_csv(
        output_dir=output_dir,
        all_metrics=all_metrics,
        all_positions=all_positions,
        market_share_df=market_share_df,
        history=history,
        row_step=csv_row_step,
    )

    return history, all_metrics, all_positions, market_share_df


def main() -> None:
    run_scenario_from_config(load_scenario_config(ACTIVE_CONFIG_PATH))


def _array_from_config(config: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(config[key], dtype=float)


def _optimizer_config(config: dict[str, Any], key: str) -> OptimizerConfig:
    optimizer_config = config.get("optimizer", {}).get(key, {})
    return OptimizerConfig(**optimizer_config)


def _resolve_output_dir(output_dir: str | Path | None) -> Path:
    if output_dir is None:
        return DEFAULT_OUTPUT_DIR

    output_path = Path(output_dir)
    if output_path.is_absolute():
        return output_path

    return PROJECT_ROOT / output_path


def _plot_configured_diagnostics(
    diagnostics: list[str],
    all_metrics: pd.DataFrame,
    all_positions: pd.DataFrame,
    output_dir: Path,
    show: bool,
) -> None:
    normalized = {diagnostic.lower() for diagnostic in diagnostics}

    if "positions" in normalized:
        plot_positions(all_positions, output_dir=output_dir, show=show)

    for metric in ("Pi", "r"):
        if metric.lower() in normalized:
            plot_metrics(all_metrics, metric=metric, output_dir=output_dir, show=show)

    if "ltv" in normalized:
        plot_ltv_dynamics(all_metrics, output_dir=output_dir, show=show)


def _apply_csv_row_step(df: pd.DataFrame, row_step: int) -> pd.DataFrame:
    if row_step <= 1 or df.empty:
        return df

    return df.iloc[::row_step].reset_index(drop=True)


def _round_numeric_values(df: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    return df.round(decimals)


def _save_scenario_csv(
    output_dir: str | Path,
    all_metrics: pd.DataFrame,
    all_positions: pd.DataFrame,
    market_share_df: pd.DataFrame,
    history: dict,
    row_step: int = 1,
) -> None:
    if row_step < 1:
        raise ValueError("plots.csv_row_step must be a positive integer")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_steps = (
        market_share_df
        .merge(
            all_positions,
            on=["regime", "t", "firm"],
            how="outer",
        )
        .merge(
            all_metrics.drop(columns=["q", "x"], errors="ignore"),
            on=["regime", "t", "firm"],
            how="left",
        )
        .sort_values(["regime", "firm", "t"])
        .reset_index(drop=True)
    )

    _round_numeric_values(_apply_csv_row_step(scenario_steps, row_step)).to_csv(
        output_dir / "scenario_steps.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.2f",
    )
    _apply_csv_row_step(all_positions, row_step).to_csv(
        output_dir / "positions_steps.csv",
        index=False,
        encoding="utf-8-sig",
    )
    _apply_csv_row_step(market_share_df, row_step).to_csv(
        output_dir / "market_share_steps.csv",
        index=False,
        encoding="utf-8-sig",
    )

    flow_frames = [
        regime_history["flows"]
        for regime_history in history.values()
        if "flows" in regime_history and not regime_history["flows"].empty
    ]

    if flow_frames:
        all_flows = pd.concat(flow_frames, ignore_index=True)
        _apply_csv_row_step(all_flows, row_step).to_csv(
            output_dir / "transition_flows_steps.csv",
            index=False,
            encoding="utf-8-sig",
        )
