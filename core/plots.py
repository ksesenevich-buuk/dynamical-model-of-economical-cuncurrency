from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except ImportError:  # seaborn is optional; plotting still works with matplotlib
    sns = None

from .geometry import EPS, wrap_array
from .metrics import compute_attraction, compute_attraction_logit


FIRM_COLORS = ("red", "green", "#333333")


def apply_plot_style(use_seaborn: bool = True):
    if use_seaborn and sns is not None:
        sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=FIRM_COLORS)


def _firm_color(firm: int) -> str:
    return FIRM_COLORS[(int(firm) - 1) % len(FIRM_COLORS)]


def _firm_colors(n: int) -> list[str]:
    return [FIRM_COLORS[i % len(FIRM_COLORS)] for i in range(n)]


def _ensure_output_dir(output_dir: Optional[str | Path]) -> Optional[Path]:
    if output_dir is None:
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _position_to_angle(x: np.ndarray | float) -> np.ndarray | float:
    return np.pi / 2.0 - 2.0 * np.pi * np.asarray(x)


def _get_final_positions(history: Dict[str, Dict[str, pd.DataFrame]], regime: str) -> np.ndarray:
    positions = history[regime]["positions"]
    t_final = int(positions["t"].max())

    return (
        positions[positions["t"] == t_final]
        .sort_values("firm")["x"]
        .to_numpy(dtype=float)
    )


def _market_shares_for_circle(
    positions: np.ndarray,
    tau: np.ndarray,
    choice_model: str,
    logit_sigma: float,
    logit_grid_size: int,
) -> tuple[dict, np.ndarray]:
    if choice_model == "deterministic":
        A, q = compute_attraction(positions, tau)
        return A, q

    if choice_model == "logit":
        A, q = compute_attraction_logit(
            positions,
            tau,
            sigma=logit_sigma,
            grid_size=logit_grid_size,
        )
        return A, q

    raise ValueError(f"Unknown choice_model: {choice_model}")


def _plot_logit_spatial_arcs(ax, A: dict, firm_colors: Sequence[str]):
    z = np.asarray(A["_z"], dtype=float)
    prob = np.asarray(A["_prob"], dtype=float)
    winners = np.argmax(prob, axis=1)
    dz = 1.0 / len(z)

    starts = np.r_[0, np.flatnonzero(np.diff(winners)) + 1]
    ends = np.r_[starts[1:], len(z)]

    for start, end in zip(starts, ends):
        winner = int(winners[start])
        left = max(0.0, float(z[start] - 0.5 * dz))
        right = min(1.0, float(z[end - 1] + 0.5 * dz))

        if right - left <= EPS:
            continue

        points = max(8, int(500 * (right - left)))
        s = np.linspace(left, right, points)
        theta = _position_to_angle(s)

        ax.plot(
            np.cos(theta),
            np.sin(theta),
            linewidth=10,
            solid_capstyle="butt",
            color=firm_colors[winner],
        )


def _plot_deterministic_spatial_arcs(ax, A: dict, firm_colors: Sequence[str]):
    for i, intervals in A.items():
        for left, right in intervals:
            if right - left <= EPS:
                continue

            points = max(8, int(500 * (right - left)))
            s = np.linspace(left, right, points)
            theta = _position_to_angle(s)

            ax.plot(
                np.cos(theta),
                np.sin(theta),
                linewidth=10,
                solid_capstyle="butt",
                color=firm_colors[i],
            )


def _plot_salop_circle_state(
    ax,
    positions: np.ndarray,
    tau: np.ndarray,
    title: str,
    firm_names: Optional[Sequence[str]] = None,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
    A_override: Optional[dict] = None,
    q_override: Optional[np.ndarray] = None,
):
    positions = wrap_array(positions)
    n = len(positions)

    if firm_names is None:
        firm_names = [f"Фирма {i + 1}" for i in range(n)]

    if A_override is None:
        A, q = _market_shares_for_circle(
            positions=positions,
            tau=tau,
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )
    else:
        A = A_override
        q = np.asarray(q_override, dtype=float)

    firm_colors = _firm_colors(n)

    theta_base = np.linspace(0.0, 2.0 * np.pi, 500)
    ax.plot(np.cos(theta_base), np.sin(theta_base), linewidth=1.0, alpha=0.25)

    if choice_model == "logit":
        _plot_logit_spatial_arcs(ax, A, firm_colors)
    else:
        _plot_deterministic_spatial_arcs(ax, A, firm_colors)

    for i, x_i in enumerate(positions):
        theta_i = _position_to_angle(x_i)
        marker_radius = 1.08
        ax.scatter(
            marker_radius * np.cos(theta_i),
            marker_radius * np.sin(theta_i),
            s=90,
            color=firm_colors[i],
            edgecolor="black",
            linewidth=0.8,
            zorder=5,
        )

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=firm_colors[i],
            markeredgecolor=firm_colors[i],
            markersize=10,
            label=f"{firm_names[i]}: x={positions[i]:.3f}, q={q[i]:.3f}",
        )
        for i in range(n)
    ]

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.axis("off")
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=min(n, 3),
        fontsize=8,
        frameon=True,
    )


def plot_initial_final_salop_circles(
    history: Dict[str, Dict[str, pd.DataFrame]],
    x0: np.ndarray,
    tau: np.ndarray,
    regimes: Optional[Sequence[str]] = None,
    output_dir: Optional[str | Path] = None,
    show: bool = True,
    use_seaborn: bool = True,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
):
    apply_plot_style(use_seaborn=use_seaborn)
    output_dir = _ensure_output_dir(output_dir)

    if regimes is None:
        regimes = list(history.keys())

    regimes = list(regimes)
    n_rows = len(regimes)

    fig_initial, axes_initial = plt.subplots(
        n_rows,
        1,
        figsize=(6.5, 4.8 * n_rows),
        squeeze=False,
    )
    fig_final, axes_final = plt.subplots(
        n_rows,
        1,
        figsize=(6.5, 4.8 * n_rows),
        squeeze=False,
    )

    for row, regime in enumerate(regimes):
        final_x = _get_final_positions(history, regime)
        t_final = int(history[regime]["positions"]["t"].max())
        final_metrics = history[regime]["metrics"]
        final_q = (
            final_metrics[final_metrics["t"] == t_final]
            .sort_values("firm")["q"]
            .to_numpy(dtype=float)
        )
        final_A = history[regime].get("areas", {}).get(t_final)

        _plot_salop_circle_state(
            axes_initial[row, 0],
            positions=x0,
            tau=tau,
            title=f"{regime}: начальное состояние, t=0",
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
        )
        _plot_salop_circle_state(
            axes_final[row, 0],
            positions=final_x,
            tau=tau,
            title=f"{regime}: конечное состояние, t={t_final}",
            choice_model=choice_model,
            logit_sigma=logit_sigma,
            logit_grid_size=logit_grid_size,
            A_override=final_A,
            q_override=final_q,
        )

    # fig_initial.suptitle(f"{regime}: начальное состояние, t=0", y=0.995)
    # fig_final.suptitle(f"{regime}: конечное состояние, t={t_final}", y=0.995)
    fig_initial.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig_final.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    if output_dir is not None:
        fig_initial.savefig(output_dir / "salop_initial_circle.png", dpi=200, bbox_inches="tight")
        fig_final.savefig(output_dir / "salop_final_circle.png", dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig_initial)
        plt.close(fig_final)

    return fig_initial, fig_final


def build_market_share_dynamics_df(
    history: Dict[str, Dict[str, pd.DataFrame]],
    x0: np.ndarray,
    tau: np.ndarray,
    regimes: Optional[Sequence[str]] = None,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
) -> pd.DataFrame:
    if regimes is None:
        regimes = list(history.keys())

    if choice_model == "deterministic":
        _, q0 = compute_attraction(x0, tau)
    elif choice_model == "logit":
        _, q0 = compute_attraction_logit(
            x0,
            tau,
            sigma=logit_sigma,
            grid_size=logit_grid_size,
        )
    else:
        raise ValueError(f"Unknown choice_model: {choice_model}")

    rows = []

    for regime in regimes:
        for i, q_i in enumerate(q0):
            rows.append({
                "regime": regime,
                "t": 0,
                "firm": i + 1,
                "q": float(q_i),
            })

        metrics = history[regime]["metrics"]
        rows.extend(
            metrics[["regime", "t", "firm", "q"]]
            .to_dict(orient="records")
        )

    return pd.DataFrame(rows).sort_values(["regime", "firm", "t"]).reset_index(drop=True)


def plot_market_share_dynamics(
    history: Dict[str, Dict[str, pd.DataFrame]],
    x0: np.ndarray,
    tau: np.ndarray,
    regimes: Optional[Sequence[str]] = None,
    output_dir: Optional[str | Path] = None,
    show: bool = True,
    use_seaborn: bool = True,
    choice_model: str = "deterministic",
    logit_sigma: float = 0.03,
    logit_grid_size: int = 1001,
):
    apply_plot_style(use_seaborn=use_seaborn)
    output_dir = _ensure_output_dir(output_dir)

    df = build_market_share_dynamics_df(
        history,
        x0=x0,
        tau=tau,
        regimes=regimes,
        choice_model=choice_model,
        logit_sigma=logit_sigma,
        logit_grid_size=logit_grid_size,
    )
    regimes = list(df["regime"].drop_duplicates())
    n_rows = len(regimes)

    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(9, 3.6 * n_rows),
        sharex=True,
        squeeze=False,
    )

    for row, regime in enumerate(regimes):
        ax = axes[row, 0]
        part = df[df["regime"] == regime]

        for firm, g in part.groupby("firm"):
            g = g.sort_values("t")
            ax.plot(g["t"], g["q"], marker="o", color=_firm_color(firm), label=f"Фирма {firm}")

        ax.set_title(f"Динамика долей рынка: режим {regime}")
        ax.set_ylabel(r"$q_i^t$")
        q_min = float(part["q"].min())
        q_max = float(part["q"].max())
        q_span = q_max - q_min
        pad = max(0.01, 0.08 * q_span)
        ax.set_ylim(max(0.0, q_min - pad), min(1.0, q_max + pad))
        ax.legend(loc="best")
        ax.grid(True, alpha=0.35)

    axes[-1, 0].set_xlabel("Период t")
    fig.tight_layout()

    if output_dir is not None:
        fig.savefig(output_dir / "market_share_dynamics.png", dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, df


def plot_positions(
    all_positions: pd.DataFrame,
    output_dir: Optional[str | Path] = None,
    show: bool = True,
    use_seaborn: bool = True,
):
    apply_plot_style(use_seaborn=use_seaborn)
    output_dir = _ensure_output_dir(output_dir)
    figures = []

    for regime, df in all_positions.groupby("regime"):
        fig, ax = plt.subplots(figsize=(8, 4))

        for firm, g in df.groupby("firm"):
            ax.plot(g["t"], g["x"], marker="o", color=_firm_color(firm), label=f"Фирма {firm}")

        ax.set_title(f"Позиции фирм, режим {regime}")
        ax.set_xlabel("t")
        ax.set_ylabel("позиция на окружности")
        ax.set_ylim(-0.02, 1.02)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()

        if output_dir is not None:
            fig.savefig(output_dir / f"positions_dynamics_{regime}.png", dpi=200, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)

        figures.append(fig)

    return figures


def plot_metrics(
    all_metrics: pd.DataFrame,
    metric: str = "Pi",
    output_dir: Optional[str | Path] = None,
    show: bool = True,
    use_seaborn: bool = True,
):
    apply_plot_style(use_seaborn=use_seaborn)
    output_dir = _ensure_output_dir(output_dir)
    figures = []

    for regime, df in all_metrics.groupby("regime"):
        fig, ax = plt.subplots(figsize=(8, 4))

        for firm, g in df.groupby("firm"):
            g = g.sort_values("t")
            ax.plot(g["t"], g[metric], marker="o", color=_firm_color(firm), label=f"Фирма {firm}")

        ax.set_title(f"Динамика {metric}: режим {regime}")
        ax.set_xlabel("Период t")
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()

        if output_dir is not None:
            fig.savefig(output_dir / f"{metric}_dynamics_{regime}.png", dpi=200, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)

        figures.append(fig)

    return figures


def plot_ltv_dynamics(
    all_metrics: pd.DataFrame,
    output_dir: Optional[str | Path] = None,
    show: bool = True,
    use_seaborn: bool = True,
):
    return plot_metrics(
        all_metrics,
        metric="LTV",
        output_dir=output_dir,
        show=show,
        use_seaborn=use_seaborn,
    )
