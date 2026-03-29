"""Visualization utilities for beam fitting comparison."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from beam_fitting.metrics import ComparisonMetrics


def plot_beam_polar(
    values: np.ndarray,
    za_deg: np.ndarray,
    az_deg: np.ndarray,
    title: str = "",
    ax: plt.Axes | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "inferno",
    log: bool = False,
) -> plt.Axes:
    """Plot a beam map on a polar projection."""
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 5))

    az_rad = np.deg2rad(az_deg)
    az_mesh, za_mesh = np.meshgrid(az_rad, za_deg)

    if log:
        norm = LogNorm(vmin=vmin or 1e-4, vmax=vmax or values.max())
        pcm = ax.pcolormesh(az_mesh, za_mesh, values, norm=norm, cmap=cmap, shading="auto")
    else:
        pcm = ax.pcolormesh(
            az_mesh, za_mesh, values, vmin=vmin, vmax=vmax, cmap=cmap, shading="auto"
        )

    ax.set_title(title, pad=15)
    ax.set_ylim(0, za_deg[-1])
    plt.colorbar(pcm, ax=ax, shrink=0.8)
    return ax


def plot_convergence_curves(
    all_metrics: dict[str, list[ComparisonMetrics]],
    metric: str = "jones_relative_rmse",
    title: str = "Convergence: NRMSE vs Number of Modes",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot convergence curves for all approaches."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    for approach_name, metrics_list in all_metrics.items():
        n_modes_list = [m.n_modes for m in metrics_list]
        values = [getattr(m, metric) for m in metrics_list]
        ax.semilogy(n_modes_list, values, "o-", label=approach_name, markersize=4)

    ax.set_xlabel("Number of modes")
    ax.set_ylabel("Normalized RMSE")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_timing_comparison(
    all_metrics: dict[str, list[ComparisonMetrics]],
    title: str = "Timing: Total Fit Time vs Number of Modes",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot timing comparison."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    for approach_name, metrics_list in all_metrics.items():
        n_modes_list = [m.n_modes for m in metrics_list]
        times = [m.total_fit_time for m in metrics_list]
        ax.plot(n_modes_list, times, "o-", label=approach_name, markersize=4)

    ax.set_xlabel("Number of modes")
    ax.set_ylabel("Total fit time (seconds)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_timing_breakdown(
    all_metrics: dict[str, list[ComparisonMetrics]],
    n_modes_target: int,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Stacked bar chart of timing breakdown at a fixed n_modes."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    approaches = []
    prepare_times = []
    matrix_times = []
    solve_times = []
    reconstruct_times = []

    for approach_name, metrics_list in all_metrics.items():
        # Find closest n_modes
        closest = min(metrics_list, key=lambda m: abs(m.n_modes - n_modes_target))
        approaches.append(approach_name)
        prepare_times.append(closest.total_prepare_time)
        matrix_times.append(closest.total_matrix_time)
        solve_times.append(closest.total_solve_time)
        reconstruct_times.append(closest.total_reconstruct_time)

    x = np.arange(len(approaches))
    width = 0.6

    ax.bar(x, prepare_times, width, label="Prepare", color="#2196F3")
    ax.bar(x, matrix_times, width, bottom=prepare_times, label="Design matrix", color="#4CAF50")
    ax.bar(
        x,
        solve_times,
        width,
        bottom=np.array(prepare_times) + np.array(matrix_times),
        label="Solve",
        color="#FF9800",
    )
    ax.bar(
        x,
        reconstruct_times,
        width,
        bottom=np.array(prepare_times) + np.array(matrix_times) + np.array(solve_times),
        label="Reconstruct",
        color="#F44336",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(approaches, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Time (seconds)")
    ax.set_title(f"Timing breakdown at ~{n_modes_target} modes")
    ax.legend()
    return ax


def plot_residual_comparison(
    residual_maps: dict[str, np.ndarray],
    za_deg: np.ndarray,
    az_deg: np.ndarray,
    title: str = "Residual maps",
) -> plt.Figure:
    """Plot 2x3 grid of residual maps for all approaches."""
    n_approaches = len(residual_maps)
    ncols = min(3, n_approaches)
    nrows = (n_approaches + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5 * ncols, 4 * nrows), subplot_kw={"projection": "polar"}
    )
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    vmax = max(np.max(np.abs(r)) for r in residual_maps.values())

    for idx, (name, residual) in enumerate(residual_maps.items()):
        row, col = divmod(idx, ncols)
        plot_beam_polar(
            np.abs(residual),
            za_deg,
            az_deg,
            title=name,
            ax=axes[row, col],
            vmin=0,
            vmax=vmax,
            cmap="magma",
        )

    # Hide unused axes
    for idx in range(n_approaches, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    fig.suptitle(title, fontsize=14, y=1.02)
    fig.tight_layout()
    return fig


def plot_rmse_vs_za(
    all_metrics: dict[str, list[ComparisonMetrics]],
    n_modes_target: int,
    za_deg: np.ndarray,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot power beam RMSE as function of zenith angle."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    for approach_name, metrics_list in all_metrics.items():
        closest = min(metrics_list, key=lambda m: abs(m.n_modes - n_modes_target))
        ax.semilogy(za_deg[: len(closest.power_rmse_vs_za)], closest.power_rmse_vs_za, label=approach_name)

    ax.set_xlabel("Zenith angle (degrees)")
    ax.set_ylabel("Power beam RMSE")
    ax.set_title(f"RMSE vs zenith angle at ~{n_modes_target} modes")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax
