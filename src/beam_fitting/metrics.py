"""Error metrics for beam fitting comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beam_fitting.approaches.base import FitResult


@dataclass
class ComparisonMetrics:
    """Aggregated metrics for one approach at one n_modes setting."""

    approach_name: str
    n_modes: int

    # Jones-level metrics
    jones_rmse: float
    jones_relative_rmse: float
    jones_max_abs_error: float

    # Power beam metrics
    power_beam_rmse: float
    power_beam_relative_rmse: float

    # Per-zenith-angle profiles
    power_rmse_vs_za: np.ndarray  # (n_za,)

    # Diagnostics
    max_condition_number: float

    # Timing
    total_prepare_time: float
    total_matrix_time: float
    total_solve_time: float
    total_reconstruct_time: float
    total_fit_time: float


def compute_power_beam(jones: np.ndarray) -> np.ndarray:
    """Compute Stokes I power beam from Jones matrix.

    Parameters
    ----------
    jones : shape (2_vec, 2_feed, n_za, n_az), complex

    Returns
    -------
    power : shape (n_za, n_az)
    """
    return np.sum(np.abs(jones) ** 2, axis=(0, 1))


def compute_jones_rmse(
    jones_true: np.ndarray, jones_fitted: np.ndarray
) -> float:
    """RMSE across all Jones matrix elements."""
    diff = jones_true - jones_fitted
    return float(np.sqrt(np.mean(np.abs(diff) ** 2)))


def compute_comparison_metrics(
    jones_true: np.ndarray,
    jones_fitted: np.ndarray,
    fit_results: dict[str, FitResult],
    approach_name: str,
    n_modes: int,
) -> ComparisonMetrics:
    """Compute all comparison metrics for one approach."""
    jones_rmse = compute_jones_rmse(jones_true, jones_fitted)
    jones_rms = float(np.sqrt(np.mean(np.abs(jones_true) ** 2)))
    jones_max = float(np.max(np.abs(jones_true - jones_fitted)))

    power_true = compute_power_beam(jones_true)
    power_fitted = compute_power_beam(jones_fitted)
    power_diff = power_true - power_fitted
    power_rmse = float(np.sqrt(np.mean(power_diff**2)))
    power_rms = float(np.sqrt(np.mean(power_true**2)))

    n_za = power_diff.shape[0]
    power_rmse_za = np.zeros(n_za)
    for i in range(n_za):
        power_rmse_za[i] = np.sqrt(np.mean(power_diff[i, :] ** 2))

    max_cond = max(r.condition_number for r in fit_results.values())
    total_prep = sum(r.prepare_time for r in fit_results.values())
    total_mat = sum(r.matrix_time for r in fit_results.values())
    total_sol = sum(r.solve_time for r in fit_results.values())
    total_rec = sum(r.reconstruct_time for r in fit_results.values())
    total_fit = sum(r.total_fit_time for r in fit_results.values())

    return ComparisonMetrics(
        approach_name=approach_name,
        n_modes=n_modes,
        jones_rmse=jones_rmse,
        jones_relative_rmse=jones_rmse / jones_rms if jones_rms > 0 else np.inf,
        jones_max_abs_error=jones_max,
        power_beam_rmse=power_rmse,
        power_beam_relative_rmse=power_rmse / power_rms if power_rms > 0 else np.inf,
        power_rmse_vs_za=power_rmse_za,
        max_condition_number=max_cond,
        total_prepare_time=total_prep,
        total_matrix_time=total_mat,
        total_solve_time=total_sol,
        total_reconstruct_time=total_rec,
        total_fit_time=total_fit,
    )
