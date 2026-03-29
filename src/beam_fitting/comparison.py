"""ComparisonRunner: orchestrate all 6 approaches and collect results."""

from __future__ import annotations

import time

import numpy as np

from beam_fitting.approaches.base import BeamFitter, FitResult
from beam_fitting.data.loader import (
    compute_disk_coords,
    extract_single_freq,
    freq_index_for_mhz,
    load_beam,
)
from beam_fitting.metrics import ComparisonMetrics, compute_comparison_metrics


class ComparisonRunner:
    """Run all registered approaches and collect comparison metrics."""

    def __init__(
        self,
        fits_path: str,
        freq_mhz: float = 150.0,
        za_max_deg: float = 90.0,
    ):
        self.fits_path = fits_path
        self.freq_mhz = freq_mhz
        self.za_max_deg = za_max_deg
        self.approaches: dict[str, BeamFitter] = {}

        # Load data once
        beam_data = load_beam(fits_path)
        self.freq_hz = beam_data["freq_hz"]
        self.za_deg = beam_data["za_deg"]
        self.az_deg = beam_data["az_deg"]
        self.freq_index = freq_index_for_mhz(self.freq_hz, freq_mhz)

        # Extract single frequency, mask to hemisphere
        n_za_mask = int(za_max_deg) + 1
        self.jones = beam_data["data"][:, :, self.freq_index, :n_za_mask, :]
        self.az_rad = np.deg2rad(self.az_deg)

        # Compute disk coordinates (linear for Zernike approaches)
        za_masked = self.za_deg[:n_za_mask]
        self.rho, self.phi = compute_disk_coords(
            za_masked, self.az_deg, za_max_deg, "linear"
        )

    def register(self, fitter: BeamFitter) -> None:
        self.approaches[fitter.name] = fitter

    def run_single(
        self, approach_name: str, n_max: int, n_repeats: int = 3
    ) -> tuple[dict[str, FitResult], ComparisonMetrics]:
        """Run one approach at given n_max, with timing averaged over n_repeats."""
        fitter = self.approaches[approach_name]

        # First run: get full results
        fit_results = fitter.fit_all(
            self.jones, self.az_rad, self.rho, self.phi, n_max
        )

        # Timing repeats
        if n_repeats > 1:
            times = {
                "prepare": [],
                "matrix": [],
                "solve": [],
                "reconstruct": [],
                "total": [],
            }
            for _ in range(n_repeats):
                r = fitter.fit_all(
                    self.jones, self.az_rad, self.rho, self.phi, n_max
                )
                for result in r.values():
                    times["prepare"].append(result.prepare_time)
                    times["matrix"].append(result.matrix_time)
                    times["solve"].append(result.solve_time)
                    times["reconstruct"].append(result.reconstruct_time)
                    times["total"].append(result.total_fit_time)

            # Average timings back into fit_results
            n_comp = len(fit_results)
            for result in fit_results.values():
                result.prepare_time = np.mean(times["prepare"]) / n_comp
                result.matrix_time = np.mean(times["matrix"]) / n_comp
                result.solve_time = np.mean(times["solve"]) / n_comp
                result.reconstruct_time = np.mean(times["reconstruct"]) / n_comp
                result.total_fit_time = np.mean(times["total"]) / n_comp

        # Reconstruct Jones
        jones_fitted = fitter.reconstruct_jones(
            fit_results, self.rho, self.phi, self.az_rad
        )

        # Compute metrics
        actual_n_modes = next(iter(fit_results.values())).n_modes
        metrics = compute_comparison_metrics(
            self.jones, jones_fitted, fit_results, approach_name, actual_n_modes
        )

        return fit_results, metrics

    def run_convergence(
        self, n_modes_targets: list[int] | None = None, n_repeats: int = 3
    ) -> dict[str, list[ComparisonMetrics]]:
        """Run convergence analysis for all approaches."""
        if n_modes_targets is None:
            n_modes_targets = [15, 28, 45, 66, 91, 120, 153, 190, 231, 276, 325]

        all_metrics: dict[str, list[ComparisonMetrics]] = {}

        for approach_name, fitter in self.approaches.items():
            print(f"\n--- {approach_name} ---")
            metrics_list = []

            for target in n_modes_targets:
                n_max = fitter.find_n_max_for_n_modes(target)
                actual_n_modes = fitter.n_modes_for_order(n_max)
                print(
                    f"  target={target}, n_max={n_max}, actual_n_modes={actual_n_modes}",
                    end="",
                )

                _, metrics = self.run_single(approach_name, n_max, n_repeats)
                metrics_list.append(metrics)
                print(
                    f"  jones_rmse={metrics.jones_relative_rmse:.4e}"
                    f"  power_rmse={metrics.power_beam_relative_rmse:.4e}"
                    f"  time={metrics.total_fit_time:.3f}s"
                )

            all_metrics[approach_name] = metrics_list

        return all_metrics

    def summary_table(
        self, all_metrics: dict[str, list[ComparisonMetrics]]
    ) -> str:
        """Format a comparison table."""
        lines = []
        header = f"{'Approach':<25} {'N_modes':>7} {'Jones NRMSE':>12} {'Power NRMSE':>12} {'Cond #':>10} {'Time (s)':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        for approach_name, metrics_list in all_metrics.items():
            for m in metrics_list:
                lines.append(
                    f"{approach_name:<25} {m.n_modes:>7d} "
                    f"{m.jones_relative_rmse:>12.4e} "
                    f"{m.power_beam_relative_rmse:>12.4e} "
                    f"{m.max_condition_number:>10.1f} "
                    f"{m.total_fit_time:>10.3f}"
                )

        return "\n".join(lines)
