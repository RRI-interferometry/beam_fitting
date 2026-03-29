"""Abstract base class for beam fitting approaches."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BeamComponent:
    """A single real-valued 2D function to be fitted."""

    values: np.ndarray  # (n_za, n_az)
    rho: np.ndarray  # (n_za, n_az)
    phi: np.ndarray  # (n_za, n_az)
    label: str = ""
    mask: np.ndarray | None = None  # (n_za, n_az), bool, True=include


@dataclass
class FitResult:
    """Result of fitting a single component."""

    approach_name: str
    component_label: str
    coefficients: np.ndarray  # (n_modes,)
    n_modes: int
    fitted_values: np.ndarray  # (n_za, n_az)
    residuals: np.ndarray  # (n_za, n_az)
    rmse: float
    relative_rmse: float
    max_abs_error: float
    rmse_per_za: np.ndarray  # (n_za,)
    condition_number: float
    # Timing breakdown (seconds)
    prepare_time: float = 0.0
    matrix_time: float = 0.0
    solve_time: float = 0.0
    reconstruct_time: float = 0.0
    total_fit_time: float = 0.0


class BeamFitter(ABC):
    """Abstract base class for all beam fitting approaches."""

    name: str = "base"

    def __init__(self, za_max_deg: float = 90.0):
        self.za_max_deg = za_max_deg

    @abstractmethod
    def prepare_components(
        self,
        jones: np.ndarray,
        az_rad: np.ndarray,
        rho: np.ndarray,
        phi: np.ndarray,
    ) -> dict[str, BeamComponent]:
        """Extract real-valued components to fit from complex Jones data.

        Parameters
        ----------
        jones : shape (2_vec, 2_feed, n_za, n_az), complex
        az_rad : shape (n_az,) or (n_za, n_az)
        rho, phi : shape (n_za, n_az) meshgrids on unit disk
        """
        ...

    @abstractmethod
    def build_design_matrix(
        self, rho: np.ndarray, phi: np.ndarray, n_max: int
    ) -> tuple[np.ndarray, list]:
        """Build design matrix. Returns (A, mode_labels)."""
        ...

    @abstractmethod
    def n_modes_for_order(self, n_max: int) -> int:
        """Number of free parameters for a given max order."""
        ...

    @abstractmethod
    def reconstruct_jones(
        self,
        fit_results: dict[str, FitResult],
        rho: np.ndarray,
        phi: np.ndarray,
        az_rad: np.ndarray,
    ) -> np.ndarray:
        """Reconstruct complex Jones matrix from fitted components.

        Returns shape (2_vec, 2_feed, n_za, n_az), complex.
        """
        ...

    def find_n_max_for_n_modes(self, target_n_modes: int) -> int:
        """Find smallest n_max giving >= target_n_modes modes."""
        for n in range(300):
            if self.n_modes_for_order(n) >= target_n_modes:
                return n
        raise ValueError(f"Cannot reach {target_n_modes} modes with n_max <= 300")

    def fit_component(
        self,
        component: BeamComponent,
        n_max: int,
        regularization: float = 0.0,
    ) -> FitResult:
        """Fit a single BeamComponent via linear least squares."""
        mask = component.mask
        if mask is None:
            mask = np.ones(component.values.shape, dtype=bool)

        rho_flat = component.rho[mask]
        phi_flat = component.phi[mask]
        data_flat = component.values[mask]

        t_matrix = time.perf_counter()
        design_matrix, mode_labels = self.build_design_matrix(rho_flat, phi_flat, n_max)
        matrix_time = time.perf_counter() - t_matrix

        n_modes_actual = design_matrix.shape[1]

        t_solve = time.perf_counter()
        if regularization > 0:
            augmented = np.vstack(
                [design_matrix, np.sqrt(regularization) * np.eye(n_modes_actual)]
            )
            augmented_data = np.concatenate([data_flat, np.zeros(n_modes_actual)])
            coeffs, _, _, sv = np.linalg.lstsq(augmented, augmented_data, rcond=None)
        else:
            coeffs, _, _, sv = np.linalg.lstsq(design_matrix, data_flat, rcond=None)
        solve_time = time.perf_counter() - t_solve

        cond = sv[0] / sv[-1] if len(sv) > 0 and sv[-1] > 0 else np.inf

        t_recon = time.perf_counter()
        rho_full = component.rho.ravel()
        phi_full = component.phi.ravel()
        design_full, _ = self.build_design_matrix(rho_full, phi_full, n_max)
        fitted_flat = design_full @ coeffs
        fitted_values = fitted_flat.reshape(component.values.shape)
        reconstruct_time = time.perf_counter() - t_recon

        residuals = component.values - fitted_values
        masked_residuals = residuals[mask]
        rmse = float(np.sqrt(np.mean(masked_residuals**2)))
        rms_data = float(np.sqrt(np.mean(data_flat**2)))
        max_abs = float(np.max(np.abs(masked_residuals)))

        n_za = component.values.shape[0]
        rmse_per_za = np.zeros(n_za)
        for i in range(n_za):
            row_mask = mask[i, :]
            if np.any(row_mask):
                rmse_per_za[i] = np.sqrt(np.mean(residuals[i, row_mask] ** 2))

        return FitResult(
            approach_name=self.name,
            component_label=component.label,
            coefficients=coeffs,
            n_modes=n_modes_actual,
            fitted_values=fitted_values,
            residuals=residuals,
            rmse=rmse,
            relative_rmse=rmse / rms_data if rms_data > 0 else np.inf,
            max_abs_error=max_abs,
            rmse_per_za=rmse_per_za,
            condition_number=cond,
            matrix_time=matrix_time,
            solve_time=solve_time,
            reconstruct_time=reconstruct_time,
        )

    def fit_all(
        self,
        jones: np.ndarray,
        az_rad: np.ndarray,
        rho: np.ndarray,
        phi: np.ndarray,
        n_max: int,
        regularization: float = 0.0,
    ) -> dict[str, FitResult]:
        """Fit all components for this approach."""
        t_prep = time.perf_counter()
        components = self.prepare_components(jones, az_rad, rho, phi)
        prepare_time = time.perf_counter() - t_prep

        t_total = time.perf_counter()
        results = {}
        for comp_name, comp in components.items():
            result = self.fit_component(comp, n_max, regularization)
            result.prepare_time = prepare_time / len(components)
            results[comp_name] = result

        total_time = time.perf_counter() - t_total + prepare_time
        for result in results.values():
            result.total_fit_time = (
                result.prepare_time
                + result.matrix_time
                + result.solve_time
                + result.reconstruct_time
            )

        return results
