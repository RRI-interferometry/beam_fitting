"""Approach 5: Hybrid Zernike + analytical singular part.

Model the zenith singularity analytically:
  J_theta^{sing}(rho, phi) = A(rho)*cos(phi) + B(rho)*sin(phi)
where A(rho) = sum_k a_k*rho^{2k}, B(rho) = sum_k b_k*rho^{2k}.

Subtract the singular part, fit the smooth residual with standard Zernike.
The full design matrix is [singular_columns | zernike_columns] — still linear.
"""

from __future__ import annotations

import numpy as np

from beam_fitting.approaches.base import BeamComponent, BeamFitter, FitResult
from beam_fitting.bases.zernike import (
    enumerate_modes,
    n_modes,
    zernike_design_matrix,
)


class HybridZernikeFitter(BeamFitter):
    name = "hybrid_zernike"

    def __init__(self, za_max_deg: float = 90.0, n_radial_singular: int = 5):
        super().__init__(za_max_deg)
        self.n_radial_singular = n_radial_singular

    def prepare_components(
        self,
        jones: np.ndarray,
        az_rad: np.ndarray,
        rho: np.ndarray,
        phi: np.ndarray,
    ) -> dict[str, BeamComponent]:
        feed_labels = ["x", "y"]
        vec_labels = ["theta", "phi"]
        components = {}

        for feed_idx, feed in enumerate(feed_labels):
            for vec_idx, vec in enumerate(vec_labels):
                j_data = jones[vec_idx, feed_idx]

                for part_label, part_data in [
                    ("real", j_data.real),
                    ("imag", j_data.imag),
                ]:
                    label = f"{feed}_J{vec}_{part_label}"
                    components[label] = BeamComponent(
                        values=part_data,
                        rho=rho,
                        phi=phi,
                        label=label,
                    )

        return components

    def _build_singular_columns(self, rho: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Build basis columns for the analytical singular part.

        Columns: rho^{2k} * cos(phi), rho^{2k} * sin(phi) for k=0..K-1
        """
        k_max = self.n_radial_singular
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        columns = []

        for k in range(k_max):
            radial = rho ** (2 * k)
            columns.append(radial * cos_phi)
            columns.append(radial * sin_phi)

        return np.column_stack(columns)

    def build_design_matrix(
        self, rho: np.ndarray, phi: np.ndarray, n_max: int
    ) -> tuple[np.ndarray, list]:
        singular_matrix = self._build_singular_columns(rho, phi)
        zernike_matrix, zernike_modes = zernike_design_matrix(n_max, rho, phi)

        combined = np.hstack([singular_matrix, zernike_matrix])
        n_sing = singular_matrix.shape[1]
        labels = [(f"sing_{i}", None) for i in range(n_sing)] + zernike_modes

        return combined, labels

    def n_modes_for_order(self, n_max: int) -> int:
        return n_modes(n_max) + 2 * self.n_radial_singular

    def reconstruct_jones(
        self,
        fit_results: dict[str, FitResult],
        rho: np.ndarray,
        phi: np.ndarray,
        az_rad: np.ndarray,
    ) -> np.ndarray:
        shape = rho.shape
        jones = np.zeros((2, 2) + shape, dtype=complex)

        for feed_idx, feed in enumerate(["x", "y"]):
            for vec_idx, vec in enumerate(["theta", "phi"]):
                j_real = fit_results[f"{feed}_J{vec}_real"].fitted_values
                j_imag = fit_results[f"{feed}_J{vec}_imag"].fitted_values
                jones[vec_idx, feed_idx] = j_real + 1j * j_imag

        return jones
