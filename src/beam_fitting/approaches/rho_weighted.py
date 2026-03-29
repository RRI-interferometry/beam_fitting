"""Approach 4: rho-weighted Zernike fitting.

Fit G(rho, phi) = rho * J(rho, phi) with standard Zernike.
G is smooth and vanishes at origin. Recover J = G / rho.
"""

from __future__ import annotations

import numpy as np

from beam_fitting.approaches.base import BeamComponent, BeamFitter, FitResult
from beam_fitting.bases.zernike import n_modes, zernike_design_matrix


class RhoWeightedZernikeFitter(BeamFitter):
    name = "rho_weighted_zernike"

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
                j_data = jones[vec_idx, feed_idx]  # (n_za, n_az), complex
                g_data = rho * j_data  # multiply by rho to absorb singularity

                for part_label, part_data in [
                    ("real", g_data.real),
                    ("imag", g_data.imag),
                ]:
                    label = f"{feed}_G{vec}_{part_label}"
                    components[label] = BeamComponent(
                        values=part_data,
                        rho=rho,
                        phi=phi,
                        label=label,
                    )

        return components

    def build_design_matrix(
        self, rho: np.ndarray, phi: np.ndarray, n_max: int
    ) -> tuple[np.ndarray, list]:
        return zernike_design_matrix(n_max, rho, phi)

    def n_modes_for_order(self, n_max: int) -> int:
        return n_modes(n_max)

    def reconstruct_jones(
        self,
        fit_results: dict[str, FitResult],
        rho: np.ndarray,
        phi: np.ndarray,
        az_rad: np.ndarray,
    ) -> np.ndarray:
        shape = rho.shape
        jones = np.zeros((2, 2) + shape, dtype=complex)

        # Avoid division by zero at rho=0
        rho_safe = np.where(rho > 0, rho, 1.0)

        for feed_idx, feed in enumerate(["x", "y"]):
            for vec_idx, vec in enumerate(["theta", "phi"]):
                g_complex = (
                    fit_results[f"{feed}_G{vec}_real"].fitted_values
                    + 1j * fit_results[f"{feed}_G{vec}_imag"].fitted_values
                )

                j_recovered = np.where(rho > 0, g_complex / rho_safe, 0.0)

                # At rho=0: estimate from the limit G/rho as rho->0
                # Use the value at the next rho ring (za=1 degree)
                if shape[0] > 1:
                    j_recovered[0, :] = j_recovered[1, :]

                jones[vec_idx, feed_idx] = j_recovered

        return jones
