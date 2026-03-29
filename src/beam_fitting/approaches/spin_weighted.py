"""Approach 2: Spin-weighted Zernike fitting.

Factor out the spin phase: F+ = e^{-iaz}(J_theta + iJ_phi) = Jx + iJy.
F+ and F- are smooth at zenith. Fit Re/Im of each with standard Zernike.
"""

from __future__ import annotations

import numpy as np

from beam_fitting.approaches.base import BeamComponent, BeamFitter, FitResult
from beam_fitting.bases.zernike import n_modes, zernike_design_matrix
from beam_fitting.data.loader import from_spin_weighted, to_spin_weighted


class SpinWeightedZernikeFitter(BeamFitter):
    name = "spin_weighted_zernike"

    def prepare_components(
        self,
        jones: np.ndarray,
        az_rad: np.ndarray,
        rho: np.ndarray,
        phi: np.ndarray,
    ) -> dict[str, BeamComponent]:
        feed_labels = ["x", "y"]
        components = {}

        for feed_idx, feed in enumerate(feed_labels):
            j_vec0 = jones[0, feed_idx]  # (n_za, n_az)
            j_vec1 = jones[1, feed_idx]

            az_2d = np.broadcast_to(az_rad[np.newaxis, :], j_vec0.shape)
            f_plus, f_minus = to_spin_weighted(j_vec0, j_vec1, az_2d)

            for spin_label, spin_data in [("Fplus", f_plus), ("Fminus", f_minus)]:
                for part_label, part_data in [
                    ("real", spin_data.real),
                    ("imag", spin_data.imag),
                ]:
                    label = f"{feed}_{spin_label}_{part_label}"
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
        az_2d = np.broadcast_to(az_rad[np.newaxis, :], shape)

        for feed_idx, feed in enumerate(["x", "y"]):
            f_plus = (
                fit_results[f"{feed}_Fplus_real"].fitted_values
                + 1j * fit_results[f"{feed}_Fplus_imag"].fitted_values
            )
            f_minus = (
                fit_results[f"{feed}_Fminus_real"].fitted_values
                + 1j * fit_results[f"{feed}_Fminus_imag"].fitted_values
            )

            j_vec0, j_vec1 = from_spin_weighted(f_plus, f_minus, az_2d)
            jones[0, feed_idx] = j_vec0
            jones[1, feed_idx] = j_vec1

        return jones
