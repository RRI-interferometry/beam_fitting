"""Approach 1: Cartesian (Ludwig-3) Zernike fitting.

Convert (theta-hat, phi-hat) -> (x-hat, y-hat) Cartesian basis where
components are smooth at zenith. Fit Re/Im of Jx, Jy with standard Zernike.
"""

from __future__ import annotations

import numpy as np

from beam_fitting.approaches.base import BeamComponent, BeamFitter, FitResult
from beam_fitting.bases.zernike import n_modes, zernike_design_matrix
from beam_fitting.data.loader import from_cartesian, to_cartesian


class CartesianZernikeFitter(BeamFitter):
    name = "cartesian_zernike"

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
            j_vec0 = jones[0, feed_idx]
            j_vec1 = jones[1, feed_idx]

            az_2d = np.broadcast_to(az_rad[np.newaxis, :], j_vec0.shape)
            j_x, j_y = to_cartesian(j_vec0, j_vec1, az_2d)

            for cart_label, cart_data in [("Jx", j_x), ("Jy", j_y)]:
                for part_label, part_data in [
                    ("real", cart_data.real),
                    ("imag", cart_data.imag),
                ]:
                    label = f"{feed}_{cart_label}_{part_label}"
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
            j_x = (
                fit_results[f"{feed}_Jx_real"].fitted_values
                + 1j * fit_results[f"{feed}_Jx_imag"].fitted_values
            )
            j_y = (
                fit_results[f"{feed}_Jy_real"].fitted_values
                + 1j * fit_results[f"{feed}_Jy_imag"].fitted_values
            )

            j_vec0, j_vec1 = from_cartesian(j_x, j_y, az_2d)
            jones[0, feed_idx] = j_vec0
            jones[1, feed_idx] = j_vec1

        return jones
