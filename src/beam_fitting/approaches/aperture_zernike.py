"""Approach 3: Aperture-plane Zernike (Nijboer-Zernike forward model).

Design matrix columns use the Nijboer-Zernike identity:
  column(n,m) = (-1)^{(n-|m|)/2} * J_{n+1}(k*rho) / (k*rho) * angular(m,phi)

This maps Zernike coefficients in the aperture plane to the beam pattern
via Bessel functions. The fit is still linear least-squares.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jv

from beam_fitting.approaches.base import BeamComponent, BeamFitter, FitResult
from beam_fitting.bases.zernike import enumerate_modes, n_modes


SPEED_OF_LIGHT = 299792458.0  # m/s
HERA_DISH_DIAMETER = 14.0  # meters


class ApertureZernikeFitter(BeamFitter):
    """Nijboer-Zernike forward model: Zernike in aperture → Bessel in beam."""

    name = "aperture_zernike"

    def __init__(self, za_max_deg: float = 90.0, freq_hz: float = 150e6):
        super().__init__(za_max_deg)
        self.freq_hz = freq_hz
        wavelength = SPEED_OF_LIGHT / freq_hz
        self.k_dish = np.pi * HERA_DISH_DIAMETER / wavelength  # pi*D/lambda

    def prepare_components(
        self,
        jones: np.ndarray,
        az_rad: np.ndarray,
        rho: np.ndarray,
        phi: np.ndarray,
    ) -> dict[str, BeamComponent]:
        """Fit Jones components directly using the NZ forward model."""
        feed_labels = ["x", "y"]
        vec_labels = ["theta", "phi"]
        components = {}

        # Use sin(za) as the radial coordinate (natural for Fourier-beam relationship)
        n_za = rho.shape[0]
        za_deg_1d = np.linspace(0, self.za_max_deg, n_za)
        sin_za = np.sin(np.deg2rad(za_deg_1d))
        # rho_beam = sin(za), normalized to [0, 1]
        rho_beam = sin_za / np.sin(np.deg2rad(self.za_max_deg))
        rho_2d = np.broadcast_to(rho_beam[:, np.newaxis], rho.shape).copy()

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
                        rho=rho_2d,
                        phi=phi,
                        label=label,
                    )

        return components

    def build_design_matrix(
        self, rho: np.ndarray, phi: np.ndarray, n_max: int
    ) -> tuple[np.ndarray, list]:
        """Build NZ forward model design matrix.

        Each column: (-1)^{(n-|m|)/2} * J_{n+1}(k*rho) / (k*rho) * angular(m,phi)
        """
        modes = enumerate_modes(n_max)
        k = self.k_dish
        kr = k * rho

        # Avoid division by zero at rho=0
        kr_safe = np.where(kr > 0, kr, 1.0)

        n_points = len(rho)
        n_cols = len(modes)
        design = np.zeros((n_points, n_cols))

        for col_idx, (n, m) in enumerate(modes):
            m_abs = abs(m)
            sign = (-1) ** ((n - m_abs) // 2)

            # Bessel function J_{n+1}(k*rho) / (k*rho)
            bessel_vals = jv(n + 1, kr)
            ratio = np.where(kr > 0, bessel_vals / kr_safe, 0.0)

            # At kr=0: J_{n+1}(0)/(0) needs special handling
            # J_v(0) = 0 for v > 0, J_0(0) = 1
            # So J_{n+1}(x)/x -> 0 for n > 0, J_1(x)/x -> 1/2 for n=0
            at_origin = np.where(kr == 0)
            if n == 0:
                ratio[at_origin] = 0.5
            else:
                ratio[at_origin] = 0.0

            # Angular part
            if m >= 0:
                angular = np.cos(m * phi)
            else:
                angular = np.sin(m_abs * phi)

            # Normalization (same as Zernike)
            norm = np.sqrt(2 * (n + 1)) if m != 0 else np.sqrt(n + 1)

            design[:, col_idx] = sign * norm * ratio * angular

        return design, modes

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

        for feed_idx, feed in enumerate(["x", "y"]):
            for vec_idx, vec in enumerate(["theta", "phi"]):
                j_real = fit_results[f"{feed}_J{vec}_real"].fitted_values
                j_imag = fit_results[f"{feed}_J{vec}_imag"].fitted_values
                jones[vec_idx, feed_idx] = j_real + 1j * j_imag

        return jones
