"""Approach 6: Fourier-Bessel basis (reference, Wilensky et al. 2024).

Uses J_0(u_n * rho) * e^{im*phi} / q_n with area-preserving projection.
Handles zenith singularity naturally: J_0(0) = 1 != 0.
"""

from __future__ import annotations

import numpy as np

from beam_fitting.approaches.base import BeamComponent, BeamFitter, FitResult
from beam_fitting.bases.fourier_bessel import (
    area_preserving_projection,
    fourier_bessel_design_matrix,
    n_fourier_bessel_modes,
)


class FourierBesselFitter(BeamFitter):
    """Fourier-Bessel beam fitter following Wilensky et al. (2024)."""

    name = "fourier_bessel"

    def __init__(
        self,
        za_max_deg: float = 90.0,
        bc_type: str = "dirichlet",
        n_radial: int = 10,
        m_max: int = 10,
        alpha_deg: float | None = None,
    ):
        """
        Parameters
        ----------
        alpha_deg : float or None
            The zenith angle (degrees) that maps to rho=1 in the area-preserving
            projection. Wilensky et al. (2024) use 92 degrees (slightly past the
            horizon) so that the Dirichlet BC (basis vanishes at rho=1) falls below
            the physical horizon. Default: za_max_deg (maps the horizon to rho=1).
            Set to 92.0 to match the paper's convention exactly.
        """
        super().__init__(za_max_deg)
        self.bc_type = bc_type
        self.n_radial = n_radial
        self.m_max = m_max
        self.alpha_deg = alpha_deg if alpha_deg is not None else za_max_deg

    def prepare_components(
        self,
        jones: np.ndarray,
        az_rad: np.ndarray,
        rho: np.ndarray,
        phi: np.ndarray,
    ) -> dict[str, BeamComponent]:
        """Fit J_theta and J_phi directly (FB handles the singularity)."""
        feed_labels = ["x", "y"]
        vec_labels = ["theta", "phi"]
        components = {}

        # Recompute rho with area-preserving projection using alpha_deg
        n_za = rho.shape[0]
        za_deg_1d = np.arange(n_za) * (self.za_max_deg / (n_za - 1)) if n_za > 1 else np.array([0.0])
        rho_ap = area_preserving_projection(za_deg_1d, self.alpha_deg)
        rho_2d = np.broadcast_to(rho_ap[:, np.newaxis], rho.shape).copy()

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
        # n_max is interpreted as n_radial for FB; m_max is from init
        return fourier_bessel_design_matrix(
            self.n_radial, self.m_max, rho, phi, self.bc_type
        )

    def n_modes_for_order(self, n_max: int) -> int:
        return n_fourier_bessel_modes(self.n_radial, self.m_max)

    def find_n_max_for_n_modes(self, target_n_modes: int) -> int:
        """Find (n_radial, m_max) giving closest to target_n_modes.

        Strategy: keep aspect ratio n_radial ≈ m_max, solve for n_modes ≈ target.
        n_modes = n_radial * (2*m_max + 1). If n_radial ≈ m_max = k,
        then n_modes ≈ k*(2k+1) ≈ 2k^2. So k ≈ sqrt(target/2).
        """
        k = max(1, int(np.sqrt(target_n_modes / 2.0)))
        # Try nearby values
        best_n_radial, best_m_max, best_diff = k, k, float("inf")
        for nr in range(max(1, k - 3), k + 5):
            for mm in range(max(0, k - 3), k + 5):
                nm = n_fourier_bessel_modes(nr, mm)
                diff = abs(nm - target_n_modes)
                if nm >= target_n_modes and diff < best_diff:
                    best_diff = diff
                    best_n_radial = nr
                    best_m_max = mm

        self.n_radial = best_n_radial
        self.m_max = best_m_max
        return best_n_radial  # return n_radial as "n_max" equivalent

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
