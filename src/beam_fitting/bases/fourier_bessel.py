"""Fourier-Bessel basis engine for beam fitting.

This module provides functions to construct a Fourier-Bessel design matrix
suitable for fitting radio telescope beam patterns on the unit disk.  The
radial basis uses zeros of J_0 (Dirichlet) or J_1 (Neumann), and the
azimuthal structure is captured by a real-valued Fourier decomposition of
exp(i*m*phi).

Convention (Wilensky et al.): all radial modes use J_0 regardless of the
azimuthal order m.
"""

from __future__ import annotations

import numpy as np
from scipy.special import j1, jn_zeros, jv


# ---------------------------------------------------------------------------
# Bessel zeros
# ---------------------------------------------------------------------------

def bessel_zeros(n_zeros: int, bc_type: str = "dirichlet") -> np.ndarray:
    """Return the first *n_zeros* Bessel-function zeros for the given BC.

    Parameters
    ----------
    n_zeros : int
        Number of zeros to compute.
    bc_type : str
        ``'dirichlet'`` -- zeros of J_0 (default).
        ``'neumann'``   -- zeros of J_1.

    Returns
    -------
    np.ndarray
        1-D array of length *n_zeros* containing the positive zeros.
    """
    if bc_type == "dirichlet":
        return jn_zeros(0, n_zeros)
    elif bc_type == "neumann":
        return jn_zeros(1, n_zeros)
    else:
        raise ValueError(
            f"Unknown bc_type '{bc_type}'; expected 'dirichlet' or 'neumann'."
        )


# ---------------------------------------------------------------------------
# Normalization factors
# ---------------------------------------------------------------------------

def normalization(u_n: np.ndarray, bc_type: str = "dirichlet") -> np.ndarray:
    """Compute the normalization constants q_n for the Fourier-Bessel basis.

    Parameters
    ----------
    u_n : np.ndarray
        1-D array of Bessel-function zeros (as returned by :func:`bessel_zeros`).
    bc_type : str
        ``'dirichlet'`` -- q_n = sqrt(pi) * |J_1(u_n)|.
        ``'neumann'``   -- q_n = sqrt(pi) * |J_2(u_n)|.

    Returns
    -------
    np.ndarray
        1-D array of normalization constants, same shape as *u_n*.
    """
    if bc_type == "dirichlet":
        return np.sqrt(np.pi) * np.abs(j1(u_n))
    elif bc_type == "neumann":
        return np.sqrt(np.pi) * np.abs(jv(2, u_n))
    else:
        raise ValueError(
            f"Unknown bc_type '{bc_type}'; expected 'dirichlet' or 'neumann'."
        )


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------

def fourier_bessel_design_matrix(
    n_radial: int,
    m_max: int,
    rho: np.ndarray,
    phi: np.ndarray,
    bc_type: str = "dirichlet",
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build the Fourier-Bessel design matrix.

    The matrix **B** has shape ``(K, N_modes)`` where ``K = len(rho)`` and
    ``N_modes = n_radial * (2 * m_max + 1)``.

    Column ordering: for each radial index *n* (1 .. *n_radial*), for each
    azimuthal order *m* (-m_max .. m_max):

    * m = 0  :  J_0(u_n * rho) / q_n
    * m > 0  :  J_0(u_n * rho) * cos(m * phi) / q_n   (real / cosine part)
    * m < 0  :  J_0(u_n * rho) * sin(|m| * phi) / q_n  (imaginary / sine part)

    All radial modes use J_0 following the Wilensky et al. convention.

    Parameters
    ----------
    n_radial : int
        Number of radial modes.
    m_max : int
        Maximum azimuthal order (non-negative).
    rho : np.ndarray
        1-D array of radial coordinates on the unit disk (0 <= rho <= 1).
    phi : np.ndarray
        1-D array of azimuthal angles in radians, same length as *rho*.
    bc_type : str
        Boundary condition type passed to :func:`bessel_zeros` and
        :func:`normalization`.

    Returns
    -------
    design_matrix : np.ndarray
        2-D array of shape ``(K, N_modes)``.
    modes : list[tuple[int, int]]
        List of ``(n, m)`` tuples describing each column, where *n* is the
        1-based radial index and *m* the signed azimuthal order.
    """
    rho = np.asarray(rho, dtype=float)
    phi = np.asarray(phi, dtype=float)

    num_samples = rho.shape[0]
    num_modes = n_fourier_bessel_modes(n_radial, m_max)

    # Pre-compute Bessel zeros and normalization
    u_n_array = bessel_zeros(n_radial, bc_type=bc_type)
    q_n_array = normalization(u_n_array, bc_type=bc_type)

    design_matrix = np.empty((num_samples, num_modes), dtype=float)
    modes: list[tuple[int, int]] = []

    azimuthal_orders = list(range(-m_max, m_max + 1))

    column_index = 0
    for radial_index in range(n_radial):
        u_n = u_n_array[radial_index]
        q_n = q_n_array[radial_index]

        # Radial part: J_0(u_n * rho) -- same for every azimuthal order
        radial_part = jv(0, u_n * rho) / q_n

        for azimuthal_order in azimuthal_orders:
            if azimuthal_order == 0:
                design_matrix[:, column_index] = radial_part
            elif azimuthal_order > 0:
                design_matrix[:, column_index] = (
                    radial_part * np.cos(azimuthal_order * phi)
                )
            else:  # azimuthal_order < 0
                design_matrix[:, column_index] = (
                    radial_part * np.sin(abs(azimuthal_order) * phi)
                )

            modes.append((radial_index + 1, azimuthal_order))
            column_index += 1

    return design_matrix, modes


# ---------------------------------------------------------------------------
# Mode count helper
# ---------------------------------------------------------------------------

def n_fourier_bessel_modes(n_radial: int, m_max: int) -> int:
    """Return the total number of Fourier-Bessel modes.

    Parameters
    ----------
    n_radial : int
        Number of radial modes.
    m_max : int
        Maximum azimuthal order (non-negative).

    Returns
    -------
    int
        ``n_radial * (2 * m_max + 1)``
    """
    return n_radial * (2 * m_max + 1)


# ---------------------------------------------------------------------------
# Area-preserving projection
# ---------------------------------------------------------------------------

def area_preserving_projection(
    za_deg: np.ndarray,
    za_max_deg: float = 90.0,
) -> np.ndarray:
    """Map zenith-angle values to the unit disk via an area-preserving projection.

    .. math::

        \\rho = \\frac{\\sqrt{1 - \\cos(\\theta)}}{\\alpha},
        \\quad \\alpha = \\sqrt{1 - \\cos(\\theta_{\\max})}

    Parameters
    ----------
    za_deg : np.ndarray
        Zenith angles in **degrees**.
    za_max_deg : float
        Maximum zenith angle in degrees (defines the disk boundary).
        Default is 90.0.

    Returns
    -------
    np.ndarray
        Projected radial coordinate *rho* in [0, 1].
    """
    za_deg = np.asarray(za_deg, dtype=float)
    za_rad = za_deg * np.pi / 180.0
    za_max_rad = za_max_deg * np.pi / 180.0

    alpha = np.sqrt(1.0 - np.cos(za_max_rad))
    rho = np.sqrt(1.0 - np.cos(za_rad)) / alpha

    return rho
