"""Zernike polynomial engine — radial polynomials, normalization, design matrix."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Index bookkeeping (OSA/ANSI single-index scheme)
# ---------------------------------------------------------------------------

def osa_index(n: int, m: int) -> int:
    """Return OSA/ANSI single index j for radial order n and azimuthal order m."""
    return (n * (n + 2) + m) // 2


def osa_inverse(j: int) -> tuple[int, int]:
    """Return (n, m) from OSA/ANSI single index j."""
    n = int(np.ceil((-3 + np.sqrt(9 + 8 * j)) / 2))
    m = 2 * j - n * (n + 2)
    return n, m


def enumerate_modes(n_max: int) -> list[tuple[int, int]]:
    """Return all valid (n, m) pairs up to radial order n_max in OSA order."""
    modes: list[tuple[int, int]] = []
    for n in range(n_max + 1):
        for m in range(-n, n + 1, 2):
            modes.append((n, m))
    return modes


def n_modes(n_max: int) -> int:
    """Return the number of Zernike modes up to radial order n_max."""
    return (n_max + 1) * (n_max + 2) // 2


# ---------------------------------------------------------------------------
# Radial polynomials
# ---------------------------------------------------------------------------

def radial_polynomial(n: int, m_abs: int, rho: NDArray[np.floating]) -> NDArray[np.floating]:
    """Compute R_n^{|m|}(rho) using the 3-term recurrence for fixed m."""
    if (n - m_abs) % 2 != 0 or n < m_abs:
        return np.zeros_like(rho)

    # rho^m with correct handling of 0^0 = 1
    if m_abs == 0:
        rho_to_m = np.ones_like(rho)
    else:
        rho_to_m = rho ** m_abs

    # Base case: R_m^m(rho) = rho^m
    if n == m_abs:
        return rho_to_m

    # Second base case: R_{m+2}^m(rho) = ((m+2)*rho^2 - (m+1)) * rho^m
    radial_m_plus_2 = ((m_abs + 2) * rho ** 2 - (m_abs + 1)) * rho_to_m
    if n == m_abs + 2:
        return radial_m_plus_2

    # General recurrence for n >= m + 4
    radial_prev_prev = rho_to_m        # R_{current-4}^m at the start of the loop
    radial_prev = radial_m_plus_2      # R_{current-2}^m at the start of the loop

    for current_n in range(m_abs + 4, n + 1, 2):
        k1_coeff = 2 * (current_n - 1)
        rho_squared_term = 2 * current_n * (current_n - 2) * rho ** 2
        scalar_term = m_abs ** 2 + current_n * (current_n - 2)
        k1 = k1_coeff * (rho_squared_term - scalar_term)

        k2 = current_n * (current_n + m_abs - 2) * (current_n - m_abs - 2)
        k3 = (current_n + m_abs) * (current_n - m_abs) * (current_n - 2)

        radial_current = (k1 * radial_prev - k2 * radial_prev_prev) / k3
        radial_prev_prev = radial_prev
        radial_prev = radial_current

    return radial_prev


def _radial_polynomials_for_m(
    m_abs: int, n_max: int, rho: NDArray[np.floating]
) -> dict[int, NDArray[np.floating]]:
    """Compute R_n^{|m|}(rho) for all valid n from m_abs to n_max via recurrence chain."""
    result: dict[int, NDArray[np.floating]] = {}

    # Only even parity steps: n and m_abs must share parity
    valid_n_values = list(range(m_abs, n_max + 1, 2))
    if not valid_n_values:
        return result

    # rho^m with correct handling of 0^0 = 1
    if m_abs == 0:
        rho_to_m = np.ones_like(rho)
    else:
        rho_to_m = rho ** m_abs

    rho_squared = rho ** 2

    # Base case: R_m^m = rho^m
    result[m_abs] = rho_to_m
    if m_abs > n_max:
        return result

    # Second base case: R_{m+2}^m
    if m_abs + 2 <= n_max:
        radial_m_plus_2 = ((m_abs + 2) * rho_squared - (m_abs + 1)) * rho_to_m
        result[m_abs + 2] = radial_m_plus_2

    if m_abs + 4 > n_max:
        return result

    # General recurrence
    radial_prev_prev = result[m_abs]
    radial_prev = result[m_abs + 2]

    for current_n in range(m_abs + 4, n_max + 1, 2):
        k1_coeff = 2 * (current_n - 1)
        rho_squared_term = 2 * current_n * (current_n - 2) * rho_squared
        scalar_term = m_abs ** 2 + current_n * (current_n - 2)
        k1 = k1_coeff * (rho_squared_term - scalar_term)

        k2 = current_n * (current_n + m_abs - 2) * (current_n - m_abs - 2)
        k3 = (current_n + m_abs) * (current_n - m_abs) * (current_n - 2)

        radial_current = (k1 * radial_prev - k2 * radial_prev_prev) / k3
        result[current_n] = radial_current

        radial_prev_prev = radial_prev
        radial_prev = radial_current

    return result


# ---------------------------------------------------------------------------
# Full Zernike polynomial
# ---------------------------------------------------------------------------

def zernike_polynomial(
    n: int, m: int, rho: NDArray[np.floating], phi: NDArray[np.floating]
) -> NDArray[np.floating]:
    """Compute Z_n^m(rho, phi) with OSA normalization."""
    m_abs = abs(m)

    # Normalization
    if m == 0:
        normalization = np.sqrt(n + 1.0)
    else:
        normalization = np.sqrt(2.0 * (n + 1.0))

    # Radial part
    radial_part = radial_polynomial(n, m_abs, rho)

    # Angular part
    if m >= 0:
        angular_part = np.cos(m * phi)
    else:
        angular_part = np.sin(m_abs * phi)

    return normalization * radial_part * angular_part


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------

def zernike_design_matrix(
    n_max: int,
    rho: NDArray[np.floating],
    phi: NDArray[np.floating],
) -> tuple[NDArray[np.floating], list[tuple[int, int]]]:
    """Build design matrix Z of shape (K, N) for all modes up to n_max."""
    modes = enumerate_modes(n_max)
    num_points = len(rho)
    num_columns = len(modes)
    design_matrix = np.empty((num_points, num_columns), dtype=np.float64)

    # Collect all unique |m| values and precompute radial polynomials for each
    unique_m_abs_values = sorted({abs(m) for _, m in modes})
    radial_cache: dict[int, dict[int, NDArray[np.floating]]] = {}
    for m_abs in unique_m_abs_values:
        radial_cache[m_abs] = _radial_polynomials_for_m(m_abs, n_max, rho)

    # Precompute angular parts
    angular_cos_cache: dict[int, NDArray[np.floating]] = {}
    angular_sin_cache: dict[int, NDArray[np.floating]] = {}

    for m_abs in unique_m_abs_values:
        if m_abs not in angular_cos_cache:
            angular_cos_cache[m_abs] = np.cos(m_abs * phi)
        if m_abs > 0 and m_abs not in angular_sin_cache:
            angular_sin_cache[m_abs] = np.sin(m_abs * phi)

    # Assemble the design matrix column by column
    for column_index, (n, m) in enumerate(modes):
        m_abs = abs(m)

        # Normalization
        if m == 0:
            normalization = np.sqrt(n + 1.0)
        else:
            normalization = np.sqrt(2.0 * (n + 1.0))

        # Radial part from cache
        radial_part = radial_cache[m_abs][n]

        # Angular part from cache
        if m >= 0:
            angular_part = angular_cos_cache[m_abs]
        else:
            angular_part = angular_sin_cache[m_abs]

        design_matrix[:, column_index] = normalization * radial_part * angular_part

    return design_matrix, modes
