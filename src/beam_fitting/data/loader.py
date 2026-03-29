"""Load HERA beam FITS files and provide coordinate/basis transformations."""

from __future__ import annotations

import numpy as np
from astropy.io import fits


def load_beam(fits_path: str) -> dict:
    """Load a UVBeam-format E-field FITS file.

    Returns dict with:
        'data': complex, shape (2_vec, 2_feed, n_freq, n_za, n_az)
        'freq_hz': shape (n_freq,)
        'za_deg': shape (n_za,)
        'az_deg': shape (n_az,)
    """
    with fits.open(fits_path) as f:
        header = f[0].header
        raw = f[0].data  # (2_complex, 2_vec, 1_spw, 2_feed, n_freq, n_za, n_az)

    data_complex = raw[0] + 1j * raw[1]  # (2_vec, 1_spw, 2_feed, n_freq, n_za, n_az)
    data_complex = data_complex[:, 0, :, :, :, :]  # drop spw -> (2_vec, 2_feed, n_freq, n_za, n_az)

    freq_start = header["CRVAL3"]
    freq_step = header["CDELT3"]
    n_freq = header["NAXIS3"]
    freq_hz = freq_start + np.arange(n_freq) * freq_step

    n_za = header["NAXIS2"]
    za_start = header["CRVAL2"]
    za_step = header["CDELT2"]
    za_deg = za_start + np.arange(n_za) * za_step

    n_az = header["NAXIS1"]
    az_start = header["CRVAL1"]
    az_step = header["CDELT1"]
    az_deg = az_start + np.arange(n_az) * az_step

    return {
        "data": data_complex,
        "freq_hz": freq_hz,
        "za_deg": za_deg,
        "az_deg": az_deg,
    }


def freq_index_for_mhz(freq_hz: np.ndarray, target_mhz: float) -> int:
    """Find the frequency channel index closest to target_mhz."""
    return int(np.argmin(np.abs(freq_hz - target_mhz * 1e6)))


def compute_disk_coords(
    za_deg: np.ndarray,
    az_deg: np.ndarray,
    za_max_deg: float = 90.0,
    projection: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """Map (za, az) grid to (rho, phi) meshgrid on the unit disk.

    Parameters
    ----------
    projection : 'linear' or 'area_preserving'

    Returns
    -------
    rho, phi : shape (n_za, n_az) meshgrids
    """
    za_rad = np.deg2rad(za_deg)
    az_rad = np.deg2rad(az_deg)

    if projection == "linear":
        rho_1d = za_deg / za_max_deg
    elif projection == "area_preserving":
        alpha = np.sqrt(1.0 - np.cos(np.deg2rad(za_max_deg)))
        rho_1d = np.sqrt(1.0 - np.cos(za_rad)) / alpha
    else:
        raise ValueError(f"Unknown projection: {projection}")

    rho, phi = np.meshgrid(rho_1d, az_rad, indexing="ij")
    return rho, phi


def to_cartesian(
    j_vec0: np.ndarray, j_vec1: np.ndarray, az_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert beam vector components to a Cartesian-like basis that is smooth at zenith.

    In pyuvdata's UVBeam FITS format, v0 = data_array[0] and v1 = data_array[1].
    Note: pyuvdata FEKO/CST readers assign E_phi to index 0 and E_theta to index 1,
    so v0 and v1 may not correspond to theta-hat and phi-hat in the standard order.

    The rotation Jx = cos(az)*v0 + sin(az)*v1, Jy = -sin(az)*v0 + cos(az)*v1
    was verified empirically to produce smooth (azimuth-independent) values at zenith
    for the HERA Vivaldi beam file, and satisfies F+ = Jx + iJy exactly.
    """
    cos_az = np.cos(az_rad)
    sin_az = np.sin(az_rad)
    j_x = cos_az * j_vec0 + sin_az * j_vec1
    j_y = -sin_az * j_vec0 + cos_az * j_vec1
    return j_x, j_y


def from_cartesian(
    j_x: np.ndarray, j_y: np.ndarray, az_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of to_cartesian: (x, y) -> (theta-hat, phi-hat)."""
    cos_az = np.cos(az_rad)
    sin_az = np.sin(az_rad)
    j_vec0 = cos_az * j_x - sin_az * j_y
    j_vec1 = sin_az * j_x + cos_az * j_y
    return j_vec0, j_vec1


def to_spin_weighted(
    j_vec0: np.ndarray, j_vec1: np.ndarray, az_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spin-weighted F+ and F- (both smooth at zenith).

    F+ = e^{-iaz} * (v0 + i*v1) = Jx + i*Jy
    F- = e^{+iaz} * (v0 - i*v1) = Jx - i*Jy
    """
    phase = np.exp(-1j * az_rad)
    e_plus = j_vec0 + 1j * j_vec1
    e_minus = j_vec0 - 1j * j_vec1
    f_plus = phase * e_plus
    f_minus = np.conj(phase) * e_minus
    return f_plus, f_minus


def from_spin_weighted(
    f_plus: np.ndarray, f_minus: np.ndarray, az_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of to_spin_weighted: recover (v0, v1) from F+, F-."""
    phase = np.exp(1j * az_rad)
    e_plus = phase * f_plus
    e_minus = np.conj(phase) * f_minus
    j_vec0 = (e_plus + e_minus) / 2.0
    j_vec1 = (e_plus - e_minus) / (2.0j)
    return j_vec0, j_vec1


def extract_single_freq(
    data: np.ndarray, freq_index: int, za_max_deg: float = 90.0
) -> dict:
    """Extract a single frequency slice, masked to za <= za_max_deg.

    Parameters
    ----------
    data : shape (2_vec, 2_feed, n_freq, n_za, n_az), complex

    Returns
    -------
    dict with 'jones': shape (2_vec, 2_feed, n_za_masked, n_az), complex
    """
    n_za_total = data.shape[3]
    # Assume 1-degree spacing starting at 0
    za_indices = np.arange(n_za_total)
    mask = za_indices <= za_max_deg
    jones = data[:, :, freq_index, mask, :]
    return {"jones": jones}
