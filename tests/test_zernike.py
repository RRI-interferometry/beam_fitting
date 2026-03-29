"""Tests for the Zernike polynomial engine."""

import numpy as np
import pytest

from beam_fitting.bases.zernike import (
    enumerate_modes,
    n_modes,
    osa_index,
    osa_inverse,
    radial_polynomial,
    zernike_design_matrix,
    zernike_polynomial,
)


class TestOSAIndexing:
    def test_first_15(self):
        expected = [
            (0, 0), (1, -1), (1, 1), (2, -2), (2, 0),
            (2, 2), (3, -3), (3, -1), (3, 1), (3, 3),
            (4, -4), (4, -2), (4, 0), (4, 2), (4, 4),
        ]
        for j, (n, m) in enumerate(expected):
            assert osa_index(n, m) == j, f"osa_index({n}, {m}) != {j}"
            assert osa_inverse(j) == (n, m), f"osa_inverse({j}) != ({n}, {m})"

    def test_roundtrip(self):
        for j in range(100):
            n, m = osa_inverse(j)
            assert osa_index(n, m) == j


class TestEnumerateModes:
    def test_count(self):
        for n_max in range(10):
            modes = enumerate_modes(n_max)
            assert len(modes) == n_modes(n_max)

    def test_valid_pairs(self):
        for n, m in enumerate_modes(6):
            assert 0 <= n <= 6
            assert -n <= m <= n
            assert (n - abs(m)) % 2 == 0


class TestRadialPolynomial:
    def test_boundary(self):
        """R_n^m(1) = 1 for all valid (n, m)."""
        rho = np.array([1.0])
        for n, m in enumerate_modes(10):
            val = radial_polynomial(n, abs(m), rho)[0]
            assert abs(val - 1.0) < 1e-10, f"R_{n}^{abs(m)}(1) = {val}"

    def test_known_values(self):
        rho = np.array([0.5])
        assert abs(radial_polynomial(2, 0, rho)[0] - (2 * 0.25 - 1)) < 1e-12
        assert abs(radial_polynomial(4, 0, rho)[0] - (6 * 0.0625 - 6 * 0.25 + 1)) < 1e-12
        assert abs(radial_polynomial(3, 1, rho)[0] - (3 * 0.125 - 2 * 0.5)) < 1e-12

    def test_origin(self):
        """R_n^m(0) = 0 for m > 0, R_n^0(0) depends on n."""
        rho = np.array([0.0])
        for n, m in enumerate_modes(8):
            val = radial_polynomial(n, abs(m), rho)[0]
            if abs(m) > 0:
                assert abs(val) < 1e-12, f"R_{n}^{abs(m)}(0) = {val}, expected 0"


class TestZernikePolynomial:
    def test_piston(self):
        rho = np.array([0.5])
        phi = np.array([1.0])
        val = zernike_polynomial(0, 0, rho, phi)[0]
        assert abs(val - 1.0) < 1e-12

    def test_tilt(self):
        rho = np.array([0.5])
        phi = np.array([0.0])
        val = zernike_polynomial(1, 1, rho, phi)[0]
        assert abs(val - 2 * 0.5 * np.cos(0)) < 1e-12


class TestDesignMatrix:
    def test_shape(self):
        rho = np.linspace(0, 1, 50)
        phi = np.linspace(0, 2 * np.pi, 50)
        Z, modes = zernike_design_matrix(4, rho, phi)
        assert Z.shape == (50, 15)
        assert len(modes) == 15

    def test_orthogonality(self):
        N_rho, N_phi = 200, 360
        rho_g = np.linspace(0, 1, N_rho + 1)[1:]
        phi_g = np.linspace(0, 2 * np.pi, N_phi, endpoint=False)
        rho_2d, phi_2d = np.meshgrid(rho_g, phi_g, indexing="ij")
        rho_flat = rho_2d.ravel()
        phi_flat = phi_2d.ravel()

        Z, _ = zernike_design_matrix(3, rho_flat, phi_flat)
        drho = 1.0 / N_rho
        dphi = 2 * np.pi / N_phi
        weights = rho_flat * drho * dphi / np.pi
        gram = Z.T @ np.diag(weights) @ Z

        np.testing.assert_allclose(np.diag(gram), 1.0, atol=0.03)
        off_diag = gram - np.diag(np.diag(gram))
        assert np.max(np.abs(off_diag)) < 0.05
