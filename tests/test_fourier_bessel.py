"""Tests for the Fourier-Bessel basis engine."""

import numpy as np
import pytest
from scipy.special import j0

from beam_fitting.bases.fourier_bessel import (
    area_preserving_projection,
    bessel_zeros,
    fourier_bessel_design_matrix,
    n_fourier_bessel_modes,
    normalization,
)


class TestBesselZeros:
    def test_dirichlet(self):
        u = bessel_zeros(5, "dirichlet")
        assert len(u) == 5
        np.testing.assert_allclose(j0(u), 0.0, atol=1e-10)

    def test_neumann(self):
        from scipy.special import j1

        u = bessel_zeros(5, "neumann")
        assert len(u) == 5
        np.testing.assert_allclose(j1(u), 0.0, atol=1e-10)


class TestNormalization:
    def test_positive(self):
        u = bessel_zeros(10)
        q = normalization(u)
        assert all(q > 0)


class TestDesignMatrix:
    def test_shape(self):
        rho = np.linspace(0, 1, 50)
        phi = np.linspace(0, 2 * np.pi, 50)
        B, modes = fourier_bessel_design_matrix(3, 2, rho, phi)
        expected = n_fourier_bessel_modes(3, 2)
        assert B.shape == (50, expected)
        assert len(modes) == expected

    def test_nonzero_at_origin(self):
        rho = np.array([0.0])
        phi = np.array([0.0])
        B, _ = fourier_bessel_design_matrix(3, 0, rho, phi)
        assert all(np.abs(B.ravel()) > 0.1)


class TestAreaPreservingProjection:
    def test_endpoints(self):
        rho = area_preserving_projection(np.array([0.0, 90.0]))
        np.testing.assert_allclose(rho[0], 0.0, atol=1e-10)
        np.testing.assert_allclose(rho[1], 1.0, atol=1e-10)

    def test_monotonic(self):
        za = np.linspace(0, 90, 100)
        rho = area_preserving_projection(za)
        assert np.all(np.diff(rho) > 0)
