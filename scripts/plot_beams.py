#!/usr/bin/env python3
"""Plot the actual beam and fitted beams from all approaches.

Usage:
    pixi run plot-beams
    pixi run plot-beams -- --n-max 20 --freq 150
    pixi run plot-beams -- --approaches spin hybrid fb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, SymLogNorm

from beam_fitting.approaches.aperture_zernike import ApertureZernikeFitter
from beam_fitting.approaches.cartesian_zernike import CartesianZernikeFitter
from beam_fitting.approaches.fourier_bessel import FourierBesselFitter
from beam_fitting.approaches.hybrid import HybridZernikeFitter
from beam_fitting.approaches.rho_weighted import RhoWeightedZernikeFitter
from beam_fitting.approaches.spin_weighted import SpinWeightedZernikeFitter
from beam_fitting.data.loader import (
    compute_disk_coords,
    freq_index_for_mhz,
    load_beam,
)
from beam_fitting.metrics import compute_power_beam


ALL_FITTERS = {
    "cart": ("Cartesian Zernike", CartesianZernikeFitter),
    "spin": ("Spin-weighted Zernike", SpinWeightedZernikeFitter),
    "aperture": ("Aperture Zernike", ApertureZernikeFitter),
    "rho": ("Rho-weighted Zernike", RhoWeightedZernikeFitter),
    "hybrid": ("Hybrid Zernike", HybridZernikeFitter),
    "fb": ("Fourier-Bessel", FourierBesselFitter),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot true and fitted beam maps.")
    p.add_argument("--fits", default="NF_HERA_Vivaldi_efield_beam_extrap_0.fits")
    p.add_argument("--freq", type=float, default=150.0, help="Frequency in MHz")
    p.add_argument("--za-max", type=float, default=90.0)
    p.add_argument("--n-max", type=int, default=20, help="Max polynomial order")
    p.add_argument(
        "--approaches",
        nargs="+",
        default=["spin", "hybrid", "fb"],
        choices=list(ALL_FITTERS.keys()) + ["all"],
    )
    p.add_argument("--feed", type=int, default=0, choices=[0, 1], help="Feed index (0=x, 1=y)")
    p.add_argument("--output", default="plots", help="Output directory")
    p.add_argument("--dpi", type=int, default=150)
    return p


def polar_beam_plot(
    ax: plt.Axes,
    values: np.ndarray,
    za_deg: np.ndarray,
    az_deg: np.ndarray,
    title: str = "",
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "inferno",
    log: bool = False,
    diverging: bool = False,
):
    """Plot beam on a polar axis."""
    az_rad = np.deg2rad(az_deg)
    az_mesh, za_mesh = np.meshgrid(az_rad, za_deg)

    if log:
        safe = np.where(values > 0, values, np.nan)
        pcm = ax.pcolormesh(
            az_mesh, za_mesh, safe,
            norm=LogNorm(vmin=vmin or np.nanpercentile(safe, 1), vmax=vmax),
            cmap=cmap, shading="auto",
        )
    elif diverging:
        absmax = max(abs(vmin or -1), abs(vmax or 1))
        pcm = ax.pcolormesh(
            az_mesh, za_mesh, values,
            vmin=-absmax, vmax=absmax,
            cmap="RdBu_r", shading="auto",
        )
    else:
        pcm = ax.pcolormesh(
            az_mesh, za_mesh, values,
            vmin=vmin, vmax=vmax, cmap=cmap, shading="auto",
        )

    ax.set_title(title, fontsize=10, pad=10)
    ax.set_ylim(0, za_deg[-1])
    ax.set_yticks([0, 30, 60, 90])
    ax.tick_params(labelsize=7)
    return pcm


def main() -> None:
    args = build_parser().parse_args()
    outdir = Path(args.output)
    outdir.mkdir(exist_ok=True)

    if "all" in args.approaches:
        args.approaches = list(ALL_FITTERS.keys())

    # Load data
    print(f"Loading {args.fits}...")
    beam = load_beam(args.fits)
    fi = freq_index_for_mhz(beam["freq_hz"], args.freq)
    n_za = int(args.za_max) + 1
    jones = beam["data"][:, :, fi, :n_za, :]
    az_rad = np.deg2rad(beam["az_deg"])
    za_deg = beam["za_deg"][:n_za]
    az_deg = beam["az_deg"]
    rho, phi = compute_disk_coords(za_deg, az_deg, args.za_max, "linear")

    power_true = compute_power_beam(jones)
    power_true_db = 10 * np.log10(np.maximum(power_true / power_true.max(), 1e-10))

    # Fit each approach
    fitted_beams = {}
    for key in args.approaches:
        display_name, fitter_cls = ALL_FITTERS[key]
        print(f"  Fitting {display_name} (n_max={args.n_max})...")

        if key == "aperture":
            fitter = fitter_cls(args.za_max, freq_hz=args.freq * 1e6)
        elif key == "fb":
            fitter = fitter_cls(args.za_max)
            fitter.find_n_max_for_n_modes(
                (args.n_max + 1) * (args.n_max + 2) // 2
            )
        else:
            fitter = fitter_cls(args.za_max)

        results = fitter.fit_all(jones, az_rad, rho, phi, args.n_max)
        jones_fit = fitter.reconstruct_jones(results, rho, phi, az_rad)
        power_fit = compute_power_beam(jones_fit)
        n_modes = next(iter(results.values())).n_modes
        nrmse = np.sqrt(np.mean((power_true - power_fit) ** 2)) / np.sqrt(
            np.mean(power_true ** 2)
        )
        fitted_beams[key] = {
            "name": display_name,
            "power": power_fit,
            "jones": jones_fit,
            "n_modes": n_modes,
            "nrmse": nrmse,
        }
        print(f"    {n_modes} modes, Power NRMSE = {nrmse:.4e}")

    n_approaches = len(fitted_beams)

    # =========================================================
    # Figure 1: Residual maps (absolute error)
    # =========================================================
    ncols = min(4, n_approaches + 1)
    nrows = (n_approaches + 1 + ncols - 1) // ncols

    fig1, axes1 = plt.subplots(
        nrows, ncols, figsize=(4.5 * ncols, 4 * nrows),
        subplot_kw={"projection": "polar"},
    )
    axes1 = np.atleast_2d(axes1)

    # True beam in first panel for reference
    ax = axes1.flat[0]
    pcm_ref = polar_beam_plot(
        ax, power_true_db, za_deg, az_deg,
        title=f"True beam ({args.freq:.0f} MHz)", vmin=-40, vmax=0, cmap="inferno",
    )

    # Residuals
    resid_max = 0
    for info in fitted_beams.values():
        resid = np.abs(power_true - info["power"])
        resid_max = max(resid_max, np.percentile(resid, 99.5))

    for idx, (key, info) in enumerate(fitted_beams.items()):
        ax = axes1.flat[idx + 1]
        residual = np.abs(power_true - info["power"])
        pcm_res = polar_beam_plot(
            ax, residual, za_deg, az_deg,
            title=f"{info['name']}\n|residual| (NRMSE={info['nrmse']:.2%})",
            vmin=0, vmax=resid_max, cmap="magma",
        )

    for idx in range(n_approaches + 1, nrows * ncols):
        axes1.flat[idx].set_visible(False)

    fig1.suptitle(
        f"Power Beam Residuals — {args.freq:.0f} MHz, n_max={args.n_max}",
        fontsize=14, y=1.02,
    )
    fig1.tight_layout()
    path1 = outdir / "beam_residuals.png"
    fig1.savefig(path1, dpi=args.dpi, bbox_inches="tight")
    print(f"\nSaved: {path1}")

    # =========================================================
    # Figure 3: Power (dB) vs zenith angle — true + fits
    # =========================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 6))

    # Azimuthally averaged power in dB
    power_avg_true = np.mean(power_true, axis=1)
    power_avg_true_db = 10 * np.log10(power_avg_true / power_avg_true.max())

    ax3a.plot(za_deg, power_avg_true_db, "k-", linewidth=2, label="True beam")
    for key, info in fitted_beams.items():
        power_avg = np.mean(info["power"], axis=1)
        power_avg_db = 10 * np.log10(np.maximum(power_avg / power_avg_true.max(), 1e-10))
        ax3a.plot(
            za_deg, power_avg_db, "--", linewidth=1.2,
            label=f"{info['name']} ({info['n_modes']} modes, NRMSE={info['nrmse']:.2%})",
        )

    ax3a.set_xlabel("Zenith angle (deg)", fontsize=11)
    ax3a.set_ylabel("Power (dB, normalized to peak)", fontsize=11)
    ax3a.set_title("Azimuthally averaged power beam", fontsize=12)
    ax3a.set_ylim(-50, 2)
    ax3a.legend(fontsize=8)
    ax3a.grid(True, alpha=0.3)

    # Residual in dB vs ZA
    for key, info in fitted_beams.items():
        power_avg_fit = np.mean(info["power"], axis=1)
        residual_db = 10 * np.log10(
            np.maximum(np.abs(power_avg_true - power_avg_fit) / power_avg_true.max(), 1e-10)
        )
        ax3b.plot(
            za_deg, residual_db, "-", linewidth=1.2,
            label=f"{info['name']} ({info['n_modes']})",
        )

    ax3b.set_xlabel("Zenith angle (deg)", fontsize=11)
    ax3b.set_ylabel("Residual power (dB, relative to peak)", fontsize=11)
    ax3b.set_title("Azimuthally averaged fit residual", fontsize=12)
    ax3b.set_ylim(-80, 0)
    ax3b.legend(fontsize=8)
    ax3b.grid(True, alpha=0.3)

    fig3.suptitle(
        f"Power Beam vs Zenith Angle — {args.freq:.0f} MHz, n_max={args.n_max}",
        fontsize=14,
    )
    fig3.tight_layout()
    path3 = outdir / "beam_power_vs_za.png"
    fig3.savefig(path3, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved: {path3}")

    plt.close("all")
    print("\nDone!")


if __name__ == "__main__":
    main()
