#!/usr/bin/env python3
"""Run the full 6-approach beam fitting comparison.

Usage:
    pixi run compare                          # defaults: 150 MHz, all approaches
    pixi run compare -- --freq 100            # 100 MHz
    pixi run compare -- --n-modes 15 45 91    # specific mode counts
    pixi run compare -- --approaches spin fb  # only spin-weighted and Fourier-Bessel
    pixi run compare -- --save-plots          # save figures to plots/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare beam fitting approaches on HERA Vivaldi beam data."
    )
    parser.add_argument(
        "--fits",
        default="NF_HERA_Vivaldi_efield_beam_extrap_0.fits",
        help="Path to the beam FITS file (default: %(default)s)",
    )
    parser.add_argument(
        "--freq",
        type=float,
        default=150.0,
        help="Frequency in MHz (default: %(default)s)",
    )
    parser.add_argument(
        "--za-max",
        type=float,
        default=90.0,
        help="Maximum zenith angle in degrees (default: %(default)s)",
    )
    parser.add_argument(
        "--n-modes",
        type=int,
        nargs="+",
        default=None,
        help="Target mode counts (default: 15 28 45 66 91 120 153 190 231 276 325)",
    )
    parser.add_argument(
        "--approaches",
        nargs="+",
        default=None,
        choices=["cart", "spin", "aperture", "rho", "hybrid", "fb", "all"],
        help="Which approaches to run (default: all)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timing repeats (default: %(default)s)",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save convergence/timing plots to plots/ directory",
    )
    return parser


def create_fitters(
    selected: list[str] | None, za_max: float, freq_hz: float
) -> dict[str, object]:
    from beam_fitting.approaches.aperture_zernike import ApertureZernikeFitter
    from beam_fitting.approaches.cartesian_zernike import CartesianZernikeFitter
    from beam_fitting.approaches.fourier_bessel import FourierBesselFitter
    from beam_fitting.approaches.hybrid import HybridZernikeFitter
    from beam_fitting.approaches.rho_weighted import RhoWeightedZernikeFitter
    from beam_fitting.approaches.spin_weighted import SpinWeightedZernikeFitter

    all_fitters = {
        "cart": ("Cartesian Zernike", CartesianZernikeFitter(za_max)),
        "spin": ("Spin-weighted Zernike", SpinWeightedZernikeFitter(za_max)),
        "aperture": ("Aperture Zernike", ApertureZernikeFitter(za_max, freq_hz=freq_hz)),
        "rho": ("Rho-weighted Zernike", RhoWeightedZernikeFitter(za_max)),
        "hybrid": ("Hybrid Zernike", HybridZernikeFitter(za_max)),
        "fb": ("Fourier-Bessel", FourierBesselFitter(za_max)),
    }

    if selected is None or "all" in selected:
        selected = list(all_fitters.keys())

    return {key: all_fitters[key] for key in selected if key in all_fitters}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    from beam_fitting.comparison import ComparisonRunner

    print(f"Loading beam: {args.fits}")
    print(f"Frequency: {args.freq} MHz, ZA max: {args.za_max}°")
    print()

    runner = ComparisonRunner(args.fits, freq_mhz=args.freq, za_max_deg=args.za_max)

    fitters = create_fitters(args.approaches, args.za_max, args.freq * 1e6)
    for key, (display_name, fitter) in fitters.items():
        runner.register(fitter)
        print(f"  Registered: {fitter.name}")

    print()
    t0 = time.perf_counter()
    all_metrics = runner.run_convergence(
        n_modes_targets=args.n_modes, n_repeats=args.repeats
    )
    elapsed = time.perf_counter() - t0

    print()
    print("=" * 80)
    print(runner.summary_table(all_metrics))
    print("=" * 80)
    print(f"\nTotal wall time: {elapsed:.1f}s")

    if args.save_plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from beam_fitting.visualization import plot_convergence_curves, plot_timing_comparison

        plots_dir = Path("plots")
        plots_dir.mkdir(exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        plot_convergence_curves(all_metrics, metric="jones_relative_rmse", title="Jones NRMSE", ax=ax1)
        plot_convergence_curves(all_metrics, metric="power_beam_relative_rmse", title="Power Beam NRMSE", ax=ax2)
        fig.tight_layout()
        fig.savefig(plots_dir / "convergence.png", dpi=150, bbox_inches="tight")
        print(f"Saved: {plots_dir / 'convergence.png'}")

        fig2, ax3 = plt.subplots(figsize=(10, 6))
        plot_timing_comparison(all_metrics, ax=ax3)
        fig2.tight_layout()
        fig2.savefig(plots_dir / "timing.png", dpi=150, bbox_inches="tight")
        print(f"Saved: {plots_dir / 'timing.png'}")

        plt.close("all")


if __name__ == "__main__":
    main()
