#!/usr/bin/env python3
"""
Compare calibration performance with and without characteristic length scaling (L_char).

Compares:
  1. Unweighted Frobenius residual: L_char = 1.0 mm
  2. Normalized by RM65 working radius: L_char = 610.0 mm

Evaluates both on:
  - Real-world dataset (data/pose_all.json)
  - Synthetic Monte Carlo benchmark (Paper Figure 3 and Figure 4 configurations)

Usage:
    python examples/compare_scaling.py
    python examples/compare_scaling.py --trials 100 --save-figures
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from simulthetcalib import (
    compute_rotation_error,
    compute_translation_error,
    rectify_cubic_symmetry,
    simultaneous_calibration,
)
from simulthetcalib.utils import compute_grasp_error
from examples.reproduce_paper import (
    DEFAULT_NOISE,
    DEFAULT_POSES,
    DEFAULT_SEED,
    METRICS,
    run_monte_carlo,
    save_figures,
    save_outputs,
)


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_L_CHAR_SCALES = (0.1, 1.0, 10.0, 50.0, 100.0, 610.0)


def compare_real_data(l_char_values=DEFAULT_L_CHAR_SCALES):
    """Compare calibration results across L_char scales on the 27 real-world pose pairs."""
    pose_file = DATA_DIR / "pose_all.json"
    if not pose_file.exists():
        print(f"Skipping real data comparison ({pose_file} not found).")
        return

    with open(pose_file, "r", encoding="utf-8") as f:
        records = json.load(f)

    T_BF_list = [np.array(r["pose_in_robot"], dtype=float) for r in records]
    T_CO_list = [np.array(r["pose_in_cam"], dtype=float) for r in records]
    T_CO_rect, mod_indices, _ = rectify_cubic_symmetry(T_BF_list, T_CO_list)

    for label, co_poses in (
        ("1A. Raw Unmodified 27 Real-World Poses", T_CO_list),
        (f"1B. Cubic-Symmetry-Rectified 27 Real-World Poses (rectified 0-based {mod_indices})", T_CO_rect),
    ):
        print("=" * 85)
        print(f"{label}")
        print("=" * 85)
        print(f"{'L_char (mm)':>12} | {'Loop Rot Mean±Std (deg)':>26} | {'Loop Trans Mean±Std (mm)':>26}")
        print("-" * 72)

        results = {}
        for l_char in l_char_values:
            res = simultaneous_calibration(
                T_BF_list, co_poses, characteristic_length=l_char
            )
            r_errs, t_errs = [], []
            for T_BF, T_CO in zip(T_BF_list, co_poses):
                r_e, t_e = compute_grasp_error(T_BF, res.T_FT, res.T_BC, T_CO)
                r_errs.append(r_e)
                t_errs.append(t_e)

            results[l_char] = res
            print(
                f"{l_char:12g} | {np.mean(r_errs):12.4f} ± {np.std(r_errs):10.4f} | "
                f"{np.mean(t_errs):12.4f} ± {np.std(t_errs):10.4f}"
            )

        if 1.0 in results and 610.0 in results:
            r0, r1 = results[1.0], results[610.0]
            print(
                f"Direct transform difference (L_char=1 vs 610 mm): "
                f"Delta T_BC = ({compute_rotation_error(r0.T_BC, r1.T_BC):.4f} deg, "
                f"{compute_translation_error(r0.T_BC, r1.T_BC):.4f} mm); "
                f"Delta T_FT = ({compute_rotation_error(r0.T_FT, r1.T_FT):.4f} deg, "
                f"{compute_translation_error(r0.T_FT, r1.T_FT):.4f} mm)\n"
            )


def compare_synthetic_benchmark(
    trials=100,
    validation_poses=1000,
    noise_levels=DEFAULT_NOISE,
    poses_list=DEFAULT_POSES,
    seed=DEFAULT_SEED,
    l_char_values=DEFAULT_L_CHAR_SCALES,
    save_figs=False,
):
    """Compare Figure 3 and Figure 4 Monte Carlo metrics across L_char scales."""
    print("\n" + "=" * 95)
    print(f"2. Synthetic Benchmark Comparison Across L_char Scales (trials={trials})")
    print("=" * 95)

    bundles = {}
    for l_char in l_char_values:
        print(f"\n--- Running L_char = {l_char:g} mm ---")
        bundles[l_char] = run_monte_carlo(
            noise_levels=noise_levels,
            num_poses_list=poses_list,
            num_trials=trials,
            validation_poses=validation_poses,
            master_seed=seed,
            characteristic_length=l_char,
        )

    print("\n" + "=" * 115)
    print("Comparison Summary: Mean Errors Across L_char Scales vs. Decoupled Baseline")
    print("=" * 115)
    scale_cols = " | ".join(f"L={l:g}".rjust(10) for l in l_char_values)
    header = f"{'Sigma':>5} | {'Poses':>5} | {'Metric':<20} | {scale_cols} | {'Baseline':>10}"
    print(header)
    print("-" * len(header))

    for noise in noise_levels:
        for poses in poses_list:
            for metric in METRICS:
                scale_vals = " | ".join(
                    f"{float(np.mean(bundles[l]['results'][(noise, poses)][f'{metric}_proposed'])):10.4f}"
                    for l in l_char_values
                )
                first_l = l_char_values[0]
                mean_b = float(np.mean(bundles[first_l]["results"][(noise, poses)][f"{metric}_baseline"]))
                print(f"{noise:5g} | {poses:5d} | {metric:<20} | {scale_vals} | {mean_b:10.4f}")
            print("-" * len(header))

    if save_figs and 1.0 in bundles and 610.0 in bundles:
        out_u = Path("results/figure34_unweighted_L1")
        out_w = Path("results/figure34_normalized_L610")
        cfg_base = {
            "noise_levels": noise_levels,
            "poses": poses_list,
            "trials": trials,
            "validation_poses": validation_poses,
            "master_seed": seed,
            "noise_type": "gaussian",
        }
        save_outputs(bundles[1.0], out_u, {**cfg_base, "characteristic_length_mm": 1.0})
        save_figures(bundles[1.0]["results"], out_u)
        save_outputs(bundles[610.0], out_w, {**cfg_base, "characteristic_length_mm": 610.0})
        save_figures(bundles[610.0]["results"], out_w)
        print(f"\nSaved unweighted figures to: {out_u}")
        print(f"Saved normalized figures to: {out_w}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20, help="Trials per config (default: 20; use 100 for full paper reproduction)")
    parser.add_argument("--validation-poses", type=int, default=200, help="Validation poses per trial (default: 200; use 1000 for full paper)")
    parser.add_argument("--save-figures", action="store_true", help="Save Figure 3 and Figure 4 for both L_char=1.0 and L_char=610.0")
    args = parser.parse_args()

    compare_real_data(DEFAULT_L_CHAR_SCALES)
    compare_synthetic_benchmark(
        trials=args.trials,
        validation_poses=args.validation_poses,
        save_figs=args.save_figures,
    )


if __name__ == "__main__":
    main()

