#!/usr/bin/env python3
"""
Reproduce Paper Results
========================

Full Monte Carlo reproduction of the simulation experiments from the paper.

This script runs 100 independent Monte Carlo trials for each combination
of noise level and number of calibration poses, comparing:
  - Proposed method: Algebraic initialization with SE(3) refinement
  - Baseline: Daniilidis hand-eye + Four-point TCP (decoupled)

Results are printed as tables and optionally saved as publication-quality
violin plots matching Figures 3 and 4 of the paper.

Usage:
    python examples/reproduce_paper.py
    python examples/reproduce_paper.py --save-figures
    python examples/reproduce_paper.py --trials 50 --noise 0.5 --poses 10

Warning:
    Running the full reproduction (3 noise levels x 4 pose counts x 100 trials)
    takes several minutes. Use --quick for a faster sanity check.
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import numpy.linalg as la

from simulthetcalib import (
    euler_to_SE3,
    generate_synthetic_data,
    simultaneous_calibration,
    compute_rotation_error,
    compute_translation_error,
)
from simulthetcalib.utils import (
    compute_grasp_error,
    generate_tool_calibration_poses,
    get_pairwise_combinations,
)
from simulthetcalib.baselines import (
    daniilidis_hand_eye_calibration,
    four_point_tcp_calibration,
)


# Ground truth (same as paper)
T_FT_GT = euler_to_SE3(0, 0, 0, 10, 10, 10)
T_BC_GT = euler_to_SE3(180, 0, 0, 500, 500, 500)
T_BT_GT = euler_to_SE3(180, 0, 0, 200, 200, 200)  # for four-point TCP


def run_single_trial(
    noise_level: float,
    num_poses: int,
    noise_type: str = "uniform",
):
    """Run a single Monte Carlo trial comparing both methods.

    Returns a dict of error metrics, or None if the trial was invalid
    (i.e., one of the methods produced an outlier result).
    """
    # Generate simultaneous calibration data
    data = generate_synthetic_data(
        T_FT_gt=T_FT_GT,
        T_BC_gt=T_BC_GT,
        num_poses=num_poses,
        noise_type=noise_type,
        noise_rot=noise_level,
        noise_trans=noise_level,
    )

    # --- Proposed method ---
    try:
        result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)
        T_BC_ours = result.T_BC
        T_FT_ours = result.T_FT
    except Exception:
        return None

    # --- Baseline: Daniilidis hand-eye ---
    try:
        T_BC_baseline = daniilidis_hand_eye_calibration(data.T_BF_list, data.T_CO_list)
    except Exception:
        return None

    # --- Baseline: Four-point TCP ---
    try:
        T_BF_tool_list = generate_tool_calibration_poses(
            T_BT_GT,
            T_FT_GT,
            num_poses=4,
            noise_type=noise_type,
            noise_rot=noise_level,
            noise_trans=noise_level,
        )
        T_FT_baseline = four_point_tcp_calibration(T_BF_tool_list)
    except Exception:
        return None

    # --- Calibration errors (vs ground truth) ---
    r_BC_ours = compute_rotation_error(T_BC_GT, T_BC_ours)
    t_BC_ours = compute_translation_error(T_BC_GT, T_BC_ours)
    r_BC_base = compute_rotation_error(T_BC_GT, T_BC_baseline)
    t_BC_base = compute_translation_error(T_BC_GT, T_BC_baseline)
    t_FT_ours = compute_translation_error(T_FT_GT, T_FT_ours)
    t_FT_base = compute_translation_error(T_FT_GT, T_FT_baseline)

    # Outlier rejection (same thresholds as original code)
    if t_BC_ours > 2 or t_FT_ours > 2:
        return None
    if t_BC_base > 5:
        return None
    if t_FT_base > 2:
        return None

    # --- Held-out loop-closure consistency ---
    # Generate 1000 validation pose pairs
    valid_data = generate_synthetic_data(
        T_FT_gt=T_FT_GT,
        T_BC_gt=T_BC_GT,
        num_poses=1000,
        noise_type=noise_type,
        noise_rot=noise_level,
        noise_trans=noise_level,
    )

    r_C_ours_list = []
    t_C_ours_list = []
    r_C_base_list = []
    t_C_base_list = []

    for T_BF_v, T_CO_v in zip(valid_data.T_BF_list, valid_data.T_CO_list):
        r_c_o, t_c_o = compute_grasp_error(T_BF_v, T_FT_ours, T_BC_ours, T_CO_v)
        r_c_b, t_c_b = compute_grasp_error(T_BF_v, T_FT_baseline, T_BC_baseline, T_CO_v)
        r_C_ours_list.append(r_c_o)
        t_C_ours_list.append(t_c_o)
        r_C_base_list.append(r_c_b)
        t_C_base_list.append(t_c_b)

    return {
        "r_BC_ours": r_BC_ours,
        "t_BC_ours": t_BC_ours,
        "r_BC_baseline": r_BC_base,
        "t_BC_baseline": t_BC_base,
        "t_FT_ours": t_FT_ours,
        "t_FT_baseline": t_FT_base,
        "r_C_ours": np.mean(r_C_ours_list),
        "t_C_ours": np.mean(t_C_ours_list),
        "r_C_baseline": np.mean(r_C_base_list),
        "t_C_baseline": np.mean(t_C_base_list),
    }


def run_monte_carlo(noise_levels, num_poses_list, num_trials=100, noise_type="uniform"):
    """Run the full Monte Carlo comparison.

    Returns a dict keyed by (noise_level, num_poses) with arrays of results.
    """
    results = {}

    for noise in noise_levels:
        for n_poses in num_poses_list:
            key = (noise, n_poses)
            metric_keys = [
                "r_BC_ours",
                "t_BC_ours",
                "r_BC_baseline",
                "t_BC_baseline",
                "t_FT_ours",
                "t_FT_baseline",
                "r_C_ours",
                "t_C_ours",
                "r_C_baseline",
                "t_C_baseline",
            ]
            collected = {k: [] for k in metric_keys}

            success_count = 0
            total_attempts = 0

            print(f"\n  sigma={noise}, poses={n_poses}: ", end="", flush=True)
            t0 = time.time()

            while success_count < num_trials:
                total_attempts += 1
                trial = run_single_trial(noise, n_poses, noise_type)

                if trial is not None:
                    for k in metric_keys:
                        collected[k].append(trial[k])
                    success_count += 1

                    if success_count % 10 == 0:
                        print(f"{success_count}", end=".", flush=True)

                if total_attempts > num_trials * 20:
                    print(
                        f" (stopped at {success_count}/{num_trials} after "
                        f"{total_attempts} attempts)",
                        end="",
                    )
                    break

            elapsed = time.time() - t0
            print(f" done ({elapsed:.1f}s, {total_attempts} attempts)")

            results[key] = {k: np.array(v) for k, v in collected.items()}

    return results


def print_results_table(results, noise_levels, num_poses_list):
    """Print a summary table matching the paper's Table 1 format."""
    print("\n" + "=" * 90)
    print("Monte Carlo Results Summary")
    print("=" * 90)

    for n_poses in num_poses_list:
        print(f"\n--- {n_poses} calibration poses ---")
        header = f"{'Metric':<30}"
        for nl in noise_levels:
            header += f"  sigma={nl:<10}"
        print(header)
        print("-" * (30 + 14 * len(noise_levels)))

        metrics = [
            ("r_BC", "R_BC error (deg)"),
            ("t_BC", "t_BC error (mm)"),
            ("t_FT", "t_FT error (mm)"),
            ("r_C", "Loop rotation discrepancy (deg)"),
            ("t_C", "Loop translation discrepancy (mm)"),
        ]

        for key_prefix, label in metrics:
            row = f"  {label:<28}"
            for nl in noise_levels:
                k = (nl, n_poses)
                if k in results and len(results[k].get(f"{key_prefix}_ours", [])) > 0:
                    ours = np.mean(results[k][f"{key_prefix}_ours"])
                    base = np.mean(results[k][f"{key_prefix}_baseline"])
                    row += f"  {ours:.3f}/{base:.3f}"
                else:
                    row += f"  {'N/A':>13}"
            print(row)

    print("=" * 90)
    print("Format: Ours / Baseline")


def main():
    parser = argparse.ArgumentParser(description="Reproduce paper Monte Carlo results")
    parser.add_argument(
        "--trials",
        type=int,
        default=100,
        help="Number of Monte Carlo trials per configuration (default: 100)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        nargs="*",
        default=None,
        help="Noise levels to test (default: 0.01 0.1 0.5)",
    )
    parser.add_argument(
        "--poses",
        type=int,
        nargs="*",
        default=None,
        help="Number of poses to test (default: 6 8 10 12)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: 10 trials, sigma=0.5, 10 poses only",
    )
    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Save publication-quality figures to figures/",
    )
    parser.add_argument(
        "--noise-type",
        default="uniform",
        choices=["gaussian", "uniform"],
        help="Noise distribution type (default: uniform)",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("SimultHETCalib: Reproduce Paper Monte Carlo Results")
    print("=" * 70)

    if args.quick:
        noise_levels = [0.5]
        num_poses_list = [10]
        num_trials = 10
        print("\n[Quick mode] Running 10 trials with sigma=0.5 and 10 poses")
    else:
        noise_levels = args.noise if args.noise else [0.01, 0.1, 0.5]
        num_poses_list = args.poses if args.poses else [6, 8, 10, 12]
        num_trials = args.trials

    print(f"\nConfiguration:")
    print(f"  Noise levels:   {noise_levels}")
    print(f"  Pose counts:    {num_poses_list}")
    print(f"  Trials/config:  {num_trials}")
    print(f"  Noise type:     {args.noise_type}")
    print(
        f"  Ground truth:   T_FT=euler(0,0,0,10,10,10), T_BC=euler(180,0,0,500,500,500)"
    )

    print("\nRunning Monte Carlo comparison...")
    t_start = time.time()

    results = run_monte_carlo(noise_levels, num_poses_list, num_trials, args.noise_type)

    total_time = time.time() - t_start
    print(f"\nTotal time: {total_time:.1f}s")

    # Print results
    print_results_table(results, noise_levels, num_poses_list)

    # Save figures if requested
    if args.save_figures:
        try:
            from simulthetcalib.visualization import (
                plot_calibration_error_violin,
                plot_grasp_error_violin,
                print_comparison_table,
            )

            fig_dir = Path(__file__).resolve().parent.parent / "figures"
            fig_dir.mkdir(exist_ok=True)

            # Only generate violin plots if we have the full grid
            if len(noise_levels) == 3 and len(num_poses_list) == 4:
                print("\nGenerating publication-quality figures...")

                fig1 = plot_calibration_error_violin(
                    results, save_path=str(fig_dir / "fig3_calibration_error.pdf")
                )
                print(f"  Saved: figures/fig3_calibration_error.pdf")

                fig2 = plot_grasp_error_violin(
                    results, save_path=str(fig_dir / "fig4_grasp_error.pdf")
                )
                print(f"  Saved: figures/fig4_grasp_error.pdf")

                print_comparison_table(results)
            else:
                print("\nSkipping violin plots (need full 3x4 grid for paper figures)")

        except ImportError as e:
            print(f"\nCould not generate figures: {e}")
            print("Install matplotlib to generate publication figures.")

    print("\nDone!")


if __name__ == "__main__":
    main()
