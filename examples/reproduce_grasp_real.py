#!/usr/bin/env python3
"""
Reproduce Real-World Grasping Accuracy Analysis and Figure 10 (Paper Section IV-C).

This script performs the statistical analysis on real-world grasping experiment data:
- Software line-length ratio (cm/cm) to metric error using the reference length (20.0 mm)
- Descriptive statistics: Mean, sample standard deviation (ddof=1), relative improvement
- Inferential statistics: Welch's two-sample independent t-test, degrees of freedom,
  95% confidence interval of mean difference, Cohen's d, and Hedges' g effect sizes
- Publication-quality LaTeX table generation
- Generation of paper Figure 10 (both English and Chinese versions)

Usage:
    # Print statistical report and LaTeX table:
    python examples/reproduce_grasp_real.py

    # Print report and save both English & Chinese Figure 10:
    python examples/reproduce_grasp_real.py --save-figures
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Enable execution directly from examples directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import stats

from simulthetcalib.visualization import plot_grasp_error_boxplot
from simulthetcalib.visualization_zh import plot_grasp_error_boxplot_zh

# Physical calibration dimension
GRIPPER_WIDTH_MM = 20.0

# Experimental observation data recorded in real-world trials
BASELINE_EUCLIDEAN = [2.681, 2.499, 1.740, 2.534, 1.842, 2.249, 2.292, 1.555, 2.010, 1.878]
BASELINE_GRIPPER = [4.315, 4.145, 3.912, 4.121, 3.707, 3.998, 4.001, 3.529, 3.741, 4.204]

OUR_EUCLIDEAN = [1.262, 0.722, 0.705, 0.777, 1.177, 1.635, 1.167, 1.054, 1.918, 1.344]
OUR_GRIPPER = [4.498, 4.116, 4.344, 4.087, 4.499, 4.323, 4.498, 4.415, 4.647, 4.851]


def compute_real_world_errors(
    pixel_errors: List[float],
    gripper_widths: List[float],
    gripper_width_mm: float = GRIPPER_WIDTH_MM,
) -> List[float]:
    """Convert software-document lengths (both in cm) to scene deviations in mm."""
    return [(e / w) * gripper_width_mm for e, w in zip(pixel_errors, gripper_widths)]


def run_statistical_analysis(
    baseline_real: List[float],
    our_real: List[float],
) -> Dict[str, float]:
    """Compute Welch's t-test, confidence intervals, and effect sizes."""
    b_arr = np.asarray(baseline_real, dtype=np.float64)
    o_arr = np.asarray(our_real, dtype=np.float64)

    n_b, n_o = len(b_arr), len(o_arr)
    mean_b, mean_o = float(np.mean(b_arr)), float(np.mean(o_arr))
    var_b = float(np.var(b_arr, ddof=1))
    var_o = float(np.var(o_arr, ddof=1))
    std_b, std_o = float(np.std(b_arr, ddof=1)), float(np.std(o_arr, ddof=1))

    improvement = (mean_b - mean_o) / mean_b * 100.0
    mean_diff = mean_b - mean_o

    # Welch's two-sample independent t-test (independent random placements)
    welch = stats.ttest_ind(b_arr, o_arr, equal_var=False)
    se = float(np.sqrt(var_b / n_b + var_o / n_o))
    welch_df = float(se**4 / ((var_b / n_b) ** 2 / (n_b - 1) + (var_o / n_o) ** 2 / (n_o - 1)))
    ci_low, ci_high = stats.t.interval(0.95, welch_df, loc=mean_diff, scale=se)

    # Effect size: Cohen's d and Hedges' g
    pooled_std = float(np.sqrt(((n_b - 1) * var_b + (n_o - 1) * var_o) / (n_b + n_o - 2)))
    cohen_d = mean_diff / pooled_std
    hedges_correction = 1.0 - 3.0 / (4.0 * (n_b + n_o) - 9.0)
    hedges_g = hedges_correction * cohen_d

    return {
        "baseline_mean": mean_b,
        "baseline_std": std_b,
        "our_mean": mean_o,
        "our_std": std_o,
        "improvement_pct": improvement,
        "mean_diff": mean_diff,
        "se": se,
        "welch_df": welch_df,
        "t_stat": float(welch.statistic),
        "p_value": float(welch.pvalue),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "cohen_d": cohen_d,
        "hedges_g": hedges_g,
    }


def format_latex_table(
    baseline_pixel: List[float],
    baseline_grip: List[float],
    baseline_real: List[float],
    our_pixel: List[float],
    our_grip: List[float],
    our_real: List[float],
) -> str:
    """Generate the LaTeX table for the paper."""
    latex_table = r"""\begin{table}[h]
  \centering
  \caption{Real-world grasping accuracy comparison}
  \label{tab:grasp_real_accuracy}
  \begin{tabular}{@{}rccccc@{}}
    \toprule
    Method & $d_{\mathrm{img}}$ & $w_{\mathrm{img}}$ & $\delta_{real}$ (mm) & $\bar{\delta}$ (mm) & $\sigma$ (mm) \\
    \midrule
"""
    for i in range(len(baseline_real)):
        latex_table += (
            f"    Baseline & {baseline_pixel[i]:.3f} & {baseline_grip[i]:.3f} & "
            f"{baseline_real[i]:.2f} & - & - \\\\\n"
        )
    latex_table += (
        f"    Baseline (Mean) & - & - & - & {np.mean(baseline_real):.2f} & "
        f"{np.std(baseline_real, ddof=1):.2f} \\\\\n"
    )
    latex_table += r"    \midrule" + "\n"
    for i in range(len(our_real)):
        latex_table += (
            f"    Ours & {our_pixel[i]:.3f} & {our_grip[i]:.3f} & "
            f"{our_real[i]:.2f} & - & - \\\\\n"
        )
    latex_table += (
        f"    Ours (Mean) & - & - & - & {np.mean(our_real):.2f} & "
        f"{np.std(our_real, ddof=1):.2f} \\\\\n"
    )
    latex_table += (
        r"    \bottomrule" + "\n"
        r"  \end{tabular}" + "\n"
        r"\end{table}" + "\n"
        r"\vspace{2mm}" + "\n"
        r"{\small $d_{\mathrm{img}}$: Euclidean distance from TCP to object center measured in software (cm)} \\" + "\n"
        r"{\small $w_{\mathrm{img}}$: Reference-edge length measured in software (cm)} \\" + "\n"
        r"{\small $\delta_{real} = \frac{d_{\mathrm{img}}}{w_{\mathrm{img}}} \times 20\,\mathrm{mm}$}"
    )
    return latex_table


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce real-world grasping accuracy analysis and Figure 10 (EN and ZH)."
    )
    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Save Figure 10 (English) and Figure 10 (Chinese) to output directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/figure10",
        help="Directory to save generated figures and tables (default: results/figure10).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI resolution (default: 300).",
    )
    args = parser.parse_args()

    baseline_real = compute_real_world_errors(BASELINE_EUCLIDEAN, BASELINE_GRIPPER)
    our_real = compute_real_world_errors(OUR_EUCLIDEAN, OUR_GRIPPER)
    stats_res = run_statistical_analysis(baseline_real, our_real)

    print("=" * 70)
    print("SimultHETCalib: Real-World Grasping Accuracy Analysis (Figure 10)")
    print("=" * 70)
    print(f"Reference physical length: {GRIPPER_WIDTH_MM} mm")
    print(f"Number of trials: {len(baseline_real)} (Baseline) vs {len(our_real)} (Proposed Method)")

    print("\n--- Baseline Method (Decoupled) ---")
    print(f"  Real errors (mm): {[round(x, 2) for x in baseline_real]}")
    print(f"  Mean error:       {stats_res['baseline_mean']:.2f} mm")
    print(f"  Sample std dev:   {stats_res['baseline_std']:.2f} mm")

    print("\n--- Proposed Method (Simultaneous) ---")
    print(f"  Real errors (mm): {[round(x, 2) for x in our_real]}")
    print(f"  Mean error:       {stats_res['our_mean']:.2f} mm")
    print(f"  Sample std dev:   {stats_res['our_std']:.2f} mm")

    print(f"\nError reduction (Improvement): {stats_res['improvement_pct']:.1f}%")

    print("\n--- Welch Two-Sample Independent t-Test ---")
    print(f"  Mean Difference (Baseline - Ours): {stats_res['mean_diff']:.3f} mm")
    print(f"  95% CI of Difference:              [{stats_res['ci_low']:.3f}, {stats_res['ci_high']:.3f}] mm")
    print(f"  t({stats_res['welch_df']:.2f}) = {stats_res['t_stat']:.3f}, p = {stats_res['p_value']:.4e}")
    print(f"  Cohen's d = {stats_res['cohen_d']:.3f}, Hedges' g = {stats_res['hedges_g']:.3f}")

    latex_tbl = format_latex_table(
        BASELINE_EUCLIDEAN,
        BASELINE_GRIPPER,
        baseline_real,
        OUR_EUCLIDEAN,
        OUR_GRIPPER,
        our_real,
    )
    print("\n" + "=" * 70)
    print("LaTeX Table (Table in Paper):")
    print("=" * 70)
    print(latex_tbl)

    if args.save_figures:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        fig_en_path = out_dir / "Figure10.png"
        fig_zh_path = out_dir / "Figure10_zh.png"
        latex_path = out_dir / "table_real_grasp.tex"

        # 1. English Figure 10
        plot_grasp_error_boxplot(
            baseline_real,
            our_real,
            save_path=str(fig_en_path),
            dpi=args.dpi,
        )
        print(f"\nSaved English Figure 10: {fig_en_path}")

        # 2. Chinese Figure 10
        plot_grasp_error_boxplot_zh(
            baseline_real,
            our_real,
            save_path=str(fig_zh_path),
            dpi=args.dpi,
        )
        print(f"Saved Chinese Figure 10: {fig_zh_path}")

        # 3. Save LaTeX table to file
        with open(latex_path, "w", encoding="utf-8") as f:
            f.write(latex_tbl)
        print(f"Saved LaTeX table:       {latex_path}")


if __name__ == "__main__":
    main()
