"""
Publication-quality visualization functions for calibration results.

Generates figures matching the paper style:
- Violin plots for calibration error comparison (Fig. 3)
- Violin plots for held-out loop-closure consistency (Fig. 4)
- Grasp accuracy target plots (Fig. 7)
- Real-world grasp error distribution (Fig. 10)
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

# Publication style settings
matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["mathtext.default"] = "regular"
matplotlib.rcParams["font.size"] = 12

# Color scheme
COLOR_OURS = "#F40009"  # Red for proposed method
COLOR_BASELINE = "#0032A0"  # Blue for baseline method


def mm2inches(mm: float) -> float:
    """Convert millimeters to inches for matplotlib figure sizing."""
    return round(mm * 0.0393701, 4)


def filter_outliers(data: np.ndarray) -> np.ndarray:
    """Remove outliers beyond 1.5*IQR from data for cleaner violin plots."""
    q25, q75 = np.percentile(data, [25, 75])
    iqr = q75 - q25
    return data[(data >= q25 - 1.5 * iqr) & (data <= q75 + 1.5 * iqr)]


# ============================================================================
# Monte Carlo Comparison Plots (Paper Figures 3 & 4)
# ============================================================================


def plot_calibration_error_violin(
    results: Dict,
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate violin plots comparing hand-eye and TCP calibration errors.

    Reproduces Figure 3 from the paper: a 3x3 grid of violin plots showing
    rotation error of T_BC, translation error of T_BC, and translation error
    of T_FT across different noise levels and number of calibration points.

    Args:
        results: Dictionary with structure:
            {
                (noise_level, num_points): {
                    "r_BC_ours": np.ndarray,    # rotation errors of T_BC (ours)
                    "r_BC_baseline": np.ndarray, # rotation errors of T_BC (baseline)
                    "t_BC_ours": np.ndarray,    # translation errors of T_BC (ours)
                    "t_BC_baseline": np.ndarray,
                    "t_FT_ours": np.ndarray,    # translation errors of T_FT (ours)
                    "t_FT_baseline": np.ndarray,
                }
            }
            noise_levels: [0.01, 0.1, 0.5], num_points: [6, 8, 10, 12]
        save_path: Path to save the figure. If None, figure is shown.
        dpi: Resolution for saving.

    Returns:
        matplotlib Figure object.
    """
    noise_levels = [0.01, 0.1, 0.5]
    num_points_list = [6, 8, 10, 12]

    fig, axes = plt.subplots(3, 3, figsize=(mm2inches(350), mm2inches(200)))

    x_odd = np.arange(1, 8, 2)
    x_even = np.arange(2, 9, 2)

    metrics = [
        ("r_BC", r"$^{B}\mathbf{R}_{C}$ error (deg)"),
        ("t_BC", r"$^{B}\mathbf{t}_{C}$ error (mm)"),
        ("t_FT", r"$^{F}\mathbf{t}_{T}$ error (mm)"),
    ]

    labels = [f"$\\sigma$={nl}" for nl in noise_levels]

    for row, noise in enumerate(noise_levels):
        for col, (metric_key, ylabel) in enumerate(metrics):
            ax = axes[row, col]

            data_ours = [
                filter_outliers(results[(noise, n)][f"{metric_key}_ours"])
                for n in num_points_list
            ]
            data_baseline = [
                filter_outliers(results[(noise, n)][f"{metric_key}_baseline"])
                for n in num_points_list
            ]

            vp_ours = ax.violinplot(data_ours, positions=x_odd, showmeans=True)
            vp_base = ax.violinplot(data_baseline, positions=x_even, showmeans=True)

            # Style violins
            for body in vp_ours["bodies"]:
                body.set_facecolor(COLOR_OURS)
                body.set_alpha(0.7)
            for key in ("cmeans", "cmins", "cmaxes", "cbars"):
                if key in vp_ours:
                    vp_ours[key].set_color(COLOR_OURS)

            for body in vp_base["bodies"]:
                body.set_facecolor(COLOR_BASELINE)
                body.set_alpha(0.7)
            for key in ("cmeans", "cmins", "cmaxes", "cbars"):
                if key in vp_base:
                    vp_base[key].set_color(COLOR_BASELINE)

            ax.grid(True, axis="y", alpha=0.3)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xticks([1.5, 3.5, 5.5, 7.5])
            ax.set_xticklabels(num_points_list)

            if row == 2:
                ax.set_xlabel("Number of calibration poses")
            if col == 0:
                ax.set_ylabel(labels[row], fontsize=11)

            # Subplot label (a, b, c, ...)
            label_char = chr(ord("a") + row * 3 + col)
            ax.set_title(f"{label_char}) {ylabel}", fontsize=10, loc="left")

    # Legend
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor=COLOR_OURS, alpha=0.7, label="Ours"),
        Patch(facecolor=COLOR_BASELINE, alpha=0.7, label="Baseline"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=2,
        fontsize=11,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_grasp_error_violin(
    results: Dict,
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate violin plots comparing held-out loop-closure discrepancies.

    Reproduces Figure 4 from the paper: a 3x2 grid showing rotation and
    translation components of the loop-closure discrepancy across noise levels.

    Args:
        results: Dictionary with structure:
            {
                (noise_level, num_points): {
                    "r_C_ours": np.ndarray,
                    "r_C_baseline": np.ndarray,
                    "t_C_ours": np.ndarray,
                    "t_C_baseline": np.ndarray,
                }
            }
        save_path: Path to save the figure.
        dpi: Resolution.

    Returns:
        matplotlib Figure object.
    """
    noise_levels = [0.01, 0.1, 0.5]
    num_points_list = [6, 8, 10, 12]

    fig, axes = plt.subplots(3, 2, figsize=(mm2inches(250), mm2inches(200)))

    x_odd = np.arange(1, 8, 2)
    x_even = np.arange(2, 9, 2)

    metrics = [
        ("r_C", r"$\mathbf{R}_{C}$ error (deg)"),
        ("t_C", r"$\mathbf{t}_{C}$ error (mm)"),
    ]

    for row, noise in enumerate(noise_levels):
        for col, (metric_key, ylabel) in enumerate(metrics):
            ax = axes[row, col]

            data_ours = [
                filter_outliers(results[(noise, n)][f"{metric_key}_ours"])
                for n in num_points_list
            ]
            data_baseline = [
                filter_outliers(results[(noise, n)][f"{metric_key}_baseline"])
                for n in num_points_list
            ]

            vp_ours = ax.violinplot(data_ours, positions=x_odd, showmeans=True)
            vp_base = ax.violinplot(data_baseline, positions=x_even, showmeans=True)

            for body in vp_ours["bodies"]:
                body.set_facecolor(COLOR_OURS)
                body.set_alpha(0.7)
            for key in ("cmeans", "cmins", "cmaxes", "cbars"):
                if key in vp_ours:
                    vp_ours[key].set_color(COLOR_OURS)

            for body in vp_base["bodies"]:
                body.set_facecolor(COLOR_BASELINE)
                body.set_alpha(0.7)
            for key in ("cmeans", "cmins", "cmaxes", "cbars"):
                if key in vp_base:
                    vp_base[key].set_color(COLOR_BASELINE)

            ax.grid(True, axis="y", alpha=0.3)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xticks([1.5, 3.5, 5.5, 7.5])
            ax.set_xticklabels(num_points_list)

            if row == 2:
                ax.set_xlabel("Number of calibration poses")

            label_char = chr(ord("a") + row * 2 + col)
            ax.set_title(
                f"{label_char}) {ylabel} ($\\sigma$={noise})", fontsize=10, loc="left"
            )

    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor=COLOR_OURS, alpha=0.7, label="Ours"),
        Patch(facecolor=COLOR_BASELINE, alpha=0.7, label="Baseline"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=2,
        fontsize=11,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


# ============================================================================
# Grasp Accuracy Target Plot (Paper Figure 7)
# ============================================================================


def plot_grasp_target(
    baseline_errors_xy: List[Tuple[float, float]],
    ours_errors_xy: List[Tuple[float, float]],
    unit_mm: float = 5.0,
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate a target plot showing grasping deviations from ideal center.

    Reproduces Figure 7 from the paper.

    Args:
        baseline_errors_xy: List of (delta_x, delta_y) in grid units for baseline.
        ours_errors_xy:     List of (delta_x, delta_y) in grid units for our method.
        unit_mm:            Scale factor from grid units to mm.
        save_path:          Path to save the figure.
        dpi:                Resolution.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw concentric circles
    for r in [5, 10, 15, 20, 25]:
        circle = Circle(
            (0, 0), r, fill=False, color="lightgray", linestyle="--", linewidth=1
        )
        ax.add_patch(circle)
        ax.text(r * 0.7, r * 0.7, f"{r}", fontsize=9, color="gray")

    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5)
    ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5)

    # Plot baseline points
    bx = [e[0] * unit_mm for e in baseline_errors_xy]
    by = [e[1] * unit_mm for e in baseline_errors_xy]
    ax.scatter(
        bx,
        by,
        c=COLOR_BASELINE,
        s=100,
        marker="o",
        label="Baseline",
        alpha=0.7,
        edgecolors="darkblue",
        linewidths=1.5,
    )
    for i, (ex, ey) in enumerate(zip(bx, by)):
        ax.annotate(
            f"{i + 1}",
            (ex, ey),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=9,
            color=COLOR_BASELINE,
        )

    # Plot our method points
    ox = [e[0] * unit_mm for e in ours_errors_xy]
    oy = [e[1] * unit_mm for e in ours_errors_xy]
    ax.scatter(
        ox,
        oy,
        c=COLOR_OURS,
        s=100,
        marker="s",
        label="Ours",
        alpha=0.7,
        edgecolors="darkred",
        linewidths=1.5,
    )
    for i, (ex, ey) in enumerate(zip(ox, oy)):
        ax.annotate(
            f"{i + 1}",
            (ex, ey),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=9,
            color=COLOR_OURS,
        )

    # Target center
    ax.scatter(0, 0, c="black", s=200, marker="+", linewidths=3, label="Target (0,0)")

    ax.set_xlim(-15, 15)
    ax.set_ylim(-10, 20)
    ax.set_xlabel("X Error (mm)", fontsize=12)
    ax.set_ylabel("Y Error (mm)", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


# ============================================================================
# Real-World Grasp Error Distribution (Paper Figure 10)
# ============================================================================


def plot_grasp_error_boxplot(
    baseline_errors: List[float],
    ours_errors: List[float],
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate a box plot comparing real-world grasping error distributions.

    Reproduces Figure 10 from the paper.

    Args:
        baseline_errors: List of grasping errors (mm) for baseline method.
        ours_errors:     List of grasping errors (mm) for proposed method.
        save_path:       Path to save the figure.
        dpi:             Resolution.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    methods = ["Baseline", "Ours"]
    bp_data = [baseline_errors, ours_errors]
    colors = [COLOR_BASELINE, COLOR_OURS]

    bp = ax.boxplot(bp_data, labels=methods, patch_artist=True, widths=0.35)

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for whisker in bp["whiskers"]:
        whisker.set(color="gray", linewidth=1.5)
    for cap in bp["caps"]:
        cap.set(color="gray", linewidth=1.5)
    for median in bp["medians"]:
        median.set(color="black", linewidth=2)

    # Scatter individual data points
    ax.scatter(
        [1] * len(baseline_errors),
        baseline_errors,
        c=COLOR_BASELINE,
        alpha=0.6,
        s=50,
        zorder=3,
        edgecolors="darkblue",
    )
    ax.scatter(
        [2] * len(ours_errors),
        ours_errors,
        c=COLOR_OURS,
        alpha=0.6,
        s=50,
        zorder=3,
        edgecolors="darkred",
    )

    ax.set_ylabel("Grasp Error (mm)", fontsize=12)
    ax.set_ylim(0, max(max(baseline_errors), max(ours_errors)) * 1.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_grasp_error_bar(
    baseline_errors: List[float],
    ours_errors: List[float],
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate a bar chart comparing mean grasping errors with std deviation.

    Args:
        baseline_errors: List of grasping errors (mm) for baseline.
        ours_errors:     List of grasping errors (mm) for proposed method.
        save_path:       Path to save the figure.
        dpi:             Resolution.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    methods = ["Baseline", "Ours"]
    means = [np.mean(baseline_errors), np.mean(ours_errors)]
    stds = [np.std(baseline_errors), np.std(ours_errors)]
    colors = [COLOR_BASELINE, COLOR_OURS]

    bars = ax.bar(
        methods,
        means,
        yerr=stds,
        capsize=5,
        color=colors,
        edgecolor="black",
        linewidth=1.5,
        alpha=0.8,
        width=0.4,
    )
    ax.set_ylabel("Grasp Error (mm)", fontsize=12)
    ax.set_ylim(0, max(means) * 1.5)
    ax.set_xlim(-0.6, 1.6)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.2,
            f"{mean:.2f}\n$\\pm${std:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


# ============================================================================
# Summary Table Printer
# ============================================================================


def print_comparison_table(
    results: Dict,
    noise_levels: List[float] = None,
    num_points: int = 10,
):
    """Print a formatted comparison table matching Table 1 from the paper.

    Args:
        results: Dictionary with results from Monte Carlo comparison.
        noise_levels: List of noise standard deviations to include.
        num_points: Number of calibration points for the table row.
    """
    if noise_levels is None:
        noise_levels = [0.01, 0.1, 0.5]

    header = f"{'Metric':<35}"
    for nl in noise_levels:
        header += f"  sigma={nl:<8}"
    print("=" * (35 + 12 * len(noise_levels)))
    print(f"Comparison Results with {num_points} Calibration Poses")
    print("=" * (35 + 12 * len(noise_levels)))
    print(header)
    print("-" * (35 + 12 * len(noise_levels)))

    metrics = [
        ("r_BC", "B_R_C (deg, Ours/Baseline)"),
        ("t_BC", "B_t_C (mm, Ours/Baseline)"),
        ("t_FT", "F_t_T (mm, Ours/Baseline)"),
        ("r_C", "R_C (deg, Ours/Baseline)"),
        ("t_C", "t_C (mm, Ours/Baseline)"),
    ]

    for key, label in metrics:
        row = f"{label:<35}"
        for nl in noise_levels:
            if (nl, num_points) in results:
                r = results[(nl, num_points)]
                ours_key = f"{key}_ours"
                base_key = f"{key}_baseline"
                if ours_key in r and base_key in r:
                    ours_val = np.mean(r[ours_key])
                    base_val = np.mean(r[base_key])
                    row += f"  {ours_val:.3f}/{base_val:.3f}"
                else:
                    row += f"  {'N/A':>11}"
            else:
                row += f"  {'N/A':>11}"
        print(row)

    print("=" * (35 + 12 * len(noise_levels)))
