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
matplotlib.rcParams["font.size"] = 17

# Figure 3/4 color scheme
COLOR_OURS = "#1F77B4"  # Original Matplotlib blue for proposed method
COLOR_BASELINE = "#FF7F0E"  # Original Matplotlib orange for baseline method


def mm2inches(mm: float) -> float:
    """Convert millimeters to inches for matplotlib figure sizing."""
    return round(mm * 0.0393701, 4)


# ============================================================================
# Monte Carlo Comparison Plots (Paper Figures 3 & 4)
# ============================================================================


def plot_calibration_error_violin(
    results: Dict,
    save_path: Optional[str] = None,
    dpi: int = 300,
    noise_levels: Optional[List[float]] = None,
    num_points_list: Optional[List[int]] = None,
) -> plt.Figure:
    """Generate Figure 3 from all finite successful attempt values."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 3 requires exactly three noise levels")

    fig, axes = plt.subplots(3, 3, figsize=(mm2inches(350), mm2inches(205)), squeeze=False)
    metrics = [
        ("bc_rotation_deg", r"$^{B}\mathbf{R}_{C}$ error (deg)"),
        ("bc_translation_mm", r"$^{B}\mathbf{t}_{C}$ error (mm)"),
        ("ft_translation_mm", r"$^{F}\mathbf{t}_{T}$ error (mm)"),
    ]
    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(ax, results, noise, num_points_list, metric)
            ax.set_title(f"({chr(ord('a') + row * 3 + col)}) {title}", fontsize=18, loc="left")
            if row == 2:
                ax.set_xlabel("Number of calibration poses", fontsize=17)
            if col == 0:
                ax.set_ylabel(f"$\\sigma$={noise:g}", fontsize=17)
    _finish_comparison_figure(fig, legend_fontsize=17)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_grasp_error_violin(
    results: Dict,
    save_path: Optional[str] = None,
    dpi: int = 300,
    noise_levels: Optional[List[float]] = None,
    num_points_list: Optional[List[int]] = None,
) -> plt.Figure:
    """Generate Figure 4 from held-out pair means without filtering."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 4 requires exactly three noise levels")

    fig, axes = plt.subplots(3, 2, figsize=(mm2inches(250), mm2inches(205)), squeeze=False)
    metrics = [
        ("loop_rotation_deg", "Rotation error on held-out poses (deg)"),
        ("loop_translation_mm", "Translation error on held-out poses (mm)"),
    ]
    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(ax, results, noise, num_points_list, metric)
            ax.set_title(f"({chr(ord('a') + row * 2 + col)}) {title}", fontsize=16, loc="left")
            if row == 2:
                ax.set_xlabel("Number of calibration poses", fontsize=15)
            if col == 0:
                ax.set_ylabel(f"$\\sigma$={noise:g}", fontsize=15)
            ax.tick_params(axis="both", labelsize=14)
    _finish_comparison_figure(fig, legend_fontsize=15)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def _plot_method_distributions(ax, results, noise, pose_counts, metric):
    """Plot every finite value, using a point when a violin is undefined."""
    offsets = {"proposed": -0.18, "baseline": 0.18}
    colors = {"proposed": COLOR_OURS, "baseline": COLOR_BASELINE}
    for method in METHODS_FOR_PLOTS:
        for index, poses in enumerate(pose_counts):
            values = np.asarray(results.get((noise, poses), {}).get(f"{metric}_{method}", []), dtype=float)
            values = values[np.isfinite(values)]
            position = index + offsets[method]
            if len(values) >= 2 and np.ptp(values) > 0:
                violin = ax.violinplot([values], positions=[position], widths=0.3, showmeans=True, showextrema=True)
                for body in violin["bodies"]:
                    body.set_facecolor(colors[method])
                    body.set_edgecolor(colors[method])
                    body.set_alpha(0.3)
                for key in ("cmeans", "cmins", "cmaxes", "cbars"):
                    violin[key].set_color(colors[method])
            elif len(values):
                ax.scatter(np.full(len(values), position), values, color=colors[method], s=14, zorder=3)
    ax.set_xticks(range(len(pose_counts)), pose_counts)
    ax.tick_params(axis="both", labelsize=16)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(True, axis="y", alpha=0.25)
    ax.margins(y=0.08)


METHODS_FOR_PLOTS = ("proposed", "baseline")


def _finish_comparison_figure(fig, legend_fontsize=17):
    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(facecolor=COLOR_OURS, alpha=0.3, label="Proposed"),
            Patch(facecolor=COLOR_BASELINE, alpha=0.3, label="Baseline"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        fontsize=legend_fontsize,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))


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
    labels: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    ylabel: str = "Grasp Error (mm)",
    save_path: Optional[str] = None,
    dpi: int = 300,
    tick_font: Optional[object] = None,
    label_font: Optional[object] = None,
) -> plt.Figure:
    """Generate a box plot comparing real-world grasping error distributions.

    Reproduces Figure 10 from the paper.

    Args:
        baseline_errors: List of grasping errors (mm) for baseline method.
        ours_errors:     List of grasping errors (mm) for proposed method.
        labels:          Custom tick labels (default: ['Baseline', 'Ours']).
        colors:          Box colors [baseline_color, ours_color] (default: ['#e74c3c', '#3498db']).
        ylabel:          Y-axis label text.
        save_path:       Path to save the figure.
        dpi:             Resolution.
        tick_font:       Optional FontProperties for tick labels.
        label_font:      Optional FontProperties for axis labels.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    methods = ["Baseline", "Ours"] if labels is None else list(labels)
    plot_colors = ["#e74c3c", "#3498db"] if colors is None else list(colors)
    bp_data = [baseline_errors, ours_errors]

    try:
        bp = ax.boxplot(bp_data, tick_labels=methods, patch_artist=True, widths=0.35)
    except TypeError:
        bp = ax.boxplot(bp_data, labels=methods, patch_artist=True, widths=0.35)

    if tick_font is not None:
        for label in ax.get_xticklabels():
            label.set_fontproperties(tick_font)
        for label in ax.get_yticklabels():
            label.set_fontproperties(tick_font)

    for patch, color in zip(bp["boxes"], plot_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for whisker in bp["whiskers"]:
        whisker.set(color="gray", linewidth=1.5)
    for cap in bp["caps"]:
        cap.set(color="gray", linewidth=1.5)
    for median in bp["medians"]:
        median.set(color="black", linewidth=2)

    # Scatter individual data points with horizontal offset for clear visibility
    offsets_base = (
        np.linspace(-0.06, 0.06, len(baseline_errors))
        if len(baseline_errors) > 1
        else np.array([0.0])
    )
    offsets_ours = (
        np.linspace(-0.06, 0.06, len(ours_errors))
        if len(ours_errors) > 1
        else np.array([0.0])
    )

    edge_base = "darkred" if plot_colors[0] == "#e74c3c" else "darkblue"
    edge_ours = "darkblue" if plot_colors[1] == "#3498db" else "darkred"

    ax.scatter(
        1 + offsets_base,
        baseline_errors,
        c=plot_colors[0],
        alpha=0.65,
        s=50,
        zorder=3,
        edgecolors=edge_base,
    )
    ax.scatter(
        2 + offsets_ours,
        ours_errors,
        c=plot_colors[1],
        alpha=0.65,
        s=50,
        zorder=3,
        edgecolors=edge_ours,
    )

    if label_font is not None:
        ax.set_ylabel(ylabel, fontproperties=label_font)
    else:
        ax.set_ylabel(ylabel, fontsize=12)

    max_val = max(max(baseline_errors), max(ours_errors)) if (baseline_errors and ours_errors) else 1.0
    ax.set_ylim(0, max_val * 1.3)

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
        ("bc_rotation_deg", "B_R_C (deg, Proposed/Baseline)"),
        ("bc_translation_mm", "B_t_C (mm, Proposed/Baseline)"),
        ("ft_translation_mm", "F_t_T (mm, Proposed/Baseline)"),
        ("loop_rotation_deg", r"$\Delta$ rotation (deg, Proposed/Baseline)"),
        ("loop_translation_mm", r"$\Delta$ translation (mm, Proposed/Baseline)"),
    ]

    for key, label in metrics:
        row = f"{label:<35}"
        for nl in noise_levels:
            if (nl, num_points) in results:
                r = results[(nl, num_points)]
                ours_key = f"{key}_proposed"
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
