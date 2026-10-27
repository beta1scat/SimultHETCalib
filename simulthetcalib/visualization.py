"""
Publication-quality visualization functions for calibration results.

Generates figures matching the paper style:
- Violin plots for calibration error comparison (Fig. 3)
- Violin plots for held-out loop-closure consistency (Fig. 4)
- Real-world grasp error distribution (Fig. 10)
"""

from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# Publication style settings
matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["mathtext.default"] = "regular"
matplotlib.rcParams["font.size"] = 17

# Figure 3/4 color scheme
COLOR_OURS = "#1F77B4"  # Matplotlib blue for proposed method
COLOR_LI = "#2CA02C"  # Matplotlib green for Li et al. (2010)
COLOR_ZHUANG = "#9467BD"  # Matplotlib purple for Zhuang et al. (2010/1994)
COLOR_BASELINE = "#FF7F0E"  # Matplotlib orange for decoupled baseline method

ALL_PLOT_METHODS = ("proposed", "li2010", "zhuang1994", "baseline")
METHOD_COLORS = {
    "proposed": COLOR_OURS,
    "li2010": COLOR_LI,
    "zhuang1994": COLOR_ZHUANG,
    "baseline": COLOR_BASELINE,
}
METHOD_LABELS = {
    "proposed": "Proposed",
    "li2010": "Li et al. (2010)",
    "zhuang1994": "Zhuang et al. (1994)",
    "baseline": "Decoupled",
}


def mm2inches(mm: float) -> float:
    """Convert millimeters to inches for matplotlib figure sizing."""
    return round(mm * 0.0393701, 4)


def _detect_active_methods(results: Dict) -> Tuple[str, ...]:
    """Detect which methods are present in the results dictionary."""
    active = []
    for method in ALL_PLOT_METHODS:
        for cell in results.values():
            if any(k.endswith(f"_{method}") and len(cell[k]) > 0 for k in cell):
                active.append(method)
                break
    return tuple(active) if active else ALL_PLOT_METHODS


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
    """Generate Figure 3 (4 comparison methods across 4 metrics)."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 3 requires exactly three noise levels")

    active_methods = _detect_active_methods(results)
    metrics = [
        ("bc_rotation_deg", r"$^{B}\mathbf{R}_{C}$ error (deg)"),
        ("bc_translation_mm", r"$^{B}\mathbf{t}_{C}$ error (mm)"),
        ("ft_rotation_deg", r"$^{F}\mathbf{R}_{T}$ error (deg)"),
        ("ft_translation_mm", r"$^{F}\mathbf{t}_{T}$ error (mm)"),
    ]
    ncols = len(metrics)
    fig, axes = plt.subplots(3, ncols, figsize=(mm2inches(440), mm2inches(205)), squeeze=False)
    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(ax, results, noise, num_points_list, metric, active_methods=active_methods)
            ax.set_title(f"({chr(ord('a') + row * ncols + col)}) {title}", fontsize=18, loc="left")
            if row == 2:
                ax.set_xlabel("Number of calibration poses", fontsize=17)
            if col == 0:
                ax.set_ylabel(f"$\\sigma$={noise:g}", fontsize=17)
    _finish_comparison_figure(fig, legend_fontsize=17, active_methods=active_methods)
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
    """Generate Figure 4 (4 comparison methods on held-out loop error)."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 4 requires exactly three noise levels")

    active_methods = _detect_active_methods(results)
    fig, axes = plt.subplots(3, 2, figsize=(mm2inches(270), mm2inches(205)), squeeze=False)
    metrics = [
        ("loop_rotation_deg", "Rotation error on held-out poses (deg)"),
        ("loop_translation_mm", "Translation error on held-out poses (mm)"),
    ]
    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(ax, results, noise, num_points_list, metric, active_methods=active_methods)
            ax.set_title(f"({chr(ord('a') + row * 2 + col)}) {title}", fontsize=16, loc="left")
            if row == 2:
                ax.set_xlabel("Number of calibration poses", fontsize=15)
            if col == 0:
                ax.set_ylabel(f"$\\sigma$={noise:g}", fontsize=15)
            ax.tick_params(axis="both", labelsize=14)
    _finish_comparison_figure(fig, legend_fontsize=15, active_methods=active_methods)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def _plot_method_distributions(ax, results, noise, pose_counts, metric, active_methods=None):
    """Plot every finite value, using a point when a violin is undefined."""
    if active_methods is None:
        active_methods = _detect_active_methods(results)

    # Four-point TCP does not calibrate 3D tool orientation R_FT; omit it on ft_rotation_deg
    if metric == "ft_rotation_deg" and len(active_methods) > 2:
        methods_to_plot = tuple(m for m in active_methods if m != "baseline")
    else:
        methods_to_plot = active_methods

    n_m = len(methods_to_plot)
    if n_m == 4:
        offsets = {m: (-0.27 + 0.18 * i) for i, m in enumerate(methods_to_plot)}
        width = 0.16
    elif n_m == 3:
        offsets = {m: (-0.22 + 0.22 * i) for i, m in enumerate(methods_to_plot)}
        width = 0.19
    else:
        offsets = {m: (-0.2 + 0.4 * i / max(1, n_m - 1)) for i, m in enumerate(methods_to_plot)}
        width = 0.25

    for method in methods_to_plot:
        color = METHOD_COLORS.get(method, COLOR_BASELINE)
        for index, poses in enumerate(pose_counts):
            values = np.asarray(results.get((noise, poses), {}).get(f"{metric}_{method}", []), dtype=float)
            values = values[np.isfinite(values)]
            position = index + offsets[method]
            if len(values) >= 2 and np.ptp(values) > 0:
                violin = ax.violinplot([values], positions=[position], widths=width, showmeans=True, showextrema=True)
                for body in violin["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.32)
                for key in ("cmeans", "cmins", "cmaxes", "cbars"):
                    violin[key].set_color(color)
            elif len(values):
                ax.scatter(np.full(len(values), position), values, color=color, s=14, zorder=3)
    ax.set_xticks(range(len(pose_counts)), pose_counts)
    ax.tick_params(axis="both", labelsize=16)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(True, axis="y", alpha=0.25)
    ax.margins(y=0.08)


def _finish_comparison_figure(fig, legend_fontsize=17, active_methods=None):
    from matplotlib.patches import Patch

    if active_methods is None:
        active_methods = ALL_PLOT_METHODS

    handles = [
        Patch(
            facecolor=METHOD_COLORS[m],
            alpha=0.35,
            label=METHOD_LABELS.get(m, m),
        )
        for m in active_methods
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        fontsize=legend_fontsize,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))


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
