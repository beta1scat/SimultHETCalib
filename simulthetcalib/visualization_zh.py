"""Chinese visualization functions for paper Figures 3 and 4."""

from typing import Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from simulthetcalib.visualization import (
    _plot_method_distributions,
    mm2inches,
    plot_grasp_error_boxplot,
)


# Use Times New Roman globally and apply SimSun explicitly to Chinese text.
matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["mathtext.fontset"] = "custom"
matplotlib.rcParams["mathtext.rm"] = "Times New Roman"
matplotlib.rcParams["mathtext.it"] = "Times New Roman:italic"
matplotlib.rcParams["mathtext.bf"] = "Times New Roman:bold"
matplotlib.rcParams["mathtext.default"] = "regular"
matplotlib.rcParams["font.size"] = 12
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

CHINESE_FONT = FontProperties(family="SimSun", size=20)
CHINESE_TITLE_FONT = FontProperties(family="SimSun", size=20)
CHINESE_LEGEND_FONT = FontProperties(family="SimSun", size=22)
CHINESE_FONT_FIGURE4 = FontProperties(family="SimSun", size=16)
CHINESE_TITLE_FONT_FIGURE4 = FontProperties(family="SimSun", size=16)
CHINESE_LEGEND_FONT_FIGURE4 = FontProperties(family="SimSun", size=18)


def plot_calibration_error_violin(
    results: Dict,
    save_path: Optional[str] = None,
    dpi: int = 600,
    noise_levels: Optional[List[float]] = None,
    num_points_list: Optional[List[int]] = None,
) -> plt.Figure:
    """Generate the Chinese version of Figure 3."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 3 requires exactly three noise levels")

    fig, axes = plt.subplots(
        3, 3, figsize=(mm2inches(350), mm2inches(205)), squeeze=False
    )
    metrics = [
        ("bc_rotation_deg", r"$^{B}\mathbf{R}_{C}$ 旋转误差 $(^{\circ})$"),
        ("bc_translation_mm", r"$^{B}\mathbf{t}_{C}$ 平移误差 $\mathrm{(mm)}$"),
        ("ft_translation_mm", r"$^{F}\mathbf{t}_{T}$ 平移误差 $\mathrm{(mm)}$"),
    ]
    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(
                ax, results, noise, num_points_list, metric
            )
            label = chr(ord("a") + row * 3 + col)
            ax.set_title(
                rf"$\mathrm{{({label})}}$ {title}",
                fontproperties=CHINESE_TITLE_FONT,
                loc="left",
            )
            if row == 2:
                ax.set_xlabel("标定位姿数量", fontproperties=CHINESE_FONT)
            if col == 0:
                ax.set_ylabel(
                    f"噪声 $\\sigma={noise:g}$", fontproperties=CHINESE_FONT
                )
    _finish_chinese_comparison_figure(fig)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_grasp_error_violin(
    results: Dict,
    save_path: Optional[str] = None,
    dpi: int = 600,
    noise_levels: Optional[List[float]] = None,
    num_points_list: Optional[List[int]] = None,
) -> plt.Figure:
    """Generate the Chinese version of Figure 4."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 4 requires exactly three noise levels")

    fig, axes = plt.subplots(
        3, 2, figsize=(mm2inches(250), mm2inches(205)), squeeze=False
    )
    metrics = [
        ("loop_rotation_deg", r"独立测试集相对闭环旋转误差 $(^{\circ})$"),
        ("loop_translation_mm", r"独立测试集相对闭环平移误差 $\mathrm{(mm)}$"),
    ]
    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(
                ax, results, noise, num_points_list, metric
            )
            label = chr(ord("a") + row * 2 + col)
            ax.set_title(
                rf"$\mathrm{{({label})}}$ {title}",
                fontproperties=CHINESE_TITLE_FONT_FIGURE4,
                loc="left",
            )
            if row == 2:
                ax.set_xlabel(
                    "标定位姿数量", fontproperties=CHINESE_FONT_FIGURE4
                )
            if col == 0:
                ax.set_ylabel(
                    f"噪声 $\\sigma={noise:g}$",
                    fontproperties=CHINESE_FONT_FIGURE4,
                )
    _finish_chinese_comparison_figure(fig, CHINESE_LEGEND_FONT_FIGURE4)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def _finish_chinese_comparison_figure(
    fig: plt.Figure,
    legend_font: FontProperties = CHINESE_LEGEND_FONT,
) -> None:
    """Apply the shared layout with Chinese method names."""
    from matplotlib.patches import Patch

    from simulthetcalib.visualization import COLOR_BASELINE, COLOR_OURS

    fig.legend(
        handles=[
            Patch(facecolor=COLOR_OURS, alpha=0.3, label="所提方法"),
            Patch(facecolor=COLOR_BASELINE, alpha=0.3, label="分步标定方法"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        prop=legend_font,
        bbox_to_anchor=(0.5, 1.05),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))


CHINESE_BOXPLOT_FONT = FontProperties(family="SimSun", size=12)


def plot_grasp_error_boxplot_zh(
    baseline_errors: List[float],
    ours_errors: List[float],
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Generate the Chinese version of Figure 10 (Real-world grasp error boxplot).

    Args:
        baseline_errors: List of real-world grasping errors (mm) for baseline method.
        ours_errors:     List of real-world grasping errors (mm) for proposed method.
        save_path:       Path to save the figure.
        dpi:             Resolution.

    Returns:
        matplotlib Figure object.
    """
    return plot_grasp_error_boxplot(
        baseline_errors,
        ours_errors,
        labels=["分步标定方法", "所提方法"],
        ylabel="抓取误差 (mm)",
        save_path=save_path,
        dpi=dpi,
        tick_font=CHINESE_BOXPLOT_FONT,
        label_font=CHINESE_BOXPLOT_FONT,
    )
