"""Chinese visualization functions for paper Figures 3 and 4."""

from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont

from simulthetcalib.visualization import (
    ALL_PLOT_METHODS,
    COLOR_BASELINE,
    COLOR_LI,
    COLOR_OURS,
    COLOR_ZHUANG,
    METHOD_COLORS,
    _detect_active_methods,
    _plot_method_distributions,
    mm2inches,
    plot_grasp_error_boxplot,
)


def _get_chinese_font_family() -> str:
    """Detect the first available Chinese font family, falling back gracefully."""
    candidate_families = ["SimSun", "Songti SC", "STSong", "SimHei", "PingFang SC"]
    for family in candidate_families:
        try:
            findfont(FontProperties(family=family), fallback_to_default=False)
            return family
        except Exception:
            pass
    return "SimSun"


CHINESE_FONT_FAMILY = _get_chinese_font_family()

# Use Times New Roman globally and apply Chinese font explicitly to Chinese text.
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

CHINESE_FONT = FontProperties(family=CHINESE_FONT_FAMILY, size=17)
CHINESE_TITLE_FONT = FontProperties(family=CHINESE_FONT_FAMILY, size=18)
CHINESE_LEGEND_FONT = FontProperties(family=CHINESE_FONT_FAMILY, size=17)

CHINESE_FONT_FIGURE4 = FontProperties(family=CHINESE_FONT_FAMILY, size=15)
CHINESE_TITLE_FONT_FIGURE4 = FontProperties(family=CHINESE_FONT_FAMILY, size=16)
CHINESE_LEGEND_FONT_FIGURE4 = FontProperties(family=CHINESE_FONT_FAMILY, size=15)

CHINESE_BOXPLOT_FONT = FontProperties(family=CHINESE_FONT_FAMILY, size=12)

METHOD_LABELS_ZH = {
    "proposed": "所提方法",
    "li2010": "Li 等人 (2010)",
    "zhuang1994": "Zhuang 等人 (1994)",
    "baseline": "分步标定方法",
}


def plot_calibration_error_violin(
    results: Dict,
    save_path: Optional[str] = None,
    dpi: int = 600,
    noise_levels: Optional[List[float]] = None,
    num_points_list: Optional[List[int]] = None,
) -> plt.Figure:
    """Generate the Chinese version of Figure 3 (4 comparison methods across 4 metrics)."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 3 requires exactly three noise levels")

    active_methods = _detect_active_methods(results)
    metrics = [
        ("bc_rotation_deg", r"$^{B}\mathbf{R}_{C}$ 旋转误差 $(^{\circ})$"),
        ("bc_translation_mm", r"$^{B}\mathbf{t}_{C}$ 平移误差 $\mathrm{(mm)}$"),
        ("ft_rotation_deg", r"$^{F}\mathbf{R}_{T}$ 旋转误差 $(^{\circ})$"),
        ("ft_translation_mm", r"$^{F}\mathbf{t}_{T}$ 平移误差 $\mathrm{(mm)}$"),
    ]
    ncols = len(metrics)
    fig, axes = plt.subplots(
        3, ncols, figsize=(mm2inches(440), mm2inches(205)), squeeze=False
    )

    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(
                ax, results, noise, num_points_list, metric, active_methods=active_methods
            )
            label = chr(ord("a") + row * ncols + col)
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

    _finish_chinese_comparison_figure(
        fig, legend_font=CHINESE_LEGEND_FONT, active_methods=active_methods
    )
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
    """Generate the Chinese version of Figure 4 (4 comparison methods on held-out loop error)."""
    noise_levels = [0.01, 0.1, 0.5] if noise_levels is None else list(noise_levels)
    num_points_list = [6, 8, 10, 12] if num_points_list is None else list(num_points_list)
    if len(noise_levels) != 3:
        raise ValueError("Figure 4 requires exactly three noise levels")

    active_methods = _detect_active_methods(results)
    fig, axes = plt.subplots(
        3, 2, figsize=(mm2inches(270), mm2inches(205)), squeeze=False
    )
    metrics = [
        ("loop_rotation_deg", r"独立测试集相对闭环旋转误差 $(^{\circ})$"),
        ("loop_translation_mm", r"独立测试集相对闭环平移误差 $\mathrm{(mm)}$"),
    ]
    for row, noise in enumerate(noise_levels):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            _plot_method_distributions(
                ax, results, noise, num_points_list, metric, active_methods=active_methods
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
            ax.tick_params(axis="both", labelsize=14)

    _finish_chinese_comparison_figure(
        fig, legend_font=CHINESE_LEGEND_FONT_FIGURE4, active_methods=active_methods
    )
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig


def _finish_chinese_comparison_figure(
    fig: plt.Figure,
    legend_font: FontProperties = CHINESE_LEGEND_FONT,
    active_methods: Optional[Tuple[str, ...]] = None,
) -> None:
    """Apply the shared layout with Chinese method names."""
    from matplotlib.patches import Patch

    from simulthetcalib.visualization import METHOD_COLORS

    if active_methods is None:
        active_methods = ALL_PLOT_METHODS

    handles = [
        Patch(
            facecolor=METHOD_COLORS[m],
            alpha=0.32,
            label=METHOD_LABELS_ZH.get(m, m),
        )
        for m in active_methods
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        prop=legend_font,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))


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
