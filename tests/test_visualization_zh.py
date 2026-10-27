"""Tests for Chinese visualization routines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from simulthetcalib.visualization_zh import (
    _get_chinese_font_family,
    plot_calibration_error_violin,
    plot_grasp_error_violin,
    plot_grasp_error_boxplot_zh,
)


def _make_dummy_results(methods=("proposed", "li2010", "zhuang1994", "baseline")):
    noise_levels = [0.01, 0.1, 0.5]
    poses_list = [6, 8, 10, 12]
    metrics = [
        "bc_rotation_deg",
        "bc_translation_mm",
        "ft_rotation_deg",
        "ft_translation_mm",
        "loop_rotation_deg",
        "loop_translation_mm",
    ]

    results = {}
    for noise in noise_levels:
        for poses in poses_list:
            results[(noise, poses)] = {
                f"{m}_{meth}": np.random.uniform(0.01, 0.5, size=10)
                for m in metrics
                for meth in methods
            }
    return results


class TestVisualizationZh:
    def test_font_family_resolution(self):
        font_family = _get_chinese_font_family()
        assert isinstance(font_family, str)
        assert len(font_family) > 0

    def test_figure3_zh_4_methods(self, tmp_path):
        results = _make_dummy_results()
        out_pdf = tmp_path / "Fig3_zh.pdf"
        fig = plot_calibration_error_violin(results, save_path=str(out_pdf), dpi=100)
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 12  # 3 rows x 4 cols
        assert out_pdf.exists()
        assert out_pdf.stat().st_size > 0
        plt.close(fig)

    def test_figure4_zh_4_methods(self, tmp_path):
        results = _make_dummy_results()
        out_pdf = tmp_path / "Fig4_zh.pdf"
        fig = plot_grasp_error_violin(results, save_path=str(out_pdf), dpi=100)
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 6  # 3 rows x 2 cols
        assert out_pdf.exists()
        assert out_pdf.stat().st_size > 0
        plt.close(fig)

    def test_figure10_zh(self, tmp_path):
        b = [10.0, 11.0, 12.0]
        o = [5.0, 6.0, 7.0]
        out_png = tmp_path / "Fig10_zh.png"
        fig = plot_grasp_error_boxplot_zh(b, o, save_path=str(out_png), dpi=100)
        assert isinstance(fig, plt.Figure)
        assert out_png.exists()
        plt.close(fig)
