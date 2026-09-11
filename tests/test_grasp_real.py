"""
Unit tests for real-world grasping accuracy analysis and Figure 10 visualization.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.reproduce_grasp_real import (
    BASELINE_EUCLIDEAN,
    BASELINE_GRIPPER,
    GRIPPER_WIDTH_MM,
    OUR_EUCLIDEAN,
    OUR_GRIPPER,
    compute_real_world_errors,
    format_latex_table,
    run_statistical_analysis,
)
from simulthetcalib.visualization import plot_grasp_error_boxplot
from simulthetcalib.visualization_zh import plot_grasp_error_boxplot_zh


class TestRealGraspAnalysis:
    """Tests for grasping data conversion and statistical analysis."""

    def test_error_conversion(self):
        """Should convert pixel error to physical mm correctly."""
        pixels = [2.0, 4.0]
        grippers = [4.0, 4.0]
        real_errors = compute_real_world_errors(pixels, grippers, gripper_width_mm=20.0)
        np.testing.assert_allclose(real_errors, [10.0, 20.0])

    def test_statistical_analysis_results(self):
        """Should correctly compute Welch t-test, Cohen's d, and Hedges' g."""
        b_real = compute_real_world_errors(BASELINE_EUCLIDEAN, BASELINE_GRIPPER, GRIPPER_WIDTH_MM)
        o_real = compute_real_world_errors(OUR_EUCLIDEAN, OUR_GRIPPER, GRIPPER_WIDTH_MM)

        res = run_statistical_analysis(b_real, o_real)

        assert 10.0 < res["baseline_mean"] < 11.0
        assert 5.0 < res["our_mean"] < 6.0
        assert res["improvement_pct"] > 45.0  # ~50.6% improvement
        assert res["p_value"] < 1e-4  # highly significant difference
        assert res["cohen_d"] > 3.0  # huge effect size
        assert res["hedges_g"] > 3.0
        assert res["ci_low"] > 0.0

    def test_latex_table_format(self):
        """LaTeX table string should contain essential table environment and labels."""
        b_real = compute_real_world_errors(BASELINE_EUCLIDEAN, BASELINE_GRIPPER, GRIPPER_WIDTH_MM)
        o_real = compute_real_world_errors(OUR_EUCLIDEAN, OUR_GRIPPER, GRIPPER_WIDTH_MM)

        table_str = format_latex_table(
            BASELINE_EUCLIDEAN,
            BASELINE_GRIPPER,
            b_real,
            OUR_EUCLIDEAN,
            OUR_GRIPPER,
            o_real,
        )

        assert r"\begin{table}" in table_str
        assert r"\end{table}" in table_str
        assert "tab:grasp_real_accuracy" in table_str
        assert "Baseline (Mean)" in table_str
        assert "Ours (Mean)" in table_str


class TestFigure10Plots:
    """Tests for Figure 10 generation in English and Chinese."""

    def test_plot_grasp_error_boxplot_en(self, tmp_path):
        """Should generate English boxplot figure and save cleanly."""
        b_real = [10.0, 11.0, 12.0]
        o_real = [5.0, 6.0, 5.5]
        out_file = tmp_path / "fig10_test.png"

        fig = plot_grasp_error_boxplot(b_real, o_real, save_path=str(out_file), dpi=100)
        assert isinstance(fig, plt.Figure)
        assert out_file.exists()
        assert out_file.stat().st_size > 0
        plt.close(fig)

    def test_plot_grasp_error_boxplot_zh(self, tmp_path):
        """Should generate Chinese boxplot figure and save cleanly."""
        b_real = [10.0, 11.0, 12.0]
        o_real = [5.0, 6.0, 5.5]
        out_file = tmp_path / "fig10_zh_test.png"

        fig = plot_grasp_error_boxplot_zh(b_real, o_real, save_path=str(out_file), dpi=100)
        assert isinstance(fig, plt.Figure)
        assert out_file.exists()
        assert out_file.stat().st_size > 0
        plt.close(fig)
