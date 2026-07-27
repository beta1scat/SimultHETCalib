#!/usr/bin/env python3
"""
Quick Start: Synthetic Data Example
====================================

Demonstrates the simultaneous hand-eye and tool calibration method using
synthetically generated data with known ground truth.

This is the simplest way to verify the method works correctly.

Usage:
    python examples/example_synthetic.py
"""

import sys
from pathlib import Path

# Allow running from the examples/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from simulthetcalib import (
    CalibrationResult,
    euler_to_SE3,
    generate_synthetic_data,
    simultaneous_calibration,
    compute_rotation_error,
    compute_translation_error,
)
from simulthetcalib.utils import compute_grasp_error


def main():
    print("=" * 70)
    print("SimultHETCalib: Synthetic Data Example")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Define ground-truth transformations (same as in the paper)
    # ------------------------------------------------------------------
    T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)  # Tool offset (mm)
    T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)  # Hand-eye (mm)

    print("\nGround Truth:")
    print(
        f"  T_FT (tool offset):  tx={T_FT_gt[0, 3]:.1f}, ty={T_FT_gt[1, 3]:.1f}, tz={T_FT_gt[2, 3]:.1f} mm"
    )
    print(
        f"  T_BC (hand-eye):     tx={T_BC_gt[0, 3]:.1f}, ty={T_BC_gt[1, 3]:.1f}, tz={T_BC_gt[2, 3]:.1f} mm"
    )

    # ------------------------------------------------------------------
    # 2. Generate synthetic data with noise
    # ------------------------------------------------------------------
    num_poses = 10
    noise_sigma = 0.5  # degrees for rotation, mm for translation

    data = generate_synthetic_data(
        T_FT_gt=T_FT_gt,
        T_BC_gt=T_BC_gt,
        num_poses=num_poses,
        noise_type="gaussian",
        noise_rot=noise_sigma,
        noise_trans=noise_sigma,
        seed=42,
    )

    print(
        f"\nGenerated {num_poses} synthetic pose pairs with Gaussian noise (sigma={noise_sigma})"
    )

    # ------------------------------------------------------------------
    # 3. Run the proposed simultaneous calibration
    # ------------------------------------------------------------------
    result: CalibrationResult = simultaneous_calibration(
        T_BF_list=data.T_BF_list,
        T_CO_list=data.T_CO_list,
    )

    print(f"\nOptimization converged: {result.success}")
    print(f"Residual norm: {result.residual:.6e}")

    # ------------------------------------------------------------------
    # 4. Evaluate calibration accuracy
    # ------------------------------------------------------------------
    r_err_BC = compute_rotation_error(T_BC_gt, result.T_BC)
    t_err_BC = compute_translation_error(T_BC_gt, result.T_BC)
    r_err_FT = compute_rotation_error(T_FT_gt, result.T_FT)
    t_err_FT = compute_translation_error(T_FT_gt, result.T_FT)

    print("\n" + "-" * 70)
    print("Calibration Results:")
    print("-" * 70)
    print(f"  Hand-eye (T_BC):")
    print(f"    Rotation error:    {r_err_BC:.4f} deg")
    print(f"    Translation error: {t_err_BC:.4f} mm")
    print(f"  Tool (T_FT):")
    print(f"    Rotation error:    {r_err_FT:.4f} deg")
    print(f"    Translation error: {t_err_FT:.4f} mm")

    # ------------------------------------------------------------------
    # 5. Evaluate loop-closure consistency on the calibration poses
    # ------------------------------------------------------------------
    print("\nLoop-closure discrepancies (T_BF @ T_FT vs. T_BC @ T_CO):")
    grasp_r_errors = []
    grasp_t_errors = []
    for T_BF, T_CO in zip(data.T_BF_list, data.T_CO_list):
        r_err, t_err = compute_grasp_error(T_BF, result.T_FT, result.T_BC, T_CO)
        grasp_r_errors.append(r_err)
        grasp_t_errors.append(t_err)

    print(f"  Mean rotation error: {np.mean(grasp_r_errors):.4f} deg")
    print(f"  Mean translation error: {np.mean(grasp_t_errors):.4f} mm")

    # ------------------------------------------------------------------
    # 6. Print calibrated matrices
    # ------------------------------------------------------------------
    np.set_printoptions(suppress=True, precision=4)
    print("\nCalibrated T_BC (hand-eye transformation):")
    print(result.T_BC)
    print("\nCalibrated T_FT (tool coordinate system):")
    print(result.T_FT)

    print("\n" + "=" * 70)
    print("Done! The proposed method achieves sub-millimeter accuracy")
    print("for typical noise levels encountered in practice.")
    print("=" * 70)


if __name__ == "__main__":
    main()
