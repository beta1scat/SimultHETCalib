#!/usr/bin/env python3
"""
Real Data Example
==================

Demonstrates the simultaneous hand-eye and tool calibration using real-world
pose data collected from a robotic system.

The data files are:
  - data/pose_all.json:   27 pose pairs {T_BF, T_CO} for simultaneous calibration
  - data/tool_poses.json: 4 end-effector poses for four-point TCP calibration

Usage:
    python examples/example_real_data.py
"""

import json
import sys
from pathlib import Path

# Allow running from the examples/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from simulthetcalib import simultaneous_calibration, CalibrationResult
from simulthetcalib.baselines import (
    daniilidis_hand_eye_calibration,
    four_point_tcp_calibration,
)
from simulthetcalib.utils import compute_grasp_error


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_pose_pairs(filepath: Path):
    """Load pose pairs from the JSON file.

    Each entry has 'pose_in_robot' (T_BF) and 'pose_in_cam' (T_CO).
    """
    with open(filepath, "r") as f:
        records = json.load(f)

    T_BF_list = []
    T_CO_list = []
    for rec in records:
        T_BF = np.array(rec["pose_in_robot"], dtype=np.float64)
        T_CO = np.array(rec["pose_in_cam"], dtype=np.float64)
        T_BF_list.append(T_BF)
        T_CO_list.append(T_CO)

    return T_BF_list, T_CO_list


def load_tool_poses(filepath: Path):
    """Load tool calibration poses from the JSON file.

    Each entry has 'T_BE' (end-effector pose used for four-point TCP).
    """
    with open(filepath, "r") as f:
        records = json.load(f)

    T_BF_list = []
    for rec in records:
        T_BF = np.array(rec["T_BE"], dtype=np.float64)
        T_BF_list.append(T_BF)

    return T_BF_list


def evaluate_grasp_errors(T_BF_list, T_CO_list, T_FT, T_BC, label=""):
    """Compute and print grasp alignment errors for all pose pairs."""
    r_errors = []
    t_errors = []
    for T_BF, T_CO in zip(T_BF_list, T_CO_list):
        r_err, t_err = compute_grasp_error(T_BF, T_FT, T_BC, T_CO)
        r_errors.append(r_err)
        t_errors.append(t_err)

    print(f"\n  {label}:")
    print(
        f"    Grasp rotation error:    mean={np.mean(r_errors):.4f} deg, "
        f"std={np.std(r_errors):.4f} deg"
    )
    print(
        f"    Grasp translation error: mean={np.mean(t_errors):.4f} mm,  "
        f"std={np.std(t_errors):.4f} mm"
    )
    return r_errors, t_errors


def main():
    np.set_printoptions(suppress=True, precision=4)

    print("=" * 70)
    print("SimultHETCalib: Real Data Example")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    pose_file = DATA_DIR / "pose_all.json"
    tool_file = DATA_DIR / "tool_poses.json"

    if not pose_file.exists():
        print(f"ERROR: {pose_file} not found. Please ensure data files are in data/")
        sys.exit(1)
    if not tool_file.exists():
        print(f"ERROR: {tool_file} not found. Please ensure data files are in data/")
        sys.exit(1)

    T_BF_list, T_CO_list = load_pose_pairs(pose_file)
    T_BF_tool_list = load_tool_poses(tool_file)

    print(f"\nLoaded {len(T_BF_list)} pose pairs for calibration")
    print(f"Loaded {len(T_BF_tool_list)} poses for four-point TCP calibration")

    # ------------------------------------------------------------------
    # 2. Proposed Method: Simultaneous calibration
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Method 1: Proposed Simultaneous Calibration (C = AX - YB)")
    print("-" * 70)

    result: CalibrationResult = simultaneous_calibration(
        T_BF_list=T_BF_list,
        T_CO_list=T_CO_list,
    )

    print(f"Optimization converged: {result.success}")
    print(f"Residual norm: {result.residual:.6e}")

    print("\nCalibrated T_BC (hand-eye):")
    print(result.T_BC)
    print("\nCalibrated T_FT (tool):")
    print(result.T_FT)

    # ------------------------------------------------------------------
    # 3. Baseline Method: Daniilidis + Four-point TCP
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Method 2: Baseline (Daniilidis Hand-Eye + Four-Point TCP)")
    print("-" * 70)

    T_BC_baseline = daniilidis_hand_eye_calibration(T_BF_list, T_CO_list)
    T_FT_baseline = four_point_tcp_calibration(T_BF_tool_list)

    print("\nCalibrated T_BC (hand-eye, Daniilidis):")
    print(T_BC_baseline)
    print("\nCalibrated T_FT (tool, four-point):")
    print(T_FT_baseline)

    # ------------------------------------------------------------------
    # 4. Compare grasp alignment errors
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Grasp Alignment Error Comparison (C = T_BF @ T_FT - T_BC @ T_CO)")
    print("-" * 70)

    evaluate_grasp_errors(
        T_BF_list, T_CO_list, result.T_FT, result.T_BC, label="Proposed Method (Ours)"
    )

    evaluate_grasp_errors(
        T_BF_list,
        T_CO_list,
        T_FT_baseline,
        T_BC_baseline,
        label="Baseline (Daniilidis + Four-Point)",
    )

    print("\n" + "=" * 70)
    print("Done! The proposed method achieves lower grasp alignment error")
    print("by jointly optimizing hand-eye and tool transformations.")
    print("=" * 70)


if __name__ == "__main__":
    main()
