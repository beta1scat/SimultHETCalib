#!/usr/bin/env python3
"""
Compare the proposed simultaneous calibration framework against:
  1. Zhuang et al. (1994) simultaneous quaternion AX = YB baseline
  2. Li et al. (2010) simultaneous Kronecker-product SVD AX = YB baseline
  3. Decoupled baseline (Daniilidis dual-quaternion AX = XB + Four-point TCP)

Evaluates across:
  - Noise levels sigma in {0.01, 0.1, 0.5}
  - Calibration pose counts N in {6, 8, 10, 12}
  - Real-world dataset (data/pose_all.json)

Metrics evaluated:
  - bc_rotation_deg:     Hand-eye rotation error (deg)
  - bc_translation_mm:   Hand-eye translation error (mm)
  - ft_rotation_deg:     TCS rotation error (deg) [Addresses Reviewer #3 Comment 2]
  - ft_translation_mm:   TCS/TCP translation error (mm)
  - loop_rotation_deg:   Held-out loop-closure rotation residual (deg)
  - loop_translation_mm: Held-out loop-closure translation residual (mm)

Usage:
    python examples/compare_simultaneous_baselines.py --trials 20
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from simulthetcalib import (
    compute_rotation_error,
    compute_translation_error,
    euler_to_SE3,
    generate_synthetic_data,
    simultaneous_calibration,
)
from simulthetcalib.baselines import (
    daniilidis_hand_eye_calibration,
    four_point_tcp_calibration,
    li_simultaneous_calibration,
    zhuang_simultaneous_calibration,
)
from simulthetcalib.utils import compute_grasp_error, generate_tool_calibration_poses
from examples.reproduce_paper import (
    DEFAULT_NOISE,
    DEFAULT_POSES,
    DEFAULT_SEED,
    T_BC_GT,
    T_BT_GT,
    T_FT_GT,
    _derived_seed,
    _failure,
    _finite_transform,
)


import shutil
from scipy.spatial.transform import Rotation
from simulthetcalib.visualization import (
    plot_calibration_error_violin,
    plot_grasp_error_violin,
)
import matplotlib.pyplot as plt


METHODS = ("proposed", "li2010", "zhuang1994", "baseline")
METRICS = (
    "bc_rotation_deg",
    "bc_translation_mm",
    "ft_rotation_deg",
    "ft_translation_mm",
    "loop_rotation_deg",
    "loop_translation_mm",
)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAPER_DIR = Path(__file__).resolve().parent.parent.parent.parent / "ISR-R2"


def _evaluate_all_metrics(T_BC, T_FT, T_BF_arr, T_CO_arr, T_BC_gt=T_BC_GT, T_FT_gt=T_FT_GT):
    if not _finite_transform(T_BC, T_FT):
        raise FloatingPointError("solver returned a non-finite transform")

    T_BT_robot = T_BF_arr @ T_FT
    T_BT_camera = T_BC @ T_CO_arr

    R_rel = np.einsum("nij,nik->njk", T_BT_robot[:, :3, :3], T_BT_camera[:, :3, :3])
    rot_vecs = Rotation.from_matrix(R_rel).as_rotvec(degrees=True)
    rotation = np.linalg.norm(rot_vecs, axis=1)
    translation = np.linalg.norm(T_BT_robot[:, :3, 3] - T_BT_camera[:, :3, 3], axis=1)

    metrics = {
        "bc_rotation_deg": compute_rotation_error(T_BC_gt, T_BC),
        "bc_translation_mm": compute_translation_error(T_BC_gt, T_BC),
        "ft_rotation_deg": compute_rotation_error(T_FT_gt, T_FT),
        "ft_translation_mm": compute_translation_error(T_FT_gt, T_FT),
        "loop_rotation_deg": float(np.mean(rotation)),
        "loop_translation_mm": float(np.mean(translation)),
    }
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError("evaluation produced a non-finite metric")
    return metrics


def _eval_pose_set(T_BF_list, T_CO_list, label: str):
    print(f"\n--- {label} ({len(T_BF_list)} pose pairs) ---")
    t0 = time.perf_counter()
    res_prop_1 = simultaneous_calibration(T_BF_list, T_CO_list, characteristic_length=1.0)
    t_prop_1_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_prop_610 = simultaneous_calibration(T_BF_list, T_CO_list, characteristic_length=610.0)
    t_prop_610_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    T_BC_zhuang, T_FT_zhuang = zhuang_simultaneous_calibration(T_BF_list, T_CO_list)
    t_zhuang_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    T_BC_li, T_FT_li = li_simultaneous_calibration(T_BF_list, T_CO_list)
    t_li_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"Condition number kappa(M): {res_prop_1.condition_number:.2f} "
        f"(rank={res_prop_1.rank}, converged={res_prop_1.success})"
    )

    candidates = [
        ("Proposed (L_char=1 mm)", res_prop_1.T_BC, res_prop_1.T_FT, t_prop_1_ms),
        ("Proposed (L_char=610 mm)", res_prop_610.T_BC, res_prop_610.T_FT, t_prop_610_ms),
        ("Li et al. 2010 (Kronecker-LS)", T_BC_li, T_FT_li, t_li_ms),
        ("Zhuang et al. 1994 (Quat-SVD)", T_BC_zhuang, T_FT_zhuang, t_zhuang_ms),
    ]

    print(f"{'Method':<32} | {'Train Rot (deg)':>20} | {'Train Trans (mm)':>20} | {'Time (ms)':>10}")
    print("-" * 92)
    for name, T_BC, T_FT, t_ms in candidates:
        r_errs, t_errs = [], []
        for T_BF, T_CO in zip(T_BF_list, T_CO_list):
            re, te = compute_grasp_error(T_BF, T_FT, T_BC, T_CO)
            r_errs.append(re)
            t_errs.append(te)
        print(
            f"{name:<32} | {np.mean(r_errs):10.4f} ± {np.std(r_errs):7.4f} | "
            f"{np.mean(t_errs):10.4f} ± {np.std(t_errs):7.4f} | {t_ms:10.2f}"
        )


def evaluate_real_dataset():
    """Compare simultaneous AX = YB methods on the 27 real-world pose pairs."""
    pose_file = DATA_DIR / "pose_all.json"
    if not pose_file.exists():
        return

    with open(pose_file, "r", encoding="utf-8") as f:
        records = json.load(f)

    T_BF_list = [np.array(r["pose_in_robot"], dtype=float) for r in records]
    T_CO_list = [np.array(r["pose_in_cam"], dtype=float) for r in records]

    print("=" * 95)
    print(f"1. Real-World Dataset Loop-Closure Comparison ({len(T_BF_list)} pose pairs)")
    print("=" * 95)

    _eval_pose_set(T_BF_list, T_CO_list, "Symmetry-corrected 27 real-world poses")


def run_benchmark(
    noise_levels=DEFAULT_NOISE,
    poses_list=DEFAULT_POSES,
    trials=100,
    validation_poses=1000,
    master_seed=DEFAULT_SEED,
    output_dir=Path("results/simultaneous_comparison"),
    copy_to_paper=True,
):
    print("\n" + "=" * 95)
    print(f"2. Synthetic Monte Carlo Comparison (trials={trials}, validation_poses={validation_poses})")
    print("=" * 95)

    summary_rows = []
    trial_records = []
    failures = []
    plot_results = {
        (noise, poses): {f"{metric}_{method}": [] for metric in METRICS for method in METHODS}
        for noise in noise_levels
        for poses in poses_list
    }
    timing_bucket = {
        "proposed_init": [],
        "proposed_refine": [],
        "proposed": [],
        "li2010": [],
        "zhuang1994": [],
        "baseline": [],
    }

    for noise in noise_levels:
        for poses in poses_list:
            started = time.time()
            bucket = {m: {metric: [] for metric in METRICS} for m in METHODS}
            cond_numbers = []

            for attempt in range(trials):
                data = generate_synthetic_data(
                    T_FT_GT,
                    T_BC_GT,
                    num_poses=poses,
                    noise_type="gaussian",
                    noise_rot=noise,
                    noise_trans=noise,
                    seed=_derived_seed(master_seed, noise, poses, attempt, 0),
                )
                validation = generate_synthetic_data(
                    T_FT_GT,
                    T_BC_GT,
                    num_poses=validation_poses,
                    noise_type="gaussian",
                    noise_rot=noise,
                    noise_trans=noise,
                    seed=_derived_seed(master_seed, noise, poses, attempt, 1),
                )
                T_BF_val = np.asarray(validation.T_BF_list, dtype=float)
                T_CO_val = np.asarray(validation.T_CO_list, dtype=float)

                # 1. Proposed
                try:
                    res_p = simultaneous_calibration(data.T_BF_list, data.T_CO_list)
                    if not res_p.success:
                        raise RuntimeError(res_p.message)
                    timing_bucket["proposed_init"].append(res_p.init_time_ms)
                    timing_bucket["proposed_refine"].append(res_p.refine_time_ms)
                    timing_bucket["proposed"].append(res_p.total_time_ms)
                    cond_numbers.append(res_p.condition_number)
                    eval_p = _evaluate_all_metrics(res_p.T_BC, res_p.T_FT, T_BF_val, T_CO_val)
                    for k, v in eval_p.items():
                        bucket["proposed"][k].append(v)
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "proposed", "status": "success", **eval_p,
                    })
                except Exception as error:
                    failures.append(_failure(noise, poses, attempt, "proposed", "fit_or_evaluate", error))
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "proposed", "status": "failure", **{m: "" for m in METRICS},
                    })

                # 2. Zhuang 1994
                try:
                    t0 = time.perf_counter()
                    T_BC_z, T_FT_z = zhuang_simultaneous_calibration(data.T_BF_list, data.T_CO_list)
                    timing_bucket["zhuang1994"].append((time.perf_counter() - t0) * 1000.0)
                    eval_z = _evaluate_all_metrics(T_BC_z, T_FT_z, T_BF_val, T_CO_val)
                    for k, v in eval_z.items():
                        bucket["zhuang1994"][k].append(v)
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "zhuang1994", "status": "success", **eval_z,
                    })
                except Exception as error:
                    failures.append(_failure(noise, poses, attempt, "zhuang1994", "fit_or_evaluate", error))
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "zhuang1994", "status": "failure", **{m: "" for m in METRICS},
                    })

                # 3. Li 2010
                try:
                    t0 = time.perf_counter()
                    T_BC_l, T_FT_l = li_simultaneous_calibration(data.T_BF_list, data.T_CO_list)
                    timing_bucket["li2010"].append((time.perf_counter() - t0) * 1000.0)
                    eval_l = _evaluate_all_metrics(T_BC_l, T_FT_l, T_BF_val, T_CO_val)
                    for k, v in eval_l.items():
                        bucket["li2010"][k].append(v)
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "li2010", "status": "success", **eval_l,
                    })
                except Exception as error:
                    failures.append(_failure(noise, poses, attempt, "li2010", "fit_or_evaluate", error))
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "li2010", "status": "failure", **{m: "" for m in METRICS},
                    })

                # 4. Decoupled Baseline
                try:
                    seed_tcp = _derived_seed(master_seed, noise, poses, attempt, 2)
                    random.seed(seed_tcp)
                    np.random.seed(seed_tcp)
                    tool_poses = generate_tool_calibration_poses(
                        T_BT_GT,
                        T_FT_GT,
                        num_poses=4,
                        noise_type="gaussian",
                        noise_rot=noise,
                        noise_trans=noise,
                    )
                    t0 = time.perf_counter()
                    T_BC_d = daniilidis_hand_eye_calibration(data.T_BF_list, data.T_CO_list)
                    T_FT_d = four_point_tcp_calibration(tool_poses)
                    timing_bucket["baseline"].append((time.perf_counter() - t0) * 1000.0)
                    eval_d = _evaluate_all_metrics(T_BC_d, T_FT_d, T_BF_val, T_CO_val)
                    for k, v in eval_d.items():
                        bucket["baseline"][k].append(v)
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "baseline", "status": "success", **eval_d,
                    })
                except Exception as error:
                    failures.append(_failure(noise, poses, attempt, "baseline", "fit_or_evaluate", error))
                    trial_records.append({
                        "noise": noise, "poses": poses, "attempt": attempt,
                        "method": "baseline", "status": "failure", **{m: "" for m in METRICS},
                    })

            for m in METHODS:
                for metric in METRICS:
                    plot_results[(noise, poses)][f"{metric}_{m}"] = np.asarray(bucket[m][metric], dtype=float)

            elapsed = time.time() - started
            print(
                f"\n[sigma={noise:g}, poses={poses:2d}] "
                f"(cond(M) = {np.mean(cond_numbers):.1f} ± {np.std(cond_numbers):.1f}, {elapsed:.1f}s)"
            )
            header = (
                f"  {'Metric':<20} | {'Proposed':>16} | {'Li (2010)':>16} | "
                f"{'Zhuang (1994)':>16} | {'Decoupled':>16}"
            )
            print(header)
            print("  " + "-" * (len(header) - 2))
            for metric in METRICS:
                mp, sp = float(np.mean(bucket["proposed"][metric])), float(np.std(bucket["proposed"][metric]))
                ml, sl = float(np.mean(bucket["li2010"][metric])), float(np.std(bucket["li2010"][metric]))
                mz, sz = float(np.mean(bucket["zhuang1994"][metric])), float(np.std(bucket["zhuang1994"][metric]))
                md, sd = float(np.mean(bucket["baseline"][metric])), float(np.std(bucket["baseline"][metric]))
                print(
                    f"  {metric:<20} | {mp:7.4f}±{sp:6.4f} | {ml:7.4f}±{sl:6.4f} | "
                    f"{mz:7.4f}±{sz:6.4f} | {md:7.4f}±{sd:6.4f}"
                )
                summary_rows.append({
                    "noise": noise,
                    "poses": poses,
                    "metric": metric,
                    "cond_mean": float(np.mean(cond_numbers)),
                    "cond_std": float(np.std(cond_numbers)),
                    "proposed_successes": len(bucket["proposed"][metric]),
                    "li2010_successes": len(bucket["li2010"][metric]),
                    "zhuang1994_successes": len(bucket["zhuang1994"][metric]),
                    "decoupled_successes": len(bucket["baseline"][metric]),
                    "proposed_mean": mp,
                    "proposed_std": sp,
                    "li2010_mean": ml,
                    "li2010_std": sl,
                    "zhuang1994_mean": mz,
                    "zhuang1994_std": sz,
                    "decoupled_mean": md,
                    "decoupled_std": sd,
                })

    print("\n" + "=" * 95)
    print(f"3. Average Computation Time Across All {len(timing_bucket['proposed'])} Runs (ms)")
    print("=" * 95)
    timing_rows = []
    for key, label in (
        ("proposed_init", "Proposed Stage 1 (algebraic + SVD)"),
        ("proposed_refine", "Proposed Stage 2 (SE(3) trf)"),
        ("proposed", "Proposed Total (Stage 1 + Stage 2)"),
        ("li2010", "Li et al. (2010) Total"),
        ("zhuang1994", "Zhuang et al. (1994) Total"),
        ("baseline", "Decoupled Baseline Total"),
    ):
        arr = np.asarray(timing_bucket[key], dtype=float)
        print(f"  {label:<36}: {np.mean(arr):8.3f} ± {np.std(arr):6.3f} ms (median={np.median(arr):.3f} ms)")
        timing_rows.append({
            "stage_or_method": key,
            "description": label,
            "runs": len(arr),
            "mean_ms": float(np.mean(arr)),
            "std_ms": float(np.std(arr)),
            "median_ms": float(np.median(arr)),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "comparison_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    trials_path = output_dir / "trial_records.csv"
    with trials_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["noise", "poses", "attempt", "method", "status", *METRICS])
        writer.writeheader()
        writer.writerows(trial_records)

    failures_path = output_dir / "failures.csv"
    with failures_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["noise", "poses", "attempt", "method", "stage", "error_type", "message"]
        )
        writer.writeheader()
        writer.writerows(failures)

    timing_path = output_dir / "timing_summary.csv"
    with timing_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys()))
        writer.writeheader()
        writer.writerows(timing_rows)

    print(f"\nSaved full comparison table to: {csv_path}")
    print(f"Saved trial records ({len(trial_records)} rows, {len(failures)} failures) to: {trials_path}")

    # Render updated Figure 3 and Figure 4
    fig3 = plot_calibration_error_violin(plot_results, dpi=600)
    fig3.savefig(output_dir / "Figure3.pdf", dpi=600, bbox_inches="tight")
    fig3.savefig(output_dir / "Figure3.png", dpi=600, bbox_inches="tight")
    plt.close(fig3)

    fig4 = plot_grasp_error_violin(plot_results, dpi=600)
    fig4.savefig(output_dir / "Figure4.pdf", dpi=600, bbox_inches="tight")
    fig4.savefig(output_dir / "Figure4.png", dpi=600, bbox_inches="tight")
    plt.close(fig4)

    if copy_to_paper and PAPER_DIR.exists():
        shutil.copy2(output_dir / "Figure3.pdf", PAPER_DIR / "Figure3.pdf")
        shutil.copy2(output_dir / "Figure4.pdf", PAPER_DIR / "Figure4.pdf")
        print(f"Updated Figure3.pdf and Figure4.pdf in {PAPER_DIR}")


def evaluate_non_identity_tool_rotations(
    trials=100,
    validation_poses=200,
    noise=0.5,
    poses=10,
    master_seed=DEFAULT_SEED,
    output_dir=Path("results/simultaneous_comparison"),
):
    """Evaluate all four methods under three distinct non-identity tool orientations R_FT != I_3."""
    print("\n" + "=" * 95)
    print(f"4. Non-Identity Tool Rotation Evaluation (sigma={noise:g}, N={poses}, trials={trials} per orientation)")
    print("=" * 95)

    tool_configs = [
        ("Orientation A: Euler(15, -20, 30) deg", euler_to_SE3(15.0, -20.0, 30.0, 12.0, -8.0, 25.0)),
        ("Orientation B: Euler(-25, 35, -15) deg", euler_to_SE3(-25.0, 35.0, -15.0, -15.0, 20.0, 30.0)),
        ("Orientation C: Euler(45, 10, -40) deg", euler_to_SE3(45.0, 10.0, -40.0, 5.0, 15.0, -12.0)),
    ]

    agg_bucket = {m: {metric: [] for metric in METRICS} for m in METHODS}
    rows = []

    for cfg_idx, (cfg_name, T_FT_gt_custom) in enumerate(tool_configs):
        bucket = {m: {metric: [] for metric in METRICS} for m in METHODS}
        for attempt in range(trials):
            seed_offset = 10_000 * (cfg_idx + 1) + attempt
            data = generate_synthetic_data(
                T_FT_gt_custom,
                T_BC_GT,
                num_poses=poses,
                noise_type="gaussian",
                noise_rot=noise,
                noise_trans=noise,
                seed=_derived_seed(master_seed, noise, poses, seed_offset, 0),
            )
            validation = generate_synthetic_data(
                T_FT_gt_custom,
                T_BC_GT,
                num_poses=validation_poses,
                noise_type="gaussian",
                noise_rot=noise,
                noise_trans=noise,
                seed=_derived_seed(master_seed, noise, poses, seed_offset, 1),
            )
            T_BF_val = np.asarray(validation.T_BF_list, dtype=float)
            T_CO_val = np.asarray(validation.T_CO_list, dtype=float)

            res_p = simultaneous_calibration(data.T_BF_list, data.T_CO_list)
            eval_p = _evaluate_all_metrics(res_p.T_BC, res_p.T_FT, T_BF_val, T_CO_val, T_BC_GT, T_FT_gt_custom)

            T_BC_z, T_FT_z = zhuang_simultaneous_calibration(data.T_BF_list, data.T_CO_list)
            eval_z = _evaluate_all_metrics(T_BC_z, T_FT_z, T_BF_val, T_CO_val, T_BC_GT, T_FT_gt_custom)

            T_BC_l, T_FT_l = li_simultaneous_calibration(data.T_BF_list, data.T_CO_list)
            eval_l = _evaluate_all_metrics(T_BC_l, T_FT_l, T_BF_val, T_CO_val, T_BC_GT, T_FT_gt_custom)

            seed_tcp = _derived_seed(master_seed, noise, poses, seed_offset, 2)
            random.seed(seed_tcp)
            np.random.seed(seed_tcp)
            tool_poses = generate_tool_calibration_poses(
                T_BT_GT,
                T_FT_gt_custom,
                num_poses=4,
                noise_type="gaussian",
                noise_rot=noise,
                noise_trans=noise,
            )
            T_BC_d = daniilidis_hand_eye_calibration(data.T_BF_list, data.T_CO_list)
            T_FT_d = four_point_tcp_calibration(tool_poses)
            eval_d = _evaluate_all_metrics(T_BC_d, T_FT_d, T_BF_val, T_CO_val, T_BC_GT, T_FT_gt_custom)

            for m_key, ev in (
                ("proposed", eval_p),
                ("li2010", eval_l),
                ("zhuang1994", eval_z),
                ("baseline", eval_d),
            ):
                for k, v in ev.items():
                    bucket[m_key][k].append(v)
                    agg_bucket[m_key][k].append(v)

        print(f"\n  [{cfg_name}]")
        for metric in METRICS:
            mp, sp = float(np.mean(bucket["proposed"][metric])), float(np.std(bucket["proposed"][metric]))
            ml, sl = float(np.mean(bucket["li2010"][metric])), float(np.std(bucket["li2010"][metric]))
            mz, sz = float(np.mean(bucket["zhuang1994"][metric])), float(np.std(bucket["zhuang1994"][metric]))
            md, sd = float(np.mean(bucket["baseline"][metric])), float(np.std(bucket["baseline"][metric]))
            print(
                f"    {metric:<20} | Prop: {mp:7.4f}±{sp:6.4f} | Li: {ml:7.4f}±{sl:6.4f} | "
                f"Zhuang: {mz:7.4f}±{sz:6.4f} | Decoupled: {md:7.4f}±{sd:6.4f}"
            )
            rows.append({
                "orientation": cfg_name,
                "metric": metric,
                "proposed_mean": mp, "proposed_std": sp,
                "li2010_mean": ml, "li2010_std": sl,
                "zhuang1994_mean": mz, "zhuang1994_std": sz,
                "decoupled_mean": md, "decoupled_std": sd,
            })

    print(f"\n  [Pooled Across All 3 Non-Identity Tool Orientations ({3 * trials} trials)]")
    for metric in METRICS:
        mp, sp = float(np.mean(agg_bucket["proposed"][metric])), float(np.std(agg_bucket["proposed"][metric]))
        ml, sl = float(np.mean(agg_bucket["li2010"][metric])), float(np.std(agg_bucket["li2010"][metric]))
        mz, sz = float(np.mean(agg_bucket["zhuang1994"][metric])), float(np.std(agg_bucket["zhuang1994"][metric]))
        md, sd = float(np.mean(agg_bucket["baseline"][metric])), float(np.std(agg_bucket["baseline"][metric]))
        print(
            f"    {metric:<20} | Prop: {mp:7.4f}±{sp:6.4f} | Li: {ml:7.4f}±{sl:6.4f} | "
            f"Zhuang: {mz:7.4f}±{sz:6.4f} | Decoupled: {md:7.4f}±{sd:6.4f}"
        )
        rows.append({
            "orientation": "Pooled (3 orientations)",
            "metric": metric,
            "proposed_mean": mp, "proposed_std": sp,
            "li2010_mean": ml, "li2010_std": sl,
            "zhuang1994_mean": mz, "zhuang1994_std": sz,
            "decoupled_mean": md, "decoupled_std": sd,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    non_id_path = output_dir / "non_identity_tool_summary.csv"
    with non_id_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved non-identity tool rotation summary to: {non_id_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100, help="Trials per configuration (default: 100)")
    parser.add_argument("--validation-poses", type=int, default=1000, help="Validation poses per trial (default: 1000)")
    parser.add_argument("--copy-to-paper", action="store_true", help="Copy reproduced Figure3.pdf/Figure4.pdf into ISR-R2")
    args = parser.parse_args()

    evaluate_real_dataset()
    run_benchmark(
        trials=args.trials,
        validation_poses=args.validation_poses,
        copy_to_paper=args.copy_to_paper,
    )
    evaluate_non_identity_tool_rotations(trials=args.trials)


if __name__ == "__main__":
    main()

