#!/usr/bin/env python3
"""Reproduce the Monte Carlo experiments behind paper Figures 3 and 4."""

import argparse
import csv
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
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
)
from simulthetcalib.utils import compute_grasp_error, generate_tool_calibration_poses


DEFAULT_NOISE = [0.01, 0.1, 0.5]
DEFAULT_POSES = [6, 8, 10, 12]
DEFAULT_TRIALS = 100
DEFAULT_VALIDATION_POSES = 1000
DEFAULT_SEED = 20262026
FIGURE_DPI = 600
METHODS = ("proposed", "baseline")
METRICS = (
    "bc_rotation_deg",
    "bc_translation_mm",
    "ft_translation_mm",
    "loop_rotation_deg",
    "loop_translation_mm",
)

T_FT_GT = euler_to_SE3(0, 0, 0, 10, 10, 10)
T_BC_GT = euler_to_SE3(180, 0, 0, 500, 500, 500)
T_BT_GT = euler_to_SE3(180, 0, 0, 200, 200, 200)


def _derived_seed(master_seed: int, noise: float, poses: int, attempt: int, stream: int) -> int:
    """Derive stable independent random streams, including for subset runs."""
    noise_code = int(round(noise * 1_000_000))
    sequence = np.random.SeedSequence([master_seed, noise_code, poses, attempt, stream])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _finite_transform(*transforms: np.ndarray) -> bool:
    return all(np.asarray(transform).shape == (4, 4) and np.isfinite(transform).all() for transform in transforms)


def _failure(noise, poses, attempt, method, stage, error):
    return {
        "noise": noise,
        "poses": poses,
        "attempt": attempt,
        "method": method,
        "stage": stage,
        "error_type": type(error).__name__,
        "message": str(error).replace("\n", " "),
    }


def _fit_proposed(data, characteristic_length: float = 1.0):
    result = simultaneous_calibration(
        data.T_BF_list,
        data.T_CO_list,
        characteristic_length=characteristic_length,
    )
    if not result.success:
        raise RuntimeError(result.message)
    if not _finite_transform(result.T_BC, result.T_FT):
        raise FloatingPointError("solver returned a non-finite transform")
    return result.T_BC, result.T_FT


def _fit_baseline(data, noise, noise_type, seed):
    T_BC = daniilidis_hand_eye_calibration(data.T_BF_list, data.T_CO_list)
    random.seed(seed)
    np.random.seed(seed)
    tool_poses = generate_tool_calibration_poses(
        T_BT_GT,
        T_FT_GT,
        num_poses=4,
        noise_type=noise_type,
        noise_rot=noise,
        noise_trans=noise,
    )
    T_FT = four_point_tcp_calibration(tool_poses)
    if not _finite_transform(T_BC, T_FT):
        raise FloatingPointError("baseline returned a non-finite transform")
    return T_BC, T_FT


def _evaluate(T_BC, T_FT, validation_data):
    rotation = np.empty(len(validation_data.T_BF_list), dtype=float)
    translation = np.empty(len(validation_data.T_BF_list), dtype=float)
    for index, (T_BF, T_CO) in enumerate(zip(validation_data.T_BF_list, validation_data.T_CO_list)):
        rotation[index], translation[index] = compute_grasp_error(T_BF, T_FT, T_BC, T_CO)

    calibration = {
        "bc_rotation_deg": compute_rotation_error(T_BC_GT, T_BC),
        "bc_translation_mm": compute_translation_error(T_BC_GT, T_BC),
        "ft_translation_mm": compute_translation_error(T_FT_GT, T_FT),
        "loop_rotation_deg": float(np.mean(rotation)),
        "loop_translation_mm": float(np.mean(translation)),
    }
    if not np.isfinite(list(calibration.values())).all() or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise FloatingPointError("evaluation produced a non-finite metric")
    return calibration, rotation, translation


def run_monte_carlo(
    noise_levels,
    num_poses_list,
    num_trials=DEFAULT_TRIALS,
    validation_poses=DEFAULT_VALIDATION_POSES,
    master_seed=DEFAULT_SEED,
    noise_type="gaussian",
    characteristic_length=1.0,
):
    """Run exactly ``num_trials`` attempts for every configuration.

    Failed methods are recorded independently and are never replaced. No
    metric-based rejection is performed.
    """
    grid = {
        (noise, poses): {f"{metric}_{method}": [] for metric in METRICS for method in METHODS}
        for noise in noise_levels
        for poses in num_poses_list
    }
    trial_records = []
    failures = []
    raw_metrics = []

    for noise in noise_levels:
        for poses in num_poses_list:
            started = time.time()
            print(f"  sigma={noise:g}, poses={poses}: ", end="", flush=True)
            for attempt in range(num_trials):
                data = generate_synthetic_data(
                    T_FT_GT,
                    T_BC_GT,
                    num_poses=poses,
                    noise_type=noise_type,
                    noise_rot=noise,
                    noise_trans=noise,
                    seed=_derived_seed(master_seed, noise, poses, attempt, 0),
                )
                validation = generate_synthetic_data(
                    T_FT_GT,
                    T_BC_GT,
                    num_poses=validation_poses,
                    noise_type=noise_type,
                    noise_rot=noise,
                    noise_trans=noise,
                    seed=_derived_seed(master_seed, noise, poses, attempt, 1),
                )

                for method in METHODS:
                    try:
                        if method == "proposed":
                            if characteristic_length == 1.0:
                                T_BC, T_FT = _fit_proposed(data)
                            else:
                                T_BC, T_FT = _fit_proposed(data, characteristic_length=characteristic_length)
                        else:
                            T_BC, T_FT = _fit_baseline(
                                data,
                                noise,
                                noise_type,
                                _derived_seed(master_seed, noise, poses, attempt, 2),
                            )
                        values, loop_rotation, loop_translation = _evaluate(T_BC, T_FT, validation)
                    except Exception as error:
                        failure = _failure(noise, poses, attempt, method, "fit_or_evaluate", error)
                        failures.append(failure)
                        trial_records.append({
                            "noise": noise,
                            "poses": poses,
                            "attempt": attempt,
                            "method": method,
                            "status": "failure",
                            **{metric: "" for metric in METRICS},
                        })
                        continue

                    trial_records.append({
                        "noise": noise,
                        "poses": poses,
                        "attempt": attempt,
                        "method": method,
                        "status": "success",
                        **values,
                    })
                    for metric, value in values.items():
                        grid[(noise, poses)][f"{metric}_{method}"].append(value)
                    raw_metrics.append({
                        "noise": noise,
                        "poses": poses,
                        "attempt": attempt,
                        "method": method,
                        "loop_rotation_deg": loop_rotation,
                        "loop_translation_mm": loop_translation,
                    })

                if (attempt + 1) % 10 == 0:
                    print(f"{attempt + 1}.", end="", flush=True)
            elapsed = time.time() - started
            success_counts = {
                method: sum(
                    record["status"] == "success"
                    and record["noise"] == noise
                    and record["poses"] == poses
                    and record["method"] == method
                    for record in trial_records
                )
                for method in METHODS
            }
            print(f" done ({elapsed:.1f}s; proposed={success_counts['proposed']}, baseline={success_counts['baseline']})")

    for values in grid.values():
        for key in values:
            values[key] = np.asarray(values[key], dtype=float)
    return {
        "results": grid,
        "trial_records": trial_records,
        "failures": failures,
        "raw_metrics": raw_metrics,
    }


def _write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summaries(bundle, noise_levels, poses_list, trials):
    rows = []
    for noise in noise_levels:
        for poses in poses_list:
            for method in METHODS:
                method_records = [
                    row for row in bundle["trial_records"]
                    if row["noise"] == noise and row["poses"] == poses and row["method"] == method
                ]
                successful = [row for row in method_records if row["status"] == "success"]
                for metric in METRICS:
                    values = np.asarray([row[metric] for row in successful], dtype=float)
                    rows.append({
                        "noise": noise,
                        "poses": poses,
                        "method": method,
                        "metric": metric,
                        "attempts": trials,
                        "successes": len(successful),
                        "failures": trials - len(successful),
                        "count": len(values),
                        "mean": float(np.mean(values)) if len(values) else "",
                        "std": float(np.std(values)) if len(values) else "",
                        "median": float(np.median(values)) if len(values) else "",
                        "min": float(np.min(values)) if len(values) else "",
                        "max": float(np.max(values)) if len(values) else "",
                    })
    return rows


def save_outputs(bundle, output_dir, config):
    """Save all aggregate and per-validation-pair values with metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_fields = ["noise", "poses", "attempt", "method", "status", *METRICS]
    failure_fields = ["noise", "poses", "attempt", "method", "stage", "error_type", "message"]
    summary_fields = [
        "noise", "poses", "method", "metric", "attempts", "successes", "failures",
        "count", "mean", "std", "median", "min", "max",
    ]
    summaries = _summaries(bundle, config["noise_levels"], config["poses"], config["trials"])
    _write_csv(output_dir / "trial_records.csv", bundle["trial_records"], trial_fields)
    _write_csv(output_dir / "summary.csv", summaries, summary_fields)
    _write_csv(output_dir / "failures.csv", bundle["failures"], failure_fields)

    successful = [row for row in bundle["trial_records"] if row["status"] == "success"]
    raw = bundle["raw_metrics"]
    validation_counts = [len(item["loop_rotation_deg"]) for item in raw]
    np.savez_compressed(
        output_dir / "metrics.npz",
        trial_noise=np.asarray([row["noise"] for row in successful], dtype=float),
        trial_poses=np.asarray([row["poses"] for row in successful], dtype=np.int32),
        trial_attempt=np.asarray([row["attempt"] for row in successful], dtype=np.int32),
        trial_method=np.asarray([row["method"] for row in successful], dtype="U8"),
        **{f"trial_{metric}": np.asarray([row[metric] for row in successful], dtype=float) for metric in METRICS},
        validation_noise=np.repeat(np.asarray([item["noise"] for item in raw], dtype=float), validation_counts),
        validation_poses=np.repeat(np.asarray([item["poses"] for item in raw], dtype=np.int32), validation_counts),
        validation_attempt=np.repeat(np.asarray([item["attempt"] for item in raw], dtype=np.int32), validation_counts),
        validation_method=np.repeat(np.asarray([item["method"] for item in raw], dtype="U8"), validation_counts),
        validation_pair=np.concatenate([np.arange(count, dtype=np.int32) for count in validation_counts]) if raw else np.array([], dtype=np.int32),
        validation_loop_rotation_deg=np.concatenate([item["loop_rotation_deg"] for item in raw]) if raw else np.array([], dtype=float),
        validation_loop_translation_mm=np.concatenate([item["loop_translation_mm"] for item in raw]) if raw else np.array([], dtype=float),
    )

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "Paper Figures 3 and 4 Monte Carlo reproduction",
        "configuration": config,
        "ground_truth": {"T_BC": T_BC_GT.tolist(), "T_FT": T_FT_GT.tolist(), "T_BT_tcp": T_BT_GT.tolist()},
        "methods": {
            "proposed": "simultaneous_calibration",
            "baseline": "Daniilidis hand-eye plus four-point TCP",
        },
        "policy": {
            "fixed_attempts": True,
            "replace_failures": False,
            "metric_rejection": False,
            "plot_filtering": False,
            "seed_derivation": "SeedSequence(master_seed, noise*1e6, poses, zero-based attempt, stream)",
        },
        "files": {
            "trial_records.csv": "One row per configuration, attempt, and method; loop metrics are held-out-pair means.",
            "summary.csv": "Descriptive statistics over finite successful attempt metrics.",
            "failures.csv": "One row per failed method attempt.",
            "metrics.npz": "Typed attempt metrics and every held-out pair metric, joined by noise/poses/attempt/method.",
            "Figure3.pdf/png": "Canonical 3x3 calibration-error figure when figure saving is requested.",
            "Figure4.pdf/png": "Canonical 3x2 held-out loop-closure figure when figure saving is requested.",
        },
        "counts": {
            "method_attempts": len(bundle["trial_records"]),
            "successful_method_attempts": len(successful),
            "failed_method_attempts": len(bundle["failures"]),
            "held_out_pair_records": int(sum(validation_counts)),
        },
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


def load_results(output_dir, noise_levels, poses_list):
    """Load successful attempt metrics for figure-only regeneration."""
    results = {
        (noise, poses): {
            f"{metric}_{method}": []
            for metric in METRICS
            for method in METHODS
        }
        for noise in noise_levels
        for poses in poses_list
    }
    records_path = output_dir / "trial_records.csv"
    if not records_path.exists():
        raise FileNotFoundError(f"Missing saved trial data: {records_path}")

    with records_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] != "success":
                continue
            key = (float(row["noise"]), int(row["poses"]))
            if key not in results:
                continue
            method = row["method"]
            for metric in METRICS:
                results[key][f"{metric}_{method}"].append(float(row[metric]))

    for values in results.values():
        for key in values:
            values[key] = np.asarray(values[key], dtype=float)
    return results


def save_figures(results, output_dir, paper_dir=None):
    """Render canonical Figure 3/4 files from in-memory or reloaded data."""
    # from simulthetcalib.visualization import (
    from simulthetcalib.visualization_zh import (
        plot_calibration_error_violin,
        plot_grasp_error_violin,
    )
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, plotter in (
        ("Figure3", plot_calibration_error_violin),
        ("Figure4", plot_grasp_error_violin),
    ):
        figure = plotter(results)
        figure.savefig(
            output_dir / f"{name}.pdf", dpi=FIGURE_DPI, bbox_inches="tight"
        )
        figure.savefig(
            output_dir / f"{name}.png", dpi=FIGURE_DPI, bbox_inches="tight"
        )
        plt.close(figure)

    if paper_dir:
        paper_dir.mkdir(parents=True, exist_ok=True)
        for name in ("Figure3.pdf", "Figure4.pdf"):
            shutil.copy2(output_dir / name, paper_dir / name)


def print_results_table(bundle, noise_levels, poses_list):
    print("\nFinite successful attempt means (proposed / baseline)")
    for poses in poses_list:
        print(f"\n{poses} calibration poses")
        for metric in METRICS:
            values = []
            for noise in noise_levels:
                cell = bundle["results"][(noise, poses)]
                proposed = cell[f"{metric}_proposed"]
                baseline = cell[f"{metric}_baseline"]
                values.append(
                    f"sigma={noise:g}: "
                    f"{np.mean(proposed):.4g}/{np.mean(baseline):.4g} "
                    f"(n={len(proposed)}/{len(baseline)})"
                    if len(proposed) and len(baseline)
                    else f"sigma={noise:g}: N/A (n={len(proposed)}/{len(baseline)})"
                )
            print(f"  {metric}: " + "; ".join(values))


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="Fixed attempts per configuration (default: 100)")
    parser.add_argument("--validation-poses", type=int, default=DEFAULT_VALIDATION_POSES, help="Independent held-out pairs per attempt (default: 1000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Master random seed (default: 20262026)")
    parser.add_argument("--noise", type=float, nargs="+", default=DEFAULT_NOISE, help="Noise levels (default: 0.01 0.1 0.5)")
    parser.add_argument("--poses", type=int, nargs="+", default=DEFAULT_POSES, help="Calibration pose counts (default: 6 8 10 12)")
    parser.add_argument("--noise-type", choices=("gaussian", "uniform"), default="gaussian", help="Noise distribution (default: gaussian)")
    parser.add_argument(
        "--characteristic-length",
        type=float,
        default=1.0,
        help="Characteristic length L_char in mm for translation residual scaling (default: 1.0)",
    )
    parser.add_argument("--quick", action="store_true", help="Use 2 attempts, 20 held-out pairs, sigma=0.5, and 6 poses")
    parser.add_argument("--save-figures", action="store_true", help="Save Figure3 and Figure4 as PDF and PNG")
    parser.add_argument("--output-dir", type=Path, default=Path("results/figure34"), help="Output directory (default: results/figure34)")
    parser.add_argument("--paper-dir", type=Path, help="Also copy Figure3.pdf and Figure4.pdf to this directory")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from output-dir/trial_records.csv without rerunning experiments")
    return parser


def main():
    args = _parser().parse_args()
    if args.trials < 1 or args.validation_poses < 1 or any(poses < 3 for poses in args.poses):
        raise SystemExit("trials and validation-poses must be positive; every pose count must be at least 3")
    if args.quick:
        args.trials, args.validation_poses, args.noise, args.poses = 2, 20, [0.5], [6]

    config = {
        "noise_levels": args.noise,
        "poses": args.poses,
        "trials": args.trials,
        "validation_poses": args.validation_poses,
        "master_seed": args.seed,
        "noise_type": args.noise_type,
        "characteristic_length_mm": args.characteristic_length,
    }
    print("Figure 3/4 reproduction")
    print(json.dumps(config, indent=2))
    started = time.time()
    if args.plot_only:
        results = load_results(args.output_dir, args.noise, args.poses)
        save_figures(results, args.output_dir, args.paper_dir)
        print(f"Regenerated figures from {args.output_dir} in {time.time() - started:.1f}s")
        return

    bundle = run_monte_carlo(
        args.noise,
        args.poses,
        args.trials,
        args.validation_poses,
        args.seed,
        args.noise_type,
        characteristic_length=args.characteristic_length,
    )
    save_outputs(bundle, args.output_dir, config)
    print_results_table(bundle, args.noise, args.poses)

    if args.save_figures or args.paper_dir:
        save_figures(bundle["results"], args.output_dir, args.paper_dir)

    print(f"Saved outputs to {args.output_dir} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
