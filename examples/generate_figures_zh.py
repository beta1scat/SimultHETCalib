#!/usr/bin/env python3
"""Generate Chinese versions of Figures 3 and 4 from simulation trial records."""

import argparse
import csv
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt

from simulthetcalib.visualization_zh import (
    plot_calibration_error_violin,
    plot_grasp_error_violin,
)

METRICS = (
    "bc_rotation_deg",
    "bc_translation_mm",
    "ft_rotation_deg",
    "ft_translation_mm",
    "loop_rotation_deg",
    "loop_translation_mm",
)
METHODS = ("proposed", "li2010", "zhuang1994", "baseline")
NOISE_LEVELS = (0.01, 0.1, 0.5)
POSES_LIST = (6, 8, 10, 12)


def load_results_from_csv(csv_path: Path):
    """Load results dictionary from trial_records.csv."""
    results = {
        (noise, poses): {f"{m}_{meth}": [] for m in METRICS for meth in METHODS}
        for noise in NOISE_LEVELS
        for poses in POSES_LIST
    }

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") != "success":
                continue
            key = (float(row["noise"]), int(row["poses"]))
            if key not in results:
                continue
            method = row["method"]
            for metric in METRICS:
                val = row.get(metric, "")
                if val != "":
                    results[key][f"{metric}_{method}"].append(float(val))

    for cell in results.values():
        for k in cell:
            cell[k] = np.asarray(cell[k], dtype=float)

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "simultaneous_comparison",
        help="Directory containing trial_records.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to input-dir)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Image resolution DPI (default: 600)",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir or input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = input_dir / "trial_records.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")

    print(f"Loading trial records from {csv_path}...")
    results = load_results_from_csv(csv_path)

    # Figure 3
    print("Generating Figure 3 (Chinese version)...")
    fig3 = plot_calibration_error_violin(results, dpi=args.dpi)
    fig3_pdf = output_dir / "Figure3_zh.pdf"
    fig3_png = output_dir / "Figure3_zh.png"
    fig3.savefig(fig3_pdf, dpi=args.dpi, bbox_inches="tight")
    fig3.savefig(fig3_png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig3)
    print(f"  Saved: {fig3_pdf}")
    print(f"  Saved: {fig3_png}")

    # Figure 4
    print("Generating Figure 4 (Chinese version)...")
    fig4 = plot_grasp_error_violin(results, dpi=args.dpi)
    fig4_pdf = output_dir / "Figure4_zh.pdf"
    fig4_png = output_dir / "Figure4_zh.png"
    fig4.savefig(fig4_pdf, dpi=args.dpi, bbox_inches="tight")
    fig4.savefig(fig4_png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig4)
    print(f"  Saved: {fig4_pdf}")
    print(f"  Saved: {fig4_png}")

    print("\nDone! All Chinese figures generated successfully.")


if __name__ == "__main__":
    main()
