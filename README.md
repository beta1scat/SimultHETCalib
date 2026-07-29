# SimultHETCalib

**Simultaneous Hand-Eye and Tool Coordinate System Calibration for Robotic Grasping**

A Python framework for simultaneous hand-eye and Tool Coordinate System (TCS) calibration using algebraic initialization and structure-preserving refinement on **SE(3)**.

> **Paper:** *"A Simultaneous Hand-Eye and Tool Coordinate System Calibration Framework for Robotic Grasping"*

---

## Overview

Traditional robot calibration methods solve hand-eye calibration and tool calibration **separately**. This framework estimates both transformations simultaneously from the same kinematic loop. The original 24-parameter linear model is retained as an efficient initialization, while the final estimates are refined on **SE(3)** so that every output is a valid rigid transformation.

### Kinematic Chain

```
                    T_BF              T_FT
  Base Frame (B) ---------> Flange (F) ---------> Tool (T)
       |                                              |
       |  T_BC                                T_CO    |
       +---------> Camera (C) ---------> Object (O) --+
```

The kinematic constraint is:

```
T_BF @ T_FT = T_BC @ T_CO
```

The final constrained objective is:

```
minimize sum_i ||T_BF[i] @ T_FT - T_BC @ T_CO[i]||_F^2
```

The matrix difference is a chordal loop-closure residual in the ambient matrix space; it is not interpreted as a rigid transformation. Additive correction matrices are used only during algebraic initialization.

## Results Reported in the Paper

| Metric | Proposed Method | Baseline (Decoupled) | Improvement |
|--------|:--------------:|:--------------------:|:-----------:|
| Hand-eye translation error (sigma=0.5) | 0.09 mm | 2.8 mm | **~31x** |
| ROS grasping error | 2.84 mm | 6.92 mm | **~59%** |
| Real-world grasping error | 6.83 mm | 11.36 mm | **~40%** |

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

### From source (recommended)

```bash
git clone https://github.com/SimultHETCalib/SimultHETCalib.git
cd SimultHETCalib
uv sync
```

This creates a virtual environment in `.venv/`, installs all dependencies (including dev and viz), and generates a `uv.lock` lockfile for reproducible builds.

### Install only production dependencies

```bash
uv sync --no-dev
```

### With visualization support (without dev tools)

```bash
uv sync --no-dev --extra viz
```

### Alternative: pip install

If you prefer pip, the project is still a standard Python package:

```bash
pip install -e .             # core only
pip install -e ".[viz]"      # with matplotlib
```

### Dependencies

- Python >= 3.10
- NumPy >= 1.20
- SciPy >= 1.7
- SymPy >= 1.9
- Matplotlib >= 3.5 *(optional, for visualization)*

## Quick Start

### Synthetic Data Example

```python
from simulthetcalib import (
    simultaneous_calibration,
    generate_synthetic_data,
    euler_to_SE3,
    compute_rotation_error,
    compute_translation_error,
)

# Define ground truth
T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)       # Tool offset (mm)
T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)   # Hand-eye (mm)

# Generate synthetic data with noise
data = generate_synthetic_data(
    T_FT_gt, T_BC_gt, num_poses=10,
    noise_type="gaussian", noise_rot=0.5, noise_trans=0.5, seed=42,
)

# Run simultaneous calibration
result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)

# Evaluate
print(f"T_BC translation error: {compute_translation_error(T_BC_gt, result.T_BC):.4f} mm")
print(f"T_FT translation error: {compute_translation_error(T_FT_gt, result.T_FT):.4f} mm")
```

### Real Data Example

```python
import json
import numpy as np
from simulthetcalib import simultaneous_calibration

# Load real-world pose data
with open("data/pose_all.json") as f:
    records = json.load(f)

T_BF_list = [np.array(r["pose_in_robot"]) for r in records]
T_CO_list = [np.array(r["pose_in_cam"]) for r in records]

# Calibrate
result = simultaneous_calibration(T_BF_list, T_CO_list)

print("Calibrated T_BC (hand-eye):")
print(result.T_BC)
print("Calibrated T_FT (tool):")
print(result.T_FT)
```

## Project Structure

```
SimultHETCalib/
├── simulthetcalib/             # Main Python package
│   ├── __init__.py             # Public API exports
│   ├── core.py                 # Algebraic initialization and SE(3) refinement
│   ├── utils.py                # Transformations, noise, synthetic data, metrics
│   ├── visualization.py        # Publication-quality plots
│   └── baselines/              # Baseline methods for comparison
│       ├── __init__.py
│       ├── daniilidis_hand_eye.py  # Dual-quaternion AX=XB solver
│       └── four_point_tcp.py       # Four-point TCP calibration
├── examples/
│   ├── example_synthetic.py    # Quick start with synthetic data
│   ├── example_real_data.py    # Real data demo
│   └── reproduce_paper.py      # Full Monte Carlo paper reproduction
├── tests/
│   ├── test_core.py            # Tests for the main solver
│   ├── test_utils.py           # Tests for utilities
│   └── test_baselines.py       # Tests for baseline methods
├── data/
│   ├── pose_all.json           # 27 real-world pose pairs
│   └── tool_poses.json         # 4 tool calibration poses
├── figures/                    # Generated figures (empty by default)
├── pyproject.toml              # Package configuration (uv / PEP 621)
├── uv.lock                     # Lockfile for reproducible installs
├── LICENSE                     # MIT License
└── README.md                   # This file
```

## API Reference

### Core Function

```python
simultaneous_calibration(
    T_BF_list,          # List of end-effector poses (4x4 SE(3) matrices)
    T_CO_list,          # List of object poses in camera frame (4x4)
    T_BC_init=None,     # Initial guess for hand-eye (default: identity)
    T_FT_init=None,     # Initial guess for tool (default: identity)
    ftol=1e-15,         # Function tolerance
    xtol=1e-15,         # Variable tolerance
    gtol=1e-15,         # Gradient tolerance
) -> CalibrationResult
```

**Returns** a `CalibrationResult` with:
- `T_BC`: Calibrated hand-eye transformation (4x4)
- `T_FT`: Calibrated tool transformation (4x4)
- `residual`: Final optimization residual norm
- `success`: Whether optimization converged
- `message`: Status message

### Baseline Methods

```python
from simulthetcalib.baselines import (
    daniilidis_hand_eye_calibration,  # AX=XB dual quaternion solver
    four_point_tcp_calibration,       # Four-point TCP calibration
)

T_BC = daniilidis_hand_eye_calibration(T_BF_list, T_CO_list)
T_FT = four_point_tcp_calibration(T_BF_tool_list)
```

### Utility Functions

```python
from simulthetcalib import (
    euler_to_SE3,              # Construct SE(3) from Euler angles (deg) + translation
    compute_rotation_error,    # Rotation error between two SE(3) matrices (degrees)
    compute_translation_error, # Translation error (Euclidean distance, mm)
    generate_synthetic_data,   # Generate synthetic calibration data with noise
)
```

## Reproducing Figures 3 and 4

The reproduction uses Gaussian noise and a deterministic master seed of
`20262026`. The full grid is noise `[0.01, 0.1, 0.5]` by pose count
`[6, 8, 10, 12]`, with exactly 100 attempts per configuration and 1,000
independently generated held-out pose pairs per attempt. Failed method attempts
are recorded but never replaced. Results are not rejected by an error threshold,
and plots use all finite successful values without IQR filtering.

The proposed method is `simultaneous_calibration`. The decoupled baseline is
Daniilidis hand-eye calibration plus four-point TCP calibration. Both methods
are attempted independently, so one method's failure does not discard the
other method's finite result.

### Quick sanity check

```bash
uv run python examples/reproduce_paper.py --quick
```

Quick mode uses two attempts, 20 held-out pairs, `sigma=0.5`, and six poses. It
is intended only to verify the pipeline.

### Full reproduction

```bash
uv run python examples/reproduce_paper.py --save-figures
```

Outputs are written under `results/figure34/`:

- `manifest.json`: configuration, method, policy, schema, and record counts
- `trial_records.csv`: every method attempt and its finite aggregate metrics
- `summary.csv`: descriptive statistics and success/failure counts
- `failures.csv`: method-specific failed attempts
- `metrics.npz`: all successful trial metrics and every held-out pair value
- `Figure3.pdf`, `Figure3.png`, `Figure4.pdf`, `Figure4.png` when `--save-figures` is used

Figure 3 is a 3x3 grid with noise by row and camera rotation, camera
translation, and tool translation error by column. Figure 4 is a 3x2 grid of
held-out relative loop-closure rotation and translation. Proposed results use
the original blue and baseline results use the original orange. All finite
outcomes are shown without metric-based rejection or IQR filtering.

Regenerate the figures from saved trial data without rerunning Monte Carlo:

```bash
uv run python examples/reproduce_paper.py --plot-only \
  --output-dir results/figure34 --paper-dir ../../ISR-R1
```

### Custom configuration

```bash
uv run python examples/reproduce_paper.py \
  --trials 3 --validation-poses 50 --seed 20262026 \
  --noise 0.1 0.5 --poses 8 10 --output-dir results/figure34-check
```

Use `--paper-dir PATH` to generate the figures and copy `Figure3.pdf` and
`Figure4.pdf` into `PATH`. The complete CLI also supports
`--noise-type uniform`; Gaussian is the default. Figure files retain the canonical full-grid
layout, so a subset run leaves uncomputed grid locations empty.

## Running Tests

```bash
# Run all tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run specific test file
uv run pytest tests/test_core.py
```

## Notation Convention

This codebase uses consistent notation following the paper:

| Symbol | Description |
|--------|-------------|
| T_BF | Flange pose in base frame (from robot controller) |
| T_FT | Tool Coordinate System relative to flange |
| T_BC | Camera pose in base frame (hand-eye transformation) |
| T_CO | Object pose in camera frame (from vision system) |
| T_BT | Tool pose in base frame = T_BF @ T_FT |
| E_T | Auxiliary tool correction used only for algebraic initialization |
| E_C | Auxiliary hand-eye correction used only for algebraic initialization |

## Method Details

The solver uses three stages:

1. **Algebraic initialization**: Auxiliary matrices `E_T` and `E_C` are estimated with the original 24-parameter least-squares system. These matrices are algebraic corrections, not rigid-body perturbations.

2. **SVD projection**: The two unconstrained rotation blocks are projected to the nearest elements of `SO(3)` using `U @ diag(1, 1, det(U @ V.T)) @ V.T`.

3. **SE(3) refinement**: Twelve tangent-space parameters update `T_FT` and `T_BC` multiplicatively through the exponential map while minimizing the unweighted chordal loop-closure residual. Consequently, all final rotations satisfy `R.T @ R = I` and `det(R) = 1`.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{simulthetcalib2026,
  title={A Simultaneous Hand-Eye and Tool Coordinate System Calibration Framework for Robotic Grasping},
  author={SimultHETCalib Authors},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
