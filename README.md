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
minimize sum_i (||rotation_difference[i]||_F^2 + ||translation_difference[i] / L_char||_2^2)
```

The matrix difference is a chordal loop-closure residual in the ambient matrix space; it is not interpreted as a rigid transformation. Additive correction matrices are used only during algebraic initialization.

## Physical Results Reported in the Paper

The independent tabletop grasping trials have mean planar deviations of
5.272 mm (proposed) and 10.682 mm (decoupled), a 50.6% reduction.
The two methods used independent random placements at nearby tabletop locations.
Software-document line lengths are measured in cm; their ratio converts to
scene millimeters using the physical 20-mm reference edge.

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

### From source (recommended)

```bash
git clone https://github.com/beta1scat/SimultHETCalib.git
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
│   ├── utils.py                # Transformations, noise, synthetic data, cubic symmetry, metrics
│   ├── visualization.py        # Publication-quality plots (4-method and 2-method)
│   └── baselines/              # Baseline methods for comparison
│       ├── __init__.py
│       ├── daniilidis_hand_eye.py  # Dual-quaternion AX=XB solver
│       ├── four_point_tcp.py       # Four-point TCP calibration
│       └── simultaneous_ax_yb.py   # Zhuang (1994) and Li et al. (2010) simultaneous AX=YB solvers
├── examples/
│   ├── example_synthetic.py              # Quick start with synthetic data
│   ├── example_real_data.py              # Real data demo
│   ├── compare_simultaneous_baselines.py # Primary 4-method reproduction (Figures 3 & 4, Table 2)
│   ├── compare_scaling.py                # Characteristic length L_char sensitivity study
│   └── reproduce_paper.py                # Two-method Monte Carlo reproduction
├── tests/
│   ├── test_core.py            # Tests for the main solver
│   ├── test_utils.py           # Tests for utilities
│   └── test_baselines.py       # Tests for decoupled and simultaneous baseline methods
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
    T_BF_list,                  # List of end-effector poses (4x4 SE(3) matrices)
    T_CO_list,                  # List of object poses in camera frame (4x4)
    T_BC_init=None,             # Initial guess for hand-eye (default: identity)
    T_FT_init=None,             # Initial guess for tool (default: identity)
    ftol=1e-15,                 # Function tolerance
    xtol=1e-15,                 # Variable tolerance
    gtol=1e-15,                 # Gradient tolerance
    characteristic_length=1.0,  # Characteristic length L_char in mm (default: 1.0)
) -> CalibrationResult
```

**Returns** a `CalibrationResult` with:
- `T_BC`: Calibrated hand-eye transformation (4x4)
- `T_FT`: Calibrated tool transformation (4x4)
- `residual`: Final optimization residual norm
- `success`: Whether both Stage 1 (`dogbox`) and Stage 2 (`trf`) converged
- `message`: Status message with rank and condition number diagnostics
- `rank`, `condition_number`: Numerical column rank and 2-norm condition number of `M`
- `characteristic_length`: Characteristic length scale `L_char` (mm)
- `init_time_ms`, `refine_time_ms`, `total_time_ms`: Stage-wise and total solver execution time (ms)

### Baseline Methods

```python
from simulthetcalib.baselines import (
    daniilidis_hand_eye_calibration,  # AX=XB dual quaternion solver
    four_point_tcp_calibration,       # Four-point TCP calibration
    zhuang_simultaneous_calibration,  # Zhuang et al. (1994) quaternion-SVD AX=YB solver
    li_simultaneous_calibration,      # Li et al. (2010) Kronecker least-squares AX=YB solver
)

T_BC = daniilidis_hand_eye_calibration(T_BF_list, T_CO_list)
T_FT = four_point_tcp_calibration(T_BF_tool_list)
T_BC_z, T_FT_z = zhuang_simultaneous_calibration(T_BF_list, T_CO_list)
T_BC_l, T_FT_l = li_simultaneous_calibration(T_BF_list, T_CO_list)
```

### Utility Functions

```python
from simulthetcalib import (
    euler_to_SE3,              # Construct SE(3) from Euler angles (deg) + translation
    compute_rotation_error,    # Rotation error between two SE(3) matrices (degrees)
    compute_translation_error, # Translation error (Euclidean distance, mm)
    generate_synthetic_data,   # Generate synthetic calibration data with noise
    rectify_cubic_symmetry,    # Solver-independent cubic rotational symmetry rectification
)
```

## Reproducing Paper Figures 3, 4, and Table 2

### Primary Four-Method Reproduction (`compare_simultaneous_baselines.py`)

The revised manuscript compares four calibration frameworks:
1. **Proposed**: Algebraic initialization + SVD projection + trust-region reflective (`trf`) $\mathrm{SE}(3)$ refinement
2. **Li et al. (2010)**: Simultaneous $12N\times 24$ Kronecker linear least-squares $\mathbf{AX}=\mathbf{YB}$ + SVD projection
3. **Zhuang et al. (1994)**: Simultaneous $4N\times 8$ quaternion-SVD + linear least-squares translation $\mathbf{AX}=\mathbf{YB}$
4. **Decoupled Baseline**: Daniilidis dual-quaternion $\mathbf{AX}=\mathbf{XB}$ + four-point TCP calibration

Run the complete four-method evaluation (real-world symmetry-corrected 27-pose training loop-closure, synthetic Monte Carlo across $\sigma \in \{0.01, 0.1, 0.5\}$ and $N \in \{6, 8, 10, 12\}$, stage-wise timing, and non-identity tool rotation benchmark):

```bash
uv run python examples/compare_simultaneous_baselines.py --trials 100 --validation-poses 1000
```

The default command writes results without modifying the manuscript. Add
`--copy-to-paper` only when intentionally replacing the manuscript figures.
`data/pose_all.json` contains the 27 symmetry-corrected observations used in the
paper; real-data residuals measure in-sample consistency. The two-method script
is retained because the scaling study and regression tests depend on it.

Outputs are written under `results/simultaneous_comparison/`:
- `comparison_summary.csv`: Table 2 statistics and success counts across all configurations
- `trial_records.csv`: Every method attempt and its six finite metrics (`bc_rotation_deg`, `bc_translation_mm`, `ft_rotation_deg`, `ft_translation_mm`, `loop_rotation_deg`, `loop_translation_mm`)
- `failures.csv`: Any failed method attempts (never replaced)
- `timing_summary.csv`: Stage 1 (`dogbox` + SVD), Stage 2 (`trf`), and total runtimes across all 1,200 trials
- `non_identity_tool_summary.csv`: Multi-orientation non-identity tool rotation results
- `Figure3.pdf`, `Figure3.png` ($3\times 4$ grid including tool rotation error) and `Figure4.pdf`, `Figure4.png` ($3\times 2$ held-out loop-closure grid)

### Characteristic Length $L_{\mathrm{char}}$ Sensitivity (`compare_scaling.py`)

To evaluate intermediate characteristic length scales $L_{\mathrm{char}} \in \{0.1, 1, 10, 50, 100, 610\}\,\text{mm}$ on both real-world and synthetic datasets:

```bash
uv run python examples/compare_scaling.py --trials 20 --validation-poses 200
```

### Two-Method Reproduction (`reproduce_paper.py`)

For the standalone two-method CLI with customizable noise distributions (`gaussian` or `uniform`) and `--plot-only` support:

```bash
uv run python examples/reproduce_paper.py --quick
uv run python examples/reproduce_paper.py --save-figures
```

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
