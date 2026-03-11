# SimultHETCalib

**Simultaneous Hand-Eye and Tool Coordinate System Calibration for Robotic Grasping**

A unified Python framework for the simultaneous calibration of hand-eye transformation (T_BC) and Tool Coordinate System (T_FT) based on a joint optimization model **C = AX - YB**.

> **Paper:** *"A Simultaneous Hand-Eye and Tool Coordinate System Calibration Framework for Robotic Grasping"*

---

## Overview

Traditional robot calibration methods solve hand-eye calibration and tool calibration **separately** (decoupled approach), which propagates errors between the two steps. This framework proposes a **simultaneous** approach that jointly optimizes both transformations in a single constrained nonlinear least-squares problem, resulting in significantly lower grasping errors.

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

The error model solved by this framework:

```
C = A * X - Y * B
```

where A = T_BF, B = T_CO, X = E_T (tool correction), Y = E_C (hand-eye correction).

## Key Results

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
│   ├── core.py                 # C = AX - YB solver (proposed method)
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

## Reproducing Paper Results

### Quick sanity check (10 trials, ~30 seconds)

```bash
uv run python examples/reproduce_paper.py --quick
```

### Full reproduction (100 trials, 3 noise levels x 4 pose counts, ~10 minutes)

```bash
uv run python examples/reproduce_paper.py --save-figures
```

### Custom configuration

```bash
uv run python examples/reproduce_paper.py --trials 50 --noise 0.5 --poses 10 12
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
| E_T | Error correction for tool coordinate system |
| E_C | Error correction for hand-eye transformation |

## Method Details

The proposed method solves the simultaneous calibration as a constrained nonlinear least-squares problem:

1. **Error Model**: Starting from the kinematic constraint T_BF @ T_FT = T_BC @ T_CO, define error corrections E_T and E_C such that T_FT_cal = T_FT_init - E_T and T_BC_cal = T_BC_init - E_C.

2. **Linear System**: The error model is expanded into a linear system E = M @ Z where Z contains the 24 unknowns (12 for E_T + 12 for E_C).

3. **Constrained Optimization**: Solved via `scipy.optimize.least_squares` with the `dogbox` method, adding 6 rotation column-norm constraints (3 for T_FT + 3 for T_BC) to ensure valid SO(3) rotation matrices.

4. **Post-processing**: Rotation matrices are normalized using `scipy.spatial.transform.Rotation` to guarantee valid SE(3) results.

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
