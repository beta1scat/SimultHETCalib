"""
Core solver for the simultaneous hand-eye and tool calibration framework.

This module implements the joint optimization model:

    C = A * X - Y * B

where:
    A = T_BF  (robot end-effector pose, from robot controller)
    B = T_CO  (object pose in camera frame, from vision system)
    X = E_T   (error correction for tool coordinate system)
    Y = E_C   (error correction for hand-eye transformation)
    C = Error (the grasp alignment error)

The system is solved via constrained nonlinear least squares with rotation
matrix column-norm constraints to ensure valid SE(3) results.

Reference:
    Section 2 of the paper: "Simultaneous calibration method for hand-eye and TCS"
    Equations (1)-(9)
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import numpy.linalg as la
import scipy.optimize
from scipy.spatial.transform import Rotation


@dataclass
class CalibrationResult:
    """Result of the simultaneous calibration.

    Attributes:
        T_BC: Calibrated hand-eye transformation (4x4 SE(3) matrix).
              Maps from camera coordinate system to robot base coordinate system.
        T_FT: Calibrated tool coordinate system (4x4 SE(3) matrix).
              Maps from tool frame to flange frame.
        residual: Final optimization residual norm.
        success:  Whether the optimization converged.
        message:  Optimization status message.
    """

    T_BC: np.ndarray
    T_FT: np.ndarray
    residual: float
    success: bool
    message: str


def simultaneous_calibration(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
    T_BC_init: Optional[np.ndarray] = None,
    T_FT_init: Optional[np.ndarray] = None,
    ftol: float = 1e-15,
    xtol: float = 1e-15,
    gtol: float = 1e-15,
) -> CalibrationResult:
    """Perform simultaneous hand-eye and tool coordinate system calibration.

    This is the main function implementing the proposed method from the paper.
    It solves the joint optimization model C = AX - YB using constrained
    nonlinear least squares.

    The kinematic chain constraint is:
        T_BF @ T_FT = T_BC @ T_CO   (Equation 1)

    The error model is:
        Error = T_BF @ E_T - E_C @ T_CO   (Equation 6)

    where E_T and E_C are the corrections to be solved.

    The system is linearized into:
        E_{12x1} = M_{12xN} @ Z_{Nx1}   (Equation 8)

    and solved with constrained least squares ensuring rotation column norms = 1.

    Args:
        T_BF_list: List of N end-effector poses in base frame (4x4 each).
                   Obtained from the robot controller.
        T_CO_list: List of N object poses in camera frame (4x4 each).
                   Obtained from the vision system (e.g., 3D surface matching).
        T_BC_init: Initial guess for hand-eye transformation (default: identity).
        T_FT_init: Initial guess for tool transformation (default: identity).
        ftol:      Function tolerance for optimization.
        xtol:      Variable tolerance for optimization.
        gtol:      Gradient tolerance for optimization.

    Returns:
        CalibrationResult with calibrated T_BC and T_FT.

    Raises:
        ValueError: If T_BF_list and T_CO_list have different lengths or < 2 poses.

    Example:
        >>> from simulthetcalib import simultaneous_calibration, generate_synthetic_data, euler_to_SE3
        >>> T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        >>> T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)
        >>> data = generate_synthetic_data(T_FT_gt, T_BC_gt, num_poses=10)
        >>> result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)
        >>> print(f"Hand-eye translation: {result.T_BC[:3, 3]}")
    """
    if len(T_BF_list) != len(T_CO_list):
        raise ValueError(
            f"T_BF_list and T_CO_list must have the same length, "
            f"got {len(T_BF_list)} and {len(T_CO_list)}"
        )
    if len(T_BF_list) < 2:
        raise ValueError("At least 2 calibration poses are required")

    # Default initial guesses
    if T_BC_init is None:
        T_BC_init = np.eye(4)
    if T_FT_init is None:
        T_FT_init = np.eye(4)

    # Build the linear system: E = M @ Z
    # M: coefficient matrix, E: error vector (right-hand side)
    M_blocks = []
    E_blocks = []

    for T_BF, T_CO in zip(T_BF_list, T_CO_list):
        M_i = _build_coefficient_matrix(T_BF, T_CO)
        E_i = _build_error_vector(T_BF, T_CO)
        M_blocks.append(M_i)
        E_blocks.append(E_i)

    M = np.vstack(M_blocks)
    E = np.concatenate(E_blocks)

    # Solve with constrained nonlinear least squares
    x0 = np.zeros(24)
    result = scipy.optimize.least_squares(
        _residual_function,
        x0,
        method="dogbox",
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        args=(M, E, T_FT_init, T_BC_init),
    )

    # Extract corrections from solution vector
    # Z = [col1(E_rot_T), col2(E_rot_T), col3(E_rot_T), e_trans_T,
    #      row1(E_C)^T, row2(E_C)^T, row3(E_C)^T]
    x = result.x

    # Tool correction: columns of rotation error + translation error
    E_FT = np.zeros((4, 4))
    E_FT[:3, 0] = x[0:3]
    E_FT[:3, 1] = x[3:6]
    E_FT[:3, 2] = x[6:9]
    E_FT[:3, 3] = x[9:12]

    # Hand-eye correction: rows of the 3x4 error matrix
    E_BC = np.zeros((4, 4))
    E_BC[0, :] = x[12:16]
    E_BC[1, :] = x[16:20]
    E_BC[2, :] = x[20:24]

    # Apply corrections
    T_FT_cal = T_FT_init - E_FT
    T_BC_cal = T_BC_init - E_BC

    # Normalize rotation matrices to ensure valid SO(3)
    T_BC_cal[:3, :3] = Rotation.from_matrix(T_BC_cal[:3, :3]).as_matrix()
    # For tool, typically only translation matters (rotation is identity)
    # but we normalize anyway for generality
    T_FT_cal[:3, :3] = Rotation.from_matrix(T_FT_cal[:3, :3]).as_matrix()

    return CalibrationResult(
        T_BC=T_BC_cal,
        T_FT=T_FT_cal,
        residual=float(la.norm(result.fun)),
        success=result.success,
        message=result.message,
    )


# ============================================================================
# Internal Functions
# ============================================================================


def _build_coefficient_matrix(T_BF: np.ndarray, T_CO: np.ndarray) -> np.ndarray:
    """Build the 12x24 coefficient matrix M_i for one pose pair.

    This implements the matrix expansion from Equation (7) of the paper.
    The matrix relates the 24 unknown error parameters to the 12 error
    equations for a single pose.

    The structure is:
        For each of the 3 rows of T_BF (rows 0,1,2):
            For each of the 4 columns (cols 0,1,2,3):
                One equation involving T_BF rotation row and T_CO column.

    Args:
        T_BF: 4x4 end-effector pose.
        T_CO: 4x4 object pose in camera frame.

    Returns:
        12x24 coefficient matrix.
    """
    T_CO_neg = -T_CO

    rows = []
    for i in range(3):  # rows of T_BF
        r_BF = T_BF[i, :3]  # 1x3 rotation row
        for j in range(4):  # columns of T_CO
            row = np.zeros(24)
            # Tool error block: r_BF at position [j*3 : j*3+3]
            row[j * 3 : j * 3 + 3] = r_BF
            # Hand-eye error block: -T_CO column at position [12 + i*4 : 12 + i*4 + 4]
            row[12 + i * 4 : 12 + i * 4 + 4] = T_CO_neg[:4, j]
            rows.append(row)

    return np.array(rows)


def _build_error_vector(T_BF: np.ndarray, T_CO: np.ndarray) -> np.ndarray:
    """Build the 12x1 error vector for one pose pair.

    This is the right-hand side of the linear system, computed as
    the first 3 rows of (T_BF - T_CO) flattened.

    Args:
        T_BF: 4x4 end-effector pose.
        T_CO: 4x4 object pose in camera frame.

    Returns:
        12-element error vector.
    """
    return (T_BF - T_CO)[:3, :].flatten()


def _residual_function(
    x: np.ndarray,
    M: np.ndarray,
    E: np.ndarray,
    T_FT_init: np.ndarray,
    T_BC_init: np.ndarray,
) -> list:
    """Compute residuals for the least-squares optimization.

    Includes:
    1. Linear system residuals: M @ x - E
    2. Rotation column-norm constraints for both T_FT and T_BC

    The rotation constraints ensure that the corrected rotation matrices
    remain valid (columns have unit norm), following SO(3) constraints.

    Args:
        x:         24-element solution vector.
        M:         Coefficient matrix (Nx24).
        E:         Error vector (Nx1).
        T_FT_init: Initial tool transformation.
        T_BC_init: Initial hand-eye transformation.

    Returns:
        List of residual values.
    """
    residuals = []

    # Linear system residuals: M @ x - E
    for row_idx in range(M.shape[0]):
        val = sum(M[row_idx, k] * x[k] for k in range(24)) - E[row_idx]
        residuals.append(val)

    # Rotation column-norm constraints for tool (T_FT)
    # Columns of the corrected rotation should have unit norm
    # x[0:3] = col1, x[3:6] = col2, x[6:9] = col3 of rotation error
    for col_start in range(0, 9, 3):
        col_idx = col_start // 3
        norm_sq = sum((T_FT_init[r, col_idx] - x[col_start + r]) ** 2 for r in range(3))
        residuals.append(norm_sq - 1.0)

    # Rotation column-norm constraints for hand-eye (T_BC)
    # x[12:16] = row0, x[16:20] = row1, x[20:24] = row2 of E_BC
    # Reconstructing column constraints from rows:
    # col_j of corrected R_BC = [T_BC_init[0,j]-x[12+j], T_BC_init[1,j]-x[16+j], T_BC_init[2,j]-x[20+j]]
    for j in range(3):
        norm_sq = (
            (T_BC_init[0, j] - x[12 + j]) ** 2
            + (T_BC_init[1, j] - x[16 + j]) ** 2
            + (T_BC_init[2, j] - x[20 + j]) ** 2
        )
        residuals.append(norm_sq - 1.0)

    return residuals
