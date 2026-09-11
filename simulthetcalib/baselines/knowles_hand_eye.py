"""
Knowles hand-eye calibration (AX = XB) with direct LM refinement and outlier rejection.

Implements the classical linear/SVD formulation based on:
    J. K. Knowles, "A note on hand-eye calibration," 1991.
    and subsequent SVD rotation fitting for R_A @ R_X = R_X @ R_B.

This baseline solves:
    T_BF[j] @ T_BF[i]^(-1) @ T_BC = T_BC @ T_CO[j] @ T_CO[i]^(-1)
for the camera-to-base transformation T_BC, with optional Levenberg-Marquardt (LM)
direct refinement and iterative outlier rejection.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.linalg as la
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def _skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix of a 3D vector."""
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _compute_relative_motion(T_i: np.ndarray, T_j: np.ndarray) -> np.ndarray:
    """Compute relative motion T_rel = T_j @ T_i^(-1)."""
    return T_j @ la.inv(T_i)


def _solve_rotation_knowles(
    valid_pairs: List[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Solve R_A @ R_X = R_X @ R_B using SVD fitting across relative motion pairs.

    Args:
        valid_pairs: List of (A_ij, B_ij) 4x4 relative motion matrices.

    Returns:
        3x3 rotation matrix R_X in SO(3).
    """
    M = np.zeros((3, 3), dtype=np.float64)
    for A, B in valid_pairs:
        R_A = A[:3, :3]
        R_B = B[:3, :3]
        M += R_B @ R_A.T

    U, _, Vh = la.svd(M)
    R_X = Vh.T @ U.T

    if la.det(R_X) < 0:
        Vh[-1, :] *= -1
        R_X = Vh.T @ U.T

    return R_X


def _solve_translation_knowles(
    R_X: np.ndarray,
    valid_pairs: List[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Solve translation t_X from (R_A - I) @ t_X = R_X @ t_B - t_A."""
    num_pairs = len(valid_pairs)
    if num_pairs == 0:
        return np.zeros(3, dtype=np.float64)

    A_mat = np.zeros((3 * num_pairs, 3), dtype=np.float64)
    b_vec = np.zeros(3 * num_pairs, dtype=np.float64)

    for idx, (A, B) in enumerate(valid_pairs):
        R_A = A[:3, :3]
        t_A = A[:3, 3]
        t_B = B[:3, 3]

        row = idx * 3
        A_mat[row : row + 3, :] = R_A - np.eye(3)
        b_vec[row : row + 3] = R_X @ t_B - t_A

    t_X = la.lstsq(A_mat, b_vec, rcond=None)[0]
    return t_X


def evaluate_hand_eye_consistency(
    T_BC: np.ndarray,
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
    T_FT: Optional[np.ndarray] = None,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Evaluate hand-eye loop consistency error across pose pairs.

    Residual: E = T_BF @ T_FT - T_BC @ T_CO

    Args:
        T_BC: 4x4 camera-to-base transformation.
        T_BF_list: Robot flange poses in base frame.
        T_CO_list: Object poses in camera frame.
        T_FT: Optional tool transformation (defaults to identity).

    Returns:
        (mean_error_mm, std_error_mm, error_records)
    """
    T_FT_mat = np.eye(4) if T_FT is None else np.asarray(T_FT, dtype=np.float64)
    errors: List[Dict[str, Any]] = []

    for idx, (T_BF, T_CO) in enumerate(zip(T_BF_list, T_CO_list)):
        T_left = T_BF @ T_FT_mat
        T_right = T_BC @ T_CO
        err_vec = (T_left[:3, 3] - T_right[:3, 3])
        err_norm = float(la.norm(err_vec))
        errors.append(
            {
                "index": idx,
                "error": err_norm,
                "error_vector": err_vec,
            }
        )

    err_values = np.array([e["error"] for e in errors], dtype=np.float64)
    mean_err = float(np.mean(err_values))
    std_err = float(np.std(err_values, ddof=1)) if len(err_values) > 1 else 0.0
    return mean_err, std_err, errors


def knowles_hand_eye_calibration(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
    T_FT: Optional[np.ndarray] = None,
    refine_lm: bool = True,
    min_rotation_rad: float = 0.01,
) -> np.ndarray:
    """Calibrate T_BC using Knowles method with optional LM refinement.

    Args:
        T_BF_list: List of N robot flange poses in base frame (4x4).
        T_CO_list: List of N object poses in camera frame (4x4).
        T_FT: Optional tool pose (4x4, defaults to identity).
        refine_lm: Whether to apply non-linear Levenberg-Marquardt refinement.
        min_rotation_rad: Minimum relative rotation angle to filter degenerate pairs.

    Returns:
        T_BC: 4x4 camera-to-base transformation.

    Raises:
        ValueError: If inputs have mismatched lengths or fewer than 3 poses.
        RuntimeError: If insufficient non-degenerate motion pairs are found.
    """
    if len(T_BF_list) != len(T_CO_list):
        raise ValueError(
            f"T_BF_list and T_CO_list must have same length, got {len(T_BF_list)} and {len(T_CO_list)}"
        )
    n = len(T_BF_list)
    if n < 3:
        raise ValueError("At least 3 calibration poses are required")

    T_FT_mat = np.eye(4) if T_FT is None else np.asarray(T_FT, dtype=np.float64)
    T_FT_inv = la.inv(T_FT_mat)

    # 1. Collect valid non-degenerate relative motion pairs
    valid_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n):
        for j in range(i + 1, n):
            A = _compute_relative_motion(T_BF_list[i], T_BF_list[j])
            B = _compute_relative_motion(T_CO_list[i], T_CO_list[j])

            rot_A = R.from_matrix(A[:3, :3]).as_rotvec()
            rot_B = R.from_matrix(B[:3, :3]).as_rotvec()

            if la.norm(rot_A) >= min_rotation_rad and la.norm(rot_B) >= min_rotation_rad:
                valid_pairs.append((A, B))

    # Fallback to all pairs if motion is subtle
    if len(valid_pairs) < 3:
        valid_pairs = [
            (
                _compute_relative_motion(T_BF_list[i], T_BF_list[j]),
                _compute_relative_motion(T_CO_list[i], T_CO_list[j]),
            )
            for i in range(n)
            for j in range(i + 1, n)
        ]

    R_init = _solve_rotation_knowles(valid_pairs)
    t_init = _solve_translation_knowles(R_init, valid_pairs)

    T_BC = np.eye(4, dtype=np.float64)
    T_BC[:3, :3] = R_init
    T_BC[:3, 3] = t_init

    if not refine_lm:
        return T_BC

    # 2. LM Non-linear Refinement
    q_init = R.from_matrix(R_init).as_quat()
    q_init = q_init / la.norm(q_init)
    params0 = np.concatenate((q_init, t_init))

    def residual_func(params: np.ndarray) -> np.ndarray:
        q = params[:4] / la.norm(params[:4])
        t = params[4:7]
        R_mat = R.from_quat(q).as_matrix()

        T_curr = np.eye(4, dtype=np.float64)
        T_curr[:3, :3] = R_mat
        T_curr[:3, 3] = t

        res_blocks = []
        for T_BF, T_CO in zip(T_BF_list, T_CO_list):
            # Constraint: T_BF @ T_FT = T_BC @ T_CO
            # Residual: T_BF - T_BC @ T_CO @ T_FT^(-1)
            T_pred = T_curr @ T_CO @ T_FT_inv
            diff = T_BF[:3, :4] - T_pred[:3, :4]
            res_blocks.append(diff.flatten())
        return np.concatenate(res_blocks)

    opt_res = least_squares(
        residual_func,
        params0,
        method="lm",
        ftol=1e-15,
        xtol=1e-15,
        gtol=1e-15,
        max_nfev=10000,
    )

    q_opt = opt_res.x[:4] / la.norm(opt_res.x[:4])
    t_opt = opt_res.x[4:7]

    T_BC_refined = np.eye(4, dtype=np.float64)
    T_BC_refined[:3, :3] = R.from_quat(q_opt).as_matrix()
    T_BC_refined[:3, 3] = t_opt
    return T_BC_refined


def knowles_hand_eye_calibration_with_outlier_rejection(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
    T_FT: Optional[np.ndarray] = None,
    max_iterations: int = 10,
    min_poses: int = 8,
    percentile_initial: float = 85.0,
    percentile_later: float = 90.0,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Perform Knowles hand-eye calibration with iterative percentile-based outlier rejection.

    Args:
        T_BF_list: Initial list of flange poses (4x4).
        T_CO_list: Initial list of object poses (4x4).
        T_FT: Optional tool pose (4x4).
        max_iterations: Maximum pruning iterations.
        min_poses: Minimum remaining poses threshold to prevent over-pruning.
        percentile_initial: Outlier percentile cutoff for first 3 iterations.
        percentile_later: Outlier percentile cutoff for subsequent iterations.

    Returns:
        (final_T_BC, history, removed_records)
    """
    if len(T_BF_list) != len(T_CO_list):
        raise ValueError("T_BF_list and T_CO_list must have the same length")
    if len(T_BF_list) < min_poses:
        raise ValueError(f"Initial pose count ({len(T_BF_list)}) is below min_poses ({min_poses})")

    indexed_BF = list(enumerate(T_BF_list))
    indexed_CO = list(enumerate(T_CO_list))

    history: List[Dict[str, Any]] = []
    removed_records: List[Dict[str, Any]] = []

    for iteration in range(max_iterations):
        curr_BF = [item[1] for item in indexed_BF]
        curr_CO = [item[1] for item in indexed_CO]

        T_BC = knowles_hand_eye_calibration(curr_BF, curr_CO, T_FT=T_FT, refine_lm=True)
        mean_err, std_err, errors = evaluate_hand_eye_consistency(
            T_BC, curr_BF, curr_CO, T_FT=T_FT
        )

        error_values = np.array([e["error"] for e in errors], dtype=np.float64)
        pct_threshold = percentile_initial if iteration < 3 else percentile_later
        cutoff_val = float(np.percentile(error_values, pct_threshold))

        # Identify outliers in current set
        local_outlier_indices = [
            e["index"] for e in errors if e["error"] > cutoff_val
        ]

        orig_outlier_indices = [indexed_BF[idx][0] for idx in local_outlier_indices]

        history.append(
            {
                "iteration": iteration + 1,
                "num_poses": len(curr_BF),
                "mean_error": mean_err,
                "std_error": std_err,
                "outliers": orig_outlier_indices,
            }
        )

        if not local_outlier_indices or (len(curr_BF) - len(local_outlier_indices)) < min_poses:
            break

        for loc_idx, orig_idx in zip(local_outlier_indices, orig_outlier_indices):
            removed_records.append(
                {
                    "original_index": orig_idx,
                    "error": errors[loc_idx]["error"],
                    "iteration": iteration + 1,
                }
            )

        indexed_BF = [item for i, item in enumerate(indexed_BF) if i not in local_outlier_indices]
        indexed_CO = [item for i, item in enumerate(indexed_CO) if i not in local_outlier_indices]

    final_BF = [item[1] for item in indexed_BF]
    final_CO = [item[1] for item in indexed_CO]
    final_T_BC = knowles_hand_eye_calibration(final_BF, final_CO, T_FT=T_FT, refine_lm=True)

    return final_T_BC, history, removed_records
