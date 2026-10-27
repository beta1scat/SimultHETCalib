"""Simultaneous hand-eye and tool calibration with SE(3) refinement."""

from dataclasses import dataclass
import time
from typing import List, Optional

import numpy as np
import numpy.linalg as la
import scipy.optimize
from scipy.linalg import expm


DEFAULT_CHARACTERISTIC_LENGTH_MM: float = 1.0


@dataclass
class CalibrationResult:
    """Result of simultaneous hand-eye and tool calibration."""

    T_BC: np.ndarray
    T_FT: np.ndarray
    residual: float
    success: bool
    message: str
    rank: int = 0
    condition_number: float = float("inf")
    characteristic_length: float = DEFAULT_CHARACTERISTIC_LENGTH_MM
    init_time_ms: float = 0.0
    refine_time_ms: float = 0.0
    total_time_ms: float = 0.0


def simultaneous_calibration(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
    T_BC_init: Optional[np.ndarray] = None,
    T_FT_init: Optional[np.ndarray] = None,
    ftol: float = 1e-15,
    xtol: float = 1e-15,
    gtol: float = 1e-15,
    characteristic_length: float = DEFAULT_CHARACTERISTIC_LENGTH_MM,
) -> CalibrationResult:
    """Estimate ``T_FT`` and ``T_BC`` from ``T_BF @ T_FT = T_BC @ T_CO``.

    The original 24-parameter matrix correction is retained only as an
    algebraic initialization. Its two rotation blocks are projected onto
    SO(3), after which 12 tangent-space parameters minimize the
    chordal loop-closure objective on SE(3). Every transform evaluated during
    the final refinement is therefore a valid rigid transformation.

    Args:
        T_BF_list: Robot flange poses in the base frame.
        T_CO_list: Object poses in the camera frame.
        T_BC_init: Initial camera-to-base transform. Defaults to identity.
        T_FT_init: Initial flange-to-tool transform. Defaults to identity.
        ftol: Function tolerance for both least-squares stages.
        xtol: Variable tolerance for both least-squares stages.
        gtol: Gradient tolerance for both least-squares stages.
        characteristic_length: Characteristic length scale ``L_char`` (in mm)
            used to weight translational residuals relative to rotational
            Frobenius residuals during SE(3) refinement. Defaults to 1.0 mm,
            the empirical unit scale adopted under millimeter coordinates.

    Returns:
        Calibrated transforms and the status of the two-stage optimization.

    Raises:
        ValueError: If the pose lists differ in length, contain fewer than
            three pose pairs, or if ``characteristic_length <= 0``.
    """
    if len(T_BF_list) != len(T_CO_list):
        raise ValueError(
            "T_BF_list and T_CO_list must have the same length, "
            f"got {len(T_BF_list)} and {len(T_CO_list)}"
        )
    if len(T_BF_list) < 3:
        raise ValueError("At least 3 calibration poses are required")
    if characteristic_length <= 0 or not np.isfinite(characteristic_length):
        raise ValueError(
            f"characteristic_length must be a finite positive number, got {characteristic_length}"
        )

    t_start = time.perf_counter()
    T_BC_initial = np.eye(4) if T_BC_init is None else np.array(T_BC_init, dtype=float, copy=True)
    T_FT_initial = np.eye(4) if T_FT_init is None else np.array(T_FT_init, dtype=float, copy=True)

    M_blocks = []
    C_blocks = []
    for T_BF, T_CO in zip(T_BF_list, T_CO_list):
        M_blocks.append(_build_coefficient_matrix(T_BF, T_CO))
        C_blocks.append(_build_error_vector(T_BF, T_CO, T_FT_initial, T_BC_initial))

    M = np.vstack(M_blocks)
    C = np.concatenate(C_blocks)
    rank, condition_number = _matrix_diagnostics(M)
    algebraic = scipy.optimize.least_squares(
        _residual_function,
        np.zeros(24),
        method="dogbox",
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        args=(M, C, T_FT_initial, T_BC_initial),
    )

    E_FT, E_BC = _unpack_corrections(algebraic.x)
    T_FT_projected = _project_se3(T_FT_initial - E_FT)
    T_BC_projected = _project_se3(T_BC_initial - E_BC)
    t_after_init = time.perf_counter()

    refinement = scipy.optimize.least_squares(
        _se3_refinement_residual,
        np.zeros(12),
        method="trf",
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        args=(
            T_BF_list,
            T_CO_list,
            T_FT_projected,
            T_BC_projected,
            float(characteristic_length),
        ),
    )

    T_FT_cal = T_FT_projected @ _se3_exp(refinement.x[:6])
    T_BC_cal = _se3_exp(refinement.x[6:]) @ T_BC_projected
    t_end = time.perf_counter()

    init_time_ms = (t_after_init - t_start) * 1000.0
    refine_time_ms = (t_end - t_after_init) * 1000.0
    total_time_ms = (t_end - t_start) * 1000.0

    success = bool(algebraic.success and refinement.success)
    message = (
        f"Algebraic initialization (rank {rank}/{M.shape[1]}, "
        f"condition {condition_number:.6g}): {algebraic.message}; "
        f"SE(3) refinement (L_char={characteristic_length:g} mm): {refinement.message}"
    )

    return CalibrationResult(
        T_BC=T_BC_cal,
        T_FT=T_FT_cal,
        residual=float(la.norm(refinement.fun)),
        success=success,
        message=message,
        rank=rank,
        condition_number=condition_number,
        characteristic_length=float(characteristic_length),
        init_time_ms=init_time_ms,
        refine_time_ms=refine_time_ms,
        total_time_ms=total_time_ms,
    )


def _build_coefficient_matrix(T_BF: np.ndarray, T_CO: np.ndarray) -> np.ndarray:
    """Build the 12x24 algebraic coefficient matrix for one pose pair."""
    rows = []
    for row_index in range(3):
        for column_index in range(4):
            row = np.zeros(24)
            row[column_index * 3 : column_index * 3 + 3] = T_BF[row_index, :3]
            row[12 + row_index * 4 : 12 + row_index * 4 + 4] = -T_CO[:, column_index]
            rows.append(row)
    return np.asarray(rows)


def _matrix_diagnostics(matrix: np.ndarray) -> tuple[int, float]:
    """Return numerical column rank and 2-norm condition number."""
    try:
        singular_values = la.svd(matrix, compute_uv=False)
    except la.LinAlgError:
        return 0, float("inf")
    if singular_values.size == 0 or not np.all(np.isfinite(singular_values)):
        return 0, float("inf")

    largest = float(singular_values[0])
    tolerance = np.finfo(singular_values.dtype).eps * max(matrix.shape) * largest
    rank = int(np.count_nonzero(singular_values > tolerance))
    if rank < matrix.shape[1] or singular_values[-1] <= tolerance:
        return rank, float("inf")
    return rank, largest / float(singular_values[-1])


def _build_error_vector(
    T_BF: np.ndarray,
    T_CO: np.ndarray,
    T_FT_init: Optional[np.ndarray] = None,
    T_BC_init: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build the initial loop-closure discrepancy for one pose pair.

    With identity initial estimates this reduces to the first three rows of
    ``T_BF - T_CO``, matching the original implementation.
    """
    T_FT_initial = np.eye(4) if T_FT_init is None else T_FT_init
    T_BC_initial = np.eye(4) if T_BC_init is None else T_BC_init
    discrepancy = T_BF @ T_FT_initial - T_BC_initial @ T_CO
    return discrepancy[:3, :].flatten()


def _residual_function(
    x: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
    T_FT_init: np.ndarray,
    T_BC_init: np.ndarray,
) -> list:
    """Evaluate the original algebraic initialization residuals."""
    residuals = list(M @ x - C)

    for column_start in range(0, 9, 3):
        column_index = column_start // 3
        corrected_column = T_FT_init[:3, column_index] - x[column_start : column_start + 3]
        residuals.append(float(corrected_column @ corrected_column - 1.0))

    for column_index in range(3):
        correction = np.array([
            x[12 + column_index],
            x[16 + column_index],
            x[20 + column_index],
        ])
        corrected_column = T_BC_init[:3, column_index] - correction
        residuals.append(float(corrected_column @ corrected_column - 1.0))

    return residuals


def _unpack_corrections(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover the two 4x4 auxiliary correction matrices."""
    E_FT = np.zeros((4, 4))
    E_FT[:3, 0] = x[0:3]
    E_FT[:3, 1] = x[3:6]
    E_FT[:3, 2] = x[6:9]
    E_FT[:3, 3] = x[9:12]

    E_BC = np.zeros((4, 4))
    E_BC[0, :] = x[12:16]
    E_BC[1, :] = x[16:20]
    E_BC[2, :] = x[20:24]
    return E_FT, E_BC


def _project_so3(R_tilde: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation."""
    U, _, Vt = la.svd(R_tilde)
    correction = np.eye(3)
    correction[2, 2] = la.det(U @ Vt)
    return U @ correction @ Vt


def _project_se3(T_tilde: np.ndarray) -> np.ndarray:
    """Project a matrix onto SE(3), retaining its translation."""
    T = np.eye(4)
    T[:3, :3] = _project_so3(T_tilde[:3, :3])
    T[:3, 3] = T_tilde[:3, 3]
    return T


def _skew(vector: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -vector[2], vector[1]],
        [vector[2], 0.0, -vector[0]],
        [-vector[1], vector[0], 0.0],
    ])


def _se3_exp(xi: np.ndarray) -> np.ndarray:
    """Map ``xi=[rho, phi]`` from se(3) to SE(3)."""
    xi_hat = np.zeros((4, 4))
    xi_hat[:3, :3] = _skew(xi[3:6])
    xi_hat[:3, 3] = xi[:3]
    T = expm(xi_hat)
    T[3, :] = [0.0, 0.0, 0.0, 1.0]
    return T


def _se3_refinement_residual(
    z: np.ndarray,
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
    T_FT_projected: np.ndarray,
    T_BC_projected: np.ndarray,
    characteristic_length: float = DEFAULT_CHARACTERISTIC_LENGTH_MM,
) -> np.ndarray:
    """Evaluate the characteristic-length-normalized chordal AX-YB residual on SE(3)."""
    T_FT = T_FT_projected @ _se3_exp(z[:6])
    T_BC = _se3_exp(z[6:]) @ T_BC_projected
    inv_scale = 1.0 / float(characteristic_length)
    blocks = []
    for T_BF, T_CO in zip(T_BF_list, T_CO_list):
        diff = (T_BF @ T_FT - T_BC @ T_CO)[:3, :]
        if inv_scale != 1.0:
            diff = diff.copy()
            diff[:, 3] *= inv_scale
        blocks.append(diff.flatten())
    return np.concatenate(blocks)

