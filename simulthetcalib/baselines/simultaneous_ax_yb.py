"""
Representative simultaneous AX = YB calibration baselines from the literature:

1. Zhuang et al. (1994):
   H. Zhuang, Z. S. Roth, and R. Sudhakar, "Simultaneous robot/world and
   tool/flange calibration by solving homogeneous transformation equations
   of the form AX = YB," IEEE Transactions on Robotics and Automation,
   vol. 10, no. 4, pp. 549-554, 1994.
   - Solves R_A @ R_X = R_Y @ R_B simultaneously for (R_X, R_Y) via unit
     quaternions and SVD, then solves R_A @ t_X - t_Y = R_Y @ t_B - t_A
     via linear least squares.

2. Li et al. (2010):
   A. Li, L. Wang, and D. Wu, "Simultaneous robot-world and hand-eye
   calibration using dual-quaternions and Kronecker product," International
   Journal of Physical Sciences, vol. 5, no. 10, pp. 1530-1536, 2010.
   - Formulates the AX = YB system via Kronecker products, projects the
     estimated rotation blocks onto SO(3) using SVD, and solves for the
     coupled translations by linear least squares.

In the eye-to-hand grasping loop:
    T_BF[i] @ T_FT = T_BC @ T_CO[i]
we have A_i = T_BF[i], B_i = T_CO[i], X = T_FT, and Y = T_BC.
"""

from typing import List, Tuple

import numpy as np
import numpy.linalg as la
from scipy.spatial.transform import Rotation


def _rot_to_quat_wxyz(R_mat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to scalar-first unit quaternion [w, x, y, z]."""
    xyzw = Rotation.from_matrix(R_mat).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert a scalar-first unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    q_norm = q / la.norm(q)
    xyzw = np.array([q_norm[1], q_norm[2], q_norm[3], q_norm[0]], dtype=np.float64)
    return Rotation.from_quat(xyzw).as_matrix()


def _quat_left_matrix(q: np.ndarray) -> np.ndarray:
    """4x4 matrix L(q) such that L(q) @ p = q * p for scalar-first quaternions."""
    w, x, y, z = q
    return np.array(
        [
            [w, -x, -y, -z],
            [x, w, -z, y],
            [y, z, w, -x],
            [z, -y, x, w],
        ],
        dtype=np.float64,
    )


def _quat_right_matrix(q: np.ndarray) -> np.ndarray:
    """4x4 matrix R(q) such that R(q) @ p = p * q for scalar-first quaternions."""
    w, x, y, z = q
    return np.array(
        [
            [w, -x, -y, -z],
            [x, w, z, -y],
            [y, -z, w, x],
            [z, y, -x, w],
        ],
        dtype=np.float64,
    )


def _project_so3(R_tilde: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) via SVD polar decomposition."""
    U, _, Vt = la.svd(R_tilde)
    S = np.eye(3)
    if la.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def _solve_translations_least_squares(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
    R_FT: np.ndarray,
    R_BC: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve R_BF[i] @ t_FT - t_BC = R_BC @ t_CO[i] - t_BF[i] for (t_FT, t_BC)."""
    J_blocks = []
    b_blocks = []
    for T_BF, T_CO in zip(T_BF_list, T_CO_list):
        R_BF, t_BF = T_BF[:3, :3], T_BF[:3, 3]
        t_CO = T_CO[:3, 3]
        J_blocks.append(np.hstack([R_BF, -np.eye(3)]))
        b_blocks.append(R_BC @ t_CO - t_BF)

    J = np.vstack(J_blocks)
    b = np.concatenate(b_blocks)
    sol, _, _, _ = la.lstsq(J, b, rcond=None)
    t_FT = sol[:3]
    t_BC = sol[3:6]
    return t_FT, t_BC


def zhuang_simultaneous_calibration(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Simultaneous hand-eye (T_BC) and tool (T_FT) calibration via Zhuang et al. (1994).

    Solves T_BF[i] @ T_FT = T_BC @ T_CO[i] in two stages:
      1. Quaternion linear homogeneous system for rotations (R_FT, R_BC).
      2. Linear least squares for translations (t_FT, t_BC).

    Args:
        T_BF_list: List of N flange poses in base frame (4x4).
        T_CO_list: List of N object poses in camera frame (4x4).

    Returns:
        (T_BC, T_FT): Tuple of 4x4 calibrated homogeneous transformations.
    """
    if len(T_BF_list) != len(T_CO_list) or len(T_BF_list) < 3:
        raise ValueError("At least 3 pose pairs of matching length are required.")

    q_A_list = [_rot_to_quat_wxyz(T[:3, :3]) for T in T_BF_list]
    q_B_list = [_rot_to_quat_wxyz(T[:3, :3]) for T in T_CO_list]

    # Enforce quaternion sign consistency across poses relative to pose 0:
    # Since <q_A0 * q_X, q_Ak * q_X> = q_A0^T q_Ak and
    # <q_Y * q_B0, q_Y * q_Bk> = q_B0^T q_Bk, their inner products must share the same sign.
    q_A0 = q_A_list[0]
    q_B0 = q_B_list[0]
    for k in range(1, len(q_A_list)):
        dot_A = float(np.dot(q_A0, q_A_list[k]))
        dot_B = float(np.dot(q_B0, q_B_list[k]))
        if dot_A * dot_B < 0:
            q_B_list[k] = -q_B_list[k]

    # Build 4N x 8 quaternion constraint matrix: L(q_A[k]) q_X - R(q_B[k]) q_Y = 0
    K_blocks = []
    for q_A, q_B in zip(q_A_list, q_B_list):
        K_blocks.append(np.hstack([_quat_left_matrix(q_A), -_quat_right_matrix(q_B)]))
    K = np.vstack(K_blocks)

    _, _, Vt = la.svd(K)
    v = Vt[-1, :]
    q_X = v[:4]
    q_Y = v[4:8]
    if la.norm(q_X) < 1e-12 or la.norm(q_Y) < 1e-12:
        raise FloatingPointError("Degenerate quaternion solution in Zhuang calibration.")

    R_FT = _quat_wxyz_to_rot(q_X)
    R_BC = _quat_wxyz_to_rot(q_Y)

    t_FT, t_BC = _solve_translations_least_squares(T_BF_list, T_CO_list, R_FT, R_BC)

    T_BC = np.eye(4)
    T_BC[:3, :3] = R_BC
    T_BC[:3, 3] = t_BC

    T_FT = np.eye(4)
    T_FT[:3, :3] = R_FT
    T_FT[:3, 3] = t_FT

    return T_BC, T_FT


def li_simultaneous_calibration(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Simultaneous hand-eye (T_BC) and tool (T_FT) calibration via Li et al. (2010).

    Uses the coupled 12N x 24 Kronecker-product linear formulation of AX = YB
    (Section 2.2 of Li et al., 2010):
      1. Simultaneously solves the coupled rotation and translation linear system:
         [ I_3 x R_BF[i],  -R_CO[i]^T x I_3,   0_{9x3},  0_{9x3} ] [vec(R_FT)]   [   0_9   ]
         [    0_{3x9},     -t_CO[i]^T x I_3,   R_BF[i],   -I_3   ] [vec(R_BC)] = [ -t_BF[i] ]
                                                                   [  t_FT   ]
                                                                   [  t_BC   ]
         via linear least squares.
      2. Projects the unconstrained 3x3 rotation estimates R_FT and R_BC onto SO(3)
         using SVD orthogonalization (without nonlinear SE(3) manifold refinement).

    Args:
        T_BF_list: List of N flange poses in base frame (4x4).
        T_CO_list: List of N object poses in camera frame (4x4).

    Returns:
        (T_BC, T_FT): Tuple of 4x4 calibrated homogeneous transformations.
    """
    if len(T_BF_list) != len(T_CO_list) or len(T_BF_list) < 3:
        raise ValueError("At least 3 pose pairs of matching length are required.")

    # Build coupled 12N x 24 Kronecker linear system A x = b
    # x = [vec(R_FT) (9), vec(R_BC) (9), t_FT (3), t_BC (3)]^T
    I3 = np.eye(3)
    Z93 = np.zeros((9, 3))
    Z39 = np.zeros((3, 9))

    A_blocks = []
    b_blocks = []
    for T_BF, T_CO in zip(T_BF_list, T_CO_list):
        R_BF = T_BF[:3, :3]
        t_BF = T_BF[:3, 3]
        R_CO = T_CO[:3, :3]
        t_CO = T_CO[:3, 3]

        rot_row = np.hstack([np.kron(I3, R_BF), -np.kron(R_CO.T, I3), Z93, Z93])
        trans_row = np.hstack([Z39, -np.kron(t_CO.reshape(1, 3), I3), R_BF, -I3])

        A_blocks.append(rot_row)
        A_blocks.append(trans_row)
        b_blocks.append(np.zeros(9))
        b_blocks.append(-t_BF)

    A = np.vstack(A_blocks)
    b = np.concatenate(b_blocks)
    sol, _, _, _ = la.lstsq(A, b, rcond=None)
    R_FT_raw = sol[:9].reshape((3, 3), order="F")
    R_BC_raw = sol[9:18].reshape((3, 3), order="F")
    t_FT = sol[18:21]
    t_BC = sol[21:24]

    R_FT = _project_so3(R_FT_raw)
    R_BC = _project_so3(R_BC_raw)

    T_BC = np.eye(4)
    T_BC[:3, :3] = R_BC
    T_BC[:3, 3] = t_BC

    T_FT = np.eye(4)
    T_FT[:3, :3] = R_FT
    T_FT[:3, 3] = t_FT

    return T_BC, T_FT

