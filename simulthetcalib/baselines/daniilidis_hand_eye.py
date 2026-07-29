"""
Daniilidis dual-quaternion hand-eye calibration (AX = XB).

Implements the method from:
    K. Daniilidis, "Hand-Eye Calibration Using Dual Quaternions,"
    International Journal of Robotics Research, vol. 18, no. 3, pp. 286-298, 1999.

This is the baseline method used for comparison in the paper. It solves the
classical AX = XB hand-eye calibration problem using dual quaternion
representation and SVD decomposition.

Note:
    This method only calibrates the hand-eye transformation (T_BC).
    The tool coordinate system (T_FT) must be calibrated separately.
"""

from typing import List

import numpy as np
import numpy.linalg as la
from scipy import linalg
import sympy

from simulthetcalib.utils import get_pairwise_combinations, skew_symmetric


# ============================================================================
# Dual Quaternion Utilities (self-contained, no external dependency)
# ============================================================================


def _rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion [w, x, y, z].

    Uses Shepperd's method for numerical stability.

    Args:
        R: 3x3 rotation matrix.

    Returns:
        4-element quaternion [w, x, y, z].
    """
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z])
    q = q / la.norm(q)
    # Similar A/B relative rotations must use the same branch of the
    # quaternion double cover. Opposite signs corrupt the linear constraints.
    if q[0] < 0:
        q = -q
    return q


def _quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _SE3_to_dual_quaternion(T: np.ndarray):
    """Convert a 4x4 SE(3) matrix to dual quaternion representation.

    A dual quaternion has the form: q_hat = q_r + epsilon * q_d
    where q_r is the rotation quaternion and q_d encodes the translation.

    Returns:
        Tuple of (q_r, q_d) where q_r is [w,x,y,z] and q_d is [w,x,y,z].
    """
    R = T[:3, :3]
    t = T[:3, 3]

    q_r = _rotation_matrix_to_quaternion(R)

    # q_d = 0.5 * t_quat * q_r, where t_quat = [0, tx, ty, tz]
    t_quat = np.array([0.0, t[0], t[1], t[2]])
    q_d = 0.5 * _quaternion_multiply(t_quat, q_r)

    return q_r, q_d


def _dual_quaternion_to_SE3(q_r: np.ndarray, q_d: np.ndarray) -> np.ndarray:
    """Convert dual quaternion representation to 4x4 SE(3) matrix.

    Args:
        q_r: Real part quaternion [w, x, y, z].
        q_d: Dual part quaternion [w, x, y, z].

    Returns:
        4x4 homogeneous transformation matrix.
    """
    R = _quaternion_to_rotation_matrix(q_r)

    # t_quat = 2 * q_d * conj(q_r)
    q_r_conj = np.array([q_r[0], -q_r[1], -q_r[2], -q_r[3]])
    t_quat = 2.0 * _quaternion_multiply(q_d, q_r_conj)
    t = t_quat[1:4]

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


# ============================================================================
# Main Calibration Function
# ============================================================================


def daniilidis_hand_eye_calibration(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
) -> np.ndarray:
    """Solve hand-eye calibration AX = XB using Daniilidis dual quaternion method.

    Given N pairs of (T_BF, T_CO), the relative motions A and B are computed:
        A_ij = T_BF_j @ inv(T_BF_i)  (robot motion)
        B_ij = T_CO_j @ inv(T_CO_i)  (camera-observed motion)

    The method constructs a linear system using dual quaternion representations
    and solves via SVD decomposition.

    Args:
        T_BF_list: List of N end-effector poses (4x4).
        T_CO_list: List of N object poses in camera frame (4x4).

    Returns:
        T_BC: 4x4 hand-eye transformation matrix.

    Reference:
        Daniilidis, K. (1999). Hand-Eye Calibration Using Dual Quaternions.
        IJRR, 18(3), 286-298.
    """
    assert len(T_BF_list) == len(T_CO_list), "Input lists must have equal length"
    assert len(T_BF_list) >= 3, "At least 3 poses required for hand-eye calibration"

    # Build the constraint matrix from all pairwise combinations
    S_blocks = []

    for (T_BF_i, T_BF_j), (T_CO_i, T_CO_j) in zip(
        get_pairwise_combinations(T_BF_list),
        get_pairwise_combinations(T_CO_list),
    ):
        # Relative motions
        A = T_BF_j @ la.inv(T_BF_i)
        B = T_CO_j @ la.inv(T_CO_i)

        # Convert to dual quaternions
        a_r, a_d = _SE3_to_dual_quaternion(A)
        b_r, b_d = _SE3_to_dual_quaternion(B)

        # Build constraint rows (Daniilidis Eq. 31)
        a_minus_b = a_r[1:4] - b_r[1:4]  # vector part difference (real)
        a_plus_b_ss = skew_symmetric(a_r[1:4] + b_r[1:4])  # skew-symmetric of sum
        ad_minus_bd = a_d[1:4] - b_d[1:4]  # vector part difference (dual)
        ad_plus_bd_ss = skew_symmetric(a_d[1:4] + b_d[1:4])

        S_top = np.concatenate(
            [a_minus_b.reshape(3, 1), a_plus_b_ss, np.zeros((3, 1)), np.zeros((3, 3))],
            axis=1,
        )

        S_bottom = np.concatenate(
            [
                ad_minus_bd.reshape(3, 1),
                ad_plus_bd_ss,
                a_minus_b.reshape(3, 1),
                a_plus_b_ss,
            ],
            axis=1,
        )

        S_i = np.vstack([S_top, S_bottom])
        S_blocks.append(S_i)

    S = np.vstack(S_blocks)

    # SVD decomposition
    U, sigma, Vh = linalg.svd(S)

    # The solution lies in the null space (last two rows of Vh)
    u1 = Vh[6, :4]
    v1 = Vh[6, 4:8]
    u2 = Vh[7, :4]
    v2 = Vh[7, 4:8]

    # Solve for the correct linear combination using the constraint
    # u1^T v1 s^2 + (u1^T v2 + u2^T v1) s + u2^T v2 = 0
    s = sympy.Symbol("s")
    s_solutions = sympy.solve(
        s**2 * float(u1.dot(v1))
        + s * float(u1.dot(v2) + u2.dot(v1))
        + float(u2.dot(v2)),
        s,
    )

    # Pick the solution that maximizes the denominator (better conditioning)
    trinomials = []
    for s_val in s_solutions:
        tri = (
            float(s_val) ** 2 * u1.dot(u1) + 2 * float(s_val) * u1.dot(u2) + u2.dot(u2)
        )
        trinomials.append(tri)

    best_idx = int(np.argmax(trinomials))
    best_s = float(s_solutions[best_idx])
    best_tri = trinomials[best_idx]

    # Solve for lambda_2
    l2 = sympy.Symbol("l2")
    l2_solutions = sympy.solve(l2**2 * best_tri - 1, l2)
    l2_val = float(l2_solutions[0])
    l1_val = best_s * l2_val

    # Reconstruct dual quaternion
    q_r = l1_val * u1 + l2_val * u2
    q_d = l1_val * v1 + l2_val * v2

    # Convert to SE(3)
    T_BC = _dual_quaternion_to_SE3(q_r, q_d)

    return T_BC
