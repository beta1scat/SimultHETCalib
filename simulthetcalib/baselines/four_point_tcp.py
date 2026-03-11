"""
Four-point TCP (Tool Center Point) calibration method.

This is the traditional method for calibrating the tool offset by bringing
the tool tip to the same fixed point in space from multiple orientations.

The method solves:
    (R_i - R_j) @ p_tool = t_j - t_i

where R_i, t_i are the rotation and translation of the i-th end-effector pose,
and p_tool is the unknown TCP offset.

This is used as the baseline TCP calibration method in the paper.
"""

from typing import List

import numpy as np
import numpy.linalg as la

from simulthetcalib.utils import euler_to_SE3


def four_point_tcp_calibration(
    T_BF_list: List[np.ndarray],
) -> np.ndarray:
    """Calibrate the Tool Center Point (TCP) using the four-point method.

    The robot brings the tool tip to a fixed point from N different
    orientations. The TCP offset is computed via least-squares fitting.

    Mathematical model:
        For consecutive pose pairs (i, i+1):
            (R_i - R_{i+1}) @ p_tool = t_{i+1} - t_i

    This is a linear system Ax = b solved by least squares.

    Note: This method only recovers the translation (TCP position).
    The tool orientation is assumed to be identity (aligned with flange).
    The returned T_FT has identity rotation.

    Args:
        T_BF_list: List of N end-effector poses (4x4 each), recorded while
                   the tool tip is at the same fixed point. Typically N >= 4.

    Returns:
        T_FT: 4x4 tool transformation (identity rotation + TCP translation).

    Reference:
        Standard four-point TCP calibration method [25] in the paper.
    """
    assert len(T_BF_list) >= 3, "At least 3 poses required for TCP calibration"

    A_blocks = []
    b_blocks = []

    for i in range(len(T_BF_list) - 1):
        R_i = T_BF_list[i][:3, :3]
        R_next = T_BF_list[i + 1][:3, :3]
        t_i = T_BF_list[i][:3, 3]
        t_next = T_BF_list[i + 1][:3, 3]

        A_blocks.append(R_i - R_next)
        b_blocks.append(t_next - t_i)

    A = np.vstack(A_blocks)
    b = np.concatenate(b_blocks)

    # Solve via least squares
    tcp, residuals, rank, sv = la.lstsq(A, b, rcond=None)

    # Build T_FT with identity rotation and computed TCP
    T_FT = euler_to_SE3(0, 0, 0, tcp[0], tcp[1], tcp[2])

    return T_FT
