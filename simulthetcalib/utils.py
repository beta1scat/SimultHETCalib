"""
Utility functions for coordinate transformations, noise generation,
synthetic data generation, and error metrics.

Notation Convention (following the paper):
    - T_BF: Flange Coordinate System (FCS) relative to Base Coordinate System (BCS)
    - T_FT: Tool Coordinate System (TCS) relative to FCS
    - T_BC: Camera Coordinate System (CCS) relative to BCS (hand-eye transformation)
    - T_CO: Object Coordinate System (OCS) relative to CCS
    - T_BT: Tool pose in BCS = T_BF @ T_FT
"""

import random
from dataclasses import dataclass
from math import cos, pi, sin
from typing import List, Optional, Tuple

import numpy as np
import numpy.linalg as la
from scipy.linalg import expm
from scipy.spatial.transform import Rotation


# ============================================================================
# Rigid Transformation Construction
# ============================================================================


def euler_to_SE3(
    alpha: float,
    beta: float,
    gamma: float,
    x: float,
    y: float,
    z: float,
) -> np.ndarray:
    """Construct a 4x4 homogeneous transformation matrix from Euler angles (degrees)
    and translation.

    The rotation is applied as Rz(gamma) @ Ry(beta) @ Rx(alpha) following the
    XYZ intrinsic convention. The final matrix is: Translation @ Rx @ Ry @ Rz.

    Args:
        alpha: Rotation around X-axis in degrees.
        beta:  Rotation around Y-axis in degrees.
        gamma: Rotation around Z-axis in degrees.
        x: Translation along X-axis (mm).
        y: Translation along Y-axis (mm).
        z: Translation along Z-axis (mm).

    Returns:
        T: 4x4 homogeneous transformation matrix in SE(3).
    """
    a = alpha * pi / 180.0
    b = beta * pi / 180.0
    g = gamma * pi / 180.0

    Rx = np.array(
        [[1, 0, 0, 0], [0, cos(a), -sin(a), 0], [0, sin(a), cos(a), 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    Ry = np.array(
        [[cos(b), 0, sin(b), 0], [0, 1, 0, 0], [-sin(b), 0, cos(b), 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    Rz = np.array(
        [[cos(g), -sin(g), 0, 0], [sin(g), cos(g), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    Trans = np.array(
        [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], dtype=np.float64
    )
    return Trans @ Rx @ Ry @ Rz


def translation_to_SE3(x: float, y: float, z: float) -> np.ndarray:
    """Construct a pure-translation SE(3) matrix (identity rotation).

    Args:
        x, y, z: Translation components (mm).

    Returns:
        4x4 homogeneous transformation matrix.
    """
    return euler_to_SE3(0.0, 0.0, 0.0, x, y, z)


# ============================================================================
# Noise Generation
# ============================================================================


def gaussian_noise_SE3(
    sigma_rot: float = 0.5,
    sigma_trans: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a right-multiplicative Lie-algebra Gaussian perturbation.

    Args:
        sigma_rot:   Standard deviation of rotation noise (degrees).
        sigma_trans: Standard deviation of translation noise (mm).
        rng: Optional NumPy random generator for deterministic sampling.

    Returns:
        4x4 noise transformation matrix.
    """
    if rng is None:
        rho = np.array([random.gauss(0.0, sigma_trans) for _ in range(3)])
        phi = np.array([random.gauss(0.0, sigma_rot) for _ in range(3)])
    else:
        rho = rng.normal(0.0, sigma_trans, size=3)
        phi = rng.normal(0.0, sigma_rot, size=3)
    xi = np.concatenate([rho, np.deg2rad(phi)])
    xi_hat = np.zeros((4, 4))
    xi_hat[:3, :3] = skew_symmetric(xi[3:])
    xi_hat[:3, 3] = xi[:3]
    return expm(xi_hat)


def uniform_noise_SE3(range_rot: float = 0.5, range_trans: float = 0.5) -> np.ndarray:
    """Generate a small random SE(3) perturbation with uniform-distributed
    rotation and translation noise.

    Args:
        range_rot:   Half-range of rotation noise (degrees). Noise in [-range_rot, range_rot].
        range_trans: Half-range of translation noise (mm). Noise in [-range_trans, range_trans].

    Returns:
        4x4 noise transformation matrix.
    """
    a = random.uniform(-range_rot, range_rot) * pi / 180.0
    b = random.uniform(-range_rot, range_rot) * pi / 180.0
    g = random.uniform(-range_rot, range_rot) * pi / 180.0

    Rx = np.array(
        [[1, 0, 0, 0], [0, cos(a), -sin(a), 0], [0, sin(a), cos(a), 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    Ry = np.array(
        [[cos(b), 0, sin(b), 0], [0, 1, 0, 0], [-sin(b), 0, cos(b), 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    Rz = np.array(
        [[cos(g), -sin(g), 0, 0], [sin(g), cos(g), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    Trans = np.array(
        [
            [1, 0, 0, random.uniform(-range_trans, range_trans)],
            [0, 1, 0, random.uniform(-range_trans, range_trans)],
            [0, 0, 1, random.uniform(-range_trans, range_trans)],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )
    return Trans @ Rx @ Ry @ Rz


# ============================================================================
# Synthetic Data Generation
# ============================================================================


@dataclass
class SyntheticData:
    """Container for synthetic calibration data.

    Attributes:
        T_BF_list: List of flange poses in base frame (from robot controller).
        T_CO_list: List of object poses in camera frame (from vision system).
        T_BC_gt:   Ground-truth hand-eye transformation.
        T_FT_gt:   Ground-truth tool coordinate system.
    """

    T_BF_list: List[np.ndarray]
    T_CO_list: List[np.ndarray]
    T_BC_gt: np.ndarray
    T_FT_gt: np.ndarray


def generate_synthetic_data(
    T_FT_gt: np.ndarray,
    T_BC_gt: np.ndarray,
    num_poses: int = 10,
    noise_type: str = "gaussian",
    noise_rot: float = 0.5,
    noise_trans: float = 0.5,
    seed: Optional[int] = None,
) -> SyntheticData:
    """Generate synthetic calibration data for simulation experiments.

    The kinematic chain is:
        T_BT = T_BF @ T_FT    (tool pose in base frame via robot)
        T_BT = T_BC @ T_CO    (tool pose in base frame via camera)

    Therefore: T_CO = inv(T_BC) @ T_BF @ T_FT

    Random end-effector poses T_BF are generated, then T_CO is computed via
    the kinematic chain. Gaussian or uniform noise is added to both T_BF and
    T_CO to simulate real-world measurement uncertainties.

    Args:
        T_FT_gt:     Ground-truth tool transformation (4x4).
        T_BC_gt:     Ground-truth hand-eye transformation (4x4).
        num_poses:   Number of calibration poses to generate.
        noise_type:  "gaussian" or "uniform".
        noise_rot:   Rotation noise level (degrees). Std dev for Gaussian, half-range for uniform.
        noise_trans: Translation noise level (mm). Std dev for Gaussian, half-range for uniform.
        seed:        Random seed for reproducibility.

    Returns:
        SyntheticData containing noisy T_BF_list, T_CO_list, and ground truths.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    noise_fn = gaussian_noise_SE3 if noise_type == "gaussian" else uniform_noise_SE3
    noise_rngs = np.random.SeedSequence(seed).spawn(2) if noise_type == "gaussian" else None
    robot_rng = np.random.default_rng(noise_rngs[0]) if noise_rngs is not None else None
    visual_rng = np.random.default_rng(noise_rngs[1]) if noise_rngs is not None else None

    T_BF_list = []
    T_CO_list = []

    for _ in range(num_poses):
        # Generate random end-effector pose
        T_BF_gt = euler_to_SE3(
            random.uniform(90.0, 180.0),
            random.uniform(0.0, 90.0),
            random.uniform(0.0, 90.0),
            random.uniform(0.0, 1000.0),
            random.uniform(0.0, 1000.0),
            random.uniform(0.0, 500.0),
        )
        # Compute tool pose in base frame
        T_BT_gt = T_BF_gt @ T_FT_gt
        # Compute object pose in camera frame
        T_CO_gt = la.inv(T_BC_gt) @ T_BT_gt

        # Add noise
        if noise_type == "gaussian":
            T_BF = T_BF_gt @ noise_fn(noise_rot, noise_trans, rng=robot_rng)
            T_CO = T_CO_gt @ noise_fn(noise_rot, noise_trans, rng=visual_rng)
        else:
            T_BF = T_BF_gt @ noise_fn(noise_rot, noise_trans)
            T_CO = T_CO_gt @ noise_fn(noise_rot, noise_trans)

        T_BF_list.append(T_BF)
        T_CO_list.append(T_CO)

    return SyntheticData(
        T_BF_list=T_BF_list,
        T_CO_list=T_CO_list,
        T_BC_gt=T_BC_gt,
        T_FT_gt=T_FT_gt,
    )


def generate_tool_calibration_poses(
    T_BT_gt: np.ndarray,
    T_FT_gt: np.ndarray,
    num_poses: int = 4,
    noise_type: str = "gaussian",
    noise_rot: float = 0.5,
    noise_trans: float = 0.5,
) -> List[np.ndarray]:
    """Generate end-effector poses for the four-point TCP calibration method.

    In this method, the tool tip is brought to the same fixed point from
    different orientations. The end-effector poses are recorded.

    Args:
        T_BT_gt:     Ground-truth tool pose in base frame.
        T_FT_gt:     Ground-truth tool offset.
        num_poses:   Number of poses (typically 4).
        noise_type:  "gaussian" or "uniform".
        noise_rot:   Rotation noise (degrees).
        noise_trans: Translation noise (mm).

    Returns:
        List of 4x4 end-effector poses T_BF.
    """
    noise_fn = gaussian_noise_SE3 if noise_type == "gaussian" else uniform_noise_SE3

    T_BF_list = []
    for _ in range(num_poses):
        # Random orientation around the fixed tool point
        T_rot = euler_to_SE3(
            random.uniform(0.0, 180.0),
            random.uniform(0.0, 180.0),
            random.uniform(0.0, 180.0),
            0,
            0,
            0,
        )
        T_BF = (
            T_BT_gt
            @ T_rot
            @ noise_fn(noise_rot, noise_trans)
            @ la.inv(T_FT_gt)
            @ noise_fn(noise_rot, noise_trans)
        )
        T_BF_list.append(T_BF)

    return T_BF_list


# ============================================================================
# Error Metrics
# ============================================================================


def compute_rotation_error(T1: np.ndarray, T2: np.ndarray) -> float:
    """Compute rotation error between two SE(3) matrices in degrees.

    Uses the axis-angle representation:
        theta = arccos((trace(R1^T @ R2) - 1) / 2)

    Args:
        T1: First 4x4 transformation matrix.
        T2: Second 4x4 transformation matrix.

    Returns:
        Rotation error in degrees.
    """
    R1 = Rotation.from_matrix(T1[:3, :3])
    R2 = Rotation.from_matrix(T2[:3, :3])
    return float(la.norm((R1.inv() * R2).as_rotvec(degrees=True)))


def compute_translation_error(T1: np.ndarray, T2: np.ndarray) -> float:
    """Compute translation error (Euclidean distance) between two SE(3) matrices.

    D = ||t1 - t2||_2

    Args:
        T1: First 4x4 transformation matrix.
        T2: Second 4x4 transformation matrix.

    Returns:
        Translation error in mm.
    """
    return float(la.norm(T1[:3, 3] - T2[:3, 3]))


def compute_grasp_error(
    T_BF: np.ndarray,
    T_FT: np.ndarray,
    T_BC: np.ndarray,
    T_CO: np.ndarray,
) -> Tuple[float, float]:
    """Compute rotation and translation loop-closure discrepancies.

    The two transforms are compared as rigid poses. Their matrix difference is
    not treated as a rigid transformation or as an independently measured
    physical grasping error.

    Args:
        T_BF: Flange pose in base frame (from robot).
        T_FT: Calibrated tool transformation.
        T_BC: Calibrated hand-eye transformation.
        T_CO: Object pose in camera frame (from vision).

    Returns:
        Tuple of (rotation_error_deg, translation_error_mm).
    """
    T_BT_robot = T_BF @ T_FT
    T_BT_camera = T_BC @ T_CO
    r_err = compute_rotation_error(T_BT_robot, T_BT_camera)
    t_err = compute_translation_error(T_BT_robot, T_BT_camera)
    return r_err, t_err


# ============================================================================
# Helper: Skew-symmetric matrix
# ============================================================================


def skew_symmetric(vec: np.ndarray) -> np.ndarray:
    """Compute the 3x3 skew-symmetric matrix of a 3D vector.

    Args:
        vec: 3D vector.

    Returns:
        3x3 skew-symmetric matrix.
    """
    return np.array([[0, -vec[2], vec[1]], [vec[2], 0, -vec[0]], [-vec[1], vec[0], 0]])


def get_pairwise_combinations(arr: list):
    """Generate all unique pairwise combinations from a list.

    Yields:
        Tuples of (arr[i], arr[j]) for all i < j.
    """
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            yield arr[i], arr[j]
