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


def get_cubic_symmetry_group() -> List[np.ndarray]:
    """Return the 24 proper rotation matrices of the cubic symmetry group in SO(3).

    The identity matrix is guaranteed to be the first element (index 0).
    """
    import itertools

    rotations: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for row_idx, col_idx in enumerate(perm):
                mat[row_idx, col_idx] = signs[row_idx]
            if round(float(la.det(mat))) == 1 and not np.allclose(mat, np.eye(3)):
                rotations.append(mat)
    return rotations


def rectify_cubic_symmetry(
    T_BF_list: List[np.ndarray],
    T_CO_list: List[np.ndarray],
) -> Tuple[List[np.ndarray], List[int], List[float]]:
    """Resolve discrete cubic rotational symmetry flips in object pose observations.

    For a symmetric cubic calibration object, 3D surface matching can return
    ``R_CO_obs[i] = R_CO_true[i] @ S_i`` where ``S_i`` belongs to the 24-element
    proper cubic rotation group ``G_cube subset SO(3)``. Because the kinematic
    loop ``R_BF[i] @ R_FT = R_BC @ R_CO[i]`` implies that the relative rotations
    ``R_BF[j]^T @ R_BF[i]`` and ``R_CO[j]^T @ R_CO[i]`` are related by a
    similarity transform, they share identical geodesic rotation angles
    independently of the unknown calibration matrices ``(R_BC, R_FT)``.

    For each pose ``i``, this function selects the unique ``S in G_cube`` that
    minimizes the mean pairwise relative rotation angle discrepancy:
        ``mean_{j != i} |theta(R_BF[j]^T @ R_BF[i]) - theta(R_CO[j]^T @ R_CO[i] @ S)|``.

    Args:
        T_BF_list: List of N robot flange poses in base frame (4x4).
        T_CO_list: List of N observed object poses in camera frame (4x4).

    Returns:
        Tuple of:
          - T_CO_rectified: List of N symmetry-rectified 4x4 object poses.
          - modified_indices: 0-based indices where a non-identity symmetry
            element ``S_i != I_3`` was selected.
          - min_mean_discrepancy_deg: Per-pose mean pairwise angle discrepancy
            (in degrees) after rectification.
    """
    n_poses = len(T_BF_list)
    if n_poses != len(T_CO_list) or n_poses < 3:
        raise ValueError("At least 3 pose pairs of matching length are required.")

    cubic_group = get_cubic_symmetry_group()

    # Precompute pairwise relative flange rotation angles theta(R_BF[j]^T @ R_BF[i])
    rel_angle_bf = np.zeros((n_poses, n_poses), dtype=np.float64)
    for i in range(n_poses):
        R_BF_i = T_BF_list[i][:3, :3]
        for j in range(i + 1, n_poses):
            R_BF_j = T_BF_list[j][:3, :3]
            ang = compute_rotation_error(
                np.block([[R_BF_j, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]]),
                np.block([[R_BF_i, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]]),
            )
            rel_angle_bf[i, j] = ang
            rel_angle_bf[j, i] = ang

    T_CO_rectified: List[np.ndarray] = []
    modified_indices: List[int] = []
    min_mean_discrepancy_deg: List[float] = []

    for i in range(n_poses):
        R_CO_i = T_CO_list[i][:3, :3]
        best_idx = 0
        best_score = float("inf")
        for s_idx, S_mat in enumerate(cubic_group):
            R_cand = R_CO_i @ S_mat
            diffs = []
            for j in range(n_poses):
                if j == i:
                    continue
                R_CO_j = T_CO_list[j][:3, :3]
                R_rel = R_CO_j.T @ R_cand
                cos_val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
                ang_co = float(np.degrees(np.arccos(cos_val)))
                diffs.append(abs(rel_angle_bf[i, j] - ang_co))
            score = float(np.mean(diffs))
            if score < best_score - 1e-9:
                best_score = score
                best_idx = s_idx

        T_new = np.array(T_CO_list[i], dtype=np.float64, copy=True)
        T_new[:3, :3] = R_CO_i @ cubic_group[best_idx]
        T_CO_rectified.append(T_new)
        if best_idx != 0:
            modified_indices.append(i)

    for i in range(n_poses):
        R_CO_i = T_CO_rectified[i][:3, :3]
        diffs = []
        for j in range(n_poses):
            if j == i:
                continue
            R_CO_j = T_CO_rectified[j][:3, :3]
            R_rel = R_CO_j.T @ R_CO_i
            cos_val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
            ang_co = float(np.degrees(np.arccos(cos_val)))
            diffs.append(abs(rel_angle_bf[i, j] - ang_co))
        min_mean_discrepancy_deg.append(float(np.mean(diffs)))

    return T_CO_rectified, modified_indices, min_mean_discrepancy_deg

