"""
Unit tests for simulthetcalib.utils module.
"""

import math
import numpy as np
import numpy.linalg as la
import pytest

from simulthetcalib.utils import (
    euler_to_SE3,
    translation_to_SE3,
    gaussian_noise_SE3,
    uniform_noise_SE3,
    generate_synthetic_data,
    generate_tool_calibration_poses,
    compute_rotation_error,
    compute_translation_error,
    compute_grasp_error,
    skew_symmetric,
    get_pairwise_combinations,
)


class TestEulerToSE3:
    """Tests for euler_to_SE3 transformation construction."""

    def test_identity(self):
        """Zero angles and zero translation should give identity."""
        T = euler_to_SE3(0, 0, 0, 0, 0, 0)
        np.testing.assert_allclose(T, np.eye(4), atol=1e-12)

    def test_pure_translation(self):
        """Zero rotation with non-zero translation."""
        T = euler_to_SE3(0, 0, 0, 100, 200, 300)
        np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], [100, 200, 300], atol=1e-12)

    def test_rotation_is_valid_SO3(self):
        """Rotation part should be a valid rotation matrix (det=1, R^T R = I)."""
        T = euler_to_SE3(30, 45, 60, 10, 20, 30)
        R = T[:3, :3]
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(la.det(R), 1.0, atol=1e-12)

    def test_last_row(self):
        """Last row should always be [0, 0, 0, 1]."""
        T = euler_to_SE3(45, 90, 135, 500, 600, 700)
        np.testing.assert_allclose(T[3, :], [0, 0, 0, 1], atol=1e-12)

    def test_180_degree_rotation(self):
        """180-degree rotation around X axis (used as paper ground truth)."""
        T = euler_to_SE3(180, 0, 0, 500, 500, 500)
        R = T[:3, :3]
        # Rx(180): [1,0,0; 0,-1,0; 0,0,-1]
        expected_R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        np.testing.assert_allclose(R, expected_R, atol=1e-10)
        np.testing.assert_allclose(T[:3, 3], [500, 500, 500], atol=1e-10)


class TestTranslationToSE3:
    """Tests for translation_to_SE3."""

    def test_basic(self):
        T = translation_to_SE3(10, 20, 30)
        np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], [10, 20, 30], atol=1e-12)


class TestNoiseGeneration:
    """Tests for noise generation functions."""

    def test_gaussian_noise_is_valid_SE3(self):
        """Gaussian noise should produce valid SE(3) matrices."""
        for _ in range(10):
            N = gaussian_noise_SE3(0.5, 0.5)
            R = N[:3, :3]
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)
            np.testing.assert_allclose(la.det(R), 1.0, atol=1e-10)
            np.testing.assert_allclose(N[3, :], [0, 0, 0, 1], atol=1e-12)

    def test_uniform_noise_is_valid_SE3(self):
        """Uniform noise should produce valid SE(3) matrices."""
        for _ in range(10):
            N = uniform_noise_SE3(0.5, 0.5)
            R = N[:3, :3]
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)
            np.testing.assert_allclose(la.det(R), 1.0, atol=1e-10)

    def test_noise_is_small_perturbation(self):
        """With small sigma, noise should be close to identity."""
        for _ in range(10):
            N = gaussian_noise_SE3(0.01, 0.01)
            np.testing.assert_allclose(N, np.eye(4), atol=0.05)


class TestSyntheticDataGeneration:
    """Tests for generate_synthetic_data."""

    def test_correct_count(self):
        T_FT = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC = euler_to_SE3(180, 0, 0, 500, 500, 500)
        data = generate_synthetic_data(T_FT, T_BC, num_poses=15, seed=42)
        assert len(data.T_BF_list) == 15
        assert len(data.T_CO_list) == 15

    def test_ground_truth_preserved(self):
        T_FT = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC = euler_to_SE3(180, 0, 0, 500, 500, 500)
        data = generate_synthetic_data(T_FT, T_BC, num_poses=5, seed=123)
        np.testing.assert_array_equal(data.T_BC_gt, T_BC)
        np.testing.assert_array_equal(data.T_FT_gt, T_FT)

    def test_poses_are_valid_SE3(self):
        T_FT = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC = euler_to_SE3(180, 0, 0, 500, 500, 500)
        data = generate_synthetic_data(T_FT, T_BC, num_poses=5, seed=42)
        for T in data.T_BF_list + data.T_CO_list:
            R = T[:3, :3]
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-8)
            np.testing.assert_allclose(T[3, :], [0, 0, 0, 1], atol=1e-12)

    def test_reproducibility_with_seed(self):
        T_FT = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC = euler_to_SE3(180, 0, 0, 500, 500, 500)
        d1 = generate_synthetic_data(T_FT, T_BC, num_poses=5, seed=99)
        d2 = generate_synthetic_data(T_FT, T_BC, num_poses=5, seed=99)
        for a, b in zip(d1.T_BF_list, d2.T_BF_list):
            np.testing.assert_array_equal(a, b)


class TestErrorMetrics:
    """Tests for rotation and translation error computation."""

    def test_zero_error_for_identical(self):
        T = euler_to_SE3(30, 45, 60, 100, 200, 300)
        assert compute_rotation_error(T, T) == pytest.approx(0.0, abs=1e-10)
        assert compute_translation_error(T, T) == pytest.approx(0.0, abs=1e-10)

    def test_translation_error_euclidean(self):
        T1 = euler_to_SE3(0, 0, 0, 0, 0, 0)
        T2 = euler_to_SE3(0, 0, 0, 3, 4, 0)
        assert compute_translation_error(T1, T2) == pytest.approx(5.0, abs=1e-10)

    def test_rotation_error_symmetric(self):
        T1 = euler_to_SE3(10, 20, 30, 0, 0, 0)
        T2 = euler_to_SE3(40, 50, 60, 0, 0, 0)
        e1 = compute_rotation_error(T1, T2)
        e2 = compute_rotation_error(T2, T1)
        assert e1 == pytest.approx(e2, abs=1e-8)

    def test_rotation_error_90_degrees(self):
        T1 = euler_to_SE3(0, 0, 0, 0, 0, 0)
        T2 = euler_to_SE3(90, 0, 0, 0, 0, 0)
        err = compute_rotation_error(T1, T2)
        assert err == pytest.approx(90.0, abs=0.1)


class TestGraspError:
    """Tests for compute_grasp_error."""

    def test_perfect_alignment(self):
        """When kinematic chain is perfectly consistent, error should be zero."""
        T_FT = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC = euler_to_SE3(180, 0, 0, 500, 500, 500)
        T_BF = euler_to_SE3(120, 45, 30, 300, 400, 200)
        T_BT = T_BF @ T_FT
        T_CO = la.inv(T_BC) @ T_BT

        r_err, t_err = compute_grasp_error(T_BF, T_FT, T_BC, T_CO)
        assert r_err == pytest.approx(0.0, abs=1e-8)
        assert t_err == pytest.approx(0.0, abs=1e-8)


class TestHelpers:
    """Tests for utility helper functions."""

    def test_skew_symmetric(self):
        v = np.array([1, 2, 3])
        S = skew_symmetric(v)
        expected = np.array([[0, -3, 2], [3, 0, -1], [-2, 1, 0]])
        np.testing.assert_array_equal(S, expected)
        # Skew symmetric: S + S^T = 0
        np.testing.assert_array_equal(S + S.T, np.zeros((3, 3)))

    def test_pairwise_combinations(self):
        items = [1, 2, 3, 4]
        pairs = list(get_pairwise_combinations(items))
        assert len(pairs) == 6  # C(4,2) = 6
        assert (1, 2) in pairs
        assert (3, 4) in pairs
