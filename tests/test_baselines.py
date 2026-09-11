"""
Unit tests for baseline calibration methods.
"""

import numpy as np
import numpy.linalg as la
import pytest

from simulthetcalib.baselines import (
    daniilidis_hand_eye_calibration,
    four_point_tcp_calibration,
    knowles_hand_eye_calibration,
    knowles_hand_eye_calibration_with_outlier_rejection,
)
from simulthetcalib.baselines.daniilidis_hand_eye import (
    _rotation_matrix_to_quaternion,
    _quaternion_to_rotation_matrix,
    _quaternion_multiply,
    _SE3_to_dual_quaternion,
    _dual_quaternion_to_SE3,
)
from simulthetcalib.utils import (
    euler_to_SE3,
    generate_synthetic_data,
    generate_tool_calibration_poses,
    compute_rotation_error,
    compute_translation_error,
)


class TestQuaternionUtilities:
    """Tests for dual quaternion helper functions."""

    def test_identity_quaternion(self):
        """Identity rotation -> quaternion [1, 0, 0, 0]."""
        R = np.eye(3)
        q = _rotation_matrix_to_quaternion(R)
        np.testing.assert_allclose(np.abs(q), [1, 0, 0, 0], atol=1e-10)

    def test_quaternion_roundtrip(self):
        """R -> q -> R should be identity operation."""
        T = euler_to_SE3(30, 45, 60, 0, 0, 0)
        R_orig = T[:3, :3]
        q = _rotation_matrix_to_quaternion(R_orig)
        R_recovered = _quaternion_to_rotation_matrix(q)
        np.testing.assert_allclose(R_recovered, R_orig, atol=1e-10)

    def test_quaternion_unit_norm(self):
        """Quaternion should have unit norm."""
        for angles in [(0, 0, 0), (90, 0, 0), (45, 30, 60), (180, 90, 45)]:
            T = euler_to_SE3(*angles, 0, 0, 0)
            q = _rotation_matrix_to_quaternion(T[:3, :3])
            assert la.norm(q) == pytest.approx(1.0, abs=1e-10)

    def test_quaternion_uses_nonnegative_scalar_branch(self):
        T = euler_to_SE3(200, 0, 0, 0, 0, 0)
        q = _rotation_matrix_to_quaternion(T[:3, :3])
        assert q[0] >= 0.0

    def test_quaternion_multiply_identity(self):
        """Multiplying by identity quaternion should be a no-op."""
        q_id = np.array([1, 0, 0, 0])
        q = np.array([0.5, 0.5, 0.5, 0.5])
        result = _quaternion_multiply(q_id, q)
        np.testing.assert_allclose(result, q, atol=1e-10)

    def test_dual_quaternion_roundtrip(self):
        """SE(3) -> dual quat -> SE(3) should be identity operation."""
        T_orig = euler_to_SE3(30, 45, 60, 100, 200, 300)
        q_r, q_d = _SE3_to_dual_quaternion(T_orig)
        T_recovered = _dual_quaternion_to_SE3(q_r, q_d)
        np.testing.assert_allclose(T_recovered, T_orig, atol=1e-10)


class TestDaniilidisHandEye:
    """Tests for the Daniilidis dual-quaternion hand-eye calibration."""

    def test_low_noise_recovery(self):
        """Should recover T_BC with low noise."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=10,
            noise_rot=0.01,
            noise_trans=0.01,
            seed=42,
        )

        T_BC_est = daniilidis_hand_eye_calibration(data.T_BF_list, data.T_CO_list)

        # Check it's a valid SE(3) matrix
        R = T_BC_est[:3, :3]
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(la.det(R), 1.0, atol=1e-6)
        np.testing.assert_allclose(T_BC_est[3, :], [0, 0, 0, 1], atol=1e-12)

        # With low noise, should be reasonably close
        t_err = compute_translation_error(T_BC_gt, T_BC_est)
        assert t_err < 5.0  # within 5mm

    def test_requires_minimum_poses(self):
        """Should raise assertion error if fewer than 3 poses."""
        T1 = [np.eye(4)] * 2
        T2 = [np.eye(4)] * 2
        with pytest.raises(AssertionError):
            daniilidis_hand_eye_calibration(T1, T2)

    def test_quaternion_sign_regression(self):
        """Equivalent A/B quaternions must not select opposite signs."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)
        seed = int(
            np.random.SeedSequence([20262026, 10000, 6, 92, 0])
            .generate_state(1, dtype=np.uint32)[0]
        )
        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=6,
            noise_type="gaussian",
            noise_rot=0.01,
            noise_trans=0.01,
            seed=seed,
        )

        estimate = daniilidis_hand_eye_calibration(data.T_BF_list, data.T_CO_list)

        assert compute_rotation_error(T_BC_gt, estimate) < 0.1
        assert compute_translation_error(T_BC_gt, estimate) < 1.0


class TestFourPointTCP:
    """Tests for the four-point TCP calibration."""

    def test_low_noise_recovery(self):
        """Should recover TCP offset with low noise."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BT_gt = euler_to_SE3(180, 0, 0, 200, 200, 200)

        T_BF_list = generate_tool_calibration_poses(
            T_BT_gt,
            T_FT_gt,
            num_poses=4,
            noise_rot=0.01,
            noise_trans=0.01,
        )

        T_FT_est = four_point_tcp_calibration(T_BF_list)

        t_err = compute_translation_error(T_FT_gt, T_FT_est)
        assert t_err < 5.0  # within 5mm

    def test_identity_rotation(self):
        """Four-point TCP should return identity rotation."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BT_gt = euler_to_SE3(180, 0, 0, 200, 200, 200)

        T_BF_list = generate_tool_calibration_poses(
            T_BT_gt,
            T_FT_gt,
            num_poses=4,
            noise_rot=0.01,
            noise_trans=0.01,
        )

        T_FT_est = four_point_tcp_calibration(T_BF_list)

        # Should have identity rotation
        np.testing.assert_allclose(T_FT_est[:3, :3], np.eye(3), atol=1e-10)

    def test_requires_minimum_poses(self):
        """Should raise assertion error if fewer than 3 poses."""
        T1 = [np.eye(4)] * 2
        with pytest.raises(AssertionError):
            four_point_tcp_calibration(T1)


class TestKnowlesHandEye:
    """Tests for Knowles hand-eye calibration and outlier rejection."""

    def test_noiseless_recovery(self):
        """Should recover ground truth T_BC with zero noise."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=8,
            noise_type="gaussian",
            noise_rot=0.0,
            noise_trans=0.0,
            seed=42,
        )

        estimate = knowles_hand_eye_calibration(
            data.T_BF_list, data.T_CO_list, T_FT=T_FT_gt, refine_lm=True
        )

        r_err = compute_rotation_error(T_BC_gt, estimate)
        t_err = compute_translation_error(T_BC_gt, estimate)

        assert r_err < 1e-4
        assert t_err < 1e-3

    def test_low_noise_recovery(self):
        """Should accurately estimate T_BC under low noise."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=10,
            noise_type="gaussian",
            noise_rot=0.01,
            noise_trans=0.01,
            seed=123,
        )

        estimate = knowles_hand_eye_calibration(
            data.T_BF_list, data.T_CO_list, T_FT=T_FT_gt, refine_lm=True
        )

        assert compute_rotation_error(T_BC_gt, estimate) < 0.2
        assert compute_translation_error(T_BC_gt, estimate) < 1.0

    def test_input_validation(self):
        """Should raise ValueError on invalid inputs."""
        T1 = [np.eye(4)] * 4
        T2 = [np.eye(4)] * 3
        with pytest.raises(ValueError, match="same length"):
            knowles_hand_eye_calibration(T1, T2)

        with pytest.raises(ValueError, match="At least 3"):
            knowles_hand_eye_calibration([np.eye(4)] * 2, [np.eye(4)] * 2)

    def test_outlier_rejection(self):
        """Iterative pruning should identify and discard corrupted poses."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=14,
            noise_type="gaussian",
            noise_rot=0.01,
            noise_trans=0.01,
            seed=999,
        )

        # Inject massive translation outlier into pose 3 and 7
        T_BF_corrupted = [T.copy() for T in data.T_BF_list]
        T_BF_corrupted[3][:3, 3] += np.array([80.0, -90.0, 70.0])
        T_BF_corrupted[7][:3, 3] += np.array([-100.0, 60.0, -80.0])

        cleaned_T_BC, history, removed = knowles_hand_eye_calibration_with_outlier_rejection(
            T_BF_corrupted,
            data.T_CO_list,
            T_FT=T_FT_gt,
            max_iterations=5,
            min_poses=8,
        )

        removed_indices = [r["original_index"] for r in removed]
        assert 3 in removed_indices
        assert 7 in removed_indices
        assert compute_translation_error(T_BC_gt, cleaned_T_BC) < 3.0
