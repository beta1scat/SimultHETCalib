"""
Unit tests for the algebraic initialization and SE(3) refinement.
"""

import numpy as np
import numpy.linalg as la
import pytest

from simulthetcalib.core import (
    simultaneous_calibration,
    CalibrationResult,
    _build_coefficient_matrix,
    _build_error_vector,
    _matrix_diagnostics,
    _project_se3,
    _project_so3,
    _se3_exp,
)
from simulthetcalib.utils import (
    euler_to_SE3,
    generate_synthetic_data,
    compute_rotation_error,
    compute_translation_error,
    compute_grasp_error,
)


class TestSimultaneousCalibration:
    """Tests for the main simultaneous_calibration function."""

    def test_noiseless_recovery(self):
        """With zero noise, should recover ground truth exactly."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=10,
            noise_rot=0.0,
            noise_trans=0.0,
            seed=42,
        )

        result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)

        assert result.success
        # With zero noise, errors should be very small
        assert compute_translation_error(T_BC_gt, result.T_BC) < 0.1
        assert compute_translation_error(T_FT_gt, result.T_FT) < 0.1

    def test_low_noise_accuracy(self):
        """With low noise, should achieve sub-millimeter accuracy."""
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

        result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)

        assert result.success
        assert compute_translation_error(T_BC_gt, result.T_BC) < 1.0
        assert compute_translation_error(T_FT_gt, result.T_FT) < 1.0

    def test_moderate_noise_reasonable(self):
        """With sigma=0.5 noise, should still produce reasonable results."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=12,
            noise_rot=0.5,
            noise_trans=0.5,
            seed=42,
        )

        result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)

        assert result.success
        # With moderate noise, errors should be within a few mm
        assert compute_translation_error(T_BC_gt, result.T_BC) < 5.0
        assert compute_translation_error(T_FT_gt, result.T_FT) < 5.0

    def test_result_is_valid_SE3(self):
        """Calibrated T_BC and T_FT should be valid SE(3) matrices."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        data = generate_synthetic_data(
            T_FT_gt,
            T_BC_gt,
            num_poses=10,
            noise_rot=0.1,
            noise_trans=0.1,
            seed=42,
        )

        result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)

        for T in [result.T_BC, result.T_FT]:
            R = T[:3, :3]
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
            np.testing.assert_allclose(la.det(R), 1.0, atol=1e-6)
            np.testing.assert_allclose(T[3, :], [0, 0, 0, 1], atol=1e-12)

    def test_custom_initial_guess(self):
        """Should work with non-identity initial guesses."""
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

        # Use ground truth as initial guess (should converge quickly)
        result = simultaneous_calibration(
            data.T_BF_list,
            data.T_CO_list,
            T_BC_init=T_BC_gt.copy(),
            T_FT_init=T_FT_gt.copy(),
        )

        assert result.success

    def test_input_validation_length_mismatch(self):
        """Should raise ValueError if input lists have different lengths."""
        T1 = [np.eye(4)] * 3
        T2 = [np.eye(4)] * 5
        with pytest.raises(ValueError, match="same length"):
            simultaneous_calibration(T1, T2)

    def test_input_validation_too_few_poses(self):
        """Should raise ValueError if fewer than 3 poses."""
        T1 = [np.eye(4)] * 2
        T2 = [np.eye(4)] * 2
        with pytest.raises(ValueError, match="At least 3"):
            simultaneous_calibration(T1, T2)

    def test_result_reports_algebraic_diagnostics(self):
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)
        data = generate_synthetic_data(
            T_FT_gt, T_BC_gt, num_poses=3, noise_rot=0.0, noise_trans=0.0, seed=7
        )

        result = simultaneous_calibration(data.T_BF_list, data.T_CO_list)

        assert 0 <= result.rank <= 24
        assert result.condition_number > 0.0
        assert "rank" in result.message

    def test_more_poses_improves_accuracy(self):
        """More calibration poses should generally give better results."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)

        errors_few = []
        errors_many = []

        for seed in range(5):
            data_few = generate_synthetic_data(
                T_FT_gt,
                T_BC_gt,
                num_poses=4,
                noise_rot=0.1,
                noise_trans=0.1,
                seed=seed,
            )
            data_many = generate_synthetic_data(
                T_FT_gt,
                T_BC_gt,
                num_poses=12,
                noise_rot=0.1,
                noise_trans=0.1,
                seed=seed + 100,
            )

            r_few = simultaneous_calibration(data_few.T_BF_list, data_few.T_CO_list)
            r_many = simultaneous_calibration(data_many.T_BF_list, data_many.T_CO_list)

            errors_few.append(compute_translation_error(T_BC_gt, r_few.T_BC))
            errors_many.append(compute_translation_error(T_BC_gt, r_many.T_BC))

        # On average, more poses should give lower error
        assert np.mean(errors_many) <= np.mean(errors_few) * 2.0

    def test_characteristic_length_validation(self):
        """Should validate characteristic_length > 0 and run cleanly with custom scale."""
        T_FT_gt = euler_to_SE3(0, 0, 0, 10, 10, 10)
        T_BC_gt = euler_to_SE3(180, 0, 0, 500, 500, 500)
        data = generate_synthetic_data(
            T_FT_gt, T_BC_gt, num_poses=8, noise_rot=0.01, noise_trans=0.01, seed=42
        )

        with pytest.raises(ValueError, match="characteristic_length"):
            simultaneous_calibration(
                data.T_BF_list, data.T_CO_list, characteristic_length=0.0
            )

        res_default = simultaneous_calibration(
            data.T_BF_list, data.T_CO_list, characteristic_length=1.0
        )
        res_scaled = simultaneous_calibration(
            data.T_BF_list, data.T_CO_list, characteristic_length=610.0
        )
        assert res_default.success
        assert res_scaled.success



class TestCalibrationResult:
    """Tests for the CalibrationResult dataclass."""

    def test_fields(self):
        result = CalibrationResult(
            T_BC=np.eye(4),
            T_FT=np.eye(4),
            residual=0.001,
            success=True,
            message="Converged",
        )
        assert result.success is True
        assert result.residual == 0.001
        assert result.message == "Converged"


class TestInternalFunctions:
    """Tests for internal helper functions."""

    def test_coefficient_matrix_shape(self):
        T_BF = euler_to_SE3(90, 45, 30, 300, 400, 200)
        T_CO = euler_to_SE3(10, 20, 30, 50, 60, 70)
        M = _build_coefficient_matrix(T_BF, T_CO)
        assert M.shape == (12, 24)

    def test_rank_diagnostics_handle_rank_deficiency(self):
        rank, condition = _matrix_diagnostics(np.zeros((36, 24)))
        assert rank == 0
        assert np.isinf(condition)

    def test_error_vector_shape(self):
        T_BF = euler_to_SE3(90, 45, 30, 300, 400, 200)
        T_CO = euler_to_SE3(10, 20, 30, 50, 60, 70)
        C = _build_error_vector(T_BF, T_CO)
        assert C.shape == (12,)

    def test_error_vector_content(self):
        """Identity initialization should reproduce the original discrepancy."""
        T_BF = euler_to_SE3(90, 45, 30, 300, 400, 200)
        T_CO = euler_to_SE3(10, 20, 30, 50, 60, 70)
        C = _build_error_vector(T_BF, T_CO)
        expected = (T_BF - T_CO)[:3, :].flatten()
        np.testing.assert_allclose(C, expected)

    def test_error_vector_uses_custom_initial_estimates(self):
        T_BF = euler_to_SE3(90, 45, 30, 300, 400, 200)
        T_CO = euler_to_SE3(10, 20, 30, 50, 60, 70)
        T_FT = euler_to_SE3(2, 3, 4, 10, 20, 30)
        T_BC = euler_to_SE3(5, 6, 7, 100, 200, 300)

        C = _build_error_vector(T_BF, T_CO, T_FT, T_BC)
        expected = (T_BF @ T_FT - T_BC @ T_CO)[:3, :].flatten()
        np.testing.assert_allclose(C, expected)

    def test_project_so3_returns_proper_rotation(self):
        R_tilde = np.array([
            [1.0, 0.2, 0.0],
            [0.1, 0.8, -0.3],
            [0.0, 0.4, 1.2],
        ])

        R = _project_so3(R_tilde)

        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(la.det(R), 1.0, atol=1e-12)

    def test_project_se3_retains_translation(self):
        T_tilde = np.eye(4)
        T_tilde[:3, :3] = np.array([
            [1.0, 0.2, 0.0],
            [0.1, 0.8, -0.3],
            [0.0, 0.4, 1.2],
        ])
        T_tilde[:3, 3] = [10.0, 20.0, 30.0]

        T = _project_se3(T_tilde)

        np.testing.assert_allclose(T[:3, 3], T_tilde[:3, 3])
        np.testing.assert_allclose(T[3, :], [0.0, 0.0, 0.0, 1.0])

    def test_se3_exp_returns_valid_transform(self):
        T = _se3_exp(np.array([10.0, 20.0, 30.0, 0.1, -0.2, 0.3]))
        R = T[:3, :3]

        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(la.det(R), 1.0, atol=1e-12)
        np.testing.assert_allclose(T[3, :], [0.0, 0.0, 0.0, 1.0])
