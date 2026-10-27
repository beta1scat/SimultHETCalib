"""
SimultHETCalib: Simultaneous Hand-Eye and Tool Coordinate System Calibration

A framework for simultaneous hand-eye and Tool Coordinate System (TCS)
calibration using algebraic initialization and refinement on SE(3).

Reference:
    "A Simultaneous Hand-Eye and Tool Coordinate System Calibration Framework
     for Robotic Grasping"
"""

__version__ = "1.0.0"
__author__ = "SimultHETCalib Authors"

from simulthetcalib.core import simultaneous_calibration, CalibrationResult
from simulthetcalib.utils import (
    euler_to_SE3,
    compute_rotation_error,
    compute_translation_error,
    generate_synthetic_data,
    rectify_cubic_symmetry,
)

__all__ = [
    "simultaneous_calibration",
    "CalibrationResult",
    "euler_to_SE3",
    "compute_rotation_error",
    "compute_translation_error",
    "generate_synthetic_data",
    "rectify_cubic_symmetry",
]
