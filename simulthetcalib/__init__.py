"""
SimultHETCalib: Simultaneous Hand-Eye and Tool Coordinate System Calibration

A unified framework for the simultaneous calibration of hand-eye transformation
and Tool Coordinate System (TCS) based on a joint optimization model (C = AX - YB).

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
)

__all__ = [
    "simultaneous_calibration",
    "CalibrationResult",
    "euler_to_SE3",
    "compute_rotation_error",
    "compute_translation_error",
    "generate_synthetic_data",
]
