"""
Baseline calibration methods for comparison.

This subpackage contains implementations of traditional decoupled calibration
methods used as baselines in the paper:

- Daniilidis dual-quaternion hand-eye calibration (AX = XB)
- Four-point TCP tool calibration
"""

from simulthetcalib.baselines.daniilidis_hand_eye import daniilidis_hand_eye_calibration
from simulthetcalib.baselines.four_point_tcp import four_point_tcp_calibration
from simulthetcalib.baselines.knowles_hand_eye import (
    evaluate_hand_eye_consistency,
    knowles_hand_eye_calibration,
    knowles_hand_eye_calibration_with_outlier_rejection,
)
from simulthetcalib.baselines.simultaneous_ax_yb import (
    li_simultaneous_calibration,
    zhuang_simultaneous_calibration,
)

__all__ = [
    "daniilidis_hand_eye_calibration",
    "four_point_tcp_calibration",
    "knowles_hand_eye_calibration",
    "knowles_hand_eye_calibration_with_outlier_rejection",
    "evaluate_hand_eye_consistency",
    "zhuang_simultaneous_calibration",
    "li_simultaneous_calibration",
]
