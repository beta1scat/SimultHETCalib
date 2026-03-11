"""
Baseline calibration methods for comparison.

This subpackage contains implementations of traditional decoupled calibration
methods used as baselines in the paper:

- Daniilidis dual-quaternion hand-eye calibration (AX = XB)
- Four-point TCP tool calibration
"""

from simulthetcalib.baselines.daniilidis_hand_eye import daniilidis_hand_eye_calibration
from simulthetcalib.baselines.four_point_tcp import four_point_tcp_calibration

__all__ = [
    "daniilidis_hand_eye_calibration",
    "four_point_tcp_calibration",
]
