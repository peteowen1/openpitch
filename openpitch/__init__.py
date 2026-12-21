"""OpenPitch — Local GPU broadcast football video -> 3D tracking & zero-Opta play-by-play (Kloppy / SkillCorner compatible)."""
from __future__ import annotations

__version__ = "0.2.0"

from openpitch.kloppy_io import load_openpitch_as_kloppy
from openpitch.pitch import PITCH_29_METERS, fit_checked_homography, fit_midfield_homography, is_valid_broadcast_H, project_pts
from openpitch.tracking import SimpleIoUTracker, extract_torso_lab, filter_active_onpitch_tracks

__all__ = [
    "__version__",
    "PITCH_29_METERS",
    "SimpleIoUTracker",
    "extract_torso_lab",
    "filter_active_onpitch_tracks",
    "fit_checked_homography",
    "fit_midfield_homography",
    "is_valid_broadcast_H",
    "load_openpitch_as_kloppy",
    "project_pts",
]
