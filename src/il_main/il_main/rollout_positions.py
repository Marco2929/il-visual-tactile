#!/usr/bin/env python3
"""Reference start positions for robot rollout evaluation.

Defines the 5 standard positions (P1..P5) across box heights (mitte, oben, unten)
measured in the robot base coordinate system ('base_link') for tool0.

Derived from teleoperation demonstrations in data/recording/episodes/external.
"""
from typing import Dict, Tuple
import numpy as np

# Mapping of position codes to human-readable German labels
POSITIONEN: Dict[str, str] = {
    "P1": "Mitte",
    "P2": "vorne links",
    "P3": "vorne rechts",
    "P4": "hinten links",
    "P5": "hinten rechts",
}

# 7D Tool0 Pose in base_link: [x, y, z, qx, qy, qz, qw]
# All 5 start positions (P1..P5) use the same clean, straight wrist orientation
# and safe start height (z ≈ 0.227 m) regardless of the physical pallet level
# ('oben', 'mitte', 'unten') — the height label only records the pallet setup.
_BASE_POSITIONS: Dict[str, np.ndarray] = {
    "P1": np.array([-0.2612, -1.0014,  0.2273,  0.6944, -0.0324,  0.0542,  0.7168], dtype=np.float64),
    "P2": np.array([-0.4364, -0.9164,  0.2276,  0.6944, -0.0324,  0.0542,  0.7168], dtype=np.float64),
    "P3": np.array([-0.0859, -0.9337,  0.2275,  0.6944, -0.0324,  0.0542,  0.7168], dtype=np.float64),
    "P4": np.array([-0.4365, -1.0690,  0.2271,  0.6944, -0.0324,  0.0542,  0.7168], dtype=np.float64),
    "P5": np.array([-0.0860, -1.0863,  0.2270,  0.6944, -0.0324,  0.0542,  0.7168], dtype=np.float64),
}

START_POSITIONS: Dict[Tuple[str, str], np.ndarray] = {
    (h, p): pose.copy()
    for h in ("mitte", "oben", "unten")
    for p, pose in _BASE_POSITIONS.items()
}


def get_start_pose(position: str, height: str = "mitte") -> np.ndarray:
    """Retrieve 7D pose [x, y, z, qx, qy, qz, qw] for a given position and height."""
    pos_key = position.upper().strip()
    if pos_key not in POSITIONEN:
        # Match by name or index
        matched = False
        for p_code, p_lbl in POSITIONEN.items():
            if pos_key.lower() == p_lbl.lower() or pos_key == p_code.lower():
                pos_key = p_code
                matched = True
                break
        if not matched:
            raise KeyError(
                f"Unknown position '{position}'. Available codes: {list(POSITIONEN.keys())} "
                f"({list(POSITIONEN.values())})"
            )

    h_key = height.lower().strip()
    key = (h_key, pos_key)
    if key in START_POSITIONS:
        return START_POSITIONS[key].copy()

    # Fallback to height 'mitte'
    fallback_key = ("mitte", pos_key)
    if fallback_key in START_POSITIONS:
        return START_POSITIONS[fallback_key].copy()

    raise KeyError(f"No pose found for key {key}")
