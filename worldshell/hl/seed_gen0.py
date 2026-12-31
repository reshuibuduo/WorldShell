#!/usr/bin/env python3
"""seed_gen0.py - Intentionally Minimal Generation-0 Naive Centroid Heuristic Seed for WorldShell-HL.

Contains ZERO hand-tuned rim grasping, ZERO self-gripper wrist point-cloud masking, ZERO hollow-cavity
detection, ZERO multi-object container slot search, and ZERO tall-object base-clearance compensation.
WorldShell-HL's outer-loop Coding Agent (`gpt-6.3-astra`) evolves this module autonomously by reading
non-privileged 3D failure traces and physical TRAP logs!
"""
from typing import Any, Dict, Optional
import numpy as np


def extract_3d_factors(
    pts_world: np.ndarray,
    ee_pos: np.ndarray,
    ee_rot: np.ndarray,
    role: str,
) -> Dict[str, Any]:
    """Gen-0 naive point-cloud factor extractor: raw median centroid and bounding box without finger masking or cavity relief."""
    pts = np.asarray(pts_world, dtype=np.float64)
    if pts.ndim != 2 or len(pts) == 0:
        return {
            "pos": ee_pos.copy(),
            "extent": np.array([0.05, 0.05, 0.05], dtype=np.float64),
            "z_bot": float(ee_pos[2] - 0.15),
            "z_top": float(ee_pos[2] - 0.10),
            "cavity_drop_m": 0.0,
            "is_hollow": False,
            "span_fit": "direct",
            "rim_point": None,
            "rim_radial_xy": None,
            "minor_axis_xy": np.array([0.0, 1.0], dtype=np.float64),
        }
    pos = np.median(pts, axis=0)
    p10 = np.percentile(pts, 10, axis=0)
    p90 = np.percentile(pts, 90, axis=0)
    ext = np.maximum(p90 - p10, 0.015)
    return {
        "pos": pos,
        "extent": ext,
        "z_bot": float(p10[2]),
        "z_top": float(p90[2]),
        "cavity_drop_m": 0.0,
        "is_hollow": False,
        "span_fit": "direct",
        "rim_point": None,
        "rim_radial_xy": None,
        "minor_axis_xy": np.array([0.0, 1.0], dtype=np.float64),
    }


def solve_grasp_plan(
    entity: Dict[str, Any],
    ee_pos: np.ndarray,
    default_top_rot: np.ndarray,
) -> Dict[str, Any]:
    """Gen-0 naive centroid top-down grasp planner (always descends to raw centroid with fixed jaw opening)."""
    pos = np.asarray(entity["pos"], dtype=np.float64)
    z_top = float(entity.get("z_top", pos[2] + 0.02))
    pre_pos = np.array([pos[0], pos[1], z_top + 0.12], dtype=np.float64)
    grasp_pos = np.array([pos[0], pos[1], pos[2]], dtype=np.float64)
    lift_pos = np.array([pos[0], pos[1], z_top + 0.14], dtype=np.float64)
    return {
        "site_used": "center",
        "pre_jaw_m": 0.078,
        "pre_pos": pre_pos,
        "grasp_pos": grasp_pos,
        "lift_pos": lift_pos,
        "rot_mat": np.asarray(default_top_rot, dtype=np.float64).copy(),
    }


def solve_place_plan(
    dest: Dict[str, Any],
    held_entity: Optional[Dict[str, Any]],
    ee_pos: np.ndarray,
    ee_rot: np.ndarray,
    default_top_rot: np.ndarray,
    depth_pts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Gen-0 naive centroid drop planner (always drops at dest centroid + 2.5cm without cavity/height/slot logic)."""
    dpos = np.asarray(dest["pos"], dtype=np.float64)
    z_top = float(dest.get("z_top", dpos[2] + 0.02))
    pre_pos = np.array([dpos[0], dpos[1], z_top + 0.14], dtype=np.float64)
    drop_pos = np.array([dpos[0], dpos[1], z_top + 0.025], dtype=np.float64)
    return {
        "site_used": "center",
        "approach": "top",
        "pre_pos": pre_pos,
        "drop_pos": drop_pos,
        "rot_mat": np.asarray(default_top_rot, dtype=np.float64).copy(),
    }
