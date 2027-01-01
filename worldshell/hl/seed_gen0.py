#!/usr/bin/env python3
"""seed_gen0.py - Intentionally Minimal Generation-0 Naive Baseline Seed for WorldShell-HL (5-Pillar Contract).

Contains ZERO self-gripper wrist point-cloud masking, ZERO 3D clutter clustering, ZERO hollow-rim
detection, ZERO rim-held COM placement compensation, ZERO vertical-jaw handle hooking, and ZERO
500 Hz wrist F/T slosh frequency identification or Zero-Vibration input shaping.
WorldShell-HL's outer-loop Coding Architect (`gpt-6.3-astra`) evolves all 5 functions autonomously
from non-privileged 3D point-cloud, proprioceptive, and wrist F/T failure traces!
"""
from typing import Any, Dict, Optional
import numpy as np


def extract_3d_factors(
    pts_world: np.ndarray,
    ee_pos: np.ndarray,
    ee_rot: np.ndarray,
    role: str,
) -> Dict[str, Any]:
    """Gen-0 naive point-cloud factor extractor: raw median centroid and [p10, p90] box."""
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
    """Gen-0 naive centroid top-down grasp planner."""
    pos = np.asarray(entity["pos"], dtype=np.float64)
    z_top = float(entity.get("z_top", pos[2] + 0.02))
    return {
        "site_used": "center",
        "pre_jaw_m": 0.078,
        "pre_pos": np.array([pos[0], pos[1], z_top + 0.12], dtype=np.float64),
        "grasp_pos": np.array([pos[0], pos[1], pos[2]], dtype=np.float64),
        "lift_pos": np.array([pos[0], pos[1], z_top + 0.14], dtype=np.float64),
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
    """Gen-0 naive centroid drop planner."""
    dpos = np.asarray(dest["pos"], dtype=np.float64)
    z_top = float(dest.get("z_top", dpos[2] + 0.02))
    return {
        "site_used": "center",
        "approach": "top",
        "pre_pos": np.array([dpos[0], dpos[1], z_top + 0.14], dtype=np.float64),
        "drop_pos": np.array([dpos[0], dpos[1], z_top + 0.025], dtype=np.float64),
        "rot_mat": np.asarray(default_top_rot, dtype=np.float64).copy(),
    }


def solve_articulation_plan(
    entity: Dict[str, Any],
    action_dir: np.ndarray,
    dist_m: float,
    ee_pos: np.ndarray,
    default_top_rot: np.ndarray,
) -> Dict[str, Any]:
    """Gen-0 naive unaligned top-down handle pull planner (fails to align front pitch or vertical jaw plane)."""
    pos = np.asarray(entity["pos"], dtype=np.float64)
    d = np.asarray(action_dir, dtype=np.float64)
    d = d / max(1e-6, float(np.linalg.norm(d)))
    engage = np.array([pos[0], pos[1], pos[2] + 0.045], dtype=np.float64)
    return {
        "pre_jaw_m": 0.025,
        "pre_pos": np.array([pos[0], pos[1], pos[2] + 0.14], dtype=np.float64),
        "engage_pos": engage,
        "pull_end_pos": engage + d * float(dist_m),
        "rot_mat": np.asarray(default_top_rot, dtype=np.float64).copy(),
    }


def solve_continuum_transport(
    fz_trace: np.ndarray,
    ty_trace: np.ndarray,
    tare_fz: float,
    dt_s: float,
    dist_m: float,
) -> Dict[str, Any]:
    """Gen-0 naive rigid-body fast transport (ignores 500Hz wrist F/T slosh ringdown & payload mass)."""
    return {
        "est_fill_pct": 50,
        "target_coaster": "coaster_low",
        "slosh_fn_hz": 0.0,
        "vel_limit": 0.45,
        "acc_limit": 2.20,
        "jerk_limit": 15.0,
        "shaper": "none",
        "bank_gain": 0.0,
    }
