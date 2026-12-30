#!/usr/bin/env python3
"""hal_base.py - Strictly Non-Privileged Hardware Abstraction Layer (HAL) interface for WorldShell v4.1.

Every simulator adapter (`hal_robosuite.py` for LIBERO & RoboCasa365, `hal_calvin.py` for CALVIN)
implements this exact real-robot sensor/actuator boundary:
- Sensors: calibrated RGB image (H, W, 3 uint8, top-down image origin), metric Depth map (H, W float32 metres),
  pure geometric `deproject(u, v, depth_val)` and `project(world_xyz)` from camera calibration ONLY,
  and robot proprioception (`ee_pos`, `ee_rot`, `gripper_open`, optional `base_pose`).
- ZERO privileged simulator object poses, joint ground truth, or BDDL state ever crosses this interface.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


def min_jerk_scalar(u: float) -> float:
    """C2 minimum-jerk 5th-order polynomial s(u) in [0, 1]."""
    u = float(max(0.0, min(1.0, u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class RobotSensorFrame:
    """One non-privileged sensor snapshot from a robot manipulation workspace."""

    def __init__(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        ee_pos: np.ndarray,
        ee_rot: np.ndarray,
        gripper_open: float,
        deproject_fn: Callable[[int, int, float], Optional[np.ndarray]],
        project_fn: Callable[[np.ndarray], Optional[Tuple[int, int]]],
        wrist_rgb: Optional[np.ndarray] = None,
        wrist_depth: Optional[np.ndarray] = None,
        wrist_deproject_fn: Optional[Callable[[int, int, float], Optional[np.ndarray]]] = None,
        wrist_project_fn: Optional[Callable[[np.ndarray], Optional[Tuple[int, int]]]] = None,
        base_pos: Optional[np.ndarray] = None,
        base_yaw: float = 0.0,
        workspace_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        self.rgb = rgb  # (H, W, 3) uint8, top-left origin
        self.depth = depth  # (H, W) float32 metres, aligned with rgb
        self.ee_pos = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        self.ee_rot = np.asarray(ee_rot, dtype=np.float64).reshape(3, 3)
        self.gripper_open = float(gripper_open)  # 0.0=closed, 1.0=open
        self.deproject_fn = deproject_fn
        self.project_fn = project_fn
        self.wrist_rgb = wrist_rgb
        self.wrist_depth = wrist_depth
        self.wrist_deproject_fn = wrist_deproject_fn
        self.wrist_project_fn = wrist_project_fn
        self.base_pos = None if base_pos is None else np.asarray(base_pos, dtype=np.float64).reshape(3)
        self.base_yaw = float(base_yaw)
        self.workspace_bounds = workspace_bounds

    def deproject_patch(
        self,
        cx: float,
        cy: float,
        bbox: Optional[List[float]] = None,
        radius_px: int = 8,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """Robust 3D point-cloud patch back-projection & local PCA/surface-normal fit around (cx, cy).

        Returns (centroid_xyz, bbox_extent_xyz, meta_dict) using ONLY metric depth + camera calibration.
        """
        H, W = self.depth.shape[:2]
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            # Use inner 65% of bbox to avoid background spill
            bw = max(4, x2 - x1)
            bh = max(4, y2 - y1)
            mx = int(bw * 0.18)
            my = int(bh * 0.18)
            ux1 = max(0, min(W - 1, x1 + mx))
            ux2 = max(ux1 + 1, min(W, x2 - mx))
            uy1 = max(0, min(H - 1, y1 + my))
            uy2 = max(uy1 + 1, min(H, y2 - my))
        else:
            icx = int(round(cx))
            icy = int(round(cy))
            ux1 = max(0, icx - radius_px)
            ux2 = min(W, icx + radius_px + 1)
            uy1 = max(0, icy - radius_px)
            uy2 = min(H, icy + radius_px + 1)

        step_x = max(1, (ux2 - ux1) // 16)
        step_y = max(1, (uy2 - uy1) // 16)
        pts = []
        for v in range(uy1, uy2, step_y):
            for u in range(ux1, ux2, step_x):
                z = float(self.depth[v, u])
                if not np.isfinite(z) or z <= 0.05 or z > 6.0:
                    continue
                p3 = self.deproject_fn(u, v, z)
                if p3 is not None and np.all(np.isfinite(p3)):
                    pts.append(p3)

        if len(pts) < 3:
            # Fallback to center pixel neighborhood
            icx = max(0, min(W - 1, int(round(cx))))
            icy = max(0, min(H - 1, int(round(cy))))
            for dv in range(-4, 5):
                for du in range(-4, 5):
                    u = max(0, min(W - 1, icx + du))
                    v = max(0, min(H - 1, icy + dv))
                    z = float(self.depth[v, u])
                    if np.isfinite(z) and 0.05 < z < 6.0:
                        p3 = self.deproject_fn(u, v, z)
                        if p3 is not None and np.all(np.isfinite(p3)):
                            pts.append(p3)

        if not pts:
            return None, None, {}

        arr = np.asarray(pts, dtype=np.float64)
        # Filter outliers via median distance
        med = np.median(arr, axis=0)
        dists = np.linalg.norm(arr - med, axis=1)
        keep = dists <= max(0.06, float(np.percentile(dists, 70)) * 1.4)
        inliers = arr[keep] if np.sum(keep) >= 3 else arr

        centroid = np.median(inliers, axis=0)
        p10 = np.percentile(inliers, 10, axis=0)
        p90 = np.percentile(inliers, 90, axis=0)
        extent = np.maximum(p90 - p10, 0.015)

        # Estimate primary horizontal yaw & surface normal via SVD
        yaw_deg = 0.0
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if len(inliers) >= 6:
            centered = inliers - np.mean(inliers, axis=0)
            try:
                _, svals, vt = np.linalg.svd(centered, full_matrices=False)
                major = vt[0]
                yaw_deg = float(np.degrees(np.arctan2(major[1], major[0])))
                normal = vt[-1]
                # Point normal toward camera/robot (+Z or toward EE)
                if np.dot(normal, self.ee_pos - centroid) < 0:
                    normal = -normal
            except Exception:
                pass

        return centroid, extent, {
            "n_pts": int(len(inliers)),
            "z_top": float(np.percentile(inliers[:, 2], 90)),
            "z_bot": float(np.percentile(inliers[:, 2], 10)),
            "yaw_deg": yaw_deg,
            "normal": normal.tolist(),
        }

    def deproject_wrist_patch(
        self,
        cx: float,
        cy: float,
        bbox: Optional[List[float]] = None,
        radius_px: int = 8,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """3D point-cloud patch back-projection from the eye-in-hand wrist RGB-D sensor."""
        if self.wrist_depth is None or self.wrist_deproject_fn is None:
            return None, None, {}
        H, W = self.wrist_depth.shape[:2]
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            bw = max(4, x2 - x1)
            bh = max(4, y2 - y1)
            mx = int(bw * 0.18)
            my = int(bh * 0.18)
            ux1 = max(0, min(W - 1, x1 + mx))
            ux2 = max(ux1 + 1, min(W, x2 - mx))
            uy1 = max(0, min(H - 1, y1 + my))
            uy2 = max(uy1 + 1, min(H, y2 - my))
        else:
            icx = int(round(cx))
            icy = int(round(cy))
            ux1 = max(0, icx - radius_px)
            ux2 = min(W, icx + radius_px + 1)
            uy1 = max(0, icy - radius_px)
            uy2 = min(H, icy + radius_px + 1)

        step_x = max(1, (ux2 - ux1) // 14)
        step_y = max(1, (uy2 - uy1) // 14)
        pts = []
        fwd_tcp = self.ee_rot[:, 2]
        for v in range(uy1, uy2, step_y):
            for u in range(ux1, ux2, step_x):
                z = float(self.wrist_depth[v, u])
                if not np.isfinite(z) or z <= 0.025 or z > 1.25:
                    continue
                p3 = self.wrist_deproject_fn(u, v, z)
                if p3 is not None and np.all(np.isfinite(p3)):
                    rel_ee = p3 - self.ee_pos
                    if float(np.dot(rel_ee, fwd_tcp)) < 0.024 and float(np.linalg.norm(rel_ee)) < 0.13:
                        continue
                    pts.append(p3)
        if not pts:
            return None, None, {}
        arr = np.asarray(pts, dtype=np.float64)
        med = np.median(arr, axis=0)
        dists = np.linalg.norm(arr - med, axis=1)
        keep = dists <= max(0.04, float(np.percentile(dists, 70)) * 1.4)
        inliers = arr[keep] if np.sum(keep) >= 3 else arr
        centroid = np.median(inliers, axis=0)
        p10 = np.percentile(inliers, 10, axis=0)
        p90 = np.percentile(inliers, 90, axis=0)
        return centroid, np.maximum(p90 - p10, 0.012), {
            "n_pts": int(len(inliers)),
            "z_top": float(p90[2]),
            "z_bot": float(p10[2]),
        }

    def deproject_wrist_foreground(
        self,
        target_hint_xyz: np.ndarray,
        radius_m: float = 0.085,
        is_top: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Zero-VLM overhead eye-in-hand 3D foreground point-cloud locking around target_hint_xyz.

        Eliminates third-person 45-deg oblique parallax by looking straight down the gripper approach axis
        at pre-grasp standoff and segmenting foreground object geometry protruding above the local support plane.
        """
        if self.wrist_depth is None or self.wrist_deproject_fn is None:
            return None
        H, W = self.wrist_depth.shape[:2]
        hint = np.asarray(target_hint_xyz, dtype=np.float64).reshape(3)
        pts = []
        fwd_tcp = self.ee_rot[:, 2]
        stride = max(2, min(H, W) // 48)
        for v in range(int(H * 0.08), int(H * 0.92), stride):
            for u in range(int(W * 0.08), int(W * 0.92), stride):
                z = float(self.wrist_depth[v, u])
                if not np.isfinite(z) or z <= 0.035 or z > 0.52:
                    continue
                p3 = self.wrist_deproject_fn(u, v, z)
                if p3 is None or not np.all(np.isfinite(p3)):
                    continue
                # Exclude the robot's own gripper hand, knuckles & fingertips (behind or within +2.4cm of TCP)
                rel_ee = p3 - self.ee_pos
                if float(np.dot(rel_ee, fwd_tcp)) < 0.024 and float(np.linalg.norm(rel_ee)) < 0.13:
                    continue
                pts.append(p3)
        if len(pts) < 20:
            return None
        arr = np.asarray(pts, dtype=np.float64)
        if is_top:
            d_xy = np.linalg.norm(arr[:, :2] - hint[:2], axis=1)
            near = arr[d_xy <= radius_m]
            if len(near) < 16:
                return None
            z_bg = float(np.percentile(near[:, 2], 15))
            fg = near[near[:, 2] > (z_bg + 0.008)]
            if len(fg) < 10:
                return None
            # Reject if multiple separate objects span a wide region (>8.5cm spread)
            p15 = np.percentile(fg[:, :2], 15, axis=0)
            p85 = np.percentile(fg[:, :2], 85, axis=0)
            spread_xy = float(np.linalg.norm(p85 - p15))
            xy_mid = 0.5 * (p15 + p85)
            z_top = float(np.percentile(fg[:, 2], 92))
            yaw_deg = 0.0
            if len(fg) >= 10:
                centered = fg[:, :2] - np.mean(fg[:, :2], axis=0)
                try:
                    _, _, vt = np.linalg.svd(centered, full_matrices=False)
                    yaw_deg = float(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])))
                except Exception:
                    pass
            return {
                "pos": np.array([xy_mid[0], xy_mid[1], 0.5 * (z_bg + z_top)], dtype=np.float64),
                "z_top": z_top,
                "z_bot": z_bg,
                "spread_m": spread_xy,
                "yaw_deg": yaw_deg,
                "n_fg": int(len(fg)),
                "ambiguous": bool(spread_xy > 0.082),
            }
        else:
            d3 = np.linalg.norm(arr - hint, axis=1)
            near = arr[d3 <= radius_m]
            if len(near) < 10:
                return None
            # Closest protruding structure (handle/knob/button) in front of door/wall plane
            d_ee = np.linalg.norm(near - self.ee_pos, axis=1)
            thresh = float(np.percentile(d_ee, 30))
            fg = near[d_ee <= thresh]
            if len(fg) < 4:
                return None
            pos_fg = np.median(fg, axis=0)
            spread = float(np.linalg.norm(np.percentile(fg, 85, axis=0) - np.percentile(fg, 15, axis=0)))
            return {
                "pos": pos_fg,
                "z_top": float(np.percentile(fg[:, 2], 90)),
                "z_bot": float(np.percentile(fg[:, 2], 10)),
                "spread_m": spread,
                "yaw_deg": 0.0,
                "n_fg": int(len(fg)),
                "ambiguous": bool(spread > 0.075),
            }


class BaseManipulatorHAL:
    """Abstract robot HAL shared across MuJoCo (LIBERO/RoboCasa) and PyBullet (CALVIN)."""

    suite_name: str = "generic"
    has_mobile_base: bool = False
    control_hz: float = 20.0

    def get_frame(self) -> RobotSensorFrame:
        raise NotImplementedError

    def step_cartesian(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray],
        gripper_close: bool,
        max_substeps: int = 28,
        pos_tol: float = 0.012,
        rot_tol_rad: float = 0.12,
        vel_limit: float = 0.25,
    ) -> Dict[str, Any]:
        """Smooth C2 minimum-jerk trajectory execution toward (target_pos, target_rot) with real tracking-error telemetry."""
        raise NotImplementedError

    def actuate_gripper(self, close: bool, steps: int = 12, target_width: Optional[float] = None) -> Dict[str, Any]:
        """Hold current pose while opening, closing, or pre-shaping parallel jaws to `target_width` metres."""
        raise NotImplementedError

    def step_mobile_base(self, dx: float, dy: float, dyaw_rad: float, max_steps: int = 40) -> Dict[str, Any]:
        """Mobile base displacement (enabled only when has_mobile_base is True)."""
        return {"ok": False, "msg": "mobile base not available on fixed-base manipulator"}

    def get_steps_used(self) -> int:
        raise NotImplementedError

    def get_max_steps(self) -> int:
        raise NotImplementedError

    def is_done_budget(self) -> bool:
        return self.get_steps_used() >= self.get_max_steps()

    def check_success(self) -> bool:
        """Evaluated ONLY by the outer benchmark harness — NEVER queried by the agent during execution!"""
        raise NotImplementedError
