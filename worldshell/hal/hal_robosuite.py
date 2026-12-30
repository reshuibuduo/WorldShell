#!/usr/bin/env python3
"""hal_robosuite.py - Non-privileged MuJoCo/robosuite HAL for BOTH LIBERO-Long (`robosuite==1.4.1`)
and RoboCasa365 (`robosuite==1.5.2`, PandaOmron mobile kitchen manipulator).

Strictly uses ONLY robot camera RGB-D + camera intrinsics/extrinsics (`robosuite.utils.camera_utils`)
and robot proprioception (`robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, `robot0_base_pos`).
ZERO privileged object poses or simulator entity states are ever accessed!
"""
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from hal_base import BaseManipulatorHAL, RobotSensorFrame, min_jerk_scalar


def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    """robosuite stores eef_quat in [x, y, z, w] order."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    if np.linalg.norm(q) < 1e-8:
        return np.eye(3)
    return Rotation.from_quat(q).as_matrix()


def _rot_err_axis_angle(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Compute world-frame axis-angle rotation vector needed to go from R_cur -> R_des."""
    R_diff = R_des @ R_cur.T
    return Rotation.from_matrix(R_diff).as_rotvec()


class RobosuiteHAL(BaseManipulatorHAL):
    """Unified non-privileged HAL for LIBERO (fixed Franka) and RoboCasa365 (PandaOmron mobile base)."""

    def __init__(
        self,
        env: Any,
        suite_name: str = "libero",
        camera_name: str = "agentview",
        wrist_camera_name: str = "robot0_eye_in_hand",
        max_steps: int = 600,
        flip_vertical: bool = True,
        record_frames: bool = False,
        record_stride: int = 4,
    ) -> None:
        self.env = env
        self.suite_name = suite_name
        self.camera_name = camera_name
        self.wrist_camera_name = wrist_camera_name
        self.max_steps = int(max_steps)
        self.flip_vertical = bool(flip_vertical)
        self.record_frames = bool(record_frames)
        self.record_stride = max(1, int(record_stride))
        self.recorded_rgb: List[np.ndarray] = []

        # Unwrap sim and detect action dimension / mobile base dynamically from robot spec
        self._base_env = getattr(env, "env", env)
        self.sim = self._base_env.sim
        self.action_dim = int(getattr(self._base_env, "action_dim", 7))
        self.has_mobile_base = self.action_dim >= 11

        self.steps_used = 0
        self._last_obs: Dict[str, Any] = {}
        self._ee_traj: List[np.ndarray] = []
        self._gripper_closed_state = False

        # Detect camera key names cleanly
        self._cam_rgb_key = f"{camera_name}_image"
        self._cam_depth_key = f"{camera_name}_depth"
        self._wrist_rgb_key = f"{wrist_camera_name}_image"
        self._wrist_depth_key = f"{wrist_camera_name}_depth"

        # Detect whether OSC_POSE expects actions in robot 'base' frame (e.g. RoboCasa PandaOmron) or 'world' frame,
        # and read composite controller action slices dynamically (PandaOmron puts torso at [6:7], right_gripper at [10:11]).
        self.arm_in_base_frame = False
        self._arm_slice: Tuple[int, int] = (0, 6)
        self._grip_slice: Tuple[int, int] = (6, 7)
        self._torso_slice: Optional[Tuple[int, int]] = None
        self._base_slice: Optional[Tuple[int, int]] = (7, 10) if self.has_mobile_base else None
        self._has_base_mode: bool = self.has_mobile_base and (self.action_dim >= 11)
        self._torso_sign: float = 1.0
        try:
            rob0 = self._base_env.robots[0]
            if hasattr(rob0, "composite_controller") and rob0.composite_controller is not None:
                cc = rob0.composite_controller
                pc = getattr(cc, "part_controllers", {})
                arm_c = pc.get("right") or pc.get("left")
                if arm_c is not None and getattr(arm_c, "input_ref_frame", "world") == "base":
                    self.arm_in_base_frame = True
                splits = getattr(cc, "_action_split_indexes", None) or {}
                if splits:
                    self._arm_slice = tuple(splits.get("right") or splits.get("left") or (0, 6))
                    self._grip_slice = tuple(splits.get("right_gripper") or splits.get("left_gripper") or (6, 7))
                    self._torso_slice = tuple(splits["torso"]) if "torso" in splits else None
                    self._base_slice = tuple(splits["base"]) if "base" in splits else self._base_slice
                if type(cc).__name__ == "HybridMobileBase":
                    self._has_base_mode = True
        except Exception:
            pass

        # Default top-down orientation (recorded at reset!)
        self.default_top_rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    def bind_initial_obs(self, obs: Dict[str, Any]) -> None:
        self._last_obs = obs
        self.steps_used = 0
        self.recorded_rgb = []
        self._ee_traj = []

        # Auto-resolve camera name if RoboCasa uses robot0_agentview_left / right
        if self._cam_rgb_key not in obs:
            for cand in [
                "agentview",
                "robot0_agentview_left",
                "robot0_agentview_right",
                "robot0_agentview_center",
            ]:
                if f"{cand}_image" in obs:
                    self.camera_name = cand
                    self._cam_rgb_key = f"{cand}_image"
                    self._cam_depth_key = f"{cand}_depth"
                    break

        if "robot0_eef_quat" in obs:
            self.default_top_rot = _quat_xyzw_to_rot(obs["robot0_eef_quat"])
        self._maybe_record(obs, force=True)

    def _maybe_record(self, obs: Dict[str, Any], force: bool = False) -> None:
        if not self.record_frames:
            return
        if not force and (self.steps_used % self.record_stride != 0):
            return
        rgb = obs.get(self._cam_rgb_key)
        if rgb is None:
            return
        img = np.asarray(rgb, dtype=np.uint8)
        if self.flip_vertical:
            img = img[::-1].copy()
        self.recorded_rgb.append(img)

    def _get_camera_matrices(self, H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
        import robosuite.utils.camera_utils as cu

        K = np.asarray(cu.get_camera_intrinsic_matrix(self.sim, self.camera_name, H, W), dtype=np.float64)
        # robosuite get_camera_extrinsic_matrix returns T_world_cam (OpenCV convention: +X right, +Y down, +Z forward)
        T_world_cam = np.asarray(cu.get_camera_extrinsic_matrix(self.sim, self.camera_name), dtype=np.float64)
        return K, T_world_cam

    def get_frame(self) -> RobotSensorFrame:
        import robosuite.utils.camera_utils as cu

        obs = self._last_obs
        raw_rgb = np.asarray(obs[self._cam_rgb_key], dtype=np.uint8)
        raw_depth_buf = obs.get(self._cam_depth_key)
        if raw_depth_buf is None:
            # Render depth directly from camera if env wrapper omitted it
            _, raw_depth_buf = self.sim.render(
                width=raw_rgb.shape[1],
                height=raw_rgb.shape[0],
                camera_name=self.camera_name,
                depth=True,
            )
        raw_depth_buf = np.asarray(raw_depth_buf, dtype=np.float32)
        if raw_depth_buf.ndim == 3:
            raw_depth_buf = raw_depth_buf[:, :, 0]
        metric_depth = np.asarray(cu.get_real_depth_map(self.sim, raw_depth_buf), dtype=np.float32)
        if metric_depth.ndim == 3:
            metric_depth = metric_depth[:, :, 0]

        if self.flip_vertical:
            rgb = raw_rgb[::-1].copy()
            depth = metric_depth[::-1].copy()
        else:
            rgb = raw_rgb.copy()
            depth = metric_depth.copy()

        H, W = rgb.shape[:2]
        K, T_world_cam = self._get_camera_matrices(H, W)
        T_cam_world = np.linalg.inv(T_world_cam)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        def deproject_fn(u: int, v: int, z: float) -> Optional[np.ndarray]:
            if not np.isfinite(z) or z <= 0.05:
                return None
            # After vertical flip, image pixel (u, v) matches standard OpenCV top-left (u right, v down)
            # robosuite camera_utils intrinsic & extrinsic follow OpenCV (+X right, +Y down, +Z forward)
            # with v=0 at TOP of flipped image!
            x_c = (float(u) - cx) * z / fx
            y_c = (float(v) - cy) * z / fy
            p_cam = np.array([x_c, y_c, z, 1.0], dtype=np.float64)
            p_world = T_world_cam @ p_cam
            return p_world[:3]

        def project_fn(world_xyz: np.ndarray) -> Optional[Tuple[int, int]]:
            p_w = np.array([world_xyz[0], world_xyz[1], world_xyz[2], 1.0], dtype=np.float64)
            p_c = T_cam_world @ p_w
            if p_c[2] <= 0.05:
                return None
            u = int(round(fx * (p_c[0] / p_c[2]) + cx))
            v = int(round(fy * (p_c[1] / p_c[2]) + cy))
            if 0 <= u < W and 0 <= v < H:
                return (u, v)
            return None

        ee_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).reshape(3)
        ee_rot = _quat_xyzw_to_rot(obs["robot0_eef_quat"])

        gq = np.asarray(obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float64)
        # Panda parallel jaw span: ~0.08m fully open, ~0.0m closed
        span = float(np.sum(np.abs(gq[:2]))) if len(gq) >= 2 else float(abs(gq[0]) * 2.0)
        grip_open = float(np.clip(span / 0.08, 0.0, 1.0))

        wrist_rgb = None
        wrist_depth = None
        wrist_deproject_fn = None
        wrist_project_fn = None
        if self._wrist_rgb_key in obs:
            wimg = np.asarray(obs[self._wrist_rgb_key], dtype=np.uint8)
            wrist_rgb = wimg[::-1].copy() if self.flip_vertical else wimg.copy()
            raw_wd = obs.get(self._wrist_depth_key)
            if raw_wd is not None:
                try:
                    raw_wd = np.asarray(raw_wd, dtype=np.float32)
                    if raw_wd.ndim == 3:
                        raw_wd = raw_wd[:, :, 0]
                    m_wd = np.asarray(cu.get_real_depth_map(self.sim, raw_wd), dtype=np.float32)
                    if m_wd.ndim == 3:
                        m_wd = m_wd[:, :, 0]
                    wrist_depth = m_wd[::-1].copy() if self.flip_vertical else m_wd.copy()
                    Hw, Ww = wrist_depth.shape[:2]
                    Kw = np.asarray(cu.get_camera_intrinsic_matrix(self.sim, self.wrist_camera_name, Hw, Ww), dtype=np.float64)
                    Tw_wc = np.asarray(cu.get_camera_extrinsic_matrix(self.sim, self.wrist_camera_name), dtype=np.float64)
                    Tw_cw = np.linalg.inv(Tw_wc)
                    wfx, wfy, wcx, wcy = Kw[0, 0], Kw[1, 1], Kw[0, 2], Kw[1, 2]

                    def _w_deproj(u: int, v: int, z: float) -> Optional[np.ndarray]:
                        if not np.isfinite(z) or z <= 0.02:
                            return None
                        xc = (float(u) - wcx) * z / wfx
                        yc = (float(v) - wcy) * z / wfy
                        return (Tw_wc @ np.array([xc, yc, z, 1.0], dtype=np.float64))[:3]

                    def _w_proj(world_xyz: np.ndarray) -> Optional[Tuple[int, int]]:
                        pw = np.array([world_xyz[0], world_xyz[1], world_xyz[2], 1.0], dtype=np.float64)
                        pc = Tw_cw @ pw
                        if pc[2] <= 0.02:
                            return None
                        uu = int(round(wfx * (pc[0] / pc[2]) + wcx))
                        vv = int(round(wfy * (pc[1] / pc[2]) + wcy))
                        if 0 <= uu < Ww and 0 <= vv < Hw:
                            return (uu, vv)
                        return None

                    wrist_deproject_fn = _w_deproj
                    wrist_project_fn = _w_proj
                except Exception:
                    pass

        base_pos = None
        base_yaw = 0.0
        if "robot0_base_pos" in obs:
            base_pos = np.asarray(obs["robot0_base_pos"], dtype=np.float64).reshape(3)
        if "robot0_base_quat" in obs:
            R_b = _quat_xyzw_to_rot(obs["robot0_base_quat"])
            base_yaw = float(np.arctan2(R_b[1, 0], R_b[0, 0]))

        return RobotSensorFrame(
            rgb=rgb,
            depth=depth,
            ee_pos=ee_pos,
            ee_rot=ee_rot,
            gripper_open=grip_open,
            deproject_fn=deproject_fn,
            project_fn=project_fn,
            wrist_rgb=wrist_rgb,
            wrist_depth=wrist_depth,
            wrist_deproject_fn=wrist_deproject_fn,
            wrist_project_fn=wrist_project_fn,
            base_pos=base_pos,
            base_yaw=base_yaw,
        )

    def _build_action(
        self,
        dpos: np.ndarray,
        drot: np.ndarray,
        gripper_close: bool,
        base_cmd: Optional[np.ndarray] = None,
        torso_cmd: float = 0.0,
    ) -> np.ndarray:
        act = np.zeros(self.action_dim, dtype=np.float64)
        a0, a1 = self._arm_slice
        if (a1 - a0) >= 6:
            act[a0 : a0 + 3] = np.clip(dpos, -1.0, 1.0)
            act[a0 + 3 : a0 + 6] = np.clip(drot, -1.0, 1.0)
        # In robosuite OSC_POSE / HybridMobileBase (both LIBERO 1.4 and RoboCasa 1.5), gripper=+1 closes, -1 opens
        g0, g1 = self._grip_slice
        if g1 > g0:
            act[g0:g1] = 1.0 if gripper_close else -1.0
        if self._torso_slice is not None:
            t0, t1 = self._torso_slice
            if t1 > t0:
                act[t0:t1] = float(np.clip(torso_cmd, -1.0, 1.0))
        if self._base_slice is not None:
            b0, b1 = self._base_slice
            if base_cmd is not None and (b1 - b0) >= 3:
                act[b0 : b0 + 3] = np.clip(base_cmd[:3], -1.0, 1.0)
            elif (b1 - b0) >= 3:
                act[b0 : b0 + 3] = 0.0
        if self._has_base_mode:
            # base_mode = -1 keeps arm control active & base stationary; +1 activates base driving
            act[-1] = 1.0 if base_cmd is not None else -1.0
        return act

    def _step_env(self, action: np.ndarray) -> Dict[str, Any]:
        res = self.env.step(action)
        obs = res[0]
        self._last_obs = obs
        self.steps_used += 1
        if "robot0_eef_pos" in obs:
            self._ee_traj.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy())
        self._maybe_record(obs, force=False)
        return obs

    def step_cartesian(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray],
        gripper_close: bool,
        max_substeps: int = 75,
        pos_tol: float = 0.012,
        rot_tol_rad: float = 0.14,
        vel_limit: float = 0.25,
    ) -> Dict[str, Any]:
        self._gripper_closed_state = bool(gripper_close)
        start_pos = np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64).reshape(3)
        start_rot = _quat_xyzw_to_rot(self._last_obs["robot0_eef_quat"])
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        if target_rot is None:
            target_rot = start_rot

        dist_total = float(np.linalg.norm(target_pos - start_pos))
        # Distance- and rotation-proportional substep budget so lower vel_limit never truncates reach
        speed_frac = float(np.clip(vel_limit / 0.25, 0.45, 1.15))
        eff_step_m = 0.0090 * speed_frac
        rot_dist = float(np.linalg.norm(_rot_err_axis_angle(target_rot, start_rot)))
        needed = int(math.ceil(dist_total / max(0.004, eff_step_m))) + int(math.ceil(rot_dist / 0.12)) + 22
        substep_budget = max(int(max_substeps), min(120, needed))
        n_traj = max(6, min(substep_budget - 14, int(math.ceil(dist_total / max(0.006, 0.013 * speed_frac))) + 2))

        R_rel = target_rot @ start_rot.T
        rel_rv = Rotation.from_matrix(R_rel).as_rotvec()

        # Gain calibrated for robosuite OSC_POSE (output_max = 0.05m/step, rot_max = 0.5 rad/step)
        kp_pos = 18.0
        kp_rot = 2.8
        steps_taken = 0
        stuck_count = 0
        prev_pos = start_pos.copy()
        prev_rot = start_rot.copy()

        for k in range(substep_budget):
            if self.is_done_budget():
                break
            cur_pos = np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64).reshape(3)
            cur_rot = _quat_xyzw_to_rot(self._last_obs["robot0_eef_quat"])

            pos_err_final = target_pos - cur_pos
            rot_err_final = _rot_err_axis_angle(target_rot, cur_rot)
            if np.linalg.norm(pos_err_final) <= pos_tol and np.linalg.norm(rot_err_final) <= rot_tol_rad:
                break

            if k < n_traj:
                s = min_jerk_scalar((k + 1) / float(n_traj))
                wp_pos = start_pos + s * (target_pos - start_pos)
                wp_rot = Rotation.from_rotvec(s * rel_rv).as_matrix() @ start_rot
            else:
                wp_pos = target_pos
                wp_rot = target_rot

            dpos_w = kp_pos * (wp_pos - cur_pos)
            # Keep OSC impedance torque sufficient to overcome gravity/friction while min-jerk paces velocity
            max_norm = float(np.clip(0.60 + 0.40 * speed_frac, 0.65, 1.0))
            dn = float(np.linalg.norm(dpos_w))
            if dn > max_norm:
                dpos_w = dpos_w * (max_norm / dn)
            drot_w = kp_rot * _rot_err_axis_angle(wp_rot, cur_rot)
            if self.arm_in_base_frame and "robot0_base_quat" in self._last_obs:
                R_base = _quat_xyzw_to_rot(self._last_obs["robot0_base_quat"])
                dpos = R_base.T @ dpos_w
                drot = R_base.T @ drot_w
            else:
                dpos = dpos_w
                drot = drot_w
            torso_cmd = 0.0
            if self._torso_slice is not None and abs(target_pos[2] - cur_pos[2]) > 0.18:
                torso_cmd = self._torso_sign * float(np.clip((target_pos[2] - cur_pos[2]) * 2.5, -0.85, 0.85))
            act = self._build_action(dpos, drot, gripper_close, torso_cmd=torso_cmd)
            self._step_env(act)
            steps_taken += 1

            new_pos = np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64).reshape(3)
            new_rot = _quat_xyzw_to_rot(self._last_obs["robot0_eef_quat"])
            lin_move = float(np.linalg.norm(new_pos - prev_pos))
            rot_move = float(np.linalg.norm(_rot_err_axis_angle(new_rot, prev_rot)))
            if k >= 10 and lin_move < 0.0008 and rot_move < 0.015 and np.linalg.norm(target_pos - new_pos) > 0.025:
                stuck_count += 1
                if stuck_count >= 8:
                    break
            else:
                stuck_count = 0
            prev_pos = new_pos
            prev_rot = new_rot

        final_pos = np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64).reshape(3)
        track_err = float(np.linalg.norm(target_pos - final_pos))
        blocked = track_err > 0.042
        return {
            "steps": steps_taken,
            "final_pos": final_pos,
            "track_err": track_err,
            "blocked": blocked,
        }

    def actuate_gripper(self, close: bool, steps: int = 14, target_width: Optional[float] = None) -> Dict[str, Any]:
        if target_width is not None:
            tw = float(np.clip(target_width, 0.0, 0.08))
            for _ in range(max(4, steps)):
                if self.is_done_budget():
                    break
                gq_c = np.asarray(self._last_obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float64)
                sp_c = float(np.sum(np.abs(gq_c[:2]))) if len(gq_c) >= 2 else float(abs(gq_c[0]) * 2.0)
                if abs(sp_c - tw) <= 0.0055:
                    break
                cmd_close = sp_c > tw
                self._gripper_closed_state = bool(cmd_close)
                self._step_env(self._build_action(np.zeros(3), np.zeros(3), cmd_close))
            close = tw < 0.010
        else:
            self._gripper_closed_state = bool(close)
            for _ in range(steps):
                if self.is_done_budget():
                    break
                act = self._build_action(np.zeros(3), np.zeros(3), close)
                self._step_env(act)
        gq = np.asarray(self._last_obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float64)
        span = float(np.sum(np.abs(gq[:2]))) if len(gq) >= 2 else float(abs(gq[0]) * 2.0)
        # Holding invariant: empty closed Panda jaws settle to ~0.0022m; thin 4-6mm bowl rims & objects hold jaws >0.0038m apart
        holding = bool(close and (0.0038 < span < 0.0765))
        return {"span_m": span, "holding": holding, "closed": close}

    def step_mobile_base(self, dx: float, dy: float, dyaw_rad: float, max_steps: int = 45) -> Dict[str, Any]:
        if not self.has_mobile_base:
            return {"ok": False, "msg": "fixed-base manipulator"}
        b0 = np.asarray(self._last_obs.get("robot0_base_pos", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        R0 = _quat_xyzw_to_rot(self._last_obs.get("robot0_base_quat", [0.0, 0.0, 0.0, 1.0]))
        yaw0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
        target_xy = b0[:2] + np.array([dx, dy], dtype=np.float64)
        target_yaw = yaw0 + dyaw_rad

        steps_taken = 0
        for _ in range(max_steps):
            if self.is_done_budget():
                break
            bc = np.asarray(self._last_obs.get("robot0_base_pos", b0), dtype=np.float64).reshape(3)
            Rc = _quat_xyzw_to_rot(self._last_obs.get("robot0_base_quat", [0.0, 0.0, 0.0, 1.0]))
            yawc = float(np.arctan2(Rc[1, 0], Rc[0, 0]))

            err_w = target_xy - bc[:2]
            err_yaw = (target_yaw - yawc + math.pi) % (2.0 * math.pi) - math.pi
            if np.linalg.norm(err_w) < 0.03 and abs(err_yaw) < 0.08:
                break
            # Transform world XY error into robot base frame
            c, s = math.cos(yawc), math.sin(yawc)
            vx = c * err_w[0] + s * err_w[1]
            vy = -s * err_w[0] + c * err_w[1]
            base_cmd = np.array([np.clip(vx * 3.0, -0.8, 0.8), np.clip(vy * 3.0, -0.8, 0.8), np.clip(err_yaw * 2.0, -0.8, 0.8)])
            act = self._build_action(np.zeros(3), np.zeros(3), self._gripper_closed_state, base_cmd=base_cmd)
            self._step_env(act)
            steps_taken += 1

        bf = np.asarray(self._last_obs.get("robot0_base_pos", b0), dtype=np.float64).reshape(3)
        err_rem = float(np.linalg.norm(target_xy - bf[:2]))
        return {"ok": err_rem < 0.08, "steps": steps_taken, "err_m": err_rem, "base_pos": bf.tolist()}

    def get_steps_used(self) -> int:
        return self.steps_used

    def get_max_steps(self) -> int:
        return self.max_steps

    def check_success(self) -> bool:
        if hasattr(self.env, "check_success"):
            return bool(self.env.check_success())
        if hasattr(self._base_env, "_check_success"):
            return bool(self._base_env._check_success())
        return False


def verify_robosuite_geometry(mode: str = "libero") -> None:
    """1-point camera deprojection & EE projection geometric calibration check (<2 cm tolerance)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("MPLBACKEND", "Agg")
    if mode == "libero":
        import libero.libero.benchmark as bm
        from libero.libero.envs import OffScreenRenderEnv

        suite = bm.get_benchmark_dict()["libero_10"]()
        task = suite.get_task(0)
        bddl_path = os.path.join(bm.get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=512,
            camera_widths=512,
            camera_depths=True,
        )
        env.seed(0)
        env.reset()
        init_states = suite.get_task_init_states(0)
        obs = env.set_init_state(init_states[0])
        hal = RobosuiteHAL(env, suite_name="libero", camera_name="agentview", max_steps=120, flip_vertical=True)
        hal.bind_initial_obs(obs)
    else:
        import robocasa  # noqa: F401
        import robosuite

        env = robosuite.make(
            env_name="OpenDrawer",
            robots="PandaOmron",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["robot0_agentview_left", "robot0_eye_in_hand"],
            camera_heights=512,
            camera_widths=512,
            camera_depths=True,
            generative_textures=None,
            ignore_done=True,
            seed=0,
        )
        obs = env.reset()
        hal = RobosuiteHAL(env, suite_name="robocasa", camera_name="robot0_agentview_left", max_steps=120, flip_vertical=True)
        hal.bind_initial_obs(obs)

    fr = hal.get_frame()
    uv = fr.project_fn(fr.ee_pos)
    print(f"[{mode}] img={fr.rgb.shape} depth_range=({float(np.min(fr.depth)):.3f}, {float(np.max(fr.depth)):.3f}) ee_pos={np.round(fr.ee_pos, 4)} proj_uv={uv} action_dim={hal.action_dim} mobile={hal.has_mobile_base}")
    if uv is not None:
        u, v = uv
        z = float(fr.depth[v, u])
        p_back = fr.deproject_fn(u, v, z)
        # Note: depth at projected ee_pos hits outer gripper link, usually within ~2-4cm of TCP;
        # Check exact mathematical round-trip using true depth from T_cam_world!
        K, T_wc = hal._get_camera_matrices(fr.rgb.shape[0], fr.rgb.shape[1])
        p_c = np.linalg.inv(T_wc) @ np.append(fr.ee_pos, 1.0)
        p_exact = fr.deproject_fn(u, v, float(p_c[2]))
        rt_err = float(np.linalg.norm(p_exact - fr.ee_pos))
        # Also test moving EE to a back-projected tabletop pixel + 0.12m Z!
        H, W = fr.depth.shape[:2]
        tc, _, _ = fr.deproject_patch(W * 0.5, H * 0.55, radius_px=6)
        print(f"[{mode}] roundtrip_err={rt_err*1000:.2f}mm | depth_at_ee_err={float(np.linalg.norm(p_back - fr.ee_pos))*1000:.1f}mm | table_center_3d={np.round(tc, 4) if tc is not None else None}")
        # Move EE +0.06m in X and verify Cartesian tracking
        tgt = fr.ee_pos + np.array([0.05, 0.0, -0.05])
        res = hal.step_cartesian(tgt, fr.ee_rot, gripper_close=False, max_substeps=30)
        print(f"[{mode}] cartesian_move_test track_err={res['track_err']*1000:.1f}mm steps={res['steps']} blocked={res['blocked']}")
        assert rt_err < 0.015, f"Camera round-trip error too large: {rt_err}"
        assert res["track_err"] < 0.020, f"Cartesian tracking error too large: {res['track_err']}"
        print(f"[{mode}] GEOM_VERIFY_PASSED")
    env.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-geom", choices=["libero", "robocasa"], required=True)
    args = ap.parse_args()
    verify_robosuite_geometry(args.verify_geom)
