#!/usr/bin/env python3
"""hal_calvin.py - Strictly Non-Privileged PyBullet HAL for CALVIN (`PlayTableSimEnv`, `calvin_scene_D`).

Uses ONLY CALVIN's static/gripper RGB-D observations + `StaticCamera.deproject()`/`project()`
and robot proprioception (`robot_obs`: TCP pos, TCP euler, gripper opening width).
ZERO privileged scene object/block/drawer/button ground truth is ever read by the agent!
"""
import contextlib
import importlib.util
import math
import os
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from hal_base import BaseManipulatorHAL, RobotSensorFrame, min_jerk_scalar


def load_calvin_official_sequences(num_sequences: int = 100) -> List[Tuple[Dict[str, Any], Tuple[str, ...]]]:
    """Load official deterministic CALVIN 5-subtask evaluation chains without needing calvin_models/PyTorch Lightning."""
    u = types.ModuleType("calvin_agent.evaluation.utils")

    @contextlib.contextmanager
    def temp_seed(seed):
        state = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(state)

    u.temp_seed = temp_seed
    sys.modules["calvin_agent"] = types.ModuleType("calvin_agent")
    sys.modules["calvin_agent.evaluation"] = types.ModuleType("calvin_agent.evaluation")
    sys.modules["calvin_agent.evaluation.utils"] = u

    # Make multistep_sequences importable cleanly for single-process deterministic generation
    eval_dir = os.environ.get("CALVIN_EVAL_DIR", "/content/calvin_eval/calvin_models/calvin_agent/evaluation")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    import multistep_sequences as ms  # type: ignore

    # Generate deterministically in single process to avoid multiprocessing fork pickling issues
    possible_conditions = {
        "led": [0, 1],
        "lightbulb": [0, 1],
        "slider": ["right", "left"],
        "drawer": ["closed", "open"],
        "red_block": ["table", "slider_right", "slider_left"],
        "blue_block": ["table", "slider_right", "slider_left"],
        "pink_block": ["table", "slider_right", "slider_left"],
        "grasped": [0],
    }
    f = lambda l: l.count("table") in [1, 2] and l.count("slider_right") < 2 and l.count("slider_left") < 2
    value_combinations = list(
        filter(
            f,
            __import__("itertools").product(*possible_conditions.values()),
        )
    )
    initial_states = [dict(zip(possible_conditions.keys(), vals)) for vals in value_combinations]
    num_seq_per_state = list(map(len, np.array_split(range(num_sequences), len(initial_states))))
    results = []
    for st, n_s in zip(initial_states, num_seq_per_state):
        if n_s > 0:
            seqs = ms.get_sequences_for_state2((st, n_s, 0))
            for item in seqs:
                results.append((st, tuple(item.tolist()) if hasattr(item, "tolist") else tuple(item)))
    return results[:num_sequences]


def make_calvin_env(scene_name: str = "calvin_scene_D"):
    """Instantiate headless PyBullet CALVIN PlayTableSimEnv + official Tasks oracle + language map via official Hydra compose."""
    import hydra
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    import yaml

    cfg_root = os.path.join(os.environ.get("CALVIN_ENV_ROOT", "/content/calvin_env"), "conf")
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(config_dir=cfg_root, version_base=None):
        cfg = hydra.compose(
            config_name="config_data_collection",
            overrides=[
                "hydra/job_logging=disabled",
                "hydra/hydra_logging=disabled",
                f"scene={scene_name}",
                "cameras=static_and_gripper",
                "env.show_gui=false",
                "use_vr=false",
                "env.use_egl=false",
                "env.use_scene_info=true",
                f"data_path={os.path.join(os.environ.get('CALVIN_ENV_ROOT', '/content/calvin_env'), 'data')}",
            ],
        )
    env = hydra.utils.instantiate(cfg.env)
    tasks_cfg = OmegaConf.load(f"{cfg_root}/tasks/new_playtable_tasks.yaml")
    task_oracle = hydra.utils.instantiate(tasks_cfg)
    val_ann = yaml.safe_load(
        open(os.environ.get("CALVIN_VAL_ANNOTATIONS", "/content/calvin_eval/calvin_models/conf/annotations/new_playtable_validation.yaml"), "r")
    )
    return env, task_oracle, val_ann


class CalvinHAL(BaseManipulatorHAL):
    """Non-privileged PyBullet HAL for CALVIN PlayTableSimEnv."""

    def __init__(
        self,
        env: Any,
        max_steps: int = 360,
        record_frames: bool = False,
        record_stride: int = 4,
    ) -> None:
        self.env = env
        self.suite_name = "calvin"
        self.has_mobile_base = False
        self.control_hz = 30.0
        self.max_steps = int(max_steps)
        self.record_frames = bool(record_frames)
        self.record_stride = max(1, int(record_stride))
        self.recorded_rgb: List[np.ndarray] = []

        self.steps_used = 0
        self._last_obs: Dict[str, Any] = {}
        self._gripper_closed_state = False
        self.static_cam = env.cameras[0]
        self.default_top_rot = Rotation.from_euler("xyz", [math.pi, 0.0, math.pi / 2.0]).as_matrix()

    def bind_obs(self, obs: Dict[str, Any], reset_step_budget: bool = True) -> None:
        self._last_obs = obs
        if reset_step_budget:
            self.steps_used = 0
        # Capture nominal downward TCP orientation
        rob = np.asarray(obs["robot_obs"], dtype=np.float64)
        self.default_top_rot = Rotation.from_euler("xyz", rob[3:6]).as_matrix()
        self._maybe_record(obs, force=True)

    def _maybe_record(self, obs: Dict[str, Any], force: bool = False) -> None:
        if not self.record_frames:
            return
        if not force and (self.steps_used % self.record_stride != 0):
            return
        rgb = obs.get("rgb_obs", {}).get("rgb_static")
        if rgb is not None:
            self.recorded_rgb.append(np.asarray(rgb, dtype=np.uint8).copy())

    def get_frame(self) -> RobotSensorFrame:
        obs = self._last_obs
        rgb = np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8).copy()
        depth = np.asarray(obs["depth_obs"]["depth_static"], dtype=np.float32).copy()
        wrist_rgb = obs["rgb_obs"].get("rgb_gripper")
        if wrist_rgb is not None:
            wrist_rgb = np.asarray(wrist_rgb, dtype=np.uint8).copy()
        wrist_depth = obs.get("depth_obs", {}).get("depth_gripper")
        if wrist_depth is not None:
            wrist_depth = np.asarray(wrist_depth, dtype=np.float32).copy()

        rob = np.asarray(obs["robot_obs"], dtype=np.float64)
        ee_pos = rob[0:3].copy()
        ee_rot = Rotation.from_euler("xyz", rob[3:6]).as_matrix()
        # rob[6] is opening width in [0, 0.08]
        grip_open = float(np.clip(rob[6] / 0.08, 0.0, 1.0))

        cam = self.static_cam
        H, W = depth.shape[:2]

        def deproject_fn(u: int, v: int, z: float) -> Optional[np.ndarray]:
            if not np.isfinite(z) or z <= 0.05:
                return None
            uu = max(0, min(W - 1, int(u)))
            vv = max(0, min(H - 1, int(v)))
            # Use official StaticCamera.deproject with exact depth value
            d_tmp = depth
            if abs(float(depth[vv, uu]) - z) > 1e-4:
                # Recompute with exact requested z using camera viewMatrix
                T_world_cam = np.linalg.inv(np.array(cam.viewMatrix).reshape((4, 4)).T)
                foc = cam.height / (2.0 * np.tan(np.deg2rad(cam.fov) / 2.0))
                x = (uu - cam.width // 2) * z / foc
                y = -(vv - cam.height // 2) * z / foc
                return (T_world_cam @ np.array([x, y, -z, 1.0]))[:3]
            return np.asarray(cam.deproject((uu, vv), d_tmp, homogeneous=False), dtype=np.float64)

        def project_fn(world_xyz: np.ndarray) -> Optional[Tuple[int, int]]:
            pt = np.array([world_xyz[0], world_xyz[1], world_xyz[2], 1.0], dtype=np.float64)
            u, v = cam.project(pt)
            u, v = int(u), int(v)
            if 0 <= u < W and 0 <= v < H:
                return (u, v)
            return None

        wrist_deproject_fn = None
        wrist_project_fn = None
        if wrist_depth is not None and len(getattr(self.env, "cameras", [])) > 1:
            gcam = self.env.cameras[1]
            vm = getattr(gcam, "view_matrix", None)
            if vm is None:
                vm = getattr(gcam, "viewMatrix", None)
            pm = getattr(gcam, "projection_matrix", None)
            if pm is None:
                pm = getattr(gcam, "projectionMatrix", None)
            if vm is not None:
                Hw, Ww = wrist_depth.shape[:2]
                Tw_wc = np.linalg.inv(np.array(vm, dtype=np.float64).reshape((4, 4)).T)
                wfoc = float(Hw) / (2.0 * math.tan(math.radians(float(gcam.fov)) / 2.0))
                view_m = np.array(vm, dtype=np.float64).reshape((4, 4)).T
                persp_m = np.array(pm, dtype=np.float64).reshape((4, 4)).T if pm is not None else None

                def _w_deproj(u: int, v: int, z: float) -> Optional[np.ndarray]:
                    if not np.isfinite(z) or z <= 0.02:
                        return None
                    xc = (float(u) - Ww // 2) * z / wfoc
                    yc = -(float(v) - Hw // 2) * z / wfoc
                    return (Tw_wc @ np.array([xc, yc, -z, 1.0], dtype=np.float64))[:3]

                def _w_proj(world_xyz: np.ndarray) -> Optional[Tuple[int, int]]:
                    if persp_m is None:
                        return None
                    pt = np.array([world_xyz[0], world_xyz[1], world_xyz[2], 1.0], dtype=np.float64)
                    pc = view_m @ pt
                    if -pc[2] <= 0.02:
                        return None
                    wpt = persp_m @ pc
                    if abs(wpt[-1]) < 1e-8:
                        return None
                    wpt = wpt / wpt[-1]
                    wpt[:3] = (wpt[:3] + 1.0) / 2.0
                    uu = int(math.floor(wpt[0] * Ww))
                    vv = int(math.floor((1.0 - wpt[1]) * Hw))
                    if 0 <= uu < Ww and 0 <= vv < Hw:
                        return (uu, vv)
                    return None

                wrist_deproject_fn = _w_deproj
                wrist_project_fn = _w_proj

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
        )

    def _step_rel(self, dpos_norm: np.ndarray, dorn_norm: np.ndarray, gripper_close: bool) -> Dict[str, Any]:
        # CALVIN relative action: 7-tuple (dx, dy, dz, drx, dry, drz, gripper) where gripper=-1 close, +1 open!
        grip_val = -1.0 if gripper_close else 1.0
        act = np.concatenate([
            np.clip(dpos_norm, -1.0, 1.0),
            np.clip(dorn_norm, -1.0, 1.0),
            np.array([grip_val], dtype=np.float64),
        ])
        obs, _, _, _ = self.env.step(act)
        self._last_obs = obs
        self.steps_used += 1
        self._maybe_record(obs, force=False)
        return obs

    def step_cartesian(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray],
        gripper_close: bool,
        max_substeps: int = 65,
        pos_tol: float = 0.014,
        rot_tol_rad: float = 0.16,
        vel_limit: float = 0.25,
    ) -> Dict[str, Any]:
        self._gripper_closed_state = bool(gripper_close)
        rob0 = np.asarray(self._last_obs["robot_obs"], dtype=np.float64)
        start_pos = rob0[0:3].copy()
        start_rot = Rotation.from_euler("xyz", rob0[3:6]).as_matrix()
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        if target_rot is None:
            target_rot = start_rot

        # CALVIN max_rel_pos = 0.02m/step, max_rel_orn = 0.05 rad/step
        dist_total = float(np.linalg.norm(target_pos - start_pos))
        step_m = 0.018 * float(np.clip(vel_limit / 0.25, 0.4, 1.0))
        substep_budget = max(int(max_substeps), min(105, int(math.ceil(dist_total / max(0.006, step_m * 0.75))) + 20))
        n_traj = max(6, min(substep_budget - 10, int(math.ceil(dist_total / max(0.008, step_m))) + 2))
        rel_rv = Rotation.from_matrix(target_rot @ start_rot.T).as_rotvec()

        steps_taken = 0
        stuck_count = 0
        prev_pos = start_pos.copy()
        prev_rot = start_rot.copy()

        for k in range(substep_budget):
            if self.is_done_budget():
                break
            rob = np.asarray(self._last_obs["robot_obs"], dtype=np.float64)
            cur_pos = rob[0:3]
            cur_eul = rob[3:6]
            cur_rot = Rotation.from_euler("xyz", cur_eul).as_matrix()

            pos_err_final = target_pos - cur_pos
            rot_err_final = Rotation.from_matrix(target_rot @ cur_rot.T).as_rotvec()
            if np.linalg.norm(pos_err_final) <= pos_tol and np.linalg.norm(rot_err_final) <= rot_tol_rad:
                break

            if k < n_traj:
                s = min_jerk_scalar((k + 1) / float(n_traj))
                wp_pos = start_pos + s * (target_pos - start_pos)
                wp_rot = Rotation.from_rotvec(s * rel_rv).as_matrix() @ start_rot
            else:
                wp_pos = target_pos
                wp_rot = target_rot

            # Convert desired delta into CALVIN normalized [-1, 1] relative action (1.0 == 0.02m, 0.05 rad)
            dpos_norm = (wp_pos - cur_pos) / 0.02
            wp_eul = Rotation.from_matrix(wp_rot).as_euler("xyz")
            deul = (wp_eul - cur_eul + math.pi) % (2.0 * math.pi) - math.pi
            dorn_norm = deul / 0.05
            self._step_rel(dpos_norm, dorn_norm, gripper_close)
            steps_taken += 1

            rob_new = np.asarray(self._last_obs["robot_obs"], dtype=np.float64)
            new_pos = rob_new[0:3]
            new_rot = Rotation.from_euler("xyz", rob_new[3:6]).as_matrix()
            lin_move = float(np.linalg.norm(new_pos - prev_pos))
            rot_move = float(np.linalg.norm(Rotation.from_matrix(new_rot @ prev_rot.T).as_rotvec()))
            if k >= 10 and lin_move < 0.0008 and rot_move < 0.015 and np.linalg.norm(target_pos - new_pos) > 0.025:
                stuck_count += 1
                if stuck_count >= 8:
                    break
            else:
                stuck_count = 0
            prev_pos = new_pos
            prev_rot = new_rot

        final_pos = np.asarray(self._last_obs["robot_obs"], dtype=np.float64)[0:3]
        track_err = float(np.linalg.norm(target_pos - final_pos))
        return {
            "steps": steps_taken,
            "final_pos": final_pos,
            "track_err": track_err,
            "blocked": track_err > 0.042,
        }

    def actuate_gripper(self, close: bool, steps: int = 12, target_width: Optional[float] = None) -> Dict[str, Any]:
        if target_width is not None:
            tw = float(np.clip(target_width, 0.0, 0.08))
            for _ in range(max(4, steps)):
                if self.is_done_budget():
                    break
                w_c = float(self._last_obs["robot_obs"][6])
                if abs(w_c - tw) <= 0.0055:
                    break
                cmd_close = w_c > tw
                self._gripper_closed_state = bool(cmd_close)
                self._step_rel(np.zeros(3), np.zeros(3), cmd_close)
            close = tw < 0.010
        else:
            self._gripper_closed_state = bool(close)
            for _ in range(steps):
                if self.is_done_budget():
                    break
                self._step_rel(np.zeros(3), np.zeros(3), close)
        width = float(self._last_obs["robot_obs"][6])
        holding = bool(close and (0.0075 < width < 0.0765))
        return {"span_m": width, "holding": holding, "closed": close}

    def get_steps_used(self) -> int:
        return self.steps_used

    def get_max_steps(self) -> int:
        return self.max_steps

    def check_success(self) -> bool:
        return False  # Evaluated externally by official CALVIN task_oracle.get_task_info_for_set()


def verify_calvin_geometry() -> None:
    """1-point camera deprojection & relative TCP tracking check (<2 cm tolerance)."""
    env, task_oracle, val_ann = make_calvin_env()
    seqs = load_calvin_official_sequences(10)
    print(f"[calvin] loaded {len(seqs)} official 5-task chains; seq0={seqs[0][1]}")
    obs = env.reset()
    hal = CalvinHAL(env, max_steps=120)
    hal.bind_obs(obs)
    fr = hal.get_frame()
    uv = fr.project_fn(fr.ee_pos)
    print(f"[calvin] img={fr.rgb.shape} depth_range=({float(np.min(fr.depth)):.3f}, {float(np.max(fr.depth)):.3f}) ee_pos={np.round(fr.ee_pos, 4)} proj_uv={uv}")
    assert uv is not None, "EE did not project into static camera"
    # Verify exact mathematical round-trip using camera viewMatrix Z
    T_cw = np.array(hal.static_cam.viewMatrix).reshape((4, 4)).T
    p_c = T_cw @ np.append(fr.ee_pos, 1.0)
    p_exact = fr.deproject_fn(uv[0], uv[1], float(-p_c[2]))
    rt_err = float(np.linalg.norm(p_exact - fr.ee_pos))
    tgt = fr.ee_pos + np.array([0.05, 0.05, -0.04])
    res = hal.step_cartesian(tgt, fr.ee_rot, gripper_close=False, max_substeps=35)
    print(f"[calvin] roundtrip_err={rt_err*1000:.2f}mm | cartesian_move_test track_err={res['track_err']*1000:.1f}mm steps={res['steps']} blocked={res['blocked']}")
    assert rt_err < 0.015, f"CALVIN round-trip error too large: {rt_err}"
    assert res["track_err"] < 0.020, f"CALVIN tracking error too large: {res['track_err']}"
    print("[calvin] GEOM_VERIFY_PASSED")
    env.close()


if __name__ == "__main__":
    verify_calvin_geometry()
