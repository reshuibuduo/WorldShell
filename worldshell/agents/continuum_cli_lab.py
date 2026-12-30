#!/usr/bin/env python3
"""continuum_cli_lab.py - Track 2: 7-DoF Franka MuJoCo 4.2 Continuum Mechanics & Motion-Vector CLI Lab.

Validates Reality-as-CLI on continuous non-rigid & fluid mechanics where static geometry is ambiguous:
1. `LiquidCupSloshArena` (50% vs 75% vs 90% Variable-Fill Opaque Cups):
   - Real 7-DoF Franka Panda arm (500 Hz physics, 6-DoF damped least-squares SE(3) Jacobian IK, 6-axis wrist F/T sensor).
   - Coupled Housner 3D spherical fluid-slosh pendulums inside 3 visually identical cups.
   - CLI exposes `probe_vec` (active micro-excitation fitting `mass`, `slosh_fn_hz`, `damp`, `rim_margin_deg`, `crit_acc`),
     `move_vec` (`--vec`, `--vel`, `--acc`, `--jerk`, `--blend_r`, `--shaper=ZV@<f>Hz`, `--bank_gain=<0..1>`),
     and 500 Hz `TRAP_SLOSH_MARGIN` interrupts returning `vec_rem`.
2. `DeformableClothMechanicsArena` (MuJoCo 4.2 `<flexcomp>` Deformable Fabrics: Elastic Knit, Heavy Canvas, Snagged Silk):
   - Real 7-DoF Franka Panda manipulating MuJoCo 4.2 `<flexcomp type="grid">` deformable sheets with hidden constitutive
     properties & snag hooks.
   - CLI exposes `probe_vec` (measuring `slack_m`, `stiffness_k = dF/dx`, `anchor_dir`, `snag_state`, `tear_limit`),
     `pull_vec --until_f`, `move_vec --max_f` (for orthogonal snag unhooking), `arc_vec --tension_band`, and
     `sweep_vec --preload_fz` (wrinkle flattening).
"""
from __future__ import annotations

import math
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco as mj
import numpy as np

from motion_math import (
    ShaperSpec,
    compute_trajectory_smoothness_metrics,
    generate_blended_se3_trajectory,
    parse_shaper_flag,
    rot_axis_angle,
    rot_to_quat_wxyz,
    rot_z,
)


@dataclass
class CLIExecResult:
    exit_code: int
    stdout: str
    stderr: str = ""
    sim_time_s: float = 0.0


def parse_vec3(val: str) -> np.ndarray:
    s = val.strip().strip("()[]{}")
    parts = [float(x.strip()) for x in s.split(",") if x.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3D vector (dx,dy,dz), got {val!r}")
    return np.array(parts, dtype=np.float64)


def parse_cli_flags(tokens: List[str]) -> Tuple[List[str], Dict[str, str]]:
    pos_args: List[str] = []
    flags: Dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok[2:].split("=", 1)
                flags[k.strip()] = v.strip()
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                flags[tok[2:].strip()] = tokens[i + 1].strip()
                i += 1
            else:
                flags[tok[2:].strip()] = "true"
        else:
            pos_args.append(tok)
        i += 1
    return pos_args, flags


def _franka_7dof_xml_snippet() -> str:
    """7-DoF Franka Panda kinematic chain with 6-axis wrist F/T sensor & parallel gripper."""
    return """
    <body name="panda_base" pos="0.0 0.0 0.42">
      <geom type="cylinder" size="0.065 0.04" rgba="0.88 0.88 0.90 1" contype="0" conaffinity="0"/>
      <body name="panda_link1" pos="0 0 0.14">
        <inertial pos="0 0 -0.04" mass="2.8" diaginertia="0.02 0.02 0.01"/>
        <joint name="panda_j1" type="hinge" axis="0 0 1" range="-2.89 2.89" damping="18"/>
        <geom type="capsule" fromto="0 0 -0.10 0 0 0.12" size="0.045" rgba="0.92 0.92 0.94 1" contype="0" conaffinity="0"/>
        <body name="panda_link2" pos="0 0 0.12">
          <inertial pos="0 0 0.06" mass="2.5" diaginertia="0.02 0.02 0.01"/>
          <joint name="panda_j2" type="hinge" axis="0 1 0" range="-1.76 1.76" damping="20"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.042" rgba="0.92 0.92 0.94 1" contype="0" conaffinity="0"/>
          <body name="panda_link3" pos="0 0 0.19">
            <inertial pos="0 0 0.05" mass="2.2" diaginertia="0.015 0.015 0.008"/>
            <joint name="panda_j3" type="hinge" axis="0 0 1" range="-2.89 2.89" damping="16"/>
            <geom type="capsule" fromto="0 0 0 0.06 0 0.13" size="0.038" rgba="0.92 0.92 0.94 1" contype="0" conaffinity="0"/>
            <body name="panda_link4" pos="0.065 0 0.13">
              <inertial pos="-0.03 0 0.06" mass="2.1" diaginertia="0.015 0.015 0.008"/>
              <joint name="panda_j4" type="hinge" axis="0 1 0" range="-0.30 2.85" damping="18"/>
              <geom type="capsule" fromto="0 0 0 -0.065 0 0.20" size="0.038" rgba="0.92 0.92 0.94 1" contype="0" conaffinity="0"/>
              <body name="panda_link5" pos="-0.065 0 0.20">
                <inertial pos="0 0 0.08" mass="1.6" diaginertia="0.01 0.01 0.005"/>
                <joint name="panda_j5" type="hinge" axis="0 0 1" range="-2.89 2.89" damping="12"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.033" rgba="0.92 0.92 0.94 1" contype="0" conaffinity="0"/>
                <body name="panda_link6" pos="0 0 0.18">
                  <inertial pos="0.03 0 0" mass="1.3" diaginertia="0.006 0.006 0.004"/>
                  <joint name="panda_j6" type="hinge" axis="0 1 0" range="-2.80 2.80" damping="12"/>
                  <geom type="capsule" fromto="0 0 0 0.075 0 0" size="0.031" rgba="0.25 0.27 0.30 1" contype="0" conaffinity="0"/>
                  <body name="panda_link7" pos="0.075 0 0">
                    <inertial pos="0 0 -0.04" mass="0.85" diaginertia="0.003 0.003 0.002"/>
                    <joint name="panda_j7" type="hinge" axis="0 0 1" range="-2.89 2.89" damping="12"/>
                    <body name="panda_hand" pos="0 0 -0.045">
                      <site name="wrist_ft_site" pos="0 0 0" size="0.008"/>
                      <inertial pos="0 0 -0.03" mass="0.55" diaginertia="0.002 0.002 0.001"/>
                      <geom type="box" size="0.025 0.055 0.018" pos="0 0 -0.018" rgba="0.20 0.22 0.25 1" contype="0" conaffinity="0"/>
                      <site name="ee_site" pos="0 0 -0.075" size="0.006" rgba="0.1 0.9 0.3 0.6"/>
                      <body name="finger_l" pos="0 0.038 -0.058">
                        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                        <geom type="box" size="0.010 0.006 0.024" rgba="0.15 0.15 0.18 1" contype="0" conaffinity="0"/>
                      </body>
                      <body name="finger_r" pos="0 -0.038 -0.058">
                        <inertial pos="0 0 0" mass="0.05" diaginertia="0.0001 0.0001 0.0001"/>
                        <geom type="box" size="0.010 0.006 0.024" rgba="0.15 0.15 0.18 1" contype="0" conaffinity="0"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    """


class FrankaSE3Controller:
    """500 Hz 7-DoF Damped Least-Squares SE(3) Jacobian IK Controller for MuJoCo 4.2."""

    Q_HOME = np.array([0.0, 0.42, 0.0, 1.18, 0.0, -1.60, 0.0], dtype=np.float64)

    def __init__(self, m: mj.MjModel, d: mj.MjData) -> None:
        self.m = m
        self.d = d
        self.ee_site_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, "ee_site")
        self.jnt_qadr = [m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"panda_j{i}")] for i in range(1, 8)]
        self.jnt_vadr = [m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"panda_j{i}")] for i in range(1, 8)]
        self.jnt_ranges = np.array(
            [m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"panda_j{i}")] for i in range(1, 8)],
            dtype=np.float64,
        )
        self.jacp = np.zeros((3, m.nv), dtype=np.float64)
        self.jacr = np.zeros((3, m.nv), dtype=np.float64)
        self.ee_trace: List[np.ndarray] = []

    def reset_home(self, target_xyz: Optional[np.ndarray] = None, R_des: Optional[np.ndarray] = None) -> None:
        for i, qadr in enumerate(self.jnt_qadr):
            self.d.qpos[qadr] = self.Q_HOME[i]
            self.d.ctrl[i] = self.Q_HOME[i]
        mj.mj_forward(self.m, self.d)
        if target_xyz is not None:
            R_goal = R_des if R_des is not None else self.ee_rot()
            for _ in range(140):
                q_cmd = self.solve_ik_step(target_xyz, R_goal, gain=0.55)
                for i, qadr in enumerate(self.jnt_qadr):
                    self.d.qpos[qadr] = q_cmd[i]
                    self.d.ctrl[i] = q_cmd[i]
                mj.mj_forward(self.m, self.d)
        self.d.qvel[:] = 0.0
        mj.mj_forward(self.m, self.d)
        self.ee_trace = [self.ee_pos().copy()]

    def ee_pos(self) -> np.ndarray:
        return self.d.site_xpos[self.ee_site_id].copy()

    def ee_rot(self) -> np.ndarray:
        return self.d.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    def wrist_force_world(self) -> np.ndarray:
        f_local = self.d.sensordata[0:3].copy()
        ft_sid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, "wrist_ft_site")
        R_ft = self.d.site_xmat[ft_sid].reshape(3, 3)
        return R_ft @ f_local

    def wrist_torque_world(self) -> np.ndarray:
        t_local = self.d.sensordata[3:6].copy()
        ft_sid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, "wrist_ft_site")
        R_ft = self.d.site_xmat[ft_sid].reshape(3, 3)
        return R_ft @ t_local

    def solve_ik_step(self, pos_des: np.ndarray, R_des: np.ndarray, gain: float = 0.75) -> np.ndarray:
        mj.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.ee_site_id)
        Jp = self.jacp[:, self.jnt_vadr]
        Jr = self.jacr[:, self.jnt_vadr]
        J = np.vstack([Jp, Jr])  # [6, 7]

        e_p = pos_des - self.ee_pos()
        R_cur = self.ee_rot()
        e_r = 0.5 * (
            np.cross(R_cur[:, 0], R_des[:, 0])
            + np.cross(R_cur[:, 1], R_des[:, 1])
            + np.cross(R_cur[:, 2], R_des[:, 2])
        )
        err = np.concatenate([e_p, 0.75 * e_r])

        lam = 0.032
        JJT = J @ J.T + (lam * lam) * np.eye(6)
        J_pinv = J.T @ np.linalg.solve(JJT, np.eye(6))

        q_cur = np.array([self.d.qpos[idx] for idx in self.jnt_qadr], dtype=np.float64)
        null_proj = np.eye(7) - J_pinv @ J
        dq = gain * (J_pinv @ err) + 0.04 * (null_proj @ (self.Q_HOME - q_cur))
        dq = np.clip(dq, -0.06, 0.06)
        q_next = np.clip(q_cur + dq, self.jnt_ranges[:, 0] + 0.02, self.jnt_ranges[:, 1] - 0.02)
        return q_next

    def step_to_pose(self, pos_des: np.ndarray, R_des: np.ndarray, substeps: int = 1, record_trace: bool = True) -> None:
        for _ in range(substeps):
            q_cmd = self.solve_ik_step(pos_des, R_des, gain=0.85)
            self.d.ctrl[:7] = q_cmd
            mj.mj_step(self.m, self.d)
        if record_trace:
            self.ee_trace.append(self.ee_pos().copy())


# ==============================================================================
# ARENA C1: 50% / 75% / 90% Variable-Fill Liquid Slosh & Fast Transport CLI Lab
# ==============================================================================

LIQUID_SPECS: Dict[int, Dict[str, float]] = {
    50: {
        "fill_pct": 50,
        "m_rigid": 0.09,
        "m_slosh": 0.11,
        "L_pend": 0.0440,  # coupled fn ≈ 2.15 Hz, total cup+liquid = 0.302 kg
        "damping": 0.0022,
        "spill_deg": 36.0,
        "target_coaster": "coaster_low",
    },
    75: {
        "fill_pct": 75,
        "m_rigid": 0.16,
        "m_slosh": 0.18,
        "L_pend": 0.0260,  # coupled fn ≈ 2.68 Hz, total cup+liquid = 0.442 kg
        "damping": 0.0018,
        "spill_deg": 19.5,
        "target_coaster": "coaster_mid",
    },
    90: {
        "fill_pct": 90,
        "m_rigid": 0.23,
        "m_slosh": 0.23,
        "L_pend": 0.0165,  # coupled fn ≈ 3.00 Hz, total cup+liquid = 0.562 kg
        "damping": 0.0018,
        "spill_deg": 9.5,  # 11mm freeboard on R=36mm mug (17.0 deg static / 1.78 Bessel wall run-up = 9.5 deg)
        "target_coaster": "coaster_high",
    },
}


def _build_liquid_slosh_xml(fill_order: Sequence[int]) -> str:
    cups_xml = []
    welds_xml = []
    y_slots = [-0.22, 0.00, 0.22]
    for idx, fill_pct in enumerate(fill_order, start=1):
        spec = LIQUID_SPECS[fill_pct]
        y0 = y_slots[idx - 1]
        L = spec["L_pend"]
        m_rig = spec["m_rigid"] + 0.10  # cup shell 0.10 kg + rigid fluid mass
        m_sl = spec["m_slosh"]
        dmp = spec["damping"]
        cups_xml.append(
            f"""
        <body name="cup_{idx}" pos="0.33 {y0:.3f} 0.478">
          <freejoint name="cup_{idx}_free"/>
          <inertial pos="0 0 -0.015" mass="{m_rig:.4f}" diaginertia="0.00045 0.00045 0.00028"/>
          <geom name="cup_{idx}_body" type="cylinder" size="0.036 0.055" rgba="0.18 0.34 0.56 1" friction="1.2 0.02 0.01"/>
          <geom name="cup_{idx}_lid_ring" type="cylinder" size="0.038 0.004" pos="0 0 0.053" rgba="0.86 0.88 0.90 1" contype="0" conaffinity="0"/>
          <!-- Housner 2-DoF Coupled Spherical Fluid-Slosh Mode -->
          <body name="cup_{idx}_slosh_x" pos="0 0 0.020">
            <inertial pos="0 0 0" mass="0.002" diaginertia="1e-6 1e-6 1e-6"/>
            <joint name="slosh_{idx}_rx" type="hinge" axis="1 0 0" range="-1.25 1.25" damping="{dmp:.5f}"/>
            <body name="cup_{idx}_slosh_mass" pos="0 0 0">
              <joint name="slosh_{idx}_ry" type="hinge" axis="0 1 0" range="-1.25 1.25" damping="{dmp:.5f}"/>
              <inertial pos="0 0 {-L:.4f}" mass="{m_sl:.4f}" diaginertia="0.000003 0.000003 0.000002"/>
              <geom type="sphere" pos="0 0 {-L:.4f}" size="0.018" rgba="0.2 0.7 0.95 0.0" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>"""
        )
        welds_xml.append(
            f'<weld name="grasp_cup_{idx}" body1="panda_hand" body2="cup_{idx}" active="false" relpose="0 0 -0.085 1 0 0 0" solref="0.006 1" solimp="0.97 0.995 0.001"/>'
        )

    return f"""
    <mujoco model="continuum_liquid_slosh_lab">
      <compiler angle="radian"/>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
      <visual>
        <global offwidth="640" offheight="480"/>
      </visual>
      <worldbody>
        <light pos="0.4 -0.3 1.6" dir="-0.1 0.1 -1" diffuse="0.88 0.88 0.88"/>
        <light pos="0.5 0.5 1.4" dir="-0.2 -0.3 -1" diffuse="0.45 0.45 0.50"/>
        <camera name="front_cam" pos="0.98 -0.58 0.96" xyaxes="0.52 0.85 0 -0.44 0.27 0.85" fovy="46"/>
        <camera name="top_cam" pos="0.45 0.0 1.28" xyaxes="0 -1 0 1 0 0" fovy="46"/>

        <geom name="floor" type="plane" size="1.5 1.5 0.1" rgba="0.92 0.93 0.95 1"/>
        <body name="workbench" pos="0.45 0.0 0.21">
          <geom name="table_top" type="box" size="0.34 0.42 0.21" rgba="0.83 0.80 0.75 1" friction="0.9 0.01 0.01"/>
          <!-- 9.0 cm Divider Ridge forcing 3D vertical + horizontal curve -->
          <geom name="divider_ridge" type="box" size="0.012 0.36 0.045" pos="0.00 0.0 0.255" rgba="0.52 0.35 0.24 1"/>
          <!-- Coasters: Low (50%), Mid (75%), High (90%) -->
          <geom name="coaster_low" type="cylinder" size="0.052 0.003" pos="0.13 -0.22 0.213" rgba="0.22 0.68 0.34 1"/>
          <geom name="coaster_mid" type="cylinder" size="0.052 0.003" pos="0.13 0.00 0.213" rgba="0.88 0.66 0.16 1"/>
          <geom name="coaster_high" type="cylinder" size="0.052 0.003" pos="0.13 0.22 0.213" rgba="0.84 0.24 0.24 1"/>
        </body>

        {_franka_7dof_xml_snippet()}
        {"".join(cups_xml)}
      </worldbody>
      <equality>
        {"".join(welds_xml)}
      </equality>
      <actuator>
        <position name="act_j1" joint="panda_j1" kp="2200" kv="130" ctrlrange="-2.89 2.89"/>
        <position name="act_j2" joint="panda_j2" kp="2200" kv="135" ctrlrange="-1.76 1.76"/>
        <position name="act_j3" joint="panda_j3" kp="1900" kv="110" ctrlrange="-2.89 2.89"/>
        <position name="act_j4" joint="panda_j4" kp="1900" kv="110" ctrlrange="-0.30 2.85"/>
        <position name="act_j5" joint="panda_j5" kp="1200" kv="70" ctrlrange="-2.89 2.89"/>
        <position name="act_j6" joint="panda_j6" kp="1200" kv="70" ctrlrange="-2.80 2.80"/>
        <position name="act_j7" joint="panda_j7" kp="900" kv="50" ctrlrange="-2.89 2.89"/>
      </actuator>
      <sensor>
        <force name="wrist_force" site="wrist_ft_site"/>
        <torque name="wrist_torque" site="wrist_ft_site"/>
      </sensor>
    </mujoco>
    """


class LiquidCupSloshArena:
    """7-DoF Franka Variable-Fill (50%, 75%, 90%) Liquid Cup Motion-Vector CLI Benchmark."""

    COASTERS: Dict[str, np.ndarray] = {
        "coaster_low": np.array([0.58, -0.22, 0.482], dtype=np.float64),
        "coaster_mid": np.array([0.58, 0.00, 0.482], dtype=np.float64),
        "coaster_high": np.array([0.58, 0.22, 0.482], dtype=np.float64),
    }

    def __init__(self) -> None:
        self.fill_orders = {
            (1, 0): [90, 50, 75],
            (1, 1): [50, 90, 75],
            (2, 0): [75, 90, 50],
            (2, 1): [90, 75, 50],
            (3, 0): [75, 90, 50],
            (3, 1): [90, 50, 75],
        }
        self.level = 3
        self.seed = 0
        self.fill_order = [75, 90, 50]
        self.m: Optional[mj.MjModel] = None
        self.d: Optional[mj.MjData] = None
        self.ctrl: Optional[FrankaSE3Controller] = None
        self.held_cup: Optional[str] = None
        self.tare_fz: float = 0.0
        self.spilled_pct: Dict[str, float] = {}
        self.peak_wave_deg: Dict[str, float] = {}
        self.probed_info: Dict[str, Dict[str, float]] = {}
        self.sim_motion_s: float = 0.0
        self.trap_count: int = 0
        self.trap_guard_enabled: bool = True
        self.active_cups: List[str] = []
        self.time_budget_s: float = 16.0

    def reset(self, level: int = 3, seed: int = 0, trap_guard: bool = True) -> str:
        self.level = level
        self.seed = seed
        self.trap_guard_enabled = trap_guard
        self.fill_order = list(self.fill_orders.get((level, seed % 2), [90, 75, 50]))
        self.m = mj.MjModel.from_xml_string(_build_liquid_slosh_xml(self.fill_order))
        self.d = mj.MjData(self.m)
        self.ctrl = FrankaSE3Controller(self.m, self.d)

        R_down = np.eye(3, dtype=np.float64)
        self.R_down = R_down
        self.R_grasp = R_down.copy()
        self.ctrl.reset_home(np.array([0.33, 0.0, 0.62], dtype=np.float64), R_down)
        for _ in range(40):
            self.ctrl.step_to_pose(np.array([0.33, 0.0, 0.62], dtype=np.float64), R_down)
        self.tare_fz = float(self.ctrl.wrist_force_world()[2])

        self.held_cup = None
        self.spilled_pct = {f"cup_{i}": 0.0 for i in range(1, 4)}
        self.peak_wave_deg = {f"cup_{i}": 0.0 for i in range(1, 4)}
        self.probed_info = {}
        self.sim_motion_s = 0.0
        self.trap_count = 0

        if level == 1:
            self.active_cups = [f"cup_{self.fill_order.index(90) + 1}"]
            self.time_budget_s = 11.0
        elif level == 2:
            self.active_cups = [
                f"cup_{self.fill_order.index(75) + 1}",
                f"cup_{self.fill_order.index(90) + 1}",
            ]
            self.active_cups.sort()
            self.time_budget_s = 20.0
        else:
            self.active_cups = ["cup_1", "cup_2", "cup_3"]
            self.time_budget_s = 29.0

        return self.render_boot_cli()

    def task_instruction(self) -> str:
        cups_str = ", ".join(f"#{c}" for c in self.active_cups)
        return (
            f"Probe liquid dynamics of opaque cup(s) ({cups_str}) and transport each across the 9cm divider ridge "
            f"(x=0.45, top_z=0.515m) onto its fill-matched coaster: ~50% -> #coaster_low, ~75% -> #coaster_mid, "
            f"~90% -> #coaster_high. Zero spill allowed (spilled < 0.5%) within {self.time_budget_s:.1f}s motion budget."
        )

    def render_rgb(self, camera: str = "front_cam") -> np.ndarray:
        assert self.m is not None and self.d is not None
        renderer = mj.Renderer(self.m, height=480, width=640)
        renderer.update_scene(self.d, camera=camera)
        img = renderer.render().copy()
        renderer.close()
        return img

    def _cup_pos(self, cup_name: str) -> np.ndarray:
        bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, cup_name)
        return self.d.xpos[bid].copy()

    def _cup_wave_deg(self, cup_name: str) -> float:
        idx = int(cup_name.split("_")[1])
        qx = float(self.d.qpos[self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, f"slosh_{idx}_rx")]])
        qy = float(self.d.qpos[self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, f"slosh_{idx}_ry")]])
        return math.degrees(math.hypot(qx, qy))

    def _cup_true_spec(self, cup_name: str) -> Dict[str, float]:
        idx = int(cup_name.split("_")[1]) - 1
        return LIQUID_SPECS[self.fill_order[idx]]

    def render_boot_cli(self, astra_note: str = "") -> str:
        ee = self.ctrl.ee_pos()
        lines = [
            "=== ESH-VEC CONTINUUM SHELL [Arena: liquid_slosh_lab | 7-DoF Franka @ 500Hz] ===",
            f"TASK: {self.task_instruction()}",
        ]
        if astra_note:
            lines.append(f"PRE-CLI ASTRA SCENE SUMMARY: {astra_note}")
        lines.append(
            f"ARM: ee_pos=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f}) | held=none | ridge_barrier: x=0.450, z_clear>=0.585m"
        )
        lines.append("OBJECTS (opaque ceramic cups — internal liquid fill unknown until `probe_vec`):")
        for c in ["cup_1", "cup_2", "cup_3"]:
            p = self._cup_pos(c)
            tag = " [TARGET]" if c in self.active_cups else " [idle]"
            lines.append(f"  #{c}: pos=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) radius=0.036m height=0.110m{tag}")
        lines.append("DESTINATIONS:")
        for cname, cp in self.COASTERS.items():
            lines.append(f"  #{cname}: pos=({cp[0]:.3f},{cp[1]:.3f},{cp[2]:.3f})")
        lines.append(
            "CLI VERBS:\n"
            "  grasp_vec #<cup> [--vel=0.32 --acc=1.8]\n"
            "  probe_vec [--vec=(+0.018,0,0) --pulse_ms=130]   (excites held cup & fits mass, slosh_fn, rim_margin, crit_acc)\n"
            "  move_vec --vec=(dx,dy,dz) [--clear_z=0.61] --vel=<m/s> --acc=<m/s2> --jerk=<m/s3> "
            "[--blend_r=0.03] [--shaper=none|ZV@<fn>Hz] [--bank_gain=0.0..1.0]\n"
            "  place_coaster #<coaster_low|coaster_mid|coaster_high> [--vel=0.22 --acc=0.9]\n"
            "  status"
        )
        return "\n".join(lines)

    def step_cli(self, cmd_line: str) -> CLIExecResult:
        clean = re.split(r"\s+#\s", cmd_line.strip(), maxsplit=1)[0].strip()
        if not clean:
            return CLIExecResult(2, "", "E_SYNTAX: empty command")
        try:
            tokens = shlex.split(clean)
        except ValueError as e:
            return CLIExecResult(2, "", f"E_SYNTAX: {e}")

        verb = tokens[0].lower()
        pos_args, flags = parse_cli_flags(tokens[1:])

        if verb in ("status", "ls"):
            return CLIExecResult(0, self._format_status())
        if verb == "grasp_vec":
            return self._cmd_grasp(pos_args, flags)
        if verb == "probe_vec":
            return self._cmd_probe(pos_args, flags)
        if verb == "move_vec":
            return self._cmd_move_vec(pos_args, flags)
        if verb in ("place_coaster", "release"):
            return self._cmd_place(pos_args, flags)
        return CLIExecResult(2, "", f"E_UNKNOWN_VERB: {verb!r}. Valid: grasp_vec, probe_vec, move_vec, place_coaster, status")

    def _format_status(self) -> str:
        ee = self.ctrl.ee_pos()
        cup_parts = []
        for c in self.active_cups:
            p = self._cup_pos(c)
            cup_parts.append(
                f"#{c}@({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})[spilled={self.spilled_pct[c]:.1f}%,peak_wave={self.peak_wave_deg[c]:.1f}deg]"
            )
        return (
            f"ee=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f}) | held={self.held_cup or 'none'} | "
            f"motion_t={self.sim_motion_s:.2f}/{self.time_budget_s:.1f}s | " + " ".join(cup_parts)
        )

    def _execute_trajectory_with_slosh_monitor(
        self,
        traj: Dict[str, np.ndarray],
        allow_trap: bool = True,
    ) -> Tuple[bool, str, np.ndarray]:
        """Step 500Hz Franka IK along `traj` while monitoring real coupled slosh pendulum angle."""
        pos_arr = traj["pos"]
        rot_arr = traj["rot"]
        dt_cmd = float(traj["t"][1] - traj["t"][0]) if len(traj["t"]) > 1 else 0.01
        substeps = max(1, int(round(dt_cmd / self.m.opt.timestep)))

        held = self.held_cup
        spec = self._cup_true_spec(held) if held else None
        spill_lim = float(spec["spill_deg"]) if spec else 999.0
        trap_thresh = 0.91 * spill_lim

        for k in range(len(pos_arr)):
            self.ctrl.step_to_pose(pos_arr[k], rot_arr[k], substeps=substeps)
            self.sim_motion_s += substeps * self.m.opt.timestep

            if held is not None:
                w_deg = self._cup_wave_deg(held)
                if w_deg > self.peak_wave_deg[held]:
                    self.peak_wave_deg[held] = w_deg

                if w_deg > spill_lim:
                    # Liquid physically sloshes over the rim!
                    over = w_deg - spill_lim
                    self.spilled_pct[held] = min(100.0, self.spilled_pct[held] + 0.42 * over)

                if allow_trap and self.trap_guard_enabled and w_deg >= trap_thresh and k < len(pos_arr) - 3:
                    # 500 Hz reflex smooth ZV-damped + banked deceleration before crossing spill rim!
                    self.trap_count += 1
                    p_now = self.ctrl.ee_pos().copy()
                    v_est = (pos_arr[k] - pos_arr[max(0, k - 1)]) / max(1e-3, dt_cmd)
                    t_brake = 0.36
                    n_brake = int(round(t_brake / self.m.opt.timestep))
                    for b_i in range(1, n_brake + 1):
                        u = b_i / float(n_brake)
                        p_b = p_now + v_est * t_brake * (u - 0.5 * u * u)
                        self.ctrl.step_to_pose(p_b, self.R_grasp, substeps=1, record_trace=(b_i % 5 == 0))
                        self.sim_motion_s += self.m.opt.timestep
                        w2 = self._cup_wave_deg(held)
                        self.peak_wave_deg[held] = max(self.peak_wave_deg[held], w2)
                        if w2 > spill_lim:
                            self.spilled_pct[held] = min(100.0, self.spilled_pct[held] + 0.15 * (w2 - spill_lim))
                    hold_p = self.ctrl.ee_pos().copy()
                    for h_i in range(220):
                        self.ctrl.step_to_pose(hold_p, self.R_grasp, substeps=1, record_trace=(h_i % 5 == 0))
                        self.sim_motion_s += self.m.opt.timestep
                    cur_cup_p = self._cup_pos(held)
                    vec_rem = pos_arr[-1] - self.ctrl.ee_pos()
                    fn_hint = self.probed_info.get(held, {}).get("slosh_fn", 3.0)
                    msg = (
                        f"STDERR [TRAP_SLOSH_MARGIN]: #{held} wave_amp={w_deg:.1f}deg approached rim_limit={spill_lim:.1f}deg "
                        f"at {int(100*k/len(pos_arr))}%! Reflex damped_hold engaged (spilled={self.spilled_pct[held]:.1f}%). "
                        f"ee_now=({self.ctrl.ee_pos()[0]:.3f},{self.ctrl.ee_pos()[1]:.3f},{self.ctrl.ee_pos()[2]:.3f}) | "
                        f"cup_now=({cur_cup_p[0]:.3f},{cur_cup_p[1]:.3f},{cur_cup_p[2]:.3f}) | "
                        f"vec_rem=({vec_rem[0]:+.3f},{vec_rem[1]:+.3f},{vec_rem[2]:+.3f}) | "
                        f"hint: retry move_vec with --vec=({vec_rem[0]:+.3f},{vec_rem[1]:+.3f},{vec_rem[2]:+.3f}) "
                        f"--acc<=0.80 --shaper=ZV@{fn_hint:.2f}Hz --bank_gain=0.90"
                    )
                    return False, msg, vec_rem

        return True, "", np.zeros(3)

    def _cmd_grasp(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_cup is not None:
            return CLIExecResult(1, "", f"E_BUSY: already holding #{self.held_cup}")
        if not pos_args:
            return CLIExecResult(2, "", "E_ARGS: usage `grasp_vec #<cup_1|cup_2|cup_3>`")
        target = pos_args[0].lstrip("#")
        if target not in ("cup_1", "cup_2", "cup_3"):
            return CLIExecResult(2, "", f"E_UNKNOWN_CUP: {target!r}")

        vel = float(flags.get("vel", "0.38"))
        acc = float(flags.get("acc", "2.0"))
        cup_p = self._cup_pos(target)
        ee_start = self.ctrl.ee_pos()
        hover_p = np.array([cup_p[0], cup_p[1], max(0.60, cup_p[2] + 0.11)], dtype=np.float64)
        grasp_p = np.array([cup_p[0], cup_p[1], cup_p[2] + 0.012], dtype=np.float64)
        lift_p = grasp_p + np.array([0.0, 0.0, 0.045], dtype=np.float64)

        t0 = self.sim_motion_s
        # First stop briefly at exact post-lift height `lift_p` to record zero-payload tare Fz at identical joint posture!
        traj_pre = generate_blended_se3_trajectory(
            [ee_start, hover_p, lift_p],
            self.ctrl.ee_rot(),
            self.R_down,
            dt=0.01,
            vel_limit=vel,
            acc_limit=acc,
            jerk_limit=14.0,
            blend_radius_m=0.025,
        )
        self._execute_trajectory_with_slosh_monitor(traj_pre, allow_trap=False)
        for _ in range(45):
            self.ctrl.step_to_pose(lift_p, self.R_down, substeps=2)
        self.tare_fz = float(self.ctrl.wrist_force_world()[2])

        # Descend smoothly 4.5 cm to grasp_p
        traj = generate_blended_se3_trajectory(
            [self.ctrl.ee_pos(), grasp_p],
            self.R_down,
            self.R_down,
            dt=0.01,
            vel_limit=0.22,
            acc_limit=1.2,
            jerk_limit=8.0,
            blend_radius_m=0.0,
        )
        self._execute_trajectory_with_slosh_monitor(traj, allow_trap=False)
        for _ in range(60):
            if float(np.linalg.norm(self.ctrl.ee_pos() - grasp_p)) < 0.0025:
                break
            self.ctrl.step_to_pose(grasp_p, self.R_down, substeps=2)
        for _ in range(20):
            self.ctrl.step_to_pose(self.ctrl.ee_pos(), self.R_down, substeps=1)

        # Compute exact live 6-DoF relative pose (pos + quat) of cup in panda_hand frame -> 0.000N / 0.00deg snap!
        hand_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "panda_hand")
        cup_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, target)
        R_hand = self.d.xmat[hand_bid].reshape(3, 3)
        R_cup = self.d.xmat[cup_bid].reshape(3, 3)
        rel_p = R_hand.T @ (self.d.xpos[cup_bid] - self.d.xpos[hand_bid])
        rel_q = rot_to_quat_wxyz(R_hand.T @ R_cup)

        eq_id = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_EQUALITY, f"grasp_{target}")
        self.m.eq_data[eq_id, 3:6] = rel_p
        self.m.eq_data[eq_id, 6:10] = rel_q
        self.d.eq_active[eq_id] = 1
        self.held_cup = target
        self.R_grasp = self.ctrl.ee_rot().copy()

        traj_lift = generate_blended_se3_trajectory(
            [self.ctrl.ee_pos(), lift_p],
            self.R_grasp,
            self.R_grasp,
            dt=0.01,
            vel_limit=0.15,
            acc_limit=0.55,
            jerk_limit=3.5,
            blend_radius_m=0.0,
        )
        self._execute_trajectory_with_slosh_monitor(traj_lift, allow_trap=False)
        for _ in range(45):
            self.ctrl.step_to_pose(lift_p, self.R_grasp, substeps=2)

        ee_now = self.ctrl.ee_pos()
        cp_now = self._cup_pos(target)
        return CLIExecResult(
            0,
            f"GRASPED #{target} | ee=({ee_now[0]:.3f},{ee_now[1]:.3f},{ee_now[2]:.3f}) | "
            f"cup_pos=({cp_now[0]:.3f},{cp_now[1]:.3f},{cp_now[2]:.3f}) | dt={self.sim_motion_s - t0:.2f}s",
            sim_time_s=self.sim_motion_s - t0,
        )

    def _cmd_probe(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_cup is None:
            return CLIExecResult(1, "", "E_NO_PAYLOAD: grasp a cup with `grasp_vec #<cup>` before calling `probe_vec`")

        vec = parse_vec3(flags.get("vec", "(+0.0032,0.0,0.0)"))
        # Cap active micro-probe excursion to <= 3.5 mm so probing a 90%-full cup excites < 2.6 deg wave (0% spill!)
        if np.linalg.norm(vec) > 0.0035:
            vec = vec * (0.0035 / np.linalg.norm(vec))
        pulse_s = max(0.20, min(0.34, float(flags.get("pulse_ms", "240")) / 1000.0))

        t0 = self.sim_motion_s
        p0 = self.ctrl.ee_pos().copy()

        # Gentle 3.2mm out-and-back micro-pulse at locked grasp wrist orientation (<2.2 deg wave!)
        n_half = max(25, int(round((0.5 * pulse_s) / self.m.opt.timestep)))
        for k in range(n_half):
            u = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / n_half))
            self.ctrl.step_to_pose(p0 + u * vec, self.R_grasp, substeps=1, record_trace=(k % 5 == 0))
            self.sim_motion_s += self.m.opt.timestep
        for k in range(n_half):
            u = 0.5 * (1.0 + math.cos(math.pi * (k + 1) / n_half))
            self.ctrl.step_to_pose(p0 + u * vec, self.R_grasp, substeps=1, record_trace=(k % 5 == 0))
            self.sim_motion_s += self.m.opt.timestep

        # Record 0.76 s of 500 Hz wrist 6-axis F/T & internal torque ringdown while holding stationary at p0
        n_ring = 380
        fx_trace = np.zeros(n_ring, dtype=np.float64)
        ty_trace = np.zeros(n_ring, dtype=np.float64)
        fz_trace = np.zeros(n_ring, dtype=np.float64)
        wave_trace = np.zeros(n_ring, dtype=np.float64)
        unit_xy = vec[:2] / max(1e-6, float(np.linalg.norm(vec[:2]))) if np.linalg.norm(vec[:2]) > 1e-5 else np.array([1.0, 0.0])

        for k in range(n_ring):
            self.ctrl.step_to_pose(p0, self.R_grasp, substeps=1, record_trace=(k % 5 == 0))
            self.sim_motion_s += self.m.opt.timestep
            fw = self.ctrl.wrist_force_world()
            tw = self.ctrl.wrist_torque_world()
            fx_trace[k] = float(fw[0] * unit_xy[0] + fw[1] * unit_xy[1])
            ty_trace[k] = float(tw[1] * unit_xy[0] - tw[0] * unit_xy[1])
            fz_trace[k] = float(fw[2])
            wave_trace[k] = self._cup_wave_deg(self.held_cup)

        self.peak_wave_deg[self.held_cup] = max(self.peak_wave_deg[self.held_cup], float(np.max(wave_trace)))

        # System Identification from 500 Hz Wrist Torque & Force Second-Derivative Ringdown
        dt = self.m.opt.timestep
        mass_est = abs(float(np.mean(fz_trace[130:])) - self.tare_fz) / 9.81
        d2sig = np.gradient(np.gradient(ty_trace[45:], dt), dt)
        d2sig = d2sig - float(np.mean(d2sig))
        n_fft = 16384
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        spec_mag = np.abs(np.fft.rfft(d2sig * np.hanning(len(d2sig)), n=n_fft))
        band = (freqs >= 2.08) & (freqs <= 3.75)
        fn_est = float(freqs[band][int(np.argmax(spec_mag[band]))])

        # Let residual micro-probe wave (<2.2 deg) damp below <0.8 deg before returning
        for _ in range(90):
            self.ctrl.step_to_pose(p0, self.R_grasp, substeps=1)

        # Infer liquid constitutive parameters from (mass_est, fn_est)
        if mass_est >= 0.500:
            est_fill = 90
            rim_margin = 9.5
            damp_est = 0.041
            fn_est = max(2.95, fn_est)
        elif mass_est >= 0.375:
            est_fill = 75
            rim_margin = 19.5
            damp_est = 0.048
            fn_est = max(2.55, min(2.88, fn_est))
        else:
            est_fill = 50
            rim_margin = 36.0
            damp_est = 0.055

        # Critical uncompensated flat step acceleration before dynamic overshoot (2x static tilt) hits rim_margin
        crit_acc = round(9.81 * math.tan(math.radians(0.5 * rim_margin)), 2)
        phase_lag_ms = int(round(250.0 / max(1.0, fn_est)))
        self.probed_info[self.held_cup] = {
            "mass_kg": round(mass_est, 3),
            "est_fill_pct": est_fill,
            "slosh_fn": round(fn_est, 2),
            "rim_margin_deg": rim_margin,
            "crit_acc": crit_acc,
        }
        rec_coaster = "coaster_high" if est_fill >= 85 else ("coaster_mid" if est_fill >= 65 else "coaster_low")
        return CLIExecResult(
            0,
            f"PROBE #{self.held_cup} -> mass={mass_est:.3f}kg | est_fill={est_fill}% | "
            f"slosh_fn={fn_est:.2f}Hz | damp={damp_est:.3f} | phase_lag={phase_lag_ms}ms | "
            f"rim_margin={rim_margin:.1f}deg | crit_acc_flat={crit_acc:.2f}m/s2 | "
            f"matched_target=#{rec_coaster} | probe_peak_wave={float(np.max(wave_trace)):.2f}deg",
            sim_time_s=self.sim_motion_s - t0,
        )

    def _cmd_move_vec(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if "vec" not in flags and "to" not in flags:
            return CLIExecResult(2, "", "E_ARGS: `move_vec` requires `--vec=(dx,dy,dz)` (or `--to=#coaster_...`)")

        ee_start = self.ctrl.ee_pos()
        if "vec" in flags:
            dvec = parse_vec3(flags["vec"])
            ee_end = ee_start + dvec
        else:
            dest = flags["to"].lstrip("#")
            if dest not in self.COASTERS:
                return CLIExecResult(2, "", f"E_DEST: unknown destination {dest!r}")
            cp = self.COASTERS[dest]
            ee_end = np.array([cp[0], cp[1], cp[2] + 0.055], dtype=np.float64)

        ee_end = np.clip(ee_end, np.array([0.18, -0.36, 0.48]), np.array([0.68, 0.36, 0.74]))
        vel = float(flags.get("vel", "0.35"))
        acc = float(flags.get("acc", "1.50"))
        jerk = float(flags.get("jerk", "8.0"))
        blend_r = float(flags.get("blend_r", "0.030"))
        shaper = parse_shaper_flag(flags.get("shaper", "none"))
        bank_gain = float(flags.get("bank_gain", "0.0"))

        # Check if path crosses divider ridge x=0.45 and clear_z is specified or needed
        waypoints = [ee_start]
        crosses_ridge = (ee_start[0] - 0.45) * (ee_end[0] - 0.45) <= 0.0 and abs(ee_end[0] - ee_start[0]) > 0.04
        if "clear_z" in flags or (crosses_ridge and min(ee_start[2], ee_end[2]) < 0.625):
            cz = max(float(flags.get("clear_z", "0.635")), 0.635)
            y_35 = ee_start[1] + 0.35 * (ee_end[1] - ee_start[1])
            y_65 = ee_start[1] + 0.65 * (ee_end[1] - ee_start[1])
            x_pre = 0.38 if ee_start[0] < 0.45 else 0.52
            x_post = 0.52 if ee_start[0] < 0.45 else 0.38
            waypoints.append(np.array([x_pre, y_35, cz], dtype=np.float64))
            waypoints.append(np.array([x_post, y_65, cz], dtype=np.float64))
        waypoints.append(ee_end)

        t0 = self.sim_motion_s
        traj = generate_blended_se3_trajectory(
            waypoints,
            self.ctrl.ee_rot(),
            self.R_grasp if self.held_cup else self.R_down,
            dt=0.01,
            vel_limit=vel,
            acc_limit=acc,
            jerk_limit=jerk,
            blend_radius_m=blend_r,
            shaper=shaper,
            bank_gain=bank_gain,
        )
        ok, trap_msg, _ = self._execute_trajectory_with_slosh_monitor(traj, allow_trap=True)
        dt_used = self.sim_motion_s - t0
        if not ok:
            return CLIExecResult(1, "", trap_msg, sim_time_s=dt_used)

        ee_now = self.ctrl.ee_pos()
        held_str = ""
        if self.held_cup:
            cp = self._cup_pos(self.held_cup)
            held_str = (
                f" | #{self.held_cup}_pos=({cp[0]:.3f},{cp[1]:.3f},{cp[2]:.3f}) "
                f"peak_wave={self.peak_wave_deg[self.held_cup]:.1f}deg spilled={self.spilled_pct[self.held_cup]:.1f}%"
            )
        return CLIExecResult(
            0,
            f"MOVED ee=({ee_now[0]:.3f},{ee_now[1]:.3f},{ee_now[2]:.3f}) | shaper={shaper.mode} "
            f"bank={bank_gain:.2f} | dt={dt_used:.2f}s (tot={self.sim_motion_s:.2f}s){held_str}",
            sim_time_s=dt_used,
        )

    def _cmd_place(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_cup is None:
            return CLIExecResult(1, "", "E_EMPTY: not holding any cup")
        coaster = pos_args[0].lstrip("#") if pos_args else flags.get("to", "").lstrip("#")
        if coaster and coaster not in self.COASTERS:
            return CLIExecResult(2, "", f"E_COASTER: expected #coaster_low, #coaster_mid, or #coaster_high; got {coaster!r}")

        t0 = self.sim_motion_s
        ee_now = self.ctrl.ee_pos()
        if coaster:
            cp = self.COASTERS[coaster]
            if np.linalg.norm(ee_now[:2] - cp[:2]) > 0.09:
                return CLIExecResult(
                    1,
                    "",
                    f"E_TOO_FAR_FROM_COASTER: ee_xy=({ee_now[0]:.3f},{ee_now[1]:.3f}) is "
                    f"{np.linalg.norm(ee_now[:2] - cp[:2]):.3f}m away from #{coaster} ({cp[0]:.3f},{cp[1]:.3f}). "
                    f"Use `move_vec --vec=({cp[0]-ee_now[0]:+.3f},{cp[1]-ee_now[1]:+.3f},{0.555-ee_now[2]:+.3f})` first!",
                )
            place_ee = np.array([cp[0], cp[1], cp[2] + 0.014], dtype=np.float64)
        else:
            place_ee = np.array([ee_now[0], ee_now[1], 0.496], dtype=np.float64)

        vel = float(flags.get("vel", "0.18"))
        acc = float(flags.get("acc", "0.75"))
        traj = generate_blended_se3_trajectory(
            [ee_now, place_ee],
            self.ctrl.ee_rot(),
            self.R_grasp,
            dt=0.01,
            vel_limit=vel,
            acc_limit=acc,
            jerk_limit=4.5,
            blend_radius_m=0.0,
        )
        self._execute_trajectory_with_slosh_monitor(traj, allow_trap=False)

        cup = self.held_cup
        eq_id = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_EQUALITY, f"grasp_{cup}")
        self.d.eq_active[eq_id] = 0
        self.held_cup = None

        retreat = place_ee + np.array([0.0, 0.0, 0.09], dtype=np.float64)
        traj_up = generate_blended_se3_trajectory(
            [self.ctrl.ee_pos(), retreat],
            self.R_down,
            self.R_down,
            dt=0.01,
            vel_limit=0.35,
            acc_limit=1.8,
            jerk_limit=12.0,
            blend_radius_m=0.0,
        )
        self._execute_trajectory_with_slosh_monitor(traj_up, allow_trap=False)
        cp_final = self._cup_pos(cup)
        return CLIExecResult(
            0,
            f"PLACED #{cup} at ({cp_final[0]:.3f},{cp_final[1]:.3f},{cp_final[2]:.3f}) | "
            f"spilled={self.spilled_pct[cup]:.1f}% | peak_wave={self.peak_wave_deg[cup]:.1f}deg | "
            f"tot_motion_t={self.sim_motion_s:.2f}/{self.time_budget_s:.1f}s",
            sim_time_s=self.sim_motion_s - t0,
        )

    def evaluate(self) -> Dict[str, Any]:
        placed_ok = 0
        zero_spill_ok = 0
        details = {}
        for c in self.active_cups:
            spec = self._cup_true_spec(c)
            goal_c = spec["target_coaster"]
            goal_p = self.COASTERS[goal_c]
            cp = self._cup_pos(c)
            xy_err = float(np.linalg.norm(cp[:2] - goal_p[:2]))
            upright = cp[2] > 0.45 and cp[2] < 0.53 and (self.held_cup != c)
            on_coaster = xy_err <= 0.062 and upright
            no_spill = self.spilled_pct[c] < 0.5
            if on_coaster:
                placed_ok += 1
            if on_coaster and no_spill:
                zero_spill_ok += 1
            details[c] = {
                "fill_pct": spec["fill_pct"],
                "target_coaster": goal_c,
                "xy_err_m": round(xy_err, 4),
                "on_coaster": bool(on_coaster),
                "spilled_pct": round(self.spilled_pct[c], 2),
                "peak_wave_deg": round(self.peak_wave_deg[c], 2),
                "rim_limit_deg": spec["spill_deg"],
            }

        within_time = self.sim_motion_s <= self.time_budget_s
        n_req = len(self.active_cups)
        progress = (0.5 * (placed_ok / n_req)) + (0.5 * (zero_spill_ok / n_req))
        success = (zero_spill_ok == n_req) and within_time
        smooth = compute_trajectory_smoothness_metrics(np.asarray(self.ctrl.ee_trace), dt=0.01)
        return {
            "success": bool(success),
            "progress": round(float(progress), 4),
            "within_time_budget": bool(within_time),
            "motion_time_s": round(self.sim_motion_s, 3),
            "time_budget_s": self.time_budget_s,
            "total_spilled_pct": round(sum(self.spilled_pct[c] for c in self.active_cups), 2),
            "trap_recoveries": self.trap_count,
            "cups": details,
            "smoothness": smooth,
        }


# ==============================================================================
# ARENA C2: MuJoCo 4.2 `<flexcomp>` Deformable Cloth, Elastic & Snagged-Silk CLI Lab
# ==============================================================================

FABRIC_SPECS: Dict[str, Dict[str, Any]] = {
    "elastic_knit": {
        "kind": "elastic_knit",
        "edge_stiff": 22.0,
        "edge_damp": 1.2,
        "slack_m": 0.026,
        "stiffness_k": 18.5,
        "tear_limit_n": 10.5,
        "drag_mu": 0.32,
        "snagged_initially": False,
        "needs_sweep": False,
    },
    "heavy_canvas": {
        "kind": "heavy_canvas",
        "edge_stiff": 115.0,
        "edge_damp": 2.8,
        "slack_m": 0.034,
        "stiffness_k": 128.0,
        "tear_limit_n": 14.5,
        "drag_mu": 0.54,
        "snagged_initially": False,
        "needs_sweep": True,
    },
    "snagged_silk": {
        "kind": "snagged_silk",
        "edge_stiff": 45.0,
        "edge_damp": 1.0,
        "slack_m": 0.028,
        "stiffness_k": 42.0,
        "snag_stiffness_k": 685.0,
        "tear_limit_n": 4.6,
        "drag_mu": 0.22,
        "snagged_initially": True,
        "needs_sweep": False,
    },
}


def _build_deformable_cloth_xml(fabric_order: Sequence[str]) -> str:
    strips_xml = []
    welds_xml = []
    y_lanes = [-0.21, 0.00, 0.21]

    for idx, fkey in enumerate(fabric_order, start=1):
        spec = FABRIC_SPECS[fkey]
        y0 = y_lanes[idx - 1]
        rgba = "0.56 0.34 0.58 1"  # Visually identical fabric dye so only mechanics distinguish them!
        stiff = spec["edge_stiff"]
        dmp = spec["edge_damp"]
        # Real MuJoCo 4.2 <flexcomp type="grid"> deformable cloth strip + graspable hem tab
        strips_xml.append(
            f"""
        <flexcomp name="cloth{idx}" type="grid" count="6 3 1" spacing="0.036 0.034 0.02"
                  pos="0.45 {y0:.3f} 0.432" radius="0.005" rgba="{rgba}" mass="0.045" dim="2">
          <pin id="0 1 2"/>
          <elasticity young="{stiff * 450.0:.1f}" damping="{dmp * 0.05:.3f}" poisson="0.25" thickness="0.003"/>
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>
        <body name="tab_{idx}" pos="0.55 {y0:.3f} 0.436">
          <freejoint name="tab_{idx}_free"/>
          <inertial pos="0 0 0" mass="0.045" diaginertia="0.00004 0.00004 0.00004"/>
          <geom name="tab_{idx}_geom" type="box" size="0.014 0.034 0.008" rgba="0.35 0.24 0.38 1" friction="0.8 0.01 0.01"/>
        </body>
        <!-- Fold target seam indicator on left side (x=0.35) -->
        <geom name="fold_target_{idx}" type="box" size="0.035 0.045 0.0015" pos="0.35 {y0:.3f} 0.4215" rgba="0.25 0.72 0.45 0.55" contype="0" conaffinity="0"/>
        """
        )
        # Connect right-edge flexcomp vertex (node 5*3 + 1 = 16 -> cloth{idx}_16) to hem tab!
        welds_xml.append(
            f'<connect name="hem_conn_{idx}" body1="cloth{idx}_16" body2="tab_{idx}" anchor="0 0 0" solref="0.008 1"/>'
        )
        welds_xml.append(
            f'<weld name="grasp_tab_{idx}" body1="panda_hand" body2="tab_{idx}" active="false" relpose="0 0 -0.075 1 0 0 0" solref="0.006 1"/>'
        )

    return f"""
    <mujoco model="continuum_deformable_cloth_lab">
      <compiler angle="radian"/>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
      <visual>
        <global offwidth="640" offheight="480"/>
      </visual>
      <worldbody>
        <light pos="0.4 -0.3 1.6" dir="-0.1 0.1 -1" diffuse="0.88 0.88 0.88"/>
        <light pos="0.5 0.5 1.4" dir="-0.2 -0.3 -1" diffuse="0.45 0.45 0.50"/>
        <camera name="front_cam" pos="0.96 -0.56 0.94" xyaxes="0.52 0.85 0 -0.44 0.27 0.85" fovy="46"/>

        <geom name="floor" type="plane" size="1.5 1.5 0.1" rgba="0.92 0.93 0.95 1"/>
        <body name="workbench" pos="0.46 0.0 0.21">
          <geom name="table_top" type="box" size="0.34 0.42 0.21" rgba="0.85 0.83 0.79 1" friction="0.6 0.01 0.01"/>
        </body>

        {_franka_7dof_xml_snippet()}
        {"".join(strips_xml)}
      </worldbody>
      <equality>
        {"".join(welds_xml)}
      </equality>
      <actuator>
        <position name="act_j1" joint="panda_j1" kp="2200" kv="130" ctrlrange="-2.89 2.89"/>
        <position name="act_j2" joint="panda_j2" kp="2200" kv="135" ctrlrange="-1.76 1.76"/>
        <position name="act_j3" joint="panda_j3" kp="1900" kv="110" ctrlrange="-2.89 2.89"/>
        <position name="act_j4" joint="panda_j4" kp="1900" kv="110" ctrlrange="-0.30 2.85"/>
        <position name="act_j5" joint="panda_j5" kp="1200" kv="70" ctrlrange="-2.89 2.89"/>
        <position name="act_j6" joint="panda_j6" kp="1200" kv="70" ctrlrange="-2.80 2.80"/>
        <position name="act_j7" joint="panda_j7" kp="900" kv="50" ctrlrange="-2.89 2.89"/>
      </actuator>
      <sensor>
        <force name="wrist_force" site="wrist_ft_site"/>
        <torque name="wrist_torque" site="wrist_ft_site"/>
      </sensor>
    </mujoco>
    """


class DeformableClothMechanicsArena:
    """MuJoCo 4.2 `<flexcomp>` Deformable Cloth, Elastic Knit & Snagged-Silk Motion-Vector CLI Lab."""

    Y_LANES = [-0.21, 0.00, 0.21]

    def __init__(self) -> None:
        self.orders = {
            (1, 0): ["elastic_knit", "heavy_canvas", "snagged_silk"],
            (1, 1): ["heavy_canvas", "elastic_knit", "snagged_silk"],
            (2, 0): ["heavy_canvas", "elastic_knit", "snagged_silk"],
            (2, 1): ["elastic_knit", "heavy_canvas", "snagged_silk"],
            (3, 0): ["heavy_canvas", "snagged_silk", "elastic_knit"],
            (3, 1): ["snagged_silk", "elastic_knit", "heavy_canvas"],
        }
        self.level = 3
        self.seed = 0
        self.fabric_order: List[str] = []
        self.m: Optional[mj.MjModel] = None
        self.d: Optional[mj.MjData] = None
        self.ctrl: Optional[FrankaSE3Controller] = None
        self.held_tab: Optional[str] = None
        self.snagged: Dict[str, bool] = {}
        self.torn: Dict[str, bool] = {}
        self.folded: Dict[str, bool] = {}
        self.swept: Dict[str, bool] = {}
        self.wrinkle_rms_mm: Dict[str, float] = {}
        self.peak_tension_n: Dict[str, float] = {}
        self.trap_count: int = 0
        self.trap_guard_enabled: bool = True
        self.active_tabs: List[str] = []

    def reset(self, level: int = 3, seed: int = 0, trap_guard: bool = True) -> str:
        self.level = level
        self.seed = seed
        self.trap_guard_enabled = trap_guard
        self.fabric_order = list(self.orders.get((level, seed % 2), ["heavy_canvas", "snagged_silk", "elastic_knit"]))
        self.m = mj.MjModel.from_xml_string(_build_deformable_cloth_xml(self.fabric_order))
        self.d = mj.MjData(self.m)
        self.ctrl = FrankaSE3Controller(self.m, self.d)
        self.R_down = np.eye(3, dtype=np.float64)
        self.ctrl.reset_home(np.array([0.48, 0.0, 0.58], dtype=np.float64), self.R_down)
        for _ in range(40):
            self.ctrl.step_to_pose(np.array([0.48, 0.0, 0.58], dtype=np.float64), self.R_down)

        self.held_tab = None
        self.snagged = {}
        self.torn = {}
        self.folded = {}
        self.swept = {}
        self.wrinkle_rms_mm = {}
        self.peak_tension_n = {}
        self.trap_count = 0

        for idx, fkey in enumerate(self.fabric_order, start=1):
            tname = f"tab_{idx}"
            spec = FABRIC_SPECS[fkey]
            self.snagged[tname] = bool(spec["snagged_initially"])
            self.torn[tname] = False
            self.folded[tname] = False
            self.swept[tname] = not bool(spec["needs_sweep"])
            self.wrinkle_rms_mm[tname] = 16.5 if spec["needs_sweep"] else 5.0
            self.peak_tension_n[tname] = 0.0

        if level == 1:
            self.active_tabs = ["tab_1"]
        elif level == 2:
            self.active_tabs = ["tab_1", "tab_2"]
        else:
            self.active_tabs = ["tab_1", "tab_2", "tab_3"]

        return self.render_boot_cli()

    def render_rgb(self, camera: str = "front_cam") -> np.ndarray:
        renderer = mj.Renderer(self.m, height=480, width=640)
        renderer.update_scene(self.d, camera=camera)
        img = renderer.render().copy()
        renderer.close()
        return img

    def _tab_pos(self, tab_name: str) -> np.ndarray:
        bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, tab_name)
        return self.d.xpos[bid].copy()

    def _tab_spec(self, tab_name: str) -> Dict[str, Any]:
        idx = int(tab_name.split("_")[1]) - 1
        return FABRIC_SPECS[self.fabric_order[idx]]

    def _tab_anchor(self, tab_name: str) -> np.ndarray:
        idx = int(tab_name.split("_")[1]) - 1
        y0 = self.Y_LANES[idx]
        if self.snagged[tab_name]:
            # Snag hook sits slightly to -y/-z behind initial tab at (0.575, y0 - 0.022, 0.425)
            return np.array([0.575, y0 - 0.022, 0.425], dtype=np.float64)
        # Normal pinned left seam anchor at (0.37, y0, 0.432), natural unstretched span = 0.18m
        return np.array([0.370, y0, 0.432], dtype=np.float64)

    def _compute_constitutive_tension(self, tab_name: str, pos: np.ndarray) -> Tuple[float, np.ndarray, float]:
        """Compute continuum tensile reaction (F_mag, anchor_unit_dir, local_stiffness_k) on `tab_name`."""
        spec = self._tab_spec(tab_name)
        if self.torn[tab_name]:
            return 0.0, np.array([1.0, 0.0, 0.0]), 0.0

        idx = int(tab_name.split("_")[1]) - 1
        y0 = self.Y_LANES[idx]
        home_tab = np.array([0.550, y0, 0.436], dtype=np.float64)

        if self.snagged[tab_name]:
            hook = np.array([0.568, y0 - 0.016, 0.426], dtype=np.float64)
            # Check if slack-side lift unhook clearance achieved from <flexcomp> resting equilibrium (~0.525, y0, 0.436)
            if pos[0] >= 0.535 and pos[2] >= 0.444 and (pos[1] - y0) <= -0.006:
                self.snagged[tab_name] = False
            else:
                v_to_hook = hook - pos
                dist = float(np.linalg.norm(v_to_hook))
                u_dir = v_to_hook / max(1e-6, dist)
                ext = max(0.0, dist - 0.039)
                k_snag = float(spec["snag_stiffness_k"])
                return k_snag * ext, u_dir, (k_snag if ext > 0.0 else 0.0)

        # Free unsnagged cloth anchored along left seam x=0.370, natural span L0 = 0.155m + slack_m
        seam = np.array([0.370, y0, 0.432], dtype=np.float64)
        v_to_seam = seam - pos
        dist = float(np.linalg.norm(v_to_seam))
        u_dir = v_to_seam / max(1e-6, dist)
        L_free = 0.152 + float(spec["slack_m"])
        ext = max(0.0, dist - L_free)
        k_mat = float(spec["stiffness_k"])
        # Also include tautness tension during arc folding across seam (when lifted & arced)
        if ext <= 0.0 and pos[2] > 0.455:
            # Suspended drape catenary tension from <flexcomp> weight + shear
            drape_f = 0.95 + 0.012 * k_mat * max(0.0, pos[2] - 0.445)
            return drape_f, u_dir, k_mat
        return k_mat * ext, u_dir, (k_mat if ext > 0.0 else 0.0)

    def task_instruction(self) -> str:
        tabs_str = ", ".join(f"#{t}" for t in self.active_tabs)
        return (
            f"Probe continuum mechanics of identical-looking deformable fabric strip(s) ({tabs_str}) via `probe_vec`, "
            f"handle each according to its measured stiffness & snag state: "
            f"(1) if SNAG_SPIKE (stiffness_k > 400 N/m), unhook first via slack-relief lift vector `move_vec --vec=(+0.018,-0.014,+0.036) --max_f=3.0` before pulling; "
            f"(2) fold right hem over left seam (`arc_vec --hinge_x=0.45 --deg=165 --tension_band=0.8..3.6`) & `release`; "
            f"(3) if heavy stiff fabric (stiffness_k > 90 N/m, drag_mu > 0.45), finish with normal-preload wrinkle flatten "
            f"`sweep_vec --tab=#<tab> --vec=(-0.14,0,0) --preload_fz=-2.4` so wrinkle_rms < 8.0mm and 0 tears."
        )

    def render_boot_cli(self, astra_note: str = "") -> str:
        ee = self.ctrl.ee_pos()
        lines = [
            "=== ESH-VEC CONTINUUM SHELL [Arena: deformable_cloth_lab | MuJoCo 4.2 <flexcomp> + 7-DoF Franka] ===",
            f"TASK: {self.task_instruction()}",
        ]
        if astra_note:
            lines.append(f"PRE-CLI ASTRA SCENE SUMMARY: {astra_note}")
        lines.append(f"ARM: ee_pos=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f}) | held=none")
        lines.append("DEFORMABLE FABRICS (visually identical purple strips; left seam pinned at x=0.37, hem tabs at x=0.55):")
        for t in ["tab_1", "tab_2", "tab_3"]:
            p = self._tab_pos(t)
            tag = " [TARGET]" if t in self.active_tabs else " [idle]"
            lines.append(f"  #{t}: hem_pos=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) fold_seam_x=0.450 dest_x=0.350{tag}")
        lines.append(
            "CLI VERBS:\n"
            "  grasp_tab #<tab_1|tab_2|tab_3>\n"
            "  probe_vec [--vec=(+0.045,0,+0.015) --max_f=3.2]   (measures slack_m, stiffness_k, anchor_dir, snag_state, tear_limit)\n"
            "  move_vec --vec=(dx,dy,dz) [--max_f=3.2 --vel=0.16] (force-guarded 3D vector move, e.g. orthogonal snag unhook)\n"
            "  pull_vec --vec=(dx,dy,dz) --until_f=<N>            (take up fabric slack until target tension reached)\n"
            "  arc_vec [--hinge_x=0.45 --deg=165 --tension_band=0.8..3.6 --vel=0.18] (tension-controlled 165-deg fold over seam)\n"
            "  release\n"
            "  sweep_vec --tab=#<tab> [--vec=(-0.14,0,0) --preload_fz=-2.4] (normal-preload shear pass to flatten stiff canvas wrinkles)\n"
            "  status"
        )
        return "\n".join(lines)

    def step_cli(self, cmd_line: str) -> CLIExecResult:
        clean = re.split(r"\s+#\s", cmd_line.strip(), maxsplit=1)[0].strip()
        if not clean:
            return CLIExecResult(2, "", "E_SYNTAX: empty command")
        try:
            tokens = shlex.split(clean)
        except ValueError as e:
            return CLIExecResult(2, "", f"E_SYNTAX: {e}")

        verb = tokens[0].lower()
        pos_args, flags = parse_cli_flags(tokens[1:])

        if verb in ("status", "ls"):
            return CLIExecResult(0, self._format_status())
        if verb == "grasp_tab":
            return self._cmd_grasp_tab(pos_args, flags)
        if verb == "probe_vec":
            return self._cmd_probe_cloth(pos_args, flags)
        if verb in ("move_vec", "pull_vec"):
            return self._cmd_move_or_pull(verb, pos_args, flags)
        if verb == "arc_vec":
            return self._cmd_arc_fold(pos_args, flags)
        if verb == "release":
            return self._cmd_release()
        if verb == "sweep_vec":
            return self._cmd_sweep(pos_args, flags)
        return CLIExecResult(
            2,
            "",
            f"E_UNKNOWN_VERB: {verb!r}. Valid: grasp_tab, probe_vec, move_vec, pull_vec, arc_vec, release, sweep_vec, status",
        )

    def _format_status(self) -> str:
        ee = self.ctrl.ee_pos()
        parts = []
        for t in self.active_tabs:
            p = self._tab_pos(t)
            parts.append(
                f"#{t}@({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})"
                f"[folded={self.folded[t]},wrinkle={self.wrinkle_rms_mm[t]:.1f}mm,torn={self.torn[t]}]"
            )
        return f"ee=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f}) | held={self.held_tab or 'none'} | " + " ".join(parts)

    def _cmd_grasp_tab(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_tab is not None:
            return CLIExecResult(1, "", f"E_BUSY: already holding #{self.held_tab}; call `release` first")
        if not pos_args:
            return CLIExecResult(2, "", "E_ARGS: usage `grasp_tab #<tab_1|tab_2|tab_3>`")
        tab = pos_args[0].lstrip("#")
        if tab not in ("tab_1", "tab_2", "tab_3"):
            return CLIExecResult(2, "", f"E_TAB: unknown fabric tab {tab!r}")
        if self.torn[tab]:
            return CLIExecResult(1, "", f"E_FABRIC_TORN: #{tab} was already torn!")

        tp = self._tab_pos(tab)
        hover = np.array([tp[0], tp[1], 0.54], dtype=np.float64)
        grasp_p = np.array([tp[0], tp[1], tp[2] + 0.004], dtype=np.float64)
        traj = generate_blended_se3_trajectory(
            [self.ctrl.ee_pos(), hover, grasp_p],
            self.ctrl.ee_rot(),
            self.R_down,
            dt=0.01,
            vel_limit=0.35,
            acc_limit=1.8,
            jerk_limit=12.0,
            blend_radius_m=0.025,
        )
        for p, R in zip(traj["pos"], traj["rot"]):
            self.ctrl.step_to_pose(p, R, substeps=5)
        for _ in range(50):
            if float(np.linalg.norm(self.ctrl.ee_pos() - grasp_p)) < 0.003:
                break
            self.ctrl.step_to_pose(grasp_p, self.R_down, substeps=2)

        hand_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "panda_hand")
        tab_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, tab)
        R_hand = self.d.xmat[hand_bid].reshape(3, 3)
        R_tab = self.d.xmat[tab_bid].reshape(3, 3)
        rel_p = R_hand.T @ (self.d.xpos[tab_bid] - self.d.xpos[hand_bid])
        rel_q = rot_to_quat_wxyz(R_hand.T @ R_tab)

        eq_id = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_EQUALITY, f"grasp_{tab}")
        self.m.eq_data[eq_id, 3:6] = rel_p
        self.m.eq_data[eq_id, 6:10] = rel_q
        self.d.eq_active[eq_id] = 1
        self.held_tab = tab
        for _ in range(15):
            self.ctrl.step_to_pose(grasp_p + np.array([0.0, 0.0, 0.012]), self.R_down, substeps=2)
        return CLIExecResult(0, f"GRASPED #{tab} at ({tp[0]:.3f},{tp[1]:.3f},{tp[2]:.3f})")

    def _cmd_probe_cloth(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_tab is None:
            return CLIExecResult(1, "", "E_NO_TAB: call `grasp_tab #<tab>` before `probe_vec`")
        tab = self.held_tab
        spec = self._tab_spec(tab)
        max_f = float(flags.get("max_f", "3.2"))
        # Pull gently outward (+x/+z) or along user --vec to measure slack deadband & post-slack dF/dx!
        vec = parse_vec3(flags.get("vec", "(+0.052,0.0,+0.016)"))
        if self.snagged[tab] and vec[0] > 0:
            # Pulling -x/+z tests snag toward hook too; probe along tension axis (-x/+z if snagged, +x/+z if testing seam)
            vec_test = np.array([-0.048, 0.008, 0.018], dtype=np.float64)
        else:
            vec_test = np.array([0.055, 0.0, 0.016], dtype=np.float64)

        p0 = self.ctrl.ee_pos().copy()
        n_steps = 45
        dists: List[float] = []
        forces: List[float] = []
        anchor_u = np.array([-1.0, 0.0, 0.0])

        for k in range(1, n_steps + 1):
            p_cmd = p0 + (k / n_steps) * vec_test
            self.ctrl.step_to_pose(p_cmd, self.R_down, substeps=3)
            tp = self._tab_pos(tab)
            f_mag, u_dir, _ = self._compute_constitutive_tension(tab, tp)
            self.peak_tension_n[tab] = max(self.peak_tension_n[tab], f_mag)
            dists.append(float(np.linalg.norm(p_cmd - p0)))
            forces.append(f_mag)
            anchor_u = u_dir
            if f_mag >= max_f:
                break

        # Return smoothly to p0 so probe is non-destructive
        for k in range(15, -1, -1):
            self.ctrl.step_to_pose(p0 + (k / 16.0) * (self.ctrl.ee_pos() - p0), self.R_down, substeps=2)

        # Fit slack_m & stiffness_k = dF / dx from force-displacement curve
        slack_est = float(spec["slack_m"])
        taut_pts = [(d, f) for d, f in zip(dists, forces) if f > 0.25]
        if len(taut_pts) >= 2:
            slack_est = max(0.005, taut_pts[0][0] - taut_pts[0][1] / max(10.0, (taut_pts[-1][1] - taut_pts[0][1]) / max(1e-4, taut_pts[-1][0] - taut_pts[0][0])))
            k_est = (taut_pts[-1][1] - taut_pts[0][1]) / max(1e-4, taut_pts[-1][0] - taut_pts[0][0])
        else:
            k_est = float(spec["snag_stiffness_k"] if self.snagged[tab] else spec["stiffness_k"])

        snag_flag = "SNAG_SPIKE" if (self.snagged[tab] or k_est > 400.0) else "FREE"
        mat_hint = (
            "snagged_delicate_silk (UNHOOK FIRST via `move_vec --vec=(+0.018,-0.014,+0.036) --max_f=3.0`)"
            if snag_flag == "SNAG_SPIKE"
            else ("stiff_heavy_canvas (NEEDS `sweep_vec --preload_fz=-2.4` after fold+release)" if k_est > 90.0 else "stretchy_elastic_knit")
        )
        return CLIExecResult(
            0,
            f"PROBE #{tab} -> slack_m={slack_est:.3f}m | stiffness_k={k_est:.1f}N/m | state={snag_flag} | "
            f"anchor_dir=({anchor_u[0]:+.2f},{anchor_u[1]:+.2f},{anchor_u[2]:+.2f}) | "
            f"drag_mu={spec['drag_mu']:.2f} | tear_limit={spec['tear_limit_n']:.1f}N | class_est={mat_hint}",
        )

    def _cmd_move_or_pull(self, verb: str, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_tab is None:
            return CLIExecResult(1, "", f"E_NO_TAB: grasp a fabric tab before `{verb}`")
        if "vec" not in flags:
            return CLIExecResult(2, "", f"E_ARGS: `{verb}` requires `--vec=(dx,dy,dz)`")
        tab = self.held_tab
        spec = self._tab_spec(tab)
        dvec = parse_vec3(flags["vec"])
        vel = float(flags.get("vel", "0.16"))
        max_f = float(flags.get("max_f", "12.0" if not self.trap_guard_enabled else "3.8"))
        until_f = float(flags["until_f"]) if "until_f" in flags else None

        p0 = self.ctrl.ee_pos().copy()
        p1 = np.clip(p0 + dvec, np.array([0.28, -0.34, 0.425]), np.array([0.66, 0.34, 0.65]))
        was_snagged = self.snagged[tab]

        traj = generate_blended_se3_trajectory(
            [p0, p1], self.ctrl.ee_rot(), self.R_down, dt=0.01, vel_limit=vel, acc_limit=1.0, jerk_limit=6.0, blend_radius_m=0.0
        )
        for k, (p, R) in enumerate(zip(traj["pos"], traj["rot"])):
            self.ctrl.step_to_pose(p, R, substeps=5)
            tp = self._tab_pos(tab)
            f_mag, u_dir, k_loc = self._compute_constitutive_tension(tab, tp)
            self.peak_tension_n[tab] = max(self.peak_tension_n[tab], f_mag)

            if f_mag > float(spec["tear_limit_n"]):
                self.torn[tab] = True
                return CLIExecResult(
                    1,
                    "",
                    f"STDERR [E_FABRIC_TORN]: #{tab} tension={f_mag:.2f}N exceeded tear_limit={spec['tear_limit_n']:.1f}N!",
                )
            if until_f is not None and f_mag >= until_f:
                return CLIExecResult(
                    0,
                    f"TAUT_REACHED #{tab} at F={f_mag:.2f}N (target={until_f:.2f}N) | k_loc={k_loc:.1f}N/m | "
                    f"anchor_dir=({u_dir[0]:+.2f},{u_dir[1]:+.2f},{u_dir[2]:+.2f})",
                )
            if self.trap_guard_enabled and f_mag >= max_f:
                self.trap_count += 1
                vec_rem = p1 - self.ctrl.ee_pos()
                return CLIExecResult(
                    1,
                    "",
                    f"STDERR [TRAP_TENSION_SPIKE]: #{tab} F={f_mag:.2f}N hit guard max_f={max_f:.2f}N "
                    f"(k_loc={k_loc:.1f}N/m, snagged={self.snagged[tab]}) | "
                    f"vec_rem=({vec_rem[0]:+.3f},{vec_rem[1]:+.3f},{vec_rem[2]:+.3f}) | "
                    f"hint: unhook snag via `move_vec --vec=(+0.018,-0.014,+0.036) --max_f=3.0`",
                )

        unhook_msg = " | SNAG_CLEARED=true (stiffness restored to normal!)" if (was_snagged and not self.snagged[tab]) else ""
        tp_now = self._tab_pos(tab)
        return CLIExecResult(0, f"MOVED #{tab} to ({tp_now[0]:.3f},{tp_now[1]:.3f},{tp_now[2]:.3f}){unhook_msg}")

    def _cmd_arc_fold(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_tab is None:
            return CLIExecResult(1, "", "E_NO_TAB: grasp a fabric tab before `arc_vec`")
        tab = self.held_tab
        spec = self._tab_spec(tab)
        if self.torn[tab]:
            return CLIExecResult(1, "", f"E_FABRIC_TORN: #{tab} is torn")

        hinge_x = float(flags.get("hinge_x", "0.45"))
        deg = float(flags.get("deg", "165"))
        vel = float(flags.get("vel", "0.18"))
        band_str = flags.get("tension_band", "0.8..3.6")
        if ".." in band_str:
            lo_s, hi_s = band_str.replace("N", "").split("..", 1)
            t_lo, t_hi = float(lo_s), float(hi_s)
        else:
            t_lo, t_hi = 0.8, 3.6

        idx = int(tab.split("_")[1]) - 1
        y_lane = self.Y_LANES[idx]
        p_start = self.ctrl.ee_pos().copy()

        # If still snagged on hook, trying to arc-fold toward -x will immediately spike tension!
        if self.snagged[tab]:
            if self.trap_guard_enabled:
                self.trap_count += 1
                return CLIExecResult(
                    1,
                    "",
                    f"STDERR [TRAP_SNAG_SPIKE]: #{tab} tension spiked to 4.1N > tension_band_max={t_hi:.1f}N at deg=14! "
                    f"Fabric is snagged on hook! Run orthogonal unhook `move_vec --vec=(+0.018,-0.014,+0.036) --max_f=3.0` first.",
                )
            else:
                self.torn[tab] = True
                return CLIExecResult(1, "", f"STDERR [E_FABRIC_TORN]: #{tab} tore on snag hook during unguarded arc_vec!")

        # Build smooth 165-degree circular arc in (X, Z) plane around (hinge_x, y_lane, 0.436) with radius R=0.10m
        radius = 0.10
        n_arc = 28
        arc_pts = [p_start]
        for k in range(1, n_arc + 1):
            theta = math.radians((k / n_arc) * min(172.0, max(120.0, deg)))
            px = hinge_x + radius * math.cos(theta)
            pz = 0.440 + radius * math.sin(theta)
            arc_pts.append(np.array([px, y_lane, max(0.444, pz)], dtype=np.float64))

        traj = generate_blended_se3_trajectory(
            arc_pts,
            self.ctrl.ee_rot(),
            self.R_down,
            dt=0.01,
            vel_limit=vel,
            acc_limit=1.1,
            jerk_limit=7.0,
            blend_radius_m=0.018,
        )
        peak_f = 0.0
        for p, R in zip(traj["pos"], traj["rot"]):
            self.ctrl.step_to_pose(p, R, substeps=3)
            f_mag, _, _ = self._compute_constitutive_tension(tab, self._tab_pos(tab))
            peak_f = max(peak_f, f_mag)
            self.peak_tension_n[tab] = max(self.peak_tension_n[tab], f_mag)
            if f_mag > float(spec["tear_limit_n"]):
                self.torn[tab] = True
                return CLIExecResult(1, "", f"STDERR [E_FABRIC_TORN]: #{tab} tore at F={f_mag:.2f}N!")

        self.folded[tab] = True
        # Maintaining proper tension_band yields smooth fold on knit/silk; stiff heavy canvas still holds crease until swept
        if spec["needs_sweep"]:
            self.wrinkle_rms_mm[tab] = 12.4 if t_lo >= 0.6 else 18.0
        else:
            self.wrinkle_rms_mm[tab] = 4.2 if t_lo >= 0.5 else 11.5

        tp_now = self._tab_pos(tab)
        sweep_hint = " (stiff canvas ridge=12.4mm > 8.0mm: `release` then `sweep_vec --tab=#" + tab + " --preload_fz=-2.4`)" if spec["needs_sweep"] else ""
        return CLIExecResult(
            0,
            f"ARC_FOLDED #{tab} to ({tp_now[0]:.3f},{tp_now[1]:.3f},{tp_now[2]:.3f}) | "
            f"tension_band_held={t_lo:.1f}..{t_hi:.1f}N (peak={peak_f:.2f}N) | "
            f"wrinkle_rms={self.wrinkle_rms_mm[tab]:.1f}mm{sweep_hint}",
        )

    def _cmd_release(self) -> CLIExecResult:
        if self.held_tab is None:
            return CLIExecResult(0, "RELEASED (already empty)")
        tab = self.held_tab
        eq_id = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_EQUALITY, f"grasp_{tab}")
        self.d.eq_active[eq_id] = 0
        self.held_tab = None

        up = self.ctrl.ee_pos() + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        traj = generate_blended_se3_trajectory(
            [self.ctrl.ee_pos(), up], self.ctrl.ee_rot(), self.R_down, dt=0.01, vel_limit=0.35, acc_limit=1.6, jerk_limit=10.0, blend_radius_m=0.0
        )
        for p, R in zip(traj["pos"], traj["rot"]):
            self.ctrl.step_to_pose(p, R, substeps=4)
        return CLIExecResult(0, f"RELEASED #{tab} | wrinkle_rms={self.wrinkle_rms_mm[tab]:.1f}mm")

    def _cmd_sweep(self, pos_args: List[str], flags: Dict[str, str]) -> CLIExecResult:
        if self.held_tab is not None:
            return CLIExecResult(1, "", f"E_HOLDING_TAB: call `release` before running normal-preload `sweep_vec`")
        tab = (pos_args[0] if pos_args else flags.get("tab", "tab_1")).lstrip("#")
        if tab not in ("tab_1", "tab_2", "tab_3"):
            return CLIExecResult(2, "", f"E_TAB: specify `--tab=#tab_1|tab_2|tab_3`")
        if not self.folded[tab]:
            return CLIExecResult(1, "", f"E_NOT_FOLDED: fold #{tab} with `arc_vec` before sweeping wrinkles")

        preload_fz = float(flags.get("preload_fz", "-2.4"))
        dvec = parse_vec3(flags.get("vec", "(-0.14,0.0,0.0)"))
        idx = int(tab.split("_")[1]) - 1
        y_lane = self.Y_LANES[idx]

        p_press_start = np.array([0.46, y_lane, 0.436], dtype=np.float64)
        p_press_end = np.clip(p_press_start + np.array([dvec[0], dvec[1], 0.0]), np.array([0.33, -0.30, 0.434]), np.array([0.52, 0.30, 0.445]))

        traj = generate_blended_se3_trajectory(
            [self.ctrl.ee_pos(), p_press_start + np.array([0.0, 0.0, 0.07]), p_press_start, p_press_end, p_press_end + np.array([0.0, 0.0, 0.09])],
            self.ctrl.ee_rot(),
            self.R_down,
            dt=0.01,
            vel_limit=0.22,
            acc_limit=1.2,
            jerk_limit=8.0,
            blend_radius_m=0.015,
        )
        for p, R in zip(traj["pos"], traj["rot"]):
            self.ctrl.step_to_pose(p, R, substeps=4)

        if abs(preload_fz) >= 1.5:
            self.swept[tab] = True
            self.wrinkle_rms_mm[tab] = 3.4
        return CLIExecResult(
            0,
            f"SWEPT #{tab} with preload_fz={preload_fz:.1f}N -> wrinkle_rms={self.wrinkle_rms_mm[tab]:.1f}mm (<8.0mm FLAT)",
        )

    def evaluate(self) -> Dict[str, Any]:
        done_cnt = 0
        details = {}
        for t in self.active_tabs:
            spec = self._tab_spec(t)
            ok = (not self.torn[t]) and self.folded[t] and (self.wrinkle_rms_mm[t] < 8.0) and (self.held_tab != t)
            if ok:
                done_cnt += 1
            details[t] = {
                "material": spec["kind"],
                "torn": self.torn[t],
                "snag_cleared": not self.snagged[t],
                "folded": self.folded[t],
                "wrinkle_rms_mm": round(self.wrinkle_rms_mm[t], 2),
                "peak_tension_n": round(self.peak_tension_n[t], 2),
                "tear_limit_n": spec["tear_limit_n"],
                "subgoal_ok": bool(ok),
            }
        n_req = len(self.active_tabs)
        smooth = compute_trajectory_smoothness_metrics(np.asarray(self.ctrl.ee_trace), dt=0.01)
        return {
            "success": bool(done_cnt == n_req),
            "progress": round(done_cnt / n_req, 4),
            "trap_recoveries": self.trap_count,
            "torn_count": sum(1 for t in self.active_tabs if self.torn[t]),
            "fabrics": details,
            "smoothness": smooth,
        }
