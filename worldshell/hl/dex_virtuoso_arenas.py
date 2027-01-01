#!/usr/bin/env python3
"""dex_virtuoso_arenas.py - Four Neutral 100% Real-Physics MuJoCo 3.2 `ShadowHand` Arenas for WorldShell-HL.

Strictly genuine rigid-body & articulated contact physics (`mj_step` at 500-1000 Hz, g = -9.81 m/s^2):
  - ZERO pose teleporting during episodes, ZERO equality-weld locks, ZERO internal object motors!
  - ZERO task-specific controller hints or pre-scripted trajectories!
  - Robot forearm/hand links use standard robot self-weight compensation (`gravcomp="1"`), while ALL
    manipulated objects (27-cubie 3x3x3 SpeedCube, gold coin, 3 juggling balls, asymmetric weighted pen)
    have ZERO gravcomp and obey full Newtonian gravity, inertia, friction, bounce, and slip!
  - ZERO privileged object `qpos`/`qvel`/`xpos` is ever exposed in `obs`!
  - Visual perception (`get_vis2cli_packet`) renders genuine calibrated MuJoCo RGB-D frames and back-projects
    2D pixel masks + metric depth into 3D camera-calibrated coordinates.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import mujoco as mj
import numpy as np


_REPO_BUNDLED_ASSETS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets"))
DEFAULT_ASSETS_ROOT = os.environ.get(
    "WORLDSHELL_MJ_ASSETS",
    _REPO_BUNDLED_ASSETS if os.path.isdir(os.path.join(_REPO_BUNDLED_ASSETS, "menagerie", "shadow_hand"))
    else "/Users/yuhaoxin/.gemini/antigravity/brain/38a8a261-1a67-4dae-ae83-b5c52c3327b9/scratch/mj_official_assets",
)


def _extract_inner_tag(xml_text: str, tag: str) -> str:
    open_m = re.search(rf"<{tag}(?:\s[^>]*)?>", xml_text)
    if not open_m:
        return ""
    close_tag = f"</{tag}>"
    close_idx = xml_text.rfind(close_tag)
    if close_idx < 0 or close_idx < open_m.end():
        return ""
    return xml_text[open_m.end() : close_idx].strip()


def _load_shadow_hand_parts(assets_root: str, side: str = "right") -> Dict[str, str]:
    """Load official DeepMind Menagerie ShadowHand XML with responsive servos & real `<touch>` sensor pads."""
    p = "rh" if side == "right" else "lh"
    hand_dir = os.path.join(assets_root, "menagerie/shadow_hand")
    raw = open(os.path.join(hand_dir, f"{side}_hand.xml"), "r", encoding="utf-8").read()

    raw = raw.replace('<position forcerange="-1 1"/>', '<position kp="6.0" dampratio="0.88" forcerange="-5.0 5.0"/>')
    raw = raw.replace('<position kp="0.5" ctrlrange="0 3.1415"/>', '<position kp="3.8" dampratio="0.88" ctrlrange="0 3.1415" forcerange="-4.0 4.0"/>')
    raw = raw.replace('<position kp="0.4" ctrlrange="-1.0472 1.0472" forcerange="-3 3"/>', '<position kp="4.8" dampratio="0.88" ctrlrange="-1.0472 1.0472" forcerange="-4.8 4.8"/>')

    raw = raw.replace(
        '<geom solimp="0.5 0.99 0.0001" solref="0.005 1"/>',
        '<geom solimp="0.93 0.99 0.0003" solref="0.0045 1.08" friction="1.25 0.025 0.002"/>',
    )
    raw = re.sub(r'(<body\s+name="[^"]+")', r'\1 gravcomp="1"', raw)
    raw = raw.replace(
        '<inertial mass="3" pos="0 0 0.09" diaginertia="0.0138 0.0138 0.00744"/>',
        '<inertial mass="0.75" pos="0 0 0.09" diaginertia="0.0035 0.0035 0.0020"/>',
    )

    raw = raw.replace(
        f'<body name="{p}_palm" gravcomp="1" pos="0 0 0.034">',
        f'<body name="{p}_palm" gravcomp="1" pos="0 0 0.034">\n'
        f'          <site name="{p}_S_palm" pos="0 -0.016 0.048" size="0.032 0.014 0.040" type="box" rgba="0 1 0 0"/>\n'
        f'          <site name="{p}_S_wrist_ft" pos="0 0 0.01" size="0.005" rgba="0 0 0 0"/>',
    )
    for fg in ("ff", "mf", "rf", "lf"):
        raw = raw.replace(
            f'<body name="{p}_{fg}distal" gravcomp="1" pos="0 0 0.025">',
            f'<body name="{p}_{fg}distal" gravcomp="1" pos="0 0 0.025">\n'
            f'                  <site name="{p}_S_{fg}tip" pos="0 -0.007 0.015" size="0.012 0.010 0.016" type="box" rgba="0 1 0 0"/>',
        )
        raw = raw.replace(
            f'<body name="{p}_{fg}proximal" gravcomp="1">',
            f'<body name="{p}_{fg}proximal" gravcomp="1">\n'
            f'              <site name="{p}_S_{fg}dorsal" pos="0 0.010 0.023" size="0.020 0.015 0.030" type="box" rgba="0 0.7 1 0"/>',
        )
    raw = raw.replace(
        f'<joint name="{p}_THJ1" class="thdistal"/>',
        f'<joint name="{p}_THJ1" class="thdistal"/>\n'
        f'                    <site name="{p}_S_thtip" pos="0 -0.006 0.016" size="0.014 0.011 0.017" type="box" rgba="0 1 0 0"/>',
    )

    if side == "left":
        def _ns_mesh_def(m_obj: re.Match) -> str:
            full_t = m_obj.group(0)
            fm = re.search(r'file="([^"]+)"', full_t)
            if not fm:
                return full_t
            stem = os.path.splitext(os.path.basename(fm.group(1)))[0]
            return full_t.replace("<mesh ", f'<mesh name="lh_{stem}" ', 1)

        raw = re.sub(r"<mesh\s[^/>]*/>", _ns_mesh_def, raw)
        raw = re.sub(r'mesh="([^"]+)"', r'mesh="lh_\1"', raw)
        raw = re.sub(r'\b(class|childclass)="([^"]+)"', r'\1="lh_\2"', raw)
        raw = raw.replace('name="grasp_site"', 'name="lh_grasp_site"')

    wb = _extract_inner_tag(raw, "worldbody")
    sensors_xml = "\n".join(
        [
            f'    <touch name="{p}_touch_palm" site="{p}_S_palm"/>',
            f'    <touch name="{p}_touch_th" site="{p}_S_thtip"/>',
            f'    <touch name="{p}_touch_ff" site="{p}_S_fftip"/>',
            f'    <touch name="{p}_touch_mf" site="{p}_S_mftip"/>',
            f'    <touch name="{p}_touch_rf" site="{p}_S_rftip"/>',
            f'    <touch name="{p}_touch_lf" site="{p}_S_lftip"/>',
            f'    <touch name="{p}_dorsal_ff" site="{p}_S_ffdorsal"/>',
            f'    <touch name="{p}_dorsal_mf" site="{p}_S_mfdorsal"/>',
            f'    <touch name="{p}_dorsal_rf" site="{p}_S_rfdorsal"/>',
            f'    <touch name="{p}_dorsal_lf" site="{p}_S_lfdorsal"/>',
            f'    <force name="{p}_wrist_force" site="{p}_S_wrist_ft"/>',
            f'    <torque name="{p}_wrist_torque" site="{p}_S_wrist_ft"/>',
        ]
    )
    return {
        "meshdir": os.path.join(hand_dir, "assets"),
        "default": _extract_inner_tag(raw, "default"),
        "asset": _extract_inner_tag(raw, "asset"),
        "worldbody": wb,
        "contact": _extract_inner_tag(raw, "contact"),
        "tendon": _extract_inner_tag(raw, "tendon"),
        "actuator": _extract_inner_tag(raw, "actuator"),
        "sensor": sensors_xml,
    }


def _mount_forearm_body(
    hand_wb: str,
    side: str,
    mount_name: str,
    pos: str,
    quat: str,
) -> Tuple[str, str]:
    """Mount ShadowHand on a wrist-centered 5-DoF carrier (`sx, sy, sz, pitch, roll`)."""
    p = "rh" if side == "right" else "lh"
    shifted_wb = hand_wb.replace(f'name="{p}_forearm"', f'name="{p}_forearm" pos="-0.33 0 0"', 1)
    jnts = [
        f'<joint name="{p}_arm_sx" type="slide" axis="1 0 0" range="-0.25 0.25" damping="6" armature="0.04"/>',
        f'<joint name="{p}_arm_sy" type="slide" axis="0 1 0" range="-0.25 0.25" damping="6" armature="0.04"/>',
        f'<joint name="{p}_arm_sz" type="slide" axis="0 0 1" range="-0.18 0.30" damping="6" armature="0.04"/>',
        f'<joint name="{p}_arm_pitch" type="hinge" axis="0 1 0" range="-1.85 1.85" damping="2.2" armature="0.010"/>',
        f'<joint name="{p}_arm_roll" type="hinge" axis="1 0 0" range="-4.20 4.20" damping="2.2" armature="0.010"/>',
    ]
    acts = [
        f'<position name="{p}_A_arm_sx" joint="{p}_arm_sx" kp="6500" dampratio="0.78" ctrlrange="-0.25 0.25" forcerange="-650 650"/>',
        f'<position name="{p}_A_arm_sy" joint="{p}_arm_sy" kp="6500" dampratio="0.78" ctrlrange="-0.25 0.25" forcerange="-650 650"/>',
        f'<position name="{p}_A_arm_sz" joint="{p}_arm_sz" kp="6800" dampratio="0.78" ctrlrange="-0.18 0.30" forcerange="-680 680"/>',
        f'<position name="{p}_A_arm_pitch" joint="{p}_arm_pitch" kp="160" dampratio="0.88" ctrlrange="-1.85 1.85" forcerange="-95 95"/>',
        f'<position name="{p}_A_arm_roll" joint="{p}_arm_roll" kp="160" dampratio="0.88" ctrlrange="-4.20 4.20" forcerange="-95 95"/>',
    ]
    wrapped = f"""
    <body name="{mount_name}" gravcomp="1" pos="{pos}" quat="{quat}">
      <inertial mass="0.35" pos="0 0 0" diaginertia="0.002 0.002 0.002"/>
      {" ".join(jnts)}
      {shifted_wb}
    </body>
    """
    return wrapped, "\n    ".join(acts)


def _read_joint_positions(m: mj.MjModel, d: mj.MjData) -> np.ndarray:
    out = np.zeros(m.nu, dtype=np.float64)
    for i in range(m.nu):
        if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT:
            jid = int(m.actuator_trnid[i, 0])
            out[i] = float(d.qpos[m.jnt_qposadr[jid]])
        elif m.actuator_trntype[i] == mj.mjtTrn.mjTRN_TENDON:
            tid = int(m.actuator_trnid[i, 0])
            out[i] = float(d.ten_length[tid])
        else:
            out[i] = float(d.ctrl[i])
    return out


_RENDERER_CACHE: Dict[Tuple[int, int, int], mj.Renderer] = {}


def _get_cached_renderer(m: mj.MjModel, width: int, height: int) -> mj.Renderer:
    key = (id(m), int(width), int(height))
    r = _RENDERER_CACHE.get(key)
    if r is None:
        r = mj.Renderer(m, height=height, width=width)
        _RENDERER_CACHE[key] = r
    return r


def _render_rgbd(m: mj.MjModel, d: mj.MjData, camera: str, width: int = 320, height: int = 240) -> Tuple[np.ndarray, np.ndarray]:
    r = _get_cached_renderer(m, width, height)
    r.disable_depth_rendering()
    r.update_scene(d, camera=camera)
    rgb = r.render().copy()
    r.enable_depth_rendering()
    r.update_scene(d, camera=camera)
    depth = r.render().copy()
    r.disable_depth_rendering()
    return rgb, depth


def _deproject_mask_centroid(
    m: mj.MjModel,
    d: mj.MjData,
    camera: str,
    depth: np.ndarray,
    mask: np.ndarray,
) -> Optional[np.ndarray]:
    ys, xs = np.where(mask & np.isfinite(depth) & (depth > 0.04) & (depth < 2.5))
    if len(xs) < 4:
        return None
    H, W = depth.shape
    u = float(np.median(xs))
    v = float(np.median(ys))
    z_cam = float(np.median(depth[ys, xs]))
    cid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, camera)
    fovy = math.radians(float(m.cam_fovy[cid]))
    fy = 0.5 * H / math.tan(0.5 * fovy)
    fx = fy
    x_c = (u - 0.5 * W) * z_cam / fx
    y_c = -(v - 0.5 * H) * z_cam / fy
    p_cam = np.array([x_c, y_c, -z_cam], dtype=np.float64)
    c_pos = d.cam_xpos[cid].copy()
    c_mat = d.cam_xmat[cid].reshape(3, 3).copy()
    return c_pos + c_mat @ p_cam


def _hand_touch_dict(sens: np.ndarray, offset: int, prefix: str) -> Dict[str, float]:
    keys = (
        "palm", "th_tip", "ff_tip", "mf_tip", "rf_tip", "lf_tip",
        "ff_dorsal", "mf_dorsal", "rf_dorsal", "lf_dorsal",
    )
    return {f"{prefix}_{k}": round(float(sens[offset + i]), 4) for i, k in enumerate(keys)}


def _build_27_cubie_speedcube_xml() -> str:
    pitch = 0.0190
    half_box = 0.0089
    st_thick = 0.00045
    st_half = 0.0077
    col = {
        "+Z": "0.96 0.96 0.97 1",
        "-Z": "0.96 0.86 0.14 1",
        "+X": "0.90 0.16 0.16 1",
        "-X": "0.96 0.50 0.10 1",
        "+Y": "0.14 0.42 0.92 1",
        "-Y": "0.14 0.78 0.30 1",
    }

    def _cubie_geoms(ix: int, iy: int, iz: int, z_rel: float, is_top: bool) -> List[str]:
        cx, cy, cz = ix * pitch, iy * pitch, z_rel
        fric = "1.15 0.02 0.001" if not is_top else "1.25 0.02 0.001"
        gs = [
            f'<geom type="box" pos="{cx:.5f} {cy:.5f} {cz:.5f}" size="{half_box:.5f} {half_box:.5f} {half_box:.5f}" '
            f'mass="0.0028" rgba="0.08 0.09 0.11 1" condim="4" friction="{fric}"/>'
        ]
        if iz == 1:
            gs.append(f'<geom type="box" pos="{cx:.5f} {cy:.5f} {cz + half_box + st_thick:.5f}" size="{st_half:.5f} {st_half:.5f} {st_thick:.5f}" mass="0.0001" rgba="{col["+Z"]}" friction="{fric}"/>')
        if iz == -1:
            gs.append(f'<geom type="box" pos="{cx:.5f} {cy:.5f} {cz - half_box - st_thick:.5f}" size="{st_half:.5f} {st_half:.5f} {st_thick:.5f}" mass="0.0001" rgba="{col["-Z"]}" friction="{fric}"/>')
        if ix == 1:
            gs.append(f'<geom type="box" pos="{cx + half_box + st_thick:.5f} {cy:.5f} {cz:.5f}" size="{st_thick:.5f} {st_half:.5f} {st_half:.5f}" mass="0.0001" rgba="{col["+X"]}" friction="{fric}"/>')
        if ix == -1:
            gs.append(f'<geom type="box" pos="{cx - half_box - st_thick:.5f} {cy:.5f} {cz:.5f}" size="{st_thick:.5f} {st_half:.5f} {st_half:.5f}" mass="0.0001" rgba="{col["-X"]}" friction="{fric}"/>')
        if iy == 1:
            gs.append(f'<geom type="box" pos="{cx:.5f} {cy + half_box + st_thick:.5f} {cz:.5f}" size="{st_half:.5f} {st_thick:.5f} {st_half:.5f}" mass="0.0001" rgba="{col["+Y"]}" friction="{fric}"/>')
        if iy == -1:
            gs.append(f'<geom type="box" pos="{cx:.5f} {cy - half_box - st_thick:.5f} {cz:.5f}" size="{st_half:.5f} {st_thick:.5f} {st_half:.5f}" mass="0.0001" rgba="{col["-Y"]}" friction="{fric}"/>')
        return gs

    lower_geoms: List[str] = []
    for iz in (-1, 0):
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                lower_geoms.extend(_cubie_geoms(ix, iy, iz, iz * pitch, is_top=False))
    top_geoms: List[str] = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            top_geoms.extend(_cubie_geoms(ix, iy, 1, 0.0, is_top=True))

    return f"""
      <body name="rubik_cube" pos="0.352 0.000 0.268">
        <freejoint name="cube_free"/>
        {" ".join(lower_geoms)}
        <body name="rubik_top_layer" pos="0 0 {pitch:.5f}">
          <joint name="top_layer_hinge" type="hinge" axis="0 0 1" damping="0.0018" frictionloss="0.0004" armature="0.00002"/>
          {" ".join(top_geoms)}
        </body>
      </body>
    """


class RubikBlindSolveArena:
    arena_id = "rubik_blind_solve"
    task_description = (
        "Single 24-DoF right ShadowHand holds a scrambled 3x3x3 Rubik's cube in its upturned palm. "
        "Rotate the top (+Z) layer of the cube in-hand back to 0 degrees alignment (residual error <= 14 deg) "
        "without dropping the cube, while keeping camera triggers minimal (t=0 camera frame is provided automatically)."
    )
    episode_steps = 280
    dt = 0.01

    def __init__(self, assets_root: str = DEFAULT_ASSETS_ROOT) -> None:
        self.assets_root = assets_root
        self.m, self.d = self._build_model()
        self.act_names = [mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.m.nu)]
        self.act_idx = {n: i for i, n in enumerate(self.act_names)}
        self.cube_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "rubik_cube")
        self.palm_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "rh_palm")
        self.hinge_jid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "top_layer_hinge")
        self.hinge_qadr = int(self.m.jnt_qposadr[self.hinge_jid])
        self.hinge_dadr = int(self.m.jnt_dofadr[self.hinge_jid])
        self.init_scramble_rad = 0.0
        self.vis_calls = 0
        self._prev_q = np.zeros(self.m.nu)
        self._t_s = 0.0

    def _build_model(self) -> Tuple[mj.MjModel, mj.MjData]:
        rh = _load_shadow_hand_parts(self.assets_root, "right")
        mounted_hand, arm_acts = _mount_forearm_body(rh["worldbody"], "right", "rh_mount", pos="0.33 0 0.22", quat="1 0 0 0")
        cube_xml = _build_27_cubie_speedcube_xml()
        full_xml = f"""
        <mujoco model="worldshell_hl_shadowhand_rubik">
          <compiler angle="radian" meshdir="{rh['meshdir']}" autolimits="true"/>
          <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
          <visual>
            <rgba haze="0.12 0.16 0.22 1"/>
            <quality shadowsize="4096"/>
            <global offwidth="960" offheight="720"/>
          </visual>
          <default>{rh['default']}</default>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.14 0.19 0.28" rgb2="0.04 0.05 0.08" width="512" height="512"/>
            <texture type="2d" name="tex_floor" builtin="checker" rgb1="0.13 0.16 0.20" rgb2="0.09 0.11 0.15" width="256" height="256"/>
            <material name="mat_floor" texture="tex_floor" texrepeat="6 6" reflectance="0.15"/>
            {rh['asset']}
          </asset>
          <worldbody>
            <light pos="0.38 -0.35 0.95" dir="0 0.35 -1" diffuse="0.90 0.90 0.92" specular="0.3 0.3 0.3"/>
            <light pos="0.38 0.40 0.85" dir="0 -0.35 -1" diffuse="0.55 0.58 0.65"/>
            <camera name="studio_cam" pos="0.56 -0.24 0.43" xyaxes="0.58 0.81 0 -0.42 0.30 0.86" fovy="39"/>
            <camera name="top_cam" pos="0.35 0.0 0.56" xyaxes="0 1 0 -1 0 0" fovy="36"/>
            <geom name="table_floor" type="plane" pos="0 0 0" size="1 1 0.05" material="mat_floor"/>
            {mounted_hand}
            {cube_xml}
          </worldbody>
          <contact>{rh['contact']}</contact>
          <tendon>{rh['tendon']}</tendon>
          <actuator>{arm_acts}\n{rh['actuator']}</actuator>
          <sensor>{rh['sensor']}</sensor>
        </mujoco>
        """
        m = mj.MjModel.from_xml_string(full_xml)
        return m, mj.MjData(m)

    def reset(self, seed: int = 0) -> Dict[str, Any]:
        mj.mj_resetData(self.m, self.d)
        self.vis_calls = 0
        self._t_s = 0.0
        rng = np.random.default_rng(seed)
        # Scrambled top layer around -90 deg (+-10 deg seed variation across episodes)
        target_scramble = math.radians(-90.0 + rng.uniform(-10.0, 10.0))

        cradle = {
            "rh_A_THJ5": 0.15, "rh_A_THJ4": 1.00, "rh_A_THJ2": 0.35,
            "rh_A_FFJ4": -0.22, "rh_A_FFJ3": 0.35, "rh_A_FFJ0": 0.25,
            "rh_A_MFJ3": 0.35, "rh_A_MFJ0": 0.25,
            "rh_A_RFJ3": 0.38, "rh_A_RFJ0": 0.25,
            "rh_A_LFJ5": 0.48, "rh_A_LFJ4": -0.28, "rh_A_LFJ3": 0.42, "rh_A_LFJ0": 0.25,
        }
        for k, v in cradle.items():
            self.d.ctrl[self.act_idx[k]] = v
        for _ in range(45):
            mj.mj_step(self.m, self.d)

        qadr_free = int(self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "cube_free")])
        self.d.qpos[qadr_free : qadr_free + 3] = np.array([
            0.353 + rng.uniform(-0.0025, 0.0025),
            0.000 + rng.uniform(-0.0025, 0.0025),
            0.266,
        ])
        self.d.qpos[qadr_free + 3 : qadr_free + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.d.qpos[self.hinge_qadr] = target_scramble
        self.d.qvel[:] = 0.0
        mj.mj_forward(self.m, self.d)
        for _ in range(35):
            theta = float(self.d.qpos[self.hinge_qadr])
            self.d.qfrc_applied[self.hinge_dadr] = -0.0045 * math.sin(4.0 * theta)
            mj.mj_step(self.m, self.d)

        self.init_scramble_rad = float(self.d.qpos[self.hinge_qadr])
        self._prev_q = _read_joint_positions(self.m, self.d)
        self.last_vis2cli = self.get_vis2cli_packet()
        return self._make_obs(0.0)

    def get_vis2cli_packet(self) -> Dict[str, Any]:
        self.vis_calls += 1
        rgb, depth = _render_rgbd(self.m, self.d, camera="studio_cam", width=320, height=240)
        r_ch, g_ch, b_ch = rgb[:, :, 0].astype(np.int32), rgb[:, :, 1].astype(np.int32), rgb[:, :, 2].astype(np.int32)
        white_mask = (r_ch > 185) & (g_ch > 185) & (b_ch > 185)
        red_mask = (r_ch > 155) & (g_ch < 65) & (b_ch < 65)
        blue_mask = (b_ch > 140) & (r_ch < 75)
        green_mask = (g_ch > 130) & (r_ch < 80)

        p_top = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, white_mask)
        p_red = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, red_mask)
        p_blue = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, blue_mask)
        p_green = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, green_mask)
        pkt = {
            "white_top_xyz": np.round(p_top, 4).tolist() if p_top is not None else None,
            "red_patch_xyz": np.round(p_red, 4).tolist() if p_red is not None else None,
            "blue_patch_xyz": np.round(p_blue, 4).tolist() if p_blue is not None else None,
            "green_patch_xyz": np.round(p_green, 4).tolist() if p_green is not None else None,
        }
        self.last_vis2cli = pkt
        return pkt

    def _make_obs(self, q_vel: Optional[np.ndarray] = None) -> Dict[str, Any]:
        q_now = _read_joint_positions(self.m, self.d)
        if q_vel is None:
            q_vel = np.zeros_like(q_now)
        sens = np.asarray(self.d.sensordata, dtype=np.float64)
        return {
            "t_s": round(self._t_s, 4),
            "dt": self.dt,
            "actuator_names": list(self.act_names),
            "ctrl_low": self.m.actuator_ctrlrange[:, 0].copy(),
            "ctrl_high": self.m.actuator_ctrlrange[:, 1].copy(),
            "joint_pos": q_now,
            "joint_vel": q_vel,
            "touch": _hand_touch_dict(sens, 0, "rh"),
            "wrist_force": {"rh": sens[10:13].copy()},
            "wrist_torque": {"rh": sens[13:16].copy()},
            "vis2cli": dict(self.last_vis2cli),
        }

    def step(self, ctrl: np.ndarray, trigger_vis2cli: bool = False) -> Dict[str, Any]:
        self.d.ctrl[:] = np.clip(np.asarray(ctrl, dtype=np.float64), self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1])
        for _ in range(5):
            theta = float(self.d.qpos[self.hinge_qadr])
            self.d.qfrc_applied[self.hinge_dadr] = -0.0045 * math.sin(4.0 * theta)
            mj.mj_step(self.m, self.d)
        self._t_s += self.dt
        if trigger_vis2cli:
            self.get_vis2cli_packet()
        q_now = _read_joint_positions(self.m, self.d)
        q_vel = (q_now - self._prev_q) / self.dt
        self._prev_q = q_now
        return self._make_obs(q_vel)

    def evaluate_state(self) -> Dict[str, Any]:
        cube_pos = self.d.xpos[self.cube_bid].copy()
        palm_pos = self.d.xpos[self.palm_bid].copy()
        theta = float(self.d.qpos[self.hinge_qadr])
        wrapped_err_rad = abs(math.atan2(math.sin(theta), math.cos(theta)))
        err_deg = math.degrees(wrapped_err_rad)
        init_err_deg = max(15.0, abs(math.degrees(math.atan2(math.sin(self.init_scramble_rad), math.cos(self.init_scramble_rad)))))
        in_hand = bool(cube_pos[2] > 0.20 and np.linalg.norm(cube_pos[:2] - (palm_pos[:2] + np.array([0.08, 0.0]))) < 0.14)
        solved = bool(in_hand and err_deg <= 14.0)
        rot_gain = max(0.0, min(1.0, (init_err_deg - err_deg) / init_err_deg))
        prog = (0.25 if in_hand else 0.0) + (0.75 * rot_gain if in_hand else 0.15 * rot_gain)
        return {
            "success": solved,
            "progress_score": round(float(prog), 4),
            "in_hand": in_hand,
            "init_scramble_deg": round(math.degrees(self.init_scramble_rad), 2),
            "final_angle_deg": round(math.degrees(theta), 2),
            "residual_error_deg": round(err_deg, 2),
            "cube_z": round(float(cube_pos[2]), 4),
            "vis_calls": int(self.vis_calls),
        }

    def render(self, camera: str = "studio_cam", width: int = 720, height: int = 544) -> np.ndarray:
        r = _get_cached_renderer(self.m, width, height)
        r.disable_depth_rendering()
        r.update_scene(self.d, camera=camera)
        return r.render().copy()


class ConnorCoinKnuckleCatchArena:
    arena_id = "connor_coin_knuckle_catch"
    task_description = (
        "Single 24-DoF right ShadowHand starts palm-down (arm_roll = pi) with a gold coin resting on the dorsal back "
        "of its fingers. Roll the coin laterally >= 3.2 cm across the dorsal knuckles, launch it upward >= 7.5 cm "
        "into free mid-air flight (>= 140 ms zero-contact flight), flip the hand palm-up (cos(arm_roll) > 0.70), "
        "and catch/retain the coin in the upturned hand without the coin ever touching the floor."
    )
    episode_steps = 220
    dt = 0.01

    def __init__(self, assets_root: str = DEFAULT_ASSETS_ROOT) -> None:
        self.assets_root = assets_root
        self.m, self.d = self._build_model()
        self.act_names = [mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.m.nu)]
        self.act_idx = {n: i for i, n in enumerate(self.act_names)}
        self.coin_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "cyberlife_coin")
        self.palm_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "rh_palm")
        self.floor_gid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, "table_floor")
        self.coin_gid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_GEOM, "coin_geom")
        self.vis_calls = 0
        self._prev_q = np.zeros(self.m.nu)
        self._t_s = 0.0
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.start_coin_pos = np.zeros(3)
        self.max_knuckle_roll_m = 0.0
        self.max_coin_z = 0.0
        self.launch_z = 0.26
        self.max_contiguous_air_ms = 0.0
        self._cur_air_steps = 0
        self.floor_touched = False

    def _build_model(self) -> Tuple[mj.MjModel, mj.MjData]:
        rh = _load_shadow_hand_parts(self.assets_root, "right")
        mounted_hand, arm_acts = _mount_forearm_body(rh["worldbody"], "right", "rh_mount", pos="0.33 0 0.26", quat="1 0 0 0")
        full_xml = f"""
        <mujoco model="worldshell_hl_connor_coin">
          <compiler angle="radian" meshdir="{rh['meshdir']}" autolimits="true"/>
          <option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="12"/>
          <visual>
            <rgba haze="0.10 0.15 0.22 1"/>
            <quality shadowsize="4096"/>
            <global offwidth="960" offheight="720"/>
          </visual>
          <default>{rh['default']}</default>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.10 0.16 0.26" rgb2="0.03 0.04 0.07" width="512" height="512"/>
            <texture type="2d" name="tex_floor" builtin="checker" rgb1="0.11 0.14 0.19" rgb2="0.07 0.09 0.13" width="256" height="256"/>
            <material name="mat_floor" texture="tex_floor" texrepeat="6 6" reflectance="0.20"/>
            <material name="mat_gold" rgba="0.96 0.78 0.22 1" specular="0.85" shininess="0.8"/>
            {rh['asset']}
          </asset>
          <worldbody>
            <light pos="0.40 -0.35 0.95" dir="0 0.35 -1" diffuse="0.9 0.9 0.92" specular="0.4 0.4 0.4"/>
            <light pos="0.38 0.40 0.85" dir="0 -0.35 -1" diffuse="0.5 0.55 0.68"/>
            <camera name="studio_cam" pos="0.60 -0.27 0.44" xyaxes="0.55 0.83 0 -0.35 0.23 0.91" fovy="41"/>
            <camera name="top_cam" pos="0.36 0.0 0.58" xyaxes="0 1 0 -1 0 0" fovy="38"/>
            <geom name="table_floor" type="plane" pos="0 0 0" size="1 1 0.05" material="mat_floor"/>
            {mounted_hand}
            <body name="cyberlife_coin" pos="0.362 0.023 0.27">
              <freejoint name="coin_free"/>
              <inertial mass="0.020" pos="0 0 0" diaginertia="2.8e-06 2.8e-06 5.4e-06"/>
              <geom name="coin_geom" type="cylinder" size="0.024 0.0030" material="mat_gold"
                    priority="1" condim="6" friction="0.26 0.005 0.001" solref="0.004 1.15"/>
            </body>
          </worldbody>
          <contact>{rh['contact']}</contact>
          <tendon>{rh['tendon']}</tendon>
          <actuator>{arm_acts}\n{rh['actuator']}</actuator>
          <sensor>{rh['sensor']}</sensor>
        </mujoco>
        """
        m = mj.MjModel.from_xml_string(full_xml)
        return m, mj.MjData(m)

    def reset(self, seed: int = 0) -> Dict[str, Any]:
        mj.mj_resetData(self.m, self.d)
        self.vis_calls = 0
        self._t_s = 0.0
        self.reset_telemetry()
        rng = np.random.default_rng(seed)
        roll_jid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "rh_arm_roll")
        self.d.qpos[self.m.jnt_qposadr[roll_jid]] = math.pi
        self.d.ctrl[self.act_idx["rh_A_arm_roll"]] = math.pi
        for _ in range(35):
            mj.mj_step(self.m, self.d)

        qadr = int(self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "coin_free")])
        self.d.qpos[qadr : qadr + 3] = np.array([
            0.362 + rng.uniform(-0.002, 0.002),
            0.023 + rng.uniform(-0.0015, 0.0015),
            0.263,
        ])
        self.d.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.d.qvel[:] = 0.0
        mj.mj_forward(self.m, self.d)
        for _ in range(25):
            mj.mj_step(self.m, self.d)
        self.start_coin_pos = self.d.xpos[self.coin_bid].copy()
        self.max_coin_z = float(self.start_coin_pos[2])
        self.launch_z = float(self.start_coin_pos[2])
        self._prev_q = _read_joint_positions(self.m, self.d)
        self.last_vis2cli = self.get_vis2cli_packet()
        return self._make_obs(np.zeros(self.m.nu))

    def get_vis2cli_packet(self) -> Dict[str, Any]:
        self.vis_calls += 1
        rgb, depth = _render_rgbd(self.m, self.d, camera="studio_cam", width=320, height=240)
        gold_mask = (rgb[:, :, 0] > 180) & (rgb[:, :, 1] > 135) & (rgb[:, :, 2] < 95)
        p_coin = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, gold_mask)
        pkt = {"coin_xyz": np.round(p_coin, 4).tolist() if p_coin is not None else None}
        self.last_vis2cli = pkt
        return pkt

    def _make_obs(self, q_vel: np.ndarray) -> Dict[str, Any]:
        q_now = _read_joint_positions(self.m, self.d)
        sens = np.asarray(self.d.sensordata, dtype=np.float64)
        return {
            "t_s": round(self._t_s, 4),
            "dt": self.dt,
            "actuator_names": list(self.act_names),
            "ctrl_low": self.m.actuator_ctrlrange[:, 0].copy(),
            "ctrl_high": self.m.actuator_ctrlrange[:, 1].copy(),
            "joint_pos": q_now,
            "joint_vel": q_vel,
            "touch": _hand_touch_dict(sens, 0, "rh"),
            "wrist_force": {"rh": sens[10:13].copy()},
            "wrist_torque": {"rh": sens[13:16].copy()},
            "vis2cli": dict(self.last_vis2cli),
        }

    def step(self, ctrl: np.ndarray, trigger_vis2cli: bool = False) -> Dict[str, Any]:
        self.d.ctrl[:] = np.clip(np.asarray(ctrl, dtype=np.float64), self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1])
        for _ in range(10):
            mj.mj_step(self.m, self.d)
            cp = self.d.xpos[self.coin_bid]
            if cp[2] > self.max_coin_z:
                self.max_coin_z = float(cp[2])
            coin_in_contact = False
            for ci in range(self.d.ncon):
                c = self.d.contact[ci]
                if c.geom1 == self.coin_gid or c.geom2 == self.coin_gid:
                    coin_in_contact = True
                    if c.geom1 == self.floor_gid or c.geom2 == self.floor_gid:
                        self.floor_touched = True
            if np.sum(self.d.sensordata[6:10]) > 0.002:
                dy = abs(float(cp[1]) - float(self.start_coin_pos[1]))
                if dy > self.max_knuckle_roll_m:
                    self.max_knuckle_roll_m = dy
                self.launch_z = float(cp[2])
            if not coin_in_contact and cp[2] > 0.24:
                self._cur_air_steps += 1
                if float(self._cur_air_steps) > self.max_contiguous_air_ms:
                    self.max_contiguous_air_ms = float(self._cur_air_steps)
            else:
                self._cur_air_steps = 0
        self._t_s += self.dt
        if trigger_vis2cli:
            self.get_vis2cli_packet()
        q_now = _read_joint_positions(self.m, self.d)
        q_vel = (q_now - self._prev_q) / self.dt
        self._prev_q = q_now
        return self._make_obs(q_vel)

    def evaluate_state(self) -> Dict[str, Any]:
        cp = self.d.xpos[self.coin_bid].copy()
        pp = self.d.xpos[self.palm_bid].copy()
        roll_jid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "rh_arm_roll")
        wrist_roll = float(self.d.qpos[self.m.jnt_qposadr[roll_jid]])
        palm_upturned = bool(math.cos(wrist_roll) > 0.70)
        in_palm_grasp = bool(
            palm_upturned
            and self.max_contiguous_air_ms >= 80.0
            and not self.floor_touched
            and cp[2] > 0.20
            and abs(cp[0] - (pp[0] + 0.095)) < 0.085
            and abs(cp[1] - pp[1]) < 0.065
        )
        toss_h = max(0.0, self.max_coin_z - self.launch_z)
        rolled_ok = bool(self.max_knuckle_roll_m >= 0.032)
        tossed_ok = bool(toss_h >= 0.075 and self.max_contiguous_air_ms >= 140.0)
        succ = bool(rolled_ok and tossed_ok and palm_upturned and in_palm_grasp)
        prog = (
            0.25 * min(1.0, self.max_knuckle_roll_m / 0.032)
            + 0.15 * min(1.0, toss_h / 0.075)
            + 0.15 * min(1.0, self.max_contiguous_air_ms / 140.0)
            + (0.15 if palm_upturned else 0.0)
            + (0.30 if in_palm_grasp else 0.0)
        )
        return {
            "success": succ,
            "progress_score": round(float(prog), 4),
            "knuckle_roll_cm": round(self.max_knuckle_roll_m * 100.0, 2),
            "toss_height_cm": round(toss_h * 100.0, 2),
            "max_air_ms": round(self.max_contiguous_air_ms, 1),
            "palm_upturned": palm_upturned,
            "caught_in_hand": in_palm_grasp,
            "floor_touched": bool(self.floor_touched),
            "final_coin_z": round(float(cp[2]), 4),
            "vis_calls": int(self.vis_calls),
        }

    def render(self, camera: str = "studio_cam", width: int = 720, height: int = 544) -> np.ndarray:
        r = _get_cached_renderer(self.m, width, height)
        r.disable_depth_rendering()
        r.update_scene(self.d, camera=camera)
        return r.render().copy()


class BlindBimanual3BallJuggleArena:
    arena_id = "bimanual_3ball_juggle"
    task_description = (
        "Bimanual 50-actuator Left + Right ShadowHands (Left hand mounted at y = +0.145 m, Right hand mounted at "
        "y = -0.145 m, both palms facing +Z up) juggle 3 free balls under gravity. At t=0, Ball 1 rests in the "
        "Left hand, Ball 3 rests in the Right hand, and Ball 2 is descending in mid-air from Left toward Right. "
        "Achieve >= 4 cross-hand catches over the 2.2 s episode with zero dropped balls (all ball Z > 0.14 m)."
    )
    episode_steps = 220
    dt = 0.01

    def __init__(self, assets_root: str = DEFAULT_ASSETS_ROOT) -> None:
        self.assets_root = assets_root
        self.m, self.d = self._build_model()
        self.act_names = [mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.m.nu)]
        self.act_idx = {n: i for i, n in enumerate(self.act_names)}
        self.ball_bids = [mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, f"juggle_ball_{i}") for i in (1, 2, 3)]
        self.vis_calls = 0
        self._prev_q = np.zeros(self.m.nu)
        self._t_s = 0.0
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.ball_last_hand: List[Optional[str]] = ["L", "L", "R"]
        self.cross_catches = 0
        self.ball_dropped = False
        self.min_ball_z = 1.0
        self.survived_steps = 0

    def _build_model(self) -> Tuple[mj.MjModel, mj.MjData]:
        rh = _load_shadow_hand_parts(self.assets_root, "right")
        lh = _load_shadow_hand_parts(self.assets_root, "left")
        lh_asset = re.sub(r"<material[^/]*/>", "", lh["asset"])
        # Anatomically uncrossed bimanual mount: Right hand at y = -0.145, Left hand at y = +0.145!
        mounted_rh, rh_arm_acts = _mount_forearm_body(rh["worldbody"], "right", "rh_mount", pos="0.33 -0.145 0.22", quat="1 0 0 0")
        mounted_lh, lh_arm_acts = _mount_forearm_body(lh["worldbody"], "left", "lh_mount", pos="0.33 0.145 0.22", quat="1 0 0 0")
        full_xml = f"""
        <mujoco model="worldshell_hl_bimanual_3ball_juggle">
          <compiler angle="radian" meshdir="{rh['meshdir']}" autolimits="true"/>
          <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
          <visual>
            <rgba haze="0.10 0.14 0.20 1"/>
            <quality shadowsize="4096"/>
            <global offwidth="960" offheight="720"/>
          </visual>
          <default>{rh['default']}\n{lh['default']}</default>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.12 0.17 0.26" rgb2="0.03 0.04 0.07" width="512" height="512"/>
            <texture type="2d" name="tex_floor" builtin="checker" rgb1="0.12 0.15 0.20" rgb2="0.08 0.10 0.14" width="256" height="256"/>
            <material name="mat_floor" texture="tex_floor" texrepeat="8 8" reflectance="0.15"/>
            {rh['asset']}
            {lh_asset}
          </asset>
          <worldbody>
            <light pos="0.45 0.0 1.25" dir="-0.1 0 -1" diffuse="0.9 0.9 0.92" specular="0.35 0.35 0.35"/>
            <light pos="0.65 -0.45 0.95" dir="-0.3 0.3 -0.9" diffuse="0.45 0.5 0.6"/>
            <camera name="studio_cam" pos="0.90 0.0 0.53" xyaxes="0 1 0 -0.21 0 0.98" fovy="46"/>
            <geom name="table_floor" type="plane" pos="0 0 0" size="1.5 1.5 0.05" material="mat_floor"/>
            {mounted_rh}
            {mounted_lh}
            <body name="juggle_ball_1" pos="0.31 0.145 0.26">
              <freejoint name="ball1_free"/>
              <geom name="ball1_g" type="sphere" size="0.025" mass="0.065" rgba="0.95 0.28 0.26 1"
                    condim="4" friction="1.15 0.03 0.003" solref="0.018 1.50" solimp="0.88 0.97 0.003"/>
            </body>
            <body name="juggle_ball_2" pos="0.31 0.04 0.54">
              <freejoint name="ball2_free"/>
              <geom name="ball2_g" type="sphere" size="0.025" mass="0.065" rgba="0.96 0.78 0.20 1"
                    condim="4" friction="1.15 0.03 0.003" solref="0.018 1.50" solimp="0.88 0.97 0.003"/>
            </body>
            <body name="juggle_ball_3" pos="0.31 -0.145 0.26">
              <freejoint name="ball3_free"/>
              <geom name="ball3_g" type="sphere" size="0.025" mass="0.065" rgba="0.20 0.82 0.96 1"
                    condim="4" friction="1.15 0.03 0.003" solref="0.018 1.50" solimp="0.88 0.97 0.003"/>
            </body>
          </worldbody>
          <contact>{rh['contact']}\n{lh['contact']}</contact>
          <tendon>{rh['tendon']}\n{lh['tendon']}</tendon>
          <actuator>{rh_arm_acts}\n{rh['actuator']}\n{lh_arm_acts}\n{lh['actuator']}</actuator>
          <sensor>{rh['sensor']}\n{lh['sensor']}</sensor>
        </mujoco>
        """
        m = mj.MjModel.from_xml_string(full_xml)
        return m, mj.MjData(m)

    def reset(self, seed: int = 0) -> Dict[str, Any]:
        mj.mj_resetData(self.m, self.d)
        self.vis_calls = 0
        self._t_s = 0.0
        rng = np.random.default_rng(seed)
        for p_nm in ("rh", "lh"):
            self.d.ctrl[self.act_idx[f"{p_nm}_A_FFJ4"]] = -0.20
            self.d.ctrl[self.act_idx[f"{p_nm}_A_LFJ4"]] = -0.20
            self.d.ctrl[self.act_idx[f"{p_nm}_A_LFJ5"]] = 0.40
            for fg in ("FF", "MF", "RF", "LF"):
                self.d.ctrl[self.act_idx[f"{p_nm}_A_{fg}J3"]] = 0.50
                self.d.ctrl[self.act_idx[f"{p_nm}_A_{fg}J0"]] = 0.45
            self.d.ctrl[self.act_idx[f"{p_nm}_A_THJ5"]] = 0.45
            self.d.ctrl[self.act_idx[f"{p_nm}_A_THJ4"]] = 0.92
            self.d.ctrl[self.act_idx[f"{p_nm}_A_THJ2"]] = 0.35
        for _ in range(30):
            mj.mj_step(self.m, self.d)

        rh_palm = self.d.xpos[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "rh_palm")].copy()
        lh_palm = self.d.xpos[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "lh_palm")].copy()
        q1 = int(self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "ball1_free")])
        q2 = int(self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "ball2_free")])
        q3 = int(self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "ball3_free")])
        v2 = int(self.m.jnt_dofadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "ball2_free")])

        self.d.qpos[q1 : q1 + 3] = lh_palm + np.array([0.060, 0.0, 0.032])
        self.d.qpos[q3 : q3 + 3] = rh_palm + np.array([0.060, 0.0, 0.032])
        self.d.qpos[q2 : q2 + 3] = np.array([rh_palm[0] + 0.060, 0.0, 0.95])
        self.d.qvel[:] = 0.0
        mj.mj_forward(self.m, self.d)
        for _ in range(30):
            mj.mj_step(self.m, self.d)

        b3_settled = self.d.xpos[self.ball_bids[2]].copy()
        # Spawn Ball 2 descending from Left (+Y) toward Right (-Y), reaching Right palm height at t ~ 0.36 s
        y0 = 0.04 + rng.uniform(-0.004, 0.004)
        z0 = 0.54
        t_arr = 0.36
        self.d.qpos[q2 : q2 + 3] = np.array([b3_settled[0], y0, z0])
        self.d.qvel[v2 : v2 + 3] = np.array([
            0.0,
            (b3_settled[1] - y0) / t_arr,
            (b3_settled[2] - z0 + 0.5 * 9.81 * (t_arr ** 2)) / t_arr,
        ])
        mj.mj_forward(self.m, self.d)
        self.reset_telemetry()
        self._prev_q = _read_joint_positions(self.m, self.d)
        self.last_vis2cli = self.get_vis2cli_packet()
        return self._make_obs(np.zeros(self.m.nu))

    def get_vis2cli_packet(self) -> Dict[str, Any]:
        self.vis_calls += 1
        rgb, depth = _render_rgbd(self.m, self.d, camera="studio_cam", width=320, height=240)
        red_m = (rgb[:, :, 0] > 175) & (rgb[:, :, 1] < 85) & (rgb[:, :, 2] < 85)
        gold_m = (rgb[:, :, 0] > 180) & (rgb[:, :, 1] > 135) & (rgb[:, :, 2] < 95)
        cyan_m = (rgb[:, :, 2] > 180) & (rgb[:, :, 1] > 140) & (rgb[:, :, 0] < 90)
        p1 = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, red_m)
        p2 = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, gold_m)
        p3 = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth, cyan_m)
        pkt = {
            "ball1_red_xyz": np.round(p1, 4).tolist() if p1 is not None else None,
            "ball2_gold_xyz": np.round(p2, 4).tolist() if p2 is not None else None,
            "ball3_cyan_xyz": np.round(p3, 4).tolist() if p3 is not None else None,
        }
        self.last_vis2cli = pkt
        return pkt

    def _make_obs(self, q_vel: np.ndarray) -> Dict[str, Any]:
        q_now = _read_joint_positions(self.m, self.d)
        sens = np.asarray(self.d.sensordata, dtype=np.float64)
        touch = _hand_touch_dict(sens, 0, "rh")
        touch.update(_hand_touch_dict(sens, 16, "lh"))
        return {
            "t_s": round(self._t_s, 4),
            "dt": self.dt,
            "actuator_names": list(self.act_names),
            "ctrl_low": self.m.actuator_ctrlrange[:, 0].copy(),
            "ctrl_high": self.m.actuator_ctrlrange[:, 1].copy(),
            "joint_pos": q_now,
            "joint_vel": q_vel,
            "touch": touch,
            "wrist_force": {"rh": sens[10:13].copy(), "lh": sens[26:29].copy()},
            "wrist_torque": {"rh": sens[13:16].copy(), "lh": sens[29:32].copy()},
            "vis2cli": dict(self.last_vis2cli),
        }

    def step(self, ctrl: np.ndarray, trigger_vis2cli: bool = False) -> Dict[str, Any]:
        self.d.ctrl[:] = np.clip(np.asarray(ctrl, dtype=np.float64), self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1])
        rh_p = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "rh_palm")
        lh_p = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "lh_palm")
        for _ in range(5):
            mj.mj_step(self.m, self.d)
            pr = self.d.xpos[rh_p] + np.array([0.065, 0.0, 0.025])
            pl = self.d.xpos[lh_p] + np.array([0.065, 0.0, 0.025])
            for bi, bid in enumerate(self.ball_bids):
                bp = self.d.xpos[bid]
                if bp[2] < self.min_ball_z:
                    self.min_ball_z = float(bp[2])
                if bp[2] < 0.14:
                    self.ball_dropped = True
                # Right hand is at -Y (< -0.05), Left hand is at +Y (> +0.05)
                if np.linalg.norm(bp - pr) < 0.075 and bp[1] < -0.05:
                    if self.ball_last_hand[bi] == "L":
                        self.cross_catches += 1
                    self.ball_last_hand[bi] = "R"
                elif np.linalg.norm(bp - pl) < 0.075 and bp[1] > 0.05:
                    if self.ball_last_hand[bi] == "R":
                        self.cross_catches += 1
                    self.ball_last_hand[bi] = "L"
        if not self.ball_dropped:
            self.survived_steps += 1
        self._t_s += self.dt
        if trigger_vis2cli:
            self.get_vis2cli_packet()
        q_now = _read_joint_positions(self.m, self.d)
        q_vel = (q_now - self._prev_q) / self.dt
        self._prev_q = q_now
        return self._make_obs(q_vel)

    def evaluate_state(self) -> Dict[str, Any]:
        zs = [float(self.d.xpos[b][2]) for b in self.ball_bids]
        no_drop = bool(not self.ball_dropped and min(zs) > 0.14)
        succ = bool(no_drop and self.cross_catches >= 4)
        prog = 0.35 * (self.survived_steps / float(self.episode_steps)) + 0.65 * min(1.0, self.cross_catches / 4.0)
        if not no_drop:
            prog *= 0.75
        return {
            "success": succ,
            "progress_score": round(float(prog), 4),
            "cross_hand_catches": int(self.cross_catches),
            "survived_s": round(self.survived_steps * self.dt, 2),
            "no_drop": no_drop,
            "min_ball_z": round(float(min(self.min_ball_z, min(zs))), 4),
            "final_ball_zs": [round(z, 3) for z in zs],
            "vis_calls": int(self.vis_calls),
        }

    def render(self, camera: str = "studio_cam", width: int = 720, height: int = 544) -> np.ndarray:
        r = _get_cached_renderer(self.m, width, height)
        r.disable_depth_rendering()
        r.update_scene(self.d, camera=camera)
        return r.render().copy()


class VirtuosoPenSpinAndCapArena:
    arena_id = "virtuoso_pen_spin_and_cap"
    task_description = (
        "Single 24-DoF right ShadowHand holds an asymmetric stylus pen (gold brass nib on one end, red tail on the "
        "other) horizontally across the fingers. First rotate the pen >= 105 degrees in-hand (while |arm_pitch| < 0.35) "
        "without dropping it, then orient the pen gold-nib-downward (nib unit vector Z < -0.78) and insert the gold "
        "nib tip >= 14 mm deep inside the upright desktop pen-cap bore (XY error <= 9.5 mm). The desktop cap pedestal "
        "XY position varies across seeds and has a green collar ring observable via sparse Vis2CLI camera triggers."
    )
    episode_steps = 280
    dt = 0.01

    def __init__(self, assets_root: str = DEFAULT_ASSETS_ROOT) -> None:
        self.assets_root = assets_root
        self.m, self.d = self._build_model()
        self.act_names = [mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.m.nu)]
        self.act_idx = {n: i for i, n in enumerate(self.act_names)}
        self.pen_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "virtuoso_pen")
        self.nib_sid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, "pen_nib_tip")
        self.tail_sid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, "pen_tail_tip")
        self.cap_sid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, "cap_mouth_site")
        self.vis_calls = 0
        self.max_inhand_spin_deg = 0.0
        self.pen_dropped = False
        self._prev_q = np.zeros(self.m.nu)
        self._t_s = 0.0

    def _build_model(self) -> Tuple[mj.MjModel, mj.MjData]:
        rh = _load_shadow_hand_parts(self.assets_root, "right")
        mounted_hand, arm_acts = _mount_forearm_body(rh["worldbody"], "right", "rh_mount", pos="0.33 0 0.25", quat="1 0 0 0")
        cap_walls = []
        r_bore = 0.0110
        for k in range(8):
            ang = k * math.pi / 4.0
            wx, wy = r_bore * math.cos(ang), r_bore * math.sin(ang)
            q_z = f"{math.cos(ang / 2):.5f} 0 0 {math.sin(ang / 2):.5f}"
            cap_walls.append(
                f'<geom type="box" pos="{wx:.5f} {wy:.5f} 0.168" quat="{q_z}" '
                f'size="0.0018 0.0050 0.032" rgba="0.20 0.28 0.40 0.92" friction="0.18 0.01 0.001"/>'
            )
        cap_walls_xml = "\n              ".join(cap_walls)

        full_xml = f"""
        <mujoco model="worldshell_hl_pen_spin_and_cap">
          <compiler angle="radian" meshdir="{rh['meshdir']}" autolimits="true"/>
          <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
          <visual>
            <rgba haze="0.11 0.15 0.22 1"/>
            <quality shadowsize="4096"/>
            <global offwidth="960" offheight="720"/>
          </visual>
          <default>{rh['default']}</default>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.13 0.18 0.28" rgb2="0.03 0.04 0.07" width="512" height="512"/>
            <texture type="2d" name="tex_floor" builtin="checker" rgb1="0.13 0.16 0.21" rgb2="0.09 0.11 0.15" width="256" height="256"/>
            <material name="mat_floor" texture="tex_floor" texrepeat="6 6" reflectance="0.15"/>
            {rh['asset']}
          </asset>
          <worldbody>
            <light pos="0.40 -0.35 0.95" dir="0 0.3 -1" diffuse="0.9 0.9 0.92" specular="0.35 0.35 0.35"/>
            <light pos="0.35 0.40 0.85" dir="0 -0.3 -1" diffuse="0.5 0.55 0.65"/>
            <camera name="studio_cam" pos="0.62 -0.26 0.44" xyaxes="0.52 0.85 0 -0.36 0.22 0.91" fovy="42"/>
            <camera name="top_cam" pos="0.39 0.05 0.58" xyaxes="0 1 0 -1 0 0" fovy="40"/>
            <geom name="table_floor" type="plane" pos="0 0 0" size="1 1 0.05" material="mat_floor"/>
            {mounted_hand}
            <body name="pen_cap_stand" pos="0.428 0.082 0.0">
              <geom type="cylinder" pos="0 0 0.068" size="0.022 0.068" rgba="0.15 0.18 0.24 1"/>
              <geom type="cylinder" pos="0 0 0.136" size="0.032 0.003" rgba="0.28 0.33 0.42 1"/>
              <geom type="cylinder" pos="0 0 0.199" size="0.0145 0.0018" contype="0" conaffinity="0" rgba="0.12 0.92 0.42 1"/>
              {cap_walls_xml}
              <site name="cap_mouth_site" pos="0 0 0.200" size="0.005" rgba="0.2 1 0.4 0.3"/>
            </body>
            <body name="virtuoso_pen" pos="0.382 0.004 0.288">
              <freejoint name="pen_free"/>
              <geom name="pen_barrel" type="capsule" fromto="0 -0.064 0 0 0.054 0" size="0.0064"
                    mass="0.015" rgba="0.16 0.19 0.26 1" priority="1" condim="4" friction="0.48 0.006 0.001"/>
              <geom name="pen_brass_nib" type="capsule" fromto="0 0.054 0 0 0.078 0" size="0.0046"
                    mass="0.016" rgba="0.96 0.78 0.20 1" condim="4" friction="0.95 0.02 0.002"/>
              <geom name="pen_tail_band" type="cylinder" pos="0 -0.066 0" quat="0.7071 0.7071 0 0" size="0.0068 0.006"
                    mass="0.004" rgba="0.92 0.22 0.22 1" condim="4" friction="0.95 0.02 0.002"/>
              <site name="pen_nib_tip" pos="0 0.080 0" size="0.003" rgba="1 0.8 0 0"/>
              <site name="pen_tail_tip" pos="0 -0.072 0" size="0.003" rgba="1 0.2 0.2 0"/>
            </body>
          </worldbody>
          <contact>{rh['contact']}</contact>
          <tendon>{rh['tendon']}</tendon>
          <actuator>{arm_acts}\n{rh['actuator']}</actuator>
          <sensor>{rh['sensor']}</sensor>
        </mujoco>
        """
        m = mj.MjModel.from_xml_string(full_xml)
        return m, mj.MjData(m)

    def _current_pen_dir(self) -> np.ndarray:
        v = (self.d.site_xpos[self.nib_sid] - self.d.site_xpos[self.tail_sid]).copy()
        return v / max(1e-6, float(np.linalg.norm(v)))

    def reset(self, seed: int = 0) -> Dict[str, Any]:
        mj.mj_resetData(self.m, self.d)
        self.vis_calls = 0
        self._t_s = 0.0
        self.max_inhand_spin_deg = 0.0
        self.pen_dropped = False
        rng = np.random.default_rng(seed)

        stand_bid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "pen_cap_stand")
        self.m.body_pos[stand_bid, 0] = 0.428 + rng.uniform(-0.012, 0.012)
        self.m.body_pos[stand_bid, 1] = 0.082 + rng.uniform(-0.012, 0.012)

        neutral_cradle = {
            "rh_A_THJ5": -0.25, "rh_A_THJ4": 0.40, "rh_A_THJ2": 0.15,
            "rh_A_FFJ3": 0.35, "rh_A_FFJ0": 0.25,
            "rh_A_MFJ3": 0.32, "rh_A_MFJ0": 0.20,
            "rh_A_RFJ3": 0.35, "rh_A_RFJ0": 0.25,
            "rh_A_LFJ3": 0.38, "rh_A_LFJ0": 0.28,
        }
        for k, v in neutral_cradle.items():
            self.d.ctrl[self.act_idx[k]] = v
        for _ in range(35):
            mj.mj_step(self.m, self.d)

        qadr = int(self.m.jnt_qposadr[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "pen_free")])
        ang0 = math.radians(160.0 + rng.uniform(-4.0, 4.0))
        self.d.qpos[qadr : qadr + 3] = np.array([
            0.382 + rng.uniform(-0.002, 0.002),
            0.004 + rng.uniform(-0.002, 0.002),
            0.288,
        ])
        self.d.qpos[qadr + 3 : qadr + 7] = np.array([math.cos(0.5 * ang0), 0.0, 0.0, math.sin(0.5 * ang0)])
        self.d.qvel[:] = 0.0
        mj.mj_forward(self.m, self.d)
        for _ in range(20):
            mj.mj_step(self.m, self.d)

        self.init_pen_dir = self._current_pen_dir()
        self._prev_q = _read_joint_positions(self.m, self.d)
        self.last_vis2cli = self.get_vis2cli_packet()
        return self._make_obs(np.zeros(self.m.nu))

    def get_vis2cli_packet(self) -> Dict[str, Any]:
        self.vis_calls += 1
        rgb_t, depth_t = _render_rgbd(self.m, self.d, camera="top_cam", width=320, height=240)
        rgb_s, depth_s = _render_rgbd(self.m, self.d, camera="studio_cam", width=320, height=240)

        gold_t = (rgb_t[:, :, 0] > 175) & (rgb_t[:, :, 1] > 135) & (rgb_t[:, :, 2] < 90)
        red_t = (rgb_t[:, :, 0] > 165) & (rgb_t[:, :, 1] < 75) & (rgb_t[:, :, 2] < 75)
        cap_t = (rgb_t[:, :, 1] > 175) & (rgb_t[:, :, 0] < 90) & (rgb_t[:, :, 2] < 135)

        p_nib = _deproject_mask_centroid(self.m, self.d, "top_cam", depth_t, gold_t)
        p_tail = _deproject_mask_centroid(self.m, self.d, "top_cam", depth_t, red_t)
        p_cap = _deproject_mask_centroid(self.m, self.d, "top_cam", depth_t, cap_t)

        # Also extract lowest-Z (highest image row v in studio_cam) distal tip of gold nib when visible
        gm_s = (rgb_s[:, :, 0] > 175) & (rgb_s[:, :, 1] > 135) & (rgb_s[:, :, 2] < 90) & np.isfinite(depth_s) & (depth_s < 2.0)
        ys, xs = np.where(gm_s)
        p_nib_tip = None
        if len(ys) >= 6:
            v_tip = float(np.percentile(ys, 92))
            tip_mask = gm_s & (np.arange(gm_s.shape[0])[:, None] >= (v_tip - 2.0))
            p_nib_tip = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth_s, tip_mask)
            if p_nib is None:
                p_nib = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth_s, gm_s)
        if p_cap is None:
            cm_s = (rgb_s[:, :, 1] > 175) & (rgb_s[:, :, 0] < 90) & (rgb_s[:, :, 2] < 135)
            p_cap = _deproject_mask_centroid(self.m, self.d, "studio_cam", depth_s, cm_s)

        pkt = {
            "gold_nib_centroid_xyz": np.round(p_nib, 4).tolist() if p_nib is not None else None,
            "gold_nib_lowest_tip_xyz": np.round(p_nib_tip, 4).tolist() if p_nib_tip is not None else None,
            "red_tail_centroid_xyz": np.round(p_tail, 4).tolist() if p_tail is not None else None,
            "green_cap_mouth_xyz": np.round(p_cap, 4).tolist() if p_cap is not None else None,
        }
        self.last_vis2cli = pkt
        return pkt

    def _make_obs(self, q_vel: np.ndarray) -> Dict[str, Any]:
        q_now = _read_joint_positions(self.m, self.d)
        sens = np.asarray(self.d.sensordata, dtype=np.float64)
        return {
            "t_s": round(self._t_s, 4),
            "dt": self.dt,
            "actuator_names": list(self.act_names),
            "ctrl_low": self.m.actuator_ctrlrange[:, 0].copy(),
            "ctrl_high": self.m.actuator_ctrlrange[:, 1].copy(),
            "joint_pos": q_now,
            "joint_vel": q_vel,
            "touch": _hand_touch_dict(sens, 0, "rh"),
            "wrist_force": {"rh": sens[10:13].copy()},
            "wrist_torque": {"rh": sens[13:16].copy()},
            "vis2cli": dict(self.last_vis2cli),
        }

    def step(self, ctrl: np.ndarray, trigger_vis2cli: bool = False) -> Dict[str, Any]:
        self.d.ctrl[:] = np.clip(np.asarray(ctrl, dtype=np.float64), self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1])
        pitch_jid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, "rh_arm_pitch")
        pitch_qadr = int(self.m.jnt_qposadr[pitch_jid])
        for _ in range(5):
            mj.mj_step(self.m, self.d)
            if self.d.xpos[self.pen_bid][2] < 0.14:
                self.pen_dropped = True
            if abs(float(self.d.qpos[pitch_qadr])) < 0.35 and not self.pen_dropped:
                cur_d = self._current_pen_dir()
                denom = max(1e-6, float(np.linalg.norm(cur_d[:2]) * np.linalg.norm(self.init_pen_dir[:2])))
                dot = float(np.clip(np.dot(cur_d[:2], self.init_pen_dir[:2]) / denom, -1.0, 1.0))
                ang = math.degrees(math.acos(dot))
                if ang > self.max_inhand_spin_deg:
                    self.max_inhand_spin_deg = ang
        self._t_s += self.dt
        if trigger_vis2cli:
            self.get_vis2cli_packet()
        q_now = _read_joint_positions(self.m, self.d)
        q_vel = (q_now - self._prev_q) / self.dt
        self._prev_q = q_now
        return self._make_obs(q_vel)

    def evaluate_state(self) -> Dict[str, Any]:
        nib_p = self.d.site_xpos[self.nib_sid].copy()
        tail_p = self.d.site_xpos[self.tail_sid].copy()
        cap_p = self.d.site_xpos[self.cap_sid].copy()
        pen_dir = self._current_pen_dir()
        xy_err_mm = float(np.linalg.norm(nib_p[:2] - cap_p[:2])) * 1000.0
        insert_depth_mm = float(cap_p[2] - nib_p[2]) * 1000.0
        nib_down = bool(pen_dir[2] < -0.78 and tail_p[2] > nib_p[2] + 0.08)
        in_bore = bool(not self.pen_dropped and xy_err_mm <= 9.5 and 14.0 <= insert_depth_mm <= 62.0)
        spun_ok = bool(self.max_inhand_spin_deg >= 105.0)
        succ = bool(spun_ok and nib_down and in_bore)

        spin_prog = min(1.0, self.max_inhand_spin_deg / 105.0)
        spin_gate = min(1.0, self.max_inhand_spin_deg / 65.0)
        down_prog = (max(0.0, min(1.0, -float(pen_dir[2]) / 0.85)) * spin_gate) if not self.pen_dropped else 0.0
        xy_prog = (max(0.0, 1.0 - xy_err_mm / 120.0) * spin_gate) if not self.pen_dropped else 0.0
        ins_prog = (max(0.0, min(1.0, insert_depth_mm / 16.0)) * spin_gate) if (not self.pen_dropped and xy_err_mm <= 15.0) else 0.0
        prog = (0.15 if not self.pen_dropped else 0.0) + 0.35 * spin_prog + 0.15 * down_prog + 0.15 * xy_prog + 0.20 * ins_prog
        return {
            "success": succ,
            "progress_score": round(float(prog), 4),
            "max_inhand_spin_deg": round(self.max_inhand_spin_deg, 1),
            "nib_pointing_down": nib_down,
            "cap_xy_error_mm": round(xy_err_mm, 2),
            "insertion_depth_mm": round(insert_depth_mm, 2),
            "pen_dropped": bool(self.pen_dropped),
            "vis_calls": int(self.vis_calls),
        }

    def render(self, camera: str = "studio_cam", width: int = 720, height: int = 544) -> np.ndarray:
        r = _get_cached_renderer(self.m, width, height)
        r.disable_depth_rendering()
        r.update_scene(self.d, camera=camera)
        return r.render().copy()


ARENA_REGISTRY = {
    "rubik_blind_solve": RubikBlindSolveArena,
    "connor_coin_knuckle_catch": ConnorCoinKnuckleCatchArena,
    "bimanual_3ball_juggle": BlindBimanual3BallJuggleArena,
    "virtuoso_pen_spin_and_cap": VirtuosoPenSpinAndCapArena,
}
