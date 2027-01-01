#!/usr/bin/env python3
"""dex_phase0_probe.py - Task-Agnostic Phase-0 Robot Proprioceptive Self-Probe for WorldShell-HL.

Performs automated motor-babbling kinematics calibration on the robot's own links/sites ONLY
(palm & fingertip touch sites fixed to robot links; ZERO task object coordinates are read!).
"""
from __future__ import annotations

from typing import Any, Dict, List
import mujoco as mj
import numpy as np


def run_phase0_body_probe(arena_cls: Any) -> str:
    """Run a 100% task-agnostic motor-babbling self-probe on a fresh arena instance."""
    arena = arena_cls()
    obs0 = arena.reset(seed=0)
    m, d = arena.m, arena.d

    # Locate robot-only proprioceptive link sites (*_S_palm, *_S_*tip, *_S_*dorsal)
    robot_sites: List[tuple[str, int]] = []
    for sid in range(m.nsite):
        sn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_SITE, sid) or ""
        if sn.startswith(("rh_S_", "lh_S_")) and not sn.endswith("wrist_ft"):
            robot_sites.append((sn, sid))

    q_base = d.qpos.copy()
    ctrl_base = obs0["joint_pos"].copy()
    d.ctrl[:] = np.clip(ctrl_base, obs0["ctrl_low"], obs0["ctrl_high"])
    mj.mj_forward(m, d)
    base_sites = {sn: d.site_xpos[sid].copy() for sn, sid in robot_sites}

    lines = [
        "### Phase-0 Automated Robot Self-Probe (Robot-Only Proprioception, Zero Object State)",
        f"- Control timestep `dt`: {obs0['dt']:.3f} s ({int(round(1.0 / obs0['dt']))} Hz), `nu = {m.nu}` actuators",
        "- Initial Robot Link Site Positions (World XYZ meters at t=0):",
    ]
    for sn, pos in base_sites.items():
        if "dorsal" not in sn:
            lines.append(f"  - `{sn}`: [{pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}]")

    lines.append("- Per-Actuator Motor-Babbling Kinematic Effect (perturbing +delta toward ctrl_high):")
    for i, act_name in enumerate(obs0["actuator_names"]):
        lo, hi = float(obs0["ctrl_low"][i]), float(obs0["ctrl_high"][i])
        q0 = float(ctrl_base[i])
        # Perturb joint/actuator slightly in kinematic forward pass on robot links
        d.qpos[:] = q_base
        d.qvel[:] = 0.0
        delta = 0.25 * (hi - lo)
        target = min(hi, q0 + delta) if (hi - q0) >= (q0 - lo) else max(lo, q0 - delta)
        signed_step = target - q0
        if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT:
            jid = int(m.actuator_trnid[i, 0])
            d.qpos[m.jnt_qposadr[jid]] = target
            mj.mj_forward(m, d)
        else:
            d.ctrl[:] = np.clip(ctrl_base, obs0["ctrl_low"], obs0["ctrl_high"])
            d.ctrl[i] = target
            for _ in range(18):
                mj.mj_step(m, d)

        best_sn = "none"
        best_dvec = np.zeros(3)
        best_norm = 0.0
        for sn, sid in robot_sites:
            if "dorsal" in sn:
                continue
            dv = (d.site_xpos[sid] - base_sites[sn]) * (1.0 if signed_step >= 0 else -1.0)
            nm = float(np.linalg.norm(dv))
            if nm > best_norm:
                best_norm = nm
                best_sn = sn
                best_dvec = dv
        lines.append(
            f"  - `[{i:02d}] {act_name}`: range=[{lo:+.2f}, {hi:+.2f}], init={q0:+.2f} | "
            f"+ctrl moves `{best_sn}` by dXYZ=[{best_dvec[0]:+.3f}, {best_dvec[1]:+.3f}, {best_dvec[2]:+.3f}] m"
        )
    return "\n".join(lines)
