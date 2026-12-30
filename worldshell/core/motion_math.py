#!/usr/bin/env python3
"""motion_math.py - Smooth SE(3) Vector Trajectory, C2 Corner Blending, ZV Slosh Shaping & Banking Kernel.

Shared physics-grounded motion parameterization kernel used across:
1. Track 1: Public `LADDER-Lite` benchmark (`RealityVectorCLIAgent` driving raw `arm.step(eef_pose, gripper)`).
2. Track 2: `Continuum-CLI Lab` (MuJoCo 4.2 7-DoF Franka manipulating 50%/75%/90% liquid cups & `<flexcomp>` cloth).
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def rot_z(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    n = float(np.linalg.norm(axis))
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = axis / n
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    q = q / max(1e-12, float(np.linalg.norm(q)))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp_rot(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, 1.0))
    q0 = rot_to_quat_wxyz(R0)
    q1 = rot_to_quat_wxyz(R1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = (1.0 - s) * q0 + s * q1
        return quat_wxyz_to_rot(q)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * s
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return quat_wxyz_to_rot(s0 * q0 + s1 * q1)


def quintic_scalars(tau: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate quintic minimum-jerk basis s(tau) and derivatives wrt tau in [0, 1]."""
    u = np.clip(tau, 0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    s = 10.0 * u3 - 15.0 * u4 + 6.0 * u5
    ds = 30.0 * u2 - 60.0 * u3 + 30.0 * u4
    dds = 60.0 * u - 180.0 * u2 + 120.0 * u3
    ddds = 60.0 - 360.0 * u + 360.0 * u2
    return s, ds, dds, ddds


def compute_quintic_duration(
    dist_m: float,
    rot_angle_rad: float,
    vel_limit: float,
    acc_limit: float,
    jerk_limit: float,
    dt: float,
    ang_vel_limit: float = 2.4,
) -> float:
    """Exact minimum duration T satisfying peak v_max, a_max, j_max for a quintic stroke."""
    vel = max(0.015, float(vel_limit))
    acc = max(0.05, float(acc_limit))
    jerk = max(0.25, float(jerk_limit))
    d = max(0.0, float(dist_m))
    t_v = (1.875 * d) / vel
    t_a = math.sqrt((5.77350269 * d) / acc)
    t_j = ((60.0 * d) / jerk) ** (1.0 / 3.0) if d > 1e-9 else 0.0
    t_rot = (1.875 * abs(rot_angle_rad)) / max(0.2, ang_vel_limit)
    T = max(t_v, t_a, t_j, t_rot, 2.0 * dt)
    return math.ceil(T / dt) * dt


@dataclass
class ShaperSpec:
    mode: str = "none"  # "none" | "ZV" | "ZVD"
    freq_hz: float = 2.8
    damping: float = 0.05


def parse_shaper_flag(shaper_str: str) -> ShaperSpec:
    """Parse CLI flag like 'none', 'ZV@3.05Hz', 'ZV@2.72Hz:0.05', 'ZVD@3.05Hz'."""
    raw = (shaper_str or "none").strip()
    if not raw or raw.lower() == "none":
        return ShaperSpec(mode="none")
    upper = raw.upper()
    mode = "ZVD" if upper.startswith("ZVD") else "ZV"
    if "@" not in raw:
        return ShaperSpec(mode=mode, freq_hz=2.8, damping=0.05)
    rhs = raw.split("@", 1)[1]
    damp = 0.05
    if ":" in rhs:
        rhs, d_str = rhs.split(":", 1)
        try:
            damp = float(d_str)
        except ValueError:
            damp = 0.05
    rhs = rhs.lower().replace("hz", "").strip()
    try:
        fn = max(0.4, min(20.0, float(rhs)))
    except ValueError:
        fn = 2.8
    return ShaperSpec(mode=mode, freq_hz=fn, damping=max(0.0, min(0.8, damp)))


def apply_input_shaper(traj_pos: np.ndarray, dt: float, spec: ShaperSpec) -> np.ndarray:
    """Convolve [N, 3] reference trajectory with Singer-Seering ZV or ZVD slosh-canceling shaper."""
    if spec.mode == "none" or len(traj_pos) < 2:
        return traj_pos
    wn = 2.0 * math.pi * spec.freq_hz
    zeta = spec.damping
    wd = wn * math.sqrt(max(1e-6, 1.0 - zeta * zeta))
    K = math.exp(-zeta * math.pi / math.sqrt(max(1e-6, 1.0 - zeta * zeta)))
    Td_half = math.pi / wd

    if spec.mode == "ZVD":
        denom = 1.0 + 2.0 * K + K * K
        amps = [1.0 / denom, (2.0 * K) / denom, (K * K) / denom]
        delays = [0.0, Td_half, 2.0 * Td_half]
    else:
        denom = 1.0 + K
        amps = [1.0 / denom, K / denom]
        delays = [0.0, Td_half]

    max_shift = int(math.ceil(delays[-1] / dt))
    N = traj_pos.shape[0]
    total_len = N + max_shift
    # Pad trajectory at start with p[0] and at end with p[-1]
    t_orig = np.arange(N, dtype=np.float64) * dt
    t_out = np.arange(total_len, dtype=np.float64) * dt
    out = np.zeros((total_len, 3), dtype=np.float64)
    for amp, dly in zip(amps, delays):
        t_query = np.clip(t_out - dly, 0.0, t_orig[-1])
        for axis in range(3):
            out[:, axis] += amp * np.interp(t_query, t_orig, traj_pos[:, axis])
    return out


def generate_blended_se3_trajectory(
    waypoints_xyz: Sequence[np.ndarray],
    R_start: np.ndarray,
    R_end: np.ndarray,
    dt: float,
    vel_limit: float = 0.28,
    acc_limit: float = 1.6,
    jerk_limit: float = 10.0,
    blend_radius_m: float = 0.025,
    shaper: Optional[ShaperSpec] = None,
    bank_gain: float = 0.0,
    max_bank_deg: float = 9.5,
    gravity: float = 9.81,
    cup_lever_m: float = 0.022,
) -> Dict[str, np.ndarray]:
    """Generate C2-continuous quintic blended SE(3) trajectory with optional ZV shaper & banking.

    waypoints_xyz: [p0, p1, ..., pM] (M >= 1).
    Uses overlapped quintic velocity superposition across intermediate via-points when blend_radius_m > 0,
    guaranteeing C2 continuity (finite acceleration & jerk) without dead-stops at corners!
    """
    pts = [np.asarray(p, dtype=np.float64).reshape(3) for p in waypoints_xyz]
    assert len(pts) >= 2, "Need at least start and end point"

    # Total rotation angle between R_start and R_end
    R_rel = R_start.T @ R_end
    cos_ang = np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)
    rot_ang = float(math.acos(cos_ang))

    seg_vecs: List[np.ndarray] = []
    seg_T: List[float] = []
    for i in range(len(pts) - 1):
        dv = pts[i + 1] - pts[i]
        dist = float(np.linalg.norm(dv))
        r_share = rot_ang / max(1, len(pts) - 1)
        Ti = compute_quintic_duration(dist, r_share, vel_limit, acc_limit, jerk_limit, dt)
        seg_vecs.append(dv)
        seg_T.append(Ti)

    # Compute start times of each segment with C2 corner overlap
    seg_t0: List[float] = [0.0]
    for i in range(1, len(seg_vecs)):
        prev_T = seg_T[i - 1]
        curr_T = seg_T[i]
        if blend_radius_m > 1e-4:
            overlap = min(0.40 * prev_T, 0.40 * curr_T, (2.2 * blend_radius_m) / max(0.03, vel_limit))
            overlap = math.floor(overlap / dt) * dt
        else:
            overlap = 0.0
        seg_t0.append(seg_t0[-1] + prev_T - overlap)

    total_T = seg_t0[-1] + seg_T[-1]
    N = max(2, int(round(total_T / dt)) + 1)
    t_grid = np.arange(N, dtype=np.float64) * dt

    pos = np.tile(pts[0], (N, 1))
    for dv, t0, Ti in zip(seg_vecs, seg_t0, seg_T):
        tau = (t_grid - t0) / max(dt, Ti)
        s, _, _, _ = quintic_scalars(tau)
        pos += s[:, None] * dv[None, :]

    # Optional ZV / ZVD slosh-canceling input shaper
    if shaper is not None and shaper.mode != "none":
        pos = apply_input_shaper(pos, dt, shaper)
        N = pos.shape[0]
        t_grid = np.arange(N, dtype=np.float64) * dt

    # Compute finite-difference velocity, acceleration, jerk on realized command stream
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)

    # Orientation interpolation (quintic SLERP + optional waiter-tray dynamic acceleration banking)
    tau_rot = t_grid / max(dt, t_grid[-1])
    s_rot, _, _, _ = quintic_scalars(tau_rot)
    max_bank_rad = math.radians(max_bank_deg)
    rots = np.zeros((N, 3, 3), dtype=np.float64)

    for k in range(N):
        R_base = slerp_rot(R_start, R_end, float(s_rot[k]))
        if abs(bank_gain) > 1e-4:
            # Apparent horizontal inertia force on liquid is -m * a_xy.
            # To keep free surface parallel to cup rim (cup local +Z or -Z depending on frame),
            # tilt local vertical axis towards +a_xy by theta = atan(|a_xy| / (g + a_z)).
            ax, ay, az = float(acc[k, 0]), float(acc[k, 1]), float(acc[k, 2])
            a_horiz = math.hypot(ax, ay)
            if a_horiz > 1e-5:
                # World rotation axis (-ay, ax, 0) tilts world +Z toward (ax, ay, 0)!
                tilt_axis = np.array([-ay, ax, 0.0], dtype=np.float64)
                eff_g = max(2.0, gravity + az)
                tilt_ang = 0.55 * bank_gain * math.atan2(a_horiz, eff_g)
                tilt_ang = max(-max_bank_rad, min(max_bank_rad, tilt_ang))
                R_tilt = rot_axis_angle(tilt_axis, tilt_ang)
                R_base = R_tilt @ R_base
                # Pivot tilt around liquid center (cup_lever_m below ee_site) so wrist pitch causes zero horizontal lever snap!
                lever_vec = np.array([0.0, 0.0, -cup_lever_m], dtype=np.float64)
                pos[k] = pos[k] + lever_vec - (R_tilt @ lever_vec)
        rots[k] = R_base

    return {
        "t": t_grid,
        "pos": pos,
        "vel": vel,
        "acc": acc,
        "jerk": jerk,
        "rot": rots,
    }


def compute_trajectory_smoothness_metrics(pos_trace: np.ndarray, dt: float) -> Dict[str, float]:
    """Compute physical smoothness metrics on realized end-effector trace [N, 3]."""
    if len(pos_trace) < 5:
        return {
            "duration_s": len(pos_trace) * dt,
            "path_len_m": 0.0,
            "peak_vel_mps": 0.0,
            "peak_acc_mps2": 0.0,
            "peak_jerk_mps3": 0.0,
            "dimensionless_sq_jerk": 0.0,
        }
    vel = np.gradient(pos_trace, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)

    v_norm = np.linalg.norm(vel, axis=1)
    a_norm = np.linalg.norm(acc, axis=1)
    j_norm = np.linalg.norm(jerk, axis=1)

    seg_d = np.linalg.norm(np.diff(pos_trace, axis=0), axis=1)
    path_len = float(np.sum(seg_d))
    net_disp = max(0.02, float(np.linalg.norm(pos_trace[-1] - pos_trace[0])))
    T = float((len(pos_trace) - 1) * dt)
    int_j2 = float(np.sum(j_norm**2) * dt)
    # Use path_len so multi-subgoal back-and-forth tasks normalize cleanly
    ref_len = max(path_len, net_disp, 0.02)
    dsj = (T**5 / (ref_len**2)) * int_j2

    return {
        "duration_s": round(T, 4),
        "path_len_m": round(path_len, 4),
        "peak_vel_mps": round(float(np.max(v_norm)), 4),
        "peak_acc_mps2": round(float(np.max(a_norm)), 4),
        "peak_jerk_mps3": round(float(np.max(j_norm)), 2),
        "dimensionless_sq_jerk": round(float(dsj), 2),
    }
