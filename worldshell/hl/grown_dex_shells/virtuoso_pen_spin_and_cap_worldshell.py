"""WorldShell-HL Gen-6: dock before releasing the asymmetric stylus.

Preserve the established capture, spin, and registration motions.
Delay substantial thumb withdrawal until the bore approach.
Use individual tactile contacts to regulate the support transfer.

All distances are meters, angles radians, and forces Newtons.
"""

import math
import numpy as np


WORLD_SHELL_SCRIPT = """
enclose --duration=0.46 --strength=1.00 --timeout=0.55
vis2cli --tag=captured_geometry
spin --angle=2.28 --duration=0.73 --lift=0.054 --timeout=0.84 --on_trap=recage
vis2cli --tag=post_spin
orient --duration=0.36 --clearance=0.044 --timeout=0.45
vis2cli --tag=downward
register --duration=0.36 --clearance=0.023 --timeout=0.45
vis2cli --tag=pre_insert
dock --duration=0.20 --clearance=0.003 --release=0.16 --timeout=0.27
meter_release --duration=0.22 --depth=0.012 --release=0.51 --timeout=0.29 --on_trap=reseal
seat --duration=0.27 --depth=0.032 --release=0.68 --compliance=0.0013 --timeout=0.36
maintain --duration=0.40 --residual=0.006
"""


# Phase-0 actuator ordering.
SX, SY, SZ, PITCH, ROLL = 0, 1, 2, 3, 4
WR2, WR1 = 5, 6
TH5, TH4, TH3, TH2, TH1 = 7, 8, 9, 10, 11
FF4, FF3, FF0 = 12, 13, 14
MF4, MF3, MF0 = 15, 16, 17
RF4, RF3, RF0 = 18, 19, 20
LF5, LF4, LF3, LF0 = 21, 22, 23, 24

PROXIMAL = (FF3, MF3, RF3, LF3)
DISTAL = (FF0, MF0, RF0, LF0)

INITIAL = np.array([
    0., 0., 0., 0., 0.,
    0., 0.,
    -0.25, 0.40, 0., 0.12, 0.,
    0., 0.35, 0.25,
    0., 0.32, 0.20,
    0., 0.35, 0.25,
    0., 0., 0.38, 0.28,
], dtype=np.float64)

HOOK = np.array([
    0., 0., 0., 0., 0.,
    0., 0.015,
    0.10, 0.53, 0.04, 0.27, 0.39,
    0.035, 0.57, 1.48,
    0.010, 0.55, 1.55,
    0.010, 0.57, 1.52,
    0.13, 0.035, 0.61, 1.48,
], dtype=np.float64)

CAGE = np.array([
    0., 0., 0., 0., 0.,
    0., 0.025,
    0.63, 0.42, 0.08, 0.48, 1.02,
    0.045, 1.30, 2.61,
    0.015, 1.32, 2.68,
    0.015, 1.31, 2.66,
    0.28, 0.050, 1.34, 2.61,
], dtype=np.float64)

THUMB_CLEAR = np.array([
    0.20, 0.88, 0.035, 0.17, 0.36
], dtype=np.float64)

PIVOT = np.array([0.329, 0., 0.250], dtype=np.float64)
NOMINAL_RED = np.array([0.278, 0.062, 0.288], dtype=np.float64)
NOMINAL_AXIS = np.array([0.370, -0.929, -0.012], dtype=np.float64)


def _clip(x, lo, hi):
    return max(lo, min(hi, float(x)))


def _smooth(x):
    x = _clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


def _duration(args, default):
    return max(0.01, float(args.get("duration", default)))


def _norm(a):
    return math.sqrt(float(
        a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
    ))


def _unit(a):
    n = _norm(a)
    if n < 1.e-8:
        return None
    return a / n


def _feature(slots, key):
    raw = slots.get(key)
    if raw is None:
        return None

    try:
        a = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None

    if a.size < 3:
        return None

    if not (
        math.isfinite(float(a[0]))
        and math.isfinite(float(a[1]))
        and math.isfinite(float(a[2]))
    ):
        return None

    return a[:3].copy()


def _read_visual(dom):
    slots = dom.get("vis_slots", {})

    gold = _feature(slots, "gold_nib_centroid_xyz")
    tip = _feature(slots, "gold_nib_lowest_tip_xyz")
    red = _feature(slots, "red_tail_centroid_xyz")
    cap = _feature(slots, "green_cap_mouth_xyz")

    axis = None

    if gold is not None and red is not None:
        d = gold - red
        length = _norm(d)

        if 0.105 < length < 0.165:
            axis = d / length

    if axis is None and tip is not None and red is not None:
        d = tip - red
        length = _norm(d)

        if 0.110 < length < 0.175:
            axis = d / length

    return gold, tip, red, cap, axis


def _roll(v, angle):
    c = math.cos(angle)
    s = math.sin(angle)

    return np.array([
        v[0],
        c * v[1] - s * v[2],
        s * v[1] + c * v[2],
    ], dtype=np.float64)


def _pitch(v, angle):
    c = math.cos(angle)
    s = math.sin(angle)

    return np.array([
        c * v[0] + s * v[2],
        v[1],
        -s * v[0] + c * v[2],
    ], dtype=np.float64)


def _world_vector(v, pose):
    return _pitch(_roll(v, pose[ROLL]), pose[PITCH])


def _local_vector(v, pose):
    return _roll(_pitch(v, -pose[PITCH]), -pose[ROLL])


def _world_point(v, pose):
    return PIVOT + pose[:3] + _world_vector(v - PIVOT, pose)


def _local_point(v, pose):
    return PIVOT + _local_vector(v - PIVOT - pose[:3], pose)


def _predict_tip(m, pose):
    return _world_point(m["local_tip"], pose)


def _predict_axis(m, pose):
    return _world_vector(m["local_axis"], pose)


def _initialize(obs, dom):
    m = dom["mem"]

    if "ctrl" in m:
        return m

    m["lo"] = np.asarray(
        obs["ctrl_low"], dtype=np.float64
    ).reshape(-1).copy()

    m["hi"] = np.asarray(
        obs["ctrl_high"], dtype=np.float64
    ).reshape(-1).copy()

    m["ctrl"] = INITIAL.copy()
    m["grip"] = CAGE.copy()

    m["seen"] = False
    m["finger_seen"] = False
    m["recovered"] = False
    m["peak_force"] = 0.

    m["local_red"] = NOMINAL_RED.copy()
    m["local_axis"] = _unit(NOMINAL_AXIS)
    m["length"] = 0.144
    m["extension"] = 0.009

    m["tip_observed"] = False
    m["red_observed"] = False
    m["axis_observed"] = False

    m["captured_tip"] = None
    m["captured_red"] = None
    m["visual_frames"] = 1

    m["release"] = 0.
    m["release_limit"] = 0.78
    m["weak_ticks"] = 0
    m["loss_ticks"] = 0
    m["load_ticks"] = 0
    m["hard_ticks"] = 0
    m["load"] = 0.
    m["resealed"] = False
    m["rim_contact"] = False

    gold, tip, red, cap, axis = _read_visual(dom)

    if cap is not None:
        m["cap"] = cap.copy()
        m["cap_samples"] = [cap.copy()]

    if tip is not None:
        m["initial_tip"] = tip.copy()

    if axis is not None:
        m["initial_axis"] = axis.copy()

    if red is not None and gold is not None:
        length = _norm(gold - red)

        if 0.115 < length < 0.155:
            m["length"] = _clip(length + 0.009, 0.135, 0.157)

    if red is not None and tip is not None:
        length = _norm(tip - red)

        if 0.125 < length < 0.163:
            m["length"] = _clip(length, 0.135, 0.157)

    if gold is not None and tip is not None and axis is not None:
        ext = float(np.dot(tip - gold, axis))

        if 0.004 < ext < 0.016:
            m["extension"] = ext

    m["local_tip"] = (
        m["local_red"] + m["length"] * m["local_axis"]
    )

    return m


def _start(obs, dom, state):
    m = _initialize(obs, dom)

    if "start" not in state:
        state["start"] = m["ctrl"].copy()

    return m, state["start"]


def _emit(m, ctrl, status):
    np.maximum(ctrl, m["lo"], out=ctrl)
    np.minimum(ctrl, m["hi"], out=ctrl)
    m["ctrl"] = ctrl.copy()
    return ctrl, status


def _forces(dom):
    hand = float(dom.get("hand_touch_n", {}).get("rh", 0.))
    palm = float(dom.get("palmar_touch_n", {}).get("rh", 0.))
    fingers = float(dom.get("fingertip_touch_n", {}).get("rh", 0.))

    return max(hand, palm, fingers), palm, fingers


def _monitor(dom, m, state):
    force, palm, fingers = _forces(dom)

    m["peak_force"] = max(m["peak_force"], force)

    if force > 0.035:
        m["seen"] = True
        state["quiet"] = 0
    else:
        state["quiet"] = state.get("quiet", 0) + 1

    if fingers > 0.025:
        m["finger_seen"] = True

    if "AIRBORNE:rh" in dom.get("events", ()):
        state["air_event"] = True

    return force, palm, fingers


def _retain(ctrl, dom, m, extra=0.):
    """Inherited pressure regulation for the captured stylus."""
    force, palm, fingers = _forces(dom)
    squeeze = float(extra)

    if force < 0.055 and m["seen"]:
        squeeze += 0.045
    elif force > 12.:
        squeeze -= 0.065
    elif fingers > 5.:
        squeeze -= 0.035

    squeeze = _clip(squeeze, -0.10, 0.16)

    ctrl[7:] = m["grip"][7:]

    for j in PROXIMAL:
        ctrl[j] += 0.45 * squeeze

    for j in DISTAL:
        ctrl[j] += squeeze

    ctrl[TH1] += 0.55 * squeeze
    ctrl[TH2] += 0.22 * squeeze

    return ctrl


def _transfer_grip(ctrl, dom, m, release):
    """Partial thumb clearance with independent containment authority."""
    release = _clip(release, 0., 0.80)

    ctrl = _retain(ctrl, dom, m, 0.023 * release)

    if release > 0.:
        ctrl[7:12] += release * (
            THUMB_CLEAR - ctrl[7:12]
        )

        # Retain the proximal enclosure as the thumb withdraws.
        ctrl[MF3] += 0.014 * release
        ctrl[RF3] += 0.014 * release
        ctrl[MF0] += 0.030 * release
        ctrl[RF0] += 0.030 * release

        # Avoid opening the index side of the cage simultaneously.
        ctrl[FF3] += 0.012 * release
        ctrl[FF0] += 0.018 * release

    m["release"] = release
    return ctrl


def _update_cap(m, cap):
    if cap is None:
        return

    if "cap" not in m:
        m["cap"] = cap.copy()
        m["cap_samples"] = [cap.copy()]
        return

    if _norm(cap - m["cap"]) > 0.025:
        return

    samples = m["cap_samples"]
    samples.append(cap.copy())

    # Preserve the parent's averaging during the main registration.
    # At the last frame downweight isolated collar outliers.
    n = len(samples)

    if n < 5:
        m["cap"] += (cap - m["cap"]) / float(n)
        return

    avg = np.zeros(3, dtype=np.float64)
    med = np.zeros(3, dtype=np.float64)

    for sample in samples:
        avg += sample

    avg /= float(n)

    for j in range(3):
        values = sorted(float(sample[j]) for sample in samples)
        med[j] = values[n // 2]

    m["cap"] = 0.65 * avg + 0.35 * med


def _valid_local(p):
    if p is None:
        return False

    return (
        0.205 < p[0] < 0.425
        and -0.130 < p[1] < 0.130
        and 0.195 < p[2] < 0.375
    )


def _endpoint_axis(tip, red, length):
    d = tip - red
    n = _norm(d)

    if n < 0.105 or n > 0.177:
        return None

    a = d / n

    if a[1] > -0.40 or abs(n - length) > 0.033:
        return None

    return a


def _store_geometry(m, tip, axis):
    axis = _unit(axis)

    if axis is None:
        return

    m["local_tip"] = tip.copy()
    m["local_axis"] = axis.copy()
    m["local_red"] = tip - m["length"] * axis


def _calibrate(dom, m, pose, stage):
    """Fuse sparse visual landmarks in a persistent grasp frame."""
    gold, tip, red, cap, axis = _read_visual(dom)

    _update_cap(m, cap)
    m["visual_frames"] += 1

    local_red = None
    local_tip = None
    local_axis = None

    if red is not None:
        candidate = _local_point(red, pose)

        if _valid_local(candidate):
            local_red = candidate

    if axis is not None:
        candidate = _unit(_local_vector(axis, pose))

        if candidate is not None and candidate[1] < -0.40:
            local_axis = candidate

    if tip is None and gold is not None:
        direction = axis

        if direction is None:
            direction = _predict_axis(m, pose)

        tip = gold + m["extension"] * direction

    if tip is not None:
        candidate = _local_point(tip, pose)

        if _valid_local(candidate):
            local_tip = candidate

    m["last_visual_stage"] = stage
    m["last_tip_visible"] = local_tip is not None
    m["last_red_visible"] = local_red is not None

    if stage == "capture":
        if local_tip is not None:
            m["captured_tip"] = local_tip.copy()
            m["tip_observed"] = True

        if local_red is not None:
            m["captured_red"] = local_red.copy()
            m["red_observed"] = True

    if local_tip is not None and local_red is not None:
        measured = _endpoint_axis(
            local_tip, local_red, m["length"]
        )

        if measured is not None:
            if local_axis is not None:
                measured = _unit(
                    0.65 * local_axis + 0.35 * measured
                )

            if measured is not None:
                length = _norm(local_tip - local_red)

                if abs(length - m["length"]) < 0.018:
                    m["length"] = (
                        0.75 * m["length"] + 0.25 * length
                    )

                _store_geometry(m, local_tip, measured)

                m["tip_observed"] = True
                m["red_observed"] = True
                m["axis_observed"] = True
                m["last_good_tip"] = local_tip.copy()
                m["last_good_red"] = local_red.copy()
                m["geometry_source"] = "simultaneous_endpoints"

                if axis is not None and "initial_axis" in m:
                    cosine = _clip(
                        np.dot(axis, m["initial_axis"]), -1., 1.
                    )

                    m["observed_axis_change_deg"] = math.degrees(
                        math.acos(cosine)
                    )

                return

    if local_red is not None and local_tip is None:
        anchor = m.get("captured_tip")

        if anchor is None:
            anchor = m.get("last_good_tip")

        if anchor is not None:
            inferred = _endpoint_axis(
                anchor, local_red, m["length"]
            )

            if inferred is not None:
                if m["axis_observed"]:
                    inferred = _unit(
                        0.45 * inferred + 0.55 * m["local_axis"]
                    )

                if inferred is not None:
                    reconstructed = (
                        local_red + m["length"] * inferred
                    )

                    fused = 0.65 * anchor + 0.35 * reconstructed

                    _store_geometry(m, fused, inferred)

                    m["red_observed"] = True
                    m["last_good_red"] = local_red.copy()
                    m["geometry_source"] = "cross_frame_endpoints"
                    return

    if local_tip is not None:
        estimate = m["local_axis"]

        if local_axis is not None:
            estimate = local_axis
            m["axis_observed"] = True

        elif m.get("last_good_red") is not None:
            inferred = _endpoint_axis(
                local_tip, m["last_good_red"], m["length"]
            )

            if inferred is not None:
                estimate = inferred

        if stage == "capture" or not m["tip_observed"]:
            _store_geometry(m, local_tip, estimate)

        else:
            residual = local_tip - m["local_tip"]

            if _norm(residual) >= 0.065:
                m["geometry_source"] = "rejected_tip"
                return

            weight = 0.90 if stage == "pre_insert" else 0.82

            _store_geometry(
                m,
                m["local_tip"] + weight * residual,
                estimate
            )

        m["tip_observed"] = True
        m["last_good_tip"] = local_tip.copy()
        m["geometry_source"] = "gold_anchor"
        return

    if local_red is not None:
        residual = local_red - m["local_red"]
        distance = _norm(residual)

        if not m["red_observed"] and not m["tip_observed"]:
            weight = 1.
        elif distance < 0.010:
            weight = 0.65
        elif distance < 0.025:
            weight = 0.42
        elif distance < 0.043:
            weight = 0.22
        else:
            m["geometry_source"] = "rejected_tail"
            return

        corrected_red = m["local_red"] + weight * residual
        corrected_tip = corrected_red + m["length"] * m["local_axis"]

        _store_geometry(m, corrected_tip, m["local_axis"])

        m["red_observed"] = True
        m["last_good_red"] = local_red.copy()
        m["geometry_source"] = "red_anchor"
        return

    m["geometry_source"] = "rigid_prediction"


def _down_angles(local_axis):
    ax = float(local_axis[0])
    ay = float(local_axis[1])
    az = float(local_axis[2])

    roll = math.atan2(-ay, -az)

    if roll < -1.:
        roll += 2. * math.pi

    rolled = _roll(local_axis, roll)

    pitch = math.atan2(ax, max(0.025, -float(rolled[2])))

    return _clip(roll, 0.85, 2.32), _clip(pitch, -0.56, 0.83)


def _translation_goal(start, delta, max_xy, max_z):
    goal = start.copy()

    dx = float(delta[0])
    dy = float(delta[1])
    dz = float(delta[2])

    distance = math.hypot(dx, dy)

    if distance > max_xy and distance > 1.e-8:
        gain = max_xy / distance
        dx *= gain
        dy *= gain

    goal[SX] += dx
    goal[SY] += dy
    goal[SZ] += _clip(dz, -max_z, max_z)

    return goal


def _target_pose(m, start, attitude, clearance, max_xy, max_z):
    if "cap" not in m:
        return None

    pose = start.copy()
    pose[ROLL] = attitude[ROLL]
    pose[PITCH] = attitude[PITCH]

    desired = m["cap"].copy()
    desired[2] += clearance

    return _translation_goal(
        pose, desired - _predict_tip(m, pose), max_xy, max_z
    )


def _record(m, ctrl, key):
    if "cap" not in m:
        return

    tip = _predict_tip(m, ctrl)
    axis = _predict_axis(m, ctrl)
    residual = tip - m["cap"]

    m[key + "_predicted_xy_m"] = math.hypot(
        float(residual[0]), float(residual[1])
    )

    m[key + "_predicted_depth_m"] = -float(residual[2])
    m[key + "_predicted_axis_z"] = float(axis[2])


def verb_enclose(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Create the established distal hook and opposed cage."""
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.46)
    strength = _clip(args.get("strength", 1.), 0.65, 1.12)

    if "goal" not in vstate:
        goal = CAGE.copy()
        goal[7:] = INITIAL[7:] + strength * (
            CAGE[7:] - INITIAL[7:]
        )

        goal[:5] = start[:5]
        goal[PITCH] = 0.
        goal[ROLL] = 0.

        hook = HOOK.copy()
        hook[:5] = start[:5]

        vstate["hook"] = hook
        vstate["goal"] = goal
        m["grip"] = goal.copy()

    goal = vstate["goal"]
    hook = vstate["hook"]

    force, palm, fingers = _monitor(dom, m, vstate)
    u = t / duration

    if u < 0.39:
        ctrl = start + _smooth(u / 0.39) * (hook - start)

    else:
        ctrl = hook + _smooth(
            (u - 0.39) / 0.54
        ) * (goal - hook)

        thumb = _smooth((u - 0.43) / 0.54)

        ctrl[7:12] = hook[7:12] + thumb * (
            goal[7:12] - hook[7:12]
        )

    if force > 15.:
        for j in DISTAL:
            ctrl[j] -= 0.08

    if t >= duration:
        m["grasp_force"] = force
        m["grasp_confirmed"] = force > 0.025 or m["seen"]
        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_spin(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Roll the enclosed stylus at neutral arm pitch."""
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.73)
    angle = float(args.get("angle", 2.28))
    lift = float(args.get("lift", 0.054))

    force, palm, fingers = _monitor(dom, m, vstate)

    if "goal" not in vstate:
        _calibrate(dom, m, start, "capture")

        goal = start.copy()
        goal[ROLL] += angle
        goal[PITCH] = 0.
        goal[SZ] += lift

        cap = m.get("cap")
        initial_tip = m.get("initial_tip")

        if cap is not None and initial_tip is not None:
            goal[SX] += _clip(
                0.48 * (cap[0] - initial_tip[0]), -0.045, 0.045
            )

            goal[SY] += _clip(
                0.48 * cap[1], -0.055, 0.055
            )

        vstate["goal"] = goal
        m["spin_goal"] = goal.copy()

    goal = vstate["goal"]
    u = t / duration

    rotation = _smooth((u - 0.055) / 0.945)
    rise = _smooth(u / 0.48)
    approach = _smooth((u - 0.12) / 0.88)

    ctrl = start.copy()
    ctrl[ROLL] += rotation * (goal[ROLL] - start[ROLL])
    ctrl[PITCH] = 0.
    ctrl[SZ] += rise * (goal[SZ] - start[SZ])
    ctrl[SX] += approach * (goal[SX] - start[SX])
    ctrl[SY] += approach * (goal[SY] - start[SY])

    ctrl = _retain(
        ctrl, dom, m, 0.025 * math.sin(math.pi * min(u, 1.))
    )

    if (
        vstate.get("air_event", False)
        and vstate.get("quiet", 0) >= 13
        and m["finger_seen"]
        and not m["recovered"]
        and 0.15 < t < duration - 0.10
    ):
        m["interrupted_roll"] = float(ctrl[ROLL])
        return _emit(m, ctrl, "TRAP:SLIP")

    if t >= duration:
        m["spin_end_force"] = force
        m["spin_commanded_deg"] = math.degrees(
            float(ctrl[ROLL] - start[ROLL])
        )
        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_recage(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Restore opposition and complete an interrupted roll."""
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    goal = m.get("spin_goal", start)

    duration = _duration(
        args,
        max(0.20, abs(float(goal[ROLL] - start[ROLL])) / 3.4)
    )

    _monitor(dom, m, vstate)

    a = _smooth(t / duration)
    close = _smooth(t / 0.09)

    ctrl = _retain(start.copy(), dom, m, 0.090 * close)
    ctrl[TH5] += 0.040 * close
    ctrl[TH2] += 0.030 * close
    ctrl[PITCH] = 0.

    ctrl[ROLL] += a * (goal[ROLL] - start[ROLL])
    ctrl[SZ] += a * (goal[SZ] - start[SZ])
    ctrl[SX] += a * (goal[SX] - start[SX])
    ctrl[SY] += a * (goal[SY] - start[SY])

    if t >= duration:
        m["recovered"] = True
        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_orient(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Reconstruct the stylus frame and point the nib downward."""
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.36)
    clearance = float(args.get("clearance", 0.044))

    _monitor(dom, m, vstate)

    if "goal" not in vstate:
        _calibrate(dom, m, start, "post_spin")

        roll, pitch = _down_angles(m["local_axis"])

        attitude = start.copy()

        attitude[ROLL] += _clip(
            roll - start[ROLL], -1.28, 1.28
        )

        attitude[PITCH] += _clip(
            pitch - start[PITCH], -0.70, 0.82
        )

        goal = _target_pose(
            m, start, attitude, clearance, 0.095, 0.075
        )

        if goal is None:
            return _emit(m, start.copy(), "TRAP:NO_COLLAR")

        goal[SX] = start[SX] + 0.78 * (
            goal[SX] - start[SX]
        )

        goal[SY] = start[SY] + 0.78 * (
            goal[SY] - start[SY]
        )

        if goal[SZ] < start[SZ]:
            goal[SZ] = start[SZ] + 0.70 * (
                goal[SZ] - start[SZ]
            )

        vstate["goal"] = goal
        m["post_spin_axis"] = _predict_axis(m, start)

    goal = vstate["goal"]
    u = t / duration

    angular = _smooth(u / 0.87)
    lateral = _smooth((u - 0.025) / 0.935)
    vertical = _smooth((u - 0.10) / 0.90)

    ctrl = start.copy()

    ctrl[ROLL] += angular * (goal[ROLL] - start[ROLL])
    ctrl[PITCH] += angular * (goal[PITCH] - start[PITCH])
    ctrl[SX] += lateral * (goal[SX] - start[SX])
    ctrl[SY] += lateral * (goal[SY] - start[SY])
    ctrl[SZ] += vertical * (goal[SZ] - start[SZ])

    ctrl = _retain(ctrl, dom, m, 0.015)

    if t >= duration:
        _record(m, ctrl, "orient")
        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_register(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Translate the downward nib above the observed green collar."""
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.36)
    clearance = float(args.get("clearance", 0.023))

    _monitor(dom, m, vstate)

    if "goal" not in vstate:
        _calibrate(dom, m, start, "downward")

        if "cap" not in m:
            return _emit(m, start.copy(), "TRAP:NO_COLLAR")

        axis = _predict_axis(m, start)
        attitude = start.copy()

        if float(axis[2]) > -0.992:
            roll, pitch = _down_angles(m["local_axis"])

            attitude[ROLL] += _clip(
                roll - start[ROLL], -0.34, 0.34
            )

            attitude[PITCH] += _clip(
                pitch - start[PITCH], -0.30, 0.30
            )

        goal = _target_pose(
            m, start, attitude, clearance, 0.155, 0.110
        )

        if goal is None:
            return _emit(m, start.copy(), "TRAP:NO_COLLAR")

        delta = goal[:3] - start[:3]

        vstate["goal"] = goal
        vstate["large_xy"] = math.hypot(
            float(delta[0]), float(delta[1])
        ) > 0.023

        m["register_delta"] = delta.copy()

    goal = vstate["goal"]
    u = t / duration

    lateral = _smooth(u / 0.82)
    angular = _smooth(u / 0.72)

    if goal[SZ] < start[SZ] and vstate["large_xy"]:
        vertical = _smooth((u - 0.30) / 0.62)
    else:
        vertical = _smooth(u / 0.91)

    ctrl = start.copy()
    ctrl[SX] += lateral * (goal[SX] - start[SX])
    ctrl[SY] += lateral * (goal[SY] - start[SY])
    ctrl[SZ] += vertical * (goal[SZ] - start[SZ])
    ctrl[ROLL] += angular * (goal[ROLL] - start[ROLL])
    ctrl[PITCH] += angular * (goal[PITCH] - start[PITCH])

    ctrl = _retain(ctrl, dom, m)

    if t >= duration:
        _record(m, ctrl, "register")
        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


# ------------------------------------------------------------------
# Support-transfer sensing.
# ------------------------------------------------------------------

def _wrist(obs):
    raw = obs.get("wrist_force")

    if isinstance(raw, dict):
        raw = raw.get("rh")

    if raw is None:
        return None

    try:
        a = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None

    if a.size < 3:
        return None

    if not (
        math.isfinite(float(a[0]))
        and math.isfinite(float(a[1]))
        and math.isfinite(float(a[2]))
    ):
        return None

    return a[:3]


def _pads(obs):
    touch = obs.get("touch", {})

    th = max(0., float(touch.get("rh_th_tip", 0.)))
    ff = max(0., float(touch.get("rh_ff_dorsal", 0.)))
    rf = max(0., float(touch.get("rh_rf_tip", 0.)))
    mf = max(0., float(touch.get("rh_mf_tip", 0.)))
    lf = max(0., float(touch.get("rh_lf_tip", 0.)))
    ld = max(0., float(touch.get("rh_lf_dorsal", 0.)))

    return th, ff, rf + mf, lf, ld


def _reference(obs, dom, m):
    pads = _pads(obs)
    wrist = _wrist(obs)
    force, palm, fingers = _forces(dom)

    m["base_pads"] = pads
    m["base_force"] = force

    if wrist is not None:
        m["base_wrist"] = wrist.copy()

    m["load"] = 0.
    m["load_ticks"] = 0
    m["hard_ticks"] = 0
    m["weak_ticks"] = 0
    m["loss_ticks"] = 0
    m["peak_entry_load"] = 0.


def _sense(obs, dom, m):
    """Detect changes relative to the pre-release grasp.

    Wrist-vector disturbance is used only at near-constant attitude.
    Tactile loss is evaluated separately from positive loading.
    """
    if "base_pads" not in m:
        _reference(obs, dom, m)

    th, ff, support, lf, ld = _pads(obs)
    th0, ff0, support0, lf0, ld0 = m["base_pads"]

    wrist = _wrist(obs)
    baseline = m.get("base_wrist")

    wrist_delta = 0.

    if wrist is not None and baseline is not None:
        dx = float(wrist[0] - baseline[0])
        dy = float(wrist[1] - baseline[1])
        dz = float(wrist[2] - baseline[2])
        wrist_delta = math.sqrt(dx * dx + dy * dy + dz * dz)

    force, palm, fingers = _forces(dom)

    positive_force = max(0., force - m["base_force"])
    pair_rise = max(0., th - th0) + max(0., ff - ff0)

    raw = max(
        wrist_delta,
        0.58 * positive_force,
        0.65 * pair_rise
    )

    load = 0.68 * m["load"] + 0.32 * raw
    m["load"] = load
    m["peak_entry_load"] = max(m["peak_entry_load"], load)

    if load > 3.5:
        m["load_ticks"] += 1
    else:
        m["load_ticks"] = max(0, m["load_ticks"] - 1)

    if load > 11.5 or positive_force > 18.:
        m["hard_ticks"] += 1
    else:
        m["hard_ticks"] = max(0, m["hard_ticks"] - 1)

    if m["load_ticks"] >= 3:
        m["rim_contact"] = True

    thumb_low = (
        th0 > 1.0 and th < max(0.65, 0.22 * th0)
    )

    index_lost = (
        ff0 > 0.35 and ff < max(0.08, 0.12 * ff0)
    )

    little_lost = (
        lf0 > 0.12 and lf < max(0.035, 0.12 * lf0)
    )

    support_low = (
        support0 > 1. and support < max(0.45, 0.42 * support0)
    )

    support_critical = (
        support0 > 1. and support < max(0.25, 0.20 * support0)
    )

    # The parent's failure retained a substantial ring-tip force.
    # Do not let that force mask simultaneous opposed-contact losses.
    opposed_loss = thumb_low and (index_lost or little_lost)
    multi_loss = index_lost and little_lost and th0 > 1.0

    weak = support_low or opposed_loss or multi_loss

    if weak:
        m["weak_ticks"] += 1
    else:
        m["weak_ticks"] = max(0, m["weak_ticks"] - 1)

    severe = (
        (opposed_loss and support_critical)
        or (support_critical and index_lost)
        or (
            "AIRBORNE:rh" in dom.get("events", ())
            and force < 0.10
        )
    )

    if severe:
        m["loss_ticks"] += 1
    else:
        m["loss_ticks"] = max(0, m["loss_ticks"] - 1)

    m["thumb_low"] = thumb_low
    m["index_lost"] = index_lost
    m["little_lost"] = little_lost
    m["support_low"] = support_low
    m["opposed_loss"] = opposed_loss
    m["support_force"] = support
    m["thumb_force"] = th
    m["index_force"] = ff

    return load


def _meter(m, requested, depth, dt, max_rate=1.8):
    """Rate-limit withdrawal and progressively relax the support gate.

    Depth is a grasp-frame command estimate, not measured insertion.
    The gate never substitutes depth for tactile information.
    """
    prev = float(m["release"])
    limit = float(m["release_limit"])

    # Keep the thumb substantially opposed above the collar.
    phase = _smooth((depth + 0.004) / 0.022)
    geometric_limit = 0.20 + 0.53 * phase

    if m["weak_ticks"] >= 2:
        if depth < 0.006:
            limit = min(limit, max(0.12, prev - 0.045))

        elif depth < 0.015:
            limit = min(limit, max(0.22, prev - 0.020))

        elif m["support_low"]:
            limit = min(limit, max(0.25, prev - 0.025))

        else:
            # Allow gradual transfer once deep enough to be guided.
            limit = min(limit, max(0.43, prev + 0.012))

    elif m["weak_ticks"] == 0:
        limit = min(0.76, limit + 0.009)

    if m["loss_ticks"] >= 2:
        limit = min(limit, max(0.10, prev - 0.065))

    if m["resealed"]:
        limit = min(limit, 0.48)

    # Under persistent load ease thumb interference, provided
    # the remaining fingers have not simultaneously lost support.
    if (
        m["load_ticks"] >= 3
        and not m["support_low"]
        and depth > 0.003
        and not m["opposed_loss"]
    ):
        geometric_limit = min(0.78, geometric_limit + 0.08)

    limit = _clip(limit, 0.08, 0.78)
    m["release_limit"] = limit

    target = min(float(requested), geometric_limit, limit)

    return prev + _clip(
        target - prev, -3.6 * dt, max_rate * dt
    )


def _axial_step(previous, requested, load, hard_ticks, dt, vmax):
    """Bound axial speed without latching a transient collision."""
    speed = float(vmax)

    if load > 4.0:
        speed = min(speed, 0.115)

    if load > 6.5:
        speed = min(speed, 0.080)

    if load > 9.0:
        speed = min(speed, 0.045)

    if load > 11.5:
        speed = min(speed, 0.016)

    if hard_ticks >= 4:
        speed = 0.

    if hard_ticks >= 6 and load > 13.:
        return previous + 0.018 * dt

    return previous + _clip(
        requested - previous, -speed * dt, 0.045 * dt
    )


def verb_dock(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Approach the collar before withdrawing major thumb support.

    --clearance  final predicted tip height above the collar
    --release    maximum initial thumb-clearance fraction
    --duration   registration and approach interval
    """
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.20)
    clearance = _clip(args.get("clearance", 0.003), 0., 0.012)
    release_goal = _clip(args.get("release", 0.16), 0., 0.28)
    dt = _clip(obs.get("dt", 0.01), 0.001, 0.025)

    _monitor(dom, m, vstate)

    if "goal" not in vstate:
        previous_tip = _predict_tip(m, start)

        _calibrate(dom, m, start, "pre_insert")

        if "cap" not in m:
            return _emit(m, start.copy(), "TRAP:NO_COLLAR")

        tip = _predict_tip(m, start)
        axis = _predict_axis(m, start)

        attitude = start.copy()

        if float(axis[2]) > -0.975:
            roll, pitch = _down_angles(m["local_axis"])

            attitude[ROLL] += _clip(
                roll - start[ROLL], -0.19, 0.19
            )

            attitude[PITCH] += _clip(
                pitch - start[PITCH], -0.16, 0.16
            )

        goal = _target_pose(
            m, start, attitude, clearance, 0.035, 0.035
        )

        if goal is None:
            return _emit(m, start.copy(), "TRAP:NO_COLLAR")

        predicted = _predict_tip(m, goal)

        # Absolute arm-slide coordinate of estimated zero penetration.
        m["mouth_z"] = float(
            goal[SZ] + m["cap"][2] - predicted[2]
        )

        m["registered_xy"] = goal[:2].copy()
        m["registered_attitude"] = goal[3:5].copy()
        m["preinsert_tip"] = tip.copy()
        m["preinsert_axis"] = axis.copy()
        m["preinsert_innovation"] = tip - previous_tip

        vstate["goal"] = goal
        vstate["z"] = float(start[SZ])

        _reference(obs, dom, m)

    goal = vstate["goal"]
    u = _clip(t / duration, 0., 1.)

    load = _sense(obs, dom, m)

    lateral = _smooth(u / 0.62)
    angular = _smooth(u / 0.60)
    axial = _smooth((u - 0.14) / 0.81)

    ctrl = start.copy()

    ctrl[SX] += lateral * (goal[SX] - start[SX])
    ctrl[SY] += lateral * (goal[SY] - start[SY])
    ctrl[ROLL] += angular * (goal[ROLL] - start[ROLL])
    ctrl[PITCH] += angular * (goal[PITCH] - start[PITCH])

    requested_z = float(
        start[SZ] + axial * (goal[SZ] - start[SZ])
    )

    z = _axial_step(
        vstate["z"], requested_z, load,
        m["hard_ticks"], dt, 0.210
    )

    z = min(float(start[SZ]) + 0.002, z)
    ctrl[SZ] = z
    vstate["z"] = z

    depth = m["mouth_z"] - z

    requested_release = release_goal * _smooth(
        (u - 0.34) / 0.59
    )

    release = _meter(
        m, requested_release, depth, dt, max_rate=1.60
    )

    ctrl = _transfer_grip(ctrl, dom, m, release)

    aligned = (
        abs(z - float(goal[SZ])) < 0.00055
        and lateral > 0.995
    )

    loaded = (
        t >= 0.14
        and m["load_ticks"] >= 3
        and load > 5.
    )

    if (u >= 0.92 and aligned) or loaded or t >= duration:
        m["dock_end_depth_cmd"] = depth
        m["dock_end_release"] = release
        m["dock_end_load"] = load
        m["dock_transition"] = (
            "CONTACT_HANDOFF" if loaded else "DOCK_HANDOFF"
        )

        _record(m, ctrl, "dock")

        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_meter_release(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Transfer opposition gradually while approaching shallow entry.

    --depth     nominal shallow penetration command
    --release   maximum thumb withdrawal during transfer
    --duration  transfer interval
    """
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.22)
    depth_goal = _clip(args.get("depth", 0.012), 0.004, 0.019)
    release_goal = _clip(args.get("release", 0.51), 0.20, 0.72)
    dt = _clip(obs.get("dt", 0.01), 0.001, 0.025)

    _monitor(dom, m, vstate)

    if "target_z" not in vstate:
        if "mouth_z" not in m:
            return _emit(m, start.copy(), "TRAP:NO_REGISTRATION")

        target_z = _clip(
            m["mouth_z"] - depth_goal,
            max(float(m["lo"][SZ]), float(start[SZ]) - 0.033),
            float(start[SZ])
        )

        vstate["target_z"] = target_z
        vstate["z"] = float(start[SZ])
        vstate["release0"] = float(m["release"])
        vstate["contact_ticks"] = 0

    load = _sense(obs, dom, m)
    u = _clip(t / duration, 0., 1.)

    ctrl = start.copy()

    center = m.get("registered_xy", start[:2])
    ctrl[SX] = center[0]
    ctrl[SY] = center[1]

    requested_z = float(
        start[SZ] + _smooth(u / 0.89) * (
            vstate["target_z"] - start[SZ]
        )
    )

    previous_z = vstate["z"]

    z = _axial_step(
        previous_z, requested_z, load,
        m["hard_ticks"], dt, 0.152
    )

    z = min(float(start[SZ]) + 0.0015, z)
    ctrl[SZ] = z
    vstate["z"] = z

    depth = m["mouth_z"] - z

    # Axial movement leads thumb withdrawal.
    release_progress = _smooth((u - 0.12) / 0.83)

    requested_release = (
        vstate["release0"]
        + release_progress * (release_goal - vstate["release0"])
    )

    release = _meter(
        m, requested_release, depth, dt, max_rate=1.95
    )

    ctrl = _transfer_grip(ctrl, dom, m, release)

    if load > 4.5 and m["load_ticks"] >= 3:
        vstate["contact_ticks"] += 1
    else:
        vstate["contact_ticks"] = 0

    # Only a severe loss of primary support triggers interruption.
    # A thumb pad unloading alone may be intentional.
    if (
        m["loss_ticks"] >= 3
        and not m["resealed"]
        and depth < 0.010
        and t > 0.045
    ):
        m["interrupted_depth_cmd"] = depth
        m["interrupted_release"] = release
        return _emit(m, ctrl, "TRAP:SUPPORT_LOSS")

    shallow_command = (
        depth >= depth_goal - 0.0006
        and t >= 0.16
    )

    load_handoff = (
        vstate["contact_ticks"] >= 4
        and t >= 0.13
    )

    if shallow_command or load_handoff or t >= duration:
        m["transfer_end_depth_cmd"] = depth
        m["transfer_end_release"] = release
        m["transfer_end_load"] = load

        if load_handoff:
            m["transfer_transition"] = "LOADED_SEAT"
        elif shallow_command:
            m["transfer_transition"] = "SHALLOW_COMMAND"
        else:
            m["transfer_transition"] = "TIMED_SEAT"

        _record(m, ctrl, "transfer")

        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_reseal(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Briefly restore opposition without undoing lateral alignment."""
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.09)

    _monitor(dom, m, vstate)

    if "release0" not in vstate:
        vstate["release0"] = float(m["release"])

    load = _sense(obs, dom, m)

    u = _smooth(t / duration)
    ctrl = start.copy()

    release0 = vstate["release0"]
    release = release0 + u * (
        max(0.08, release0 - 0.18) - release0
    )

    ctrl = _transfer_grip(ctrl, dom, m, release)

    ctrl[MF0] += 0.035 * u
    ctrl[RF0] += 0.035 * u
    ctrl[TH1] += 0.045 * u

    if load > 9.:
        ctrl[SZ] += 0.0012 * u

    if t >= duration:
        m["resealed"] = True
        m["release_limit"] = max(0.22, release + 0.12)
        m["loss_ticks"] = 0
        m["weak_ticks"] = 0

        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_seat(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Advance the registered nib while metering remaining opposition.

    --depth       nominal final axial command
    --release     terminal clearance fraction
    --compliance  maximum lateral rim-search radius
    --duration    loaded seating interval
    """
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.27)
    depth_goal = _clip(args.get("depth", 0.032), 0.018, 0.038)
    release_goal = _clip(args.get("release", 0.68), 0.30, 0.78)
    compliance = _clip(args.get("compliance", 0.0013), 0., 0.0025)
    dt = _clip(obs.get("dt", 0.01), 0.001, 0.025)

    _monitor(dom, m, vstate)

    if "target_z" not in vstate:
        if "mouth_z" not in m:
            return _emit(m, start.copy(), "TRAP:NO_REGISTRATION")

        target_z = _clip(
            m["mouth_z"] - depth_goal,
            max(float(m["lo"][SZ]), float(start[SZ]) - 0.039),
            float(start[SZ])
        )

        vstate["target_z"] = target_z
        vstate["z"] = float(start[SZ])
        vstate["release0"] = float(m["release"])
        vstate["center"] = m.get(
            "registered_xy", start[:2]
        ).copy()

        vstate["contact_time"] = None
        vstate["stable_ticks"] = 0
        vstate["overload_ticks"] = 0

        m["seat_target_z"] = target_z
        m["seat_requested_depth_m"] = depth_goal

    load = _sense(obs, dom, m)
    u = _clip(t / duration, 0., 1.)

    previous_z = vstate["z"]
    target_z = vstate["target_z"]

    if (
        vstate["contact_time"] is None
        and m["load_ticks"] >= 3
        and load > 3.6
    ):
        vstate["contact_time"] = t
        m["seat_contact_depth_cmd"] = m["mouth_z"] - previous_z

    if load > 11.5:
        vstate["overload_ticks"] += 1
    else:
        vstate["overload_ticks"] = max(
            0, vstate["overload_ticks"] - 1
        )

    requested_z = float(
        start[SZ] + _smooth(u / 0.87) * (
            target_z - start[SZ]
        )
    )

    z = _axial_step(
        previous_z, requested_z, load,
        m["hard_ticks"], dt, 0.165
    )

    # Never undo the complete shallow approach under load.
    z = min(float(start[SZ]) + 0.0020, z)

    ctrl = start.copy()
    center = vstate["center"]

    ctrl[SX] = center[0]
    ctrl[SY] = center[1]
    ctrl[SZ] = z

    vstate["z"] = z
    depth = m["mouth_z"] - z

    contact_time = vstate["contact_time"]

    if contact_time is not None and depth < 0.023:
        elapsed = max(0., t - contact_time)
        rise = _smooth(elapsed / 0.040)
        decay = 1. - _smooth((u - 0.67) / 0.27)
        gain = _clip((load - 3.2) / 3.8, 0., 1.)

        radius = compliance * rise * decay * gain

        if m["support_low"]:
            radius *= 0.35

        phase = 2. * math.pi * elapsed / 0.175

        ctrl[SX] += radius * math.cos(phase)
        ctrl[SY] += radius * math.sin(phase)

        m["seat_compliance_radius_m"] = radius

    release0 = vstate["release0"]
    requested_release = release0 + _smooth(
        (u - 0.03) / 0.80
    ) * (release_goal - release0)

    if m["load_ticks"] >= 3 and not m["support_low"]:
        requested_release = min(
            0.75, requested_release + 0.035
        )

    release = _meter(
        m, requested_release, depth, dt, max_rate=1.65
    )

    ctrl = _transfer_grip(ctrl, dom, m, release)

    if (
        abs(z - target_z) < 0.00055
        and load < 8.
        and m["loss_ticks"] == 0
    ):
        vstate["stable_ticks"] += 1
    else:
        vstate["stable_ticks"] = 0

    settled_command = (
        u >= 0.92 and vstate["stable_ticks"] >= 3
    )

    if settled_command or t >= duration:
        ctrl[SX] = center[0]
        ctrl[SY] = center[1]

        m["seat_end_load"] = load
        m["seat_end_release"] = release
        m["seat_end_depth_cmd"] = depth
        m["seat_command_reached"] = abs(z - target_z) < 0.0007

        if m["hard_ticks"] >= 4:
            m["seat_transition"] = "OVERLOAD_HOLD"
        elif settled_command:
            m["seat_transition"] = "SETTLED_COMMAND"
        else:
            m["seat_transition"] = "RESIDUAL_HOLD"

        _record(m, ctrl, "seat")

        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


def verb_maintain(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Maintain the transferred grasp and finish unloaded residual travel.

    --residual  maximum additional arm-slide motion during the hold
    --duration  terminal holding interval
    """
    m, start = _start(obs, dom, vstate)

    t = float(dom["cmd_elapsed_s"])
    duration = _duration(args, 0.40)
    residual = _clip(args.get("residual", 0.006), 0., 0.009)
    dt = _clip(obs.get("dt", 0.01), 0.001, 0.025)

    _monitor(dom, m, vstate)

    if "z" not in vstate:
        vstate["z"] = float(start[SZ])
        vstate["target_z"] = max(
            float(m.get("seat_target_z", start[SZ])),
            float(start[SZ]) - residual
        )
        vstate["release0"] = float(m["release"])
        vstate["stable_ticks"] = 0
        vstate["overload_ticks"] = 0

    load = _sense(obs, dom, m)
    ctrl = start.copy()

    z = vstate["z"]

    if (
        load < 5.0
        and m["loss_ticks"] == 0
        and not m["support_low"]
    ):
        vstate["stable_ticks"] += 1
    else:
        vstate["stable_ticks"] = 0

    if load > 12.:
        vstate["overload_ticks"] += 1
    else:
        vstate["overload_ticks"] = 0

    if (
        vstate["stable_ticks"] >= 3
        and t < 0.22
        and z > vstate["target_z"]
    ):
        z = max(
            vstate["target_z"],
            z - 0.038 * dt
        )

    if vstate["overload_ticks"] >= 4:
        z = min(
            float(start[SZ]) + 0.0018,
            z + 0.012 * dt
        )

    ctrl[SZ] = z
    vstate["z"] = z

    center = m.get("registered_xy")

    if center is not None:
        ctrl[SX] = center[0]
        ctrl[SY] = center[1]

    # Do not replay the release trajectory or snap back to CAGE.
    release = float(m["release"])

    if m["loss_ticks"] >= 2:
        release = max(0.10, release - 0.022)

    elif (
        m["support_low"]
        and m["weak_ticks"] >= 3
        and m.get("mouth_z", z) - z < 0.014
    ):
        release = max(0.16, release - 0.012)

    elif (
        load > 5.
        and load < 10.
        and not m["support_low"]
        and not m["opposed_loss"]
    ):
        release = min(
            vstate["release0"] + 0.035,
            release + 0.004
        )

    ctrl = _transfer_grip(ctrl, dom, m, release)

    m["hold_load"] = load
    m["hold_release"] = release

    if "mouth_z" in m:
        m["hold_depth_cmd"] = m["mouth_z"] - z

    if t >= duration:
        _record(m, ctrl, "final")
        return _emit(m, ctrl, "EXIT_OK")

    return _emit(m, ctrl, "RUNNING")


CLI_VERBS = {
    "enclose": verb_enclose,
    "spin": verb_spin,
    "recage": verb_recage,
    "orient": verb_orient,
    "register": verb_register,
    "dock": verb_dock,
    "meter_release": verb_meter_release,
    "reseal": verb_reseal,
    "seat": verb_seat,
    "maintain": verb_maintain,
}