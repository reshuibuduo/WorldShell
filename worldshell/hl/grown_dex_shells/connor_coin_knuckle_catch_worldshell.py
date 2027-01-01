#!/usr/bin/env python3
"""WorldShell-HL: dorsal coin sweep, ballistic launch, inversion and catch.

Generation 1. Uses only proprioception, tactile feedback and sparse RGB-D
World-DOM observations. All distances are metres and times are seconds.
"""

import math
import numpy as np


WORLD_SHELL_SCRIPT = """
settle --duration=0.10
sweep --distance=0.060 --duration=0.38 --stroke=0.041 --stroke_time=0.055 --pause=0.135
vis2cli --tag=prelaunch
pop --speed=1.82 --rise=0.215 --ramp=0.095 --withdraw=0.095
invert --duration=0.175 --depth=-0.038
intercept --duration=0.48 --lead=0.045 --depth=-0.025 --on_trap=recapture
retain --duration=1.30 --curl=0.58 --on_trap=recapture
"""


# Phase-0 actuator map.
SX = 0
SY = 1
SZ = 2
PITCH = 3
ROLL = 4
WRJ2 = 5
WRJ1 = 6
THJ5 = 7
THJ4 = 8
THJ3 = 9
THJ2 = 10
THJ1 = 11

ABDUCT = (12, 15, 18, 22)
KNUCKLE = (13, 16, 19, 23)
DISTAL = (14, 17, 20, 24)
LFJ5 = 21

PI = math.pi
G = 9.81
PALM_X = 0.295
CATCH_X = 0.314


def _clip(x, lo, hi):
    return min(hi, max(lo, x))


def _smooth(x):
    x = _clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _arg(args, key, default):
    return float(args.get(key, default))


def _time(dom):
    return float(dom["cmd_elapsed_s"])


def _force(dom, name):
    return float(dom.get(name, {}).get("rh", 0.0))


def _dorsal(dom):
    return _force(dom, "dorsal_touch_n")


def _palmar(dom):
    return _force(dom, "palmar_touch_n")


def _hand(dom):
    return _force(dom, "hand_touch_n")


def _coin(dom):
    xyz = dom.get("vis_slots", {}).get("coin_xyz")
    if xyz is None or len(xyz) < 3:
        return None

    x = float(xyz[0])
    y = float(xyz[1])
    z = float(xyz[2])

    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None

    if z < -0.02 or z > 1.50:
        return None

    return (x, y, z)


def _init(obs, dom):
    m = dom["mem"]

    if "neutral" not in m:
        n = len(obs["actuator_names"])
        u = np.zeros(n, dtype=np.float64)
        u[ROLL] = PI

        m["neutral"] = u
        m["last_ctrl"] = u.copy()
        m["low"] = np.asarray(obs["ctrl_low"], dtype=np.float64)
        m["high"] = np.asarray(obs["ctrl_high"], dtype=np.float64)

        m["coin0"] = _coin(dom)
        m["samples"] = []
        m["flight_refreshes"] = 0
        m["air_start"] = None
        m["caught"] = False
        m["catch_xy"] = (0.060, 0.0)
        m["launch_y"] = 0.0
        m["launch_x"] = 0.0

        # Cache the actuator mapping for subsequent stages.
        m["actuator_index"] = {
            str(name): i for i, name in enumerate(obs["actuator_names"])
        }

    return m


def _output(obs, dom, u, status="RUNNING"):
    m = dom["mem"]
    np.clip(u, m["low"], m["high"], out=u)
    m["last_ctrl"] = u.copy()
    return u, status


def _flat(m, x, y, z, roll):
    u = m["neutral"].copy()
    u[SX] = x
    u[SY] = y
    u[SZ] = z
    u[PITCH] = 0.0
    u[ROLL] = roll
    u[WRJ2] = 0.0
    u[WRJ1] = 0.0
    return u


def _cup(u, amount):
    """Positive finger flexion cups the hand after inversion."""
    a = _clip(amount, 0.0, 1.0)

    # Slightly stronger flexion along the outer edges.
    u[13] = 0.39 * a
    u[16] = 0.29 * a
    u[19] = 0.32 * a
    u[23] = 0.45 * a

    u[14] = 0.66 * a
    u[17] = 0.54 * a
    u[20] = 0.60 * a
    u[24] = 0.77 * a

    u[12] = 0.035 * a
    u[15] = 0.012 * a
    u[18] = 0.012 * a
    u[22] = 0.040 * a
    u[LFJ5] = 0.17 * a

    u[THJ5] = 0.24 * a
    u[THJ4] = 0.42 * a
    u[THJ3] = 0.025 * a
    u[THJ2] = 0.15 * a
    u[THJ1] = 0.36 * a

    return u


def _roll_position(obs):
    q = obs["joint_pos"]
    if len(q) > ROLL:
        return float(q[ROLL])
    return PI


def _vertical_velocity(obs):
    v = obs["joint_vel"]
    if len(v) > SZ:
        return float(v[SZ])
    return 0.0


def _vertical_position(obs):
    q = obs["joint_pos"]
    if len(q) > SZ:
        return float(q[SZ])
    return 0.0


def _record_visual(obs, dom):
    """Consume a requested visual observation on the following tick."""
    m = dom["mem"]
    if not m.get("pending_visual", False):
        return

    m["pending_visual"] = False
    xyz = _coin(dom)
    if xyz is None:
        return

    ts = float(m.get("visual_request_time", obs["t_s"]))
    samples = m["samples"]

    if samples and ts <= samples[-1][0] + 0.005:
        return

    if samples:
        prev = samples[-1]
        dt = ts - prev[0]

        # Reject impossible RGB-D jumps instead of chasing an outlier.
        if dt > 0.0:
            dx = xyz[0] - prev[1]
            dy = xyz[1] - prev[2]
            if dx * dx + dy * dy > (0.045 + 2.5 * dt) ** 2:
                return

    samples.append((ts, xyz[0], xyz[1], xyz[2]))


def _request_visual(obs, dom):
    m = dom["mem"]
    if m.get("pending_visual", False):
        return False

    # Initial frame + prelaunch frame + three flight frames = five.
    if m["flight_refreshes"] >= 3:
        return False

    m["flight_refreshes"] += 1
    m["pending_visual"] = True
    m["visual_request_time"] = float(obs["t_s"])
    return True


def _flight_age(obs, m):
    air = m.get("air_start")
    if air is None:
        return 0.0
    return max(0.0, float(obs["t_s"]) - float(air))


def _estimate_target(obs, dom, depth, lead):
    """Fit a gravity-constrained trajectory to recent visual samples."""
    m = dom["mem"]
    samples = m["samples"]
    now = float(obs["t_s"])

    if not samples:
        return m["catch_xy"], 0.18

    last = samples[-1]
    ts, x, y, z = last

    vx = 0.0
    vy = 0.0
    vz = max(0.0, float(m.get("release_vz", 1.60)))
    vz -= G * max(0.0, ts - float(m.get("air_start", ts)))

    if len(samples) >= 2:
        first = samples[0]
        dt = ts - first[0]

        if dt >= 0.035:
            vx = (x - first[1]) / dt
            vy = (y - first[2]) / dt
            vz = (z - first[3]) / dt - 0.5 * G * dt

            vx = _clip(vx, -0.85, 0.85)
            vy = _clip(vy, -0.85, 0.85)
            vz = _clip(vz, -3.5, 3.5)

    # Approximate receiving surface height from the measured palm site.
    plane_z = 0.254 + depth
    discr = vz * vz + 2.0 * G * (z - plane_z)

    if discr > 0.0:
        crossing = (vz + math.sqrt(discr)) / G
    else:
        crossing = 0.0

    crossing = _clip(crossing, 0.0, 0.55)
    remaining = max(0.0, crossing - (now - ts))

    # Predict in world coordinates, then convert to arm translations.
    projection = _clip(crossing + 0.15 * lead, 0.0, 0.45)

    target_x = x + vx * projection - CATCH_X
    target_y = y + vy * projection

    target_x = _clip(target_x, -0.17, 0.20)
    target_y = _clip(target_y, -0.20, 0.20)

    if len(samples) == 1:
        old_x, old_y = m["catch_xy"]
        target_x = 0.70 * target_x + 0.30 * old_x
        target_y = 0.70 * target_y + 0.30 * old_y

    m["catch_xy"] = (target_x, target_y)
    m["estimated_crossing"] = remaining

    return (target_x, target_y), remaining


def _approach(current, target, step):
    return current + _clip(target - current, -step, step)


def _air_edge(obs, dom, m):
    """Confirm separation through the tactile bus, not object state."""
    if _hand(dom) < 0.012:
        m["air_ticks"] = m.get("air_ticks", 0) + 1
    else:
        m["air_ticks"] = 0

    edge = "AIRBORNE:rh" in dom.get("events", ())

    if m.get("air_start") is None:
        if edge or m["air_ticks"] >= 2:
            m["air_start"] = float(obs["t_s"])
            m["release_vz"] = max(
                0.8, float(m.get("peak_vz", _vertical_velocity(obs)))
            )
            return True

    return m.get("air_start") is not None


def settle(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
    """Establish the horizontal dorsal support and contact baseline."""
    m = _init(obs, dom)
    t = _time(dom)
    duration = _arg(args, "duration", 0.10)

    u = _flat(m, 0.0, 0.0, 0.0, PI)

    if _dorsal(dom) > 0.025:
        vstate["stable"] = vstate.get("stable", 0) + 1
        m["support_force"] = _dorsal(dom)
    else:
        vstate["stable"] = 0

    if t >= duration and vstate["stable"] >= 3:
        return _output(obs, dom, u, "EXIT_OK")

    if t >= duration + 0.12:
        return _output(obs, dom, u, "EXIT_OK")

    return _output(obs, dom, u)


def sweep(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
    """Transport the coin laterally, then slide the knuckles underneath it."""
    m = _init(obs, dom)
    t = _time(dom)

    distance = _arg(args, "distance", 0.060)
    duration = _arg(args, "duration", 0.38)
    stroke = _arg(args, "stroke", 0.041)
    stroke_time = _arg(args, "stroke_time", 0.055)
    pause = _arg(args, "pause", 0.135)

    if "direction" not in vstate:
        xyz = m.get("coin0")
        start_y = xyz[1] if xyz is not None else 0.018

        # Start on the index/middle side; counterstroke should shift
        # support toward the ring/little side of the dorsal platform.
        vstate["direction"] = -1.0 if start_y >= 0.0 else 1.0
        vstate["initial_dorsal"] = _dorsal(dom)

    direction = vstate["direction"]

    if t < duration:
        # Low-acceleration carry keeps static friction available.
        p = t / max(duration, 0.01)
        y = direction * distance * _smooth(p)
    else:
        # Higher-acceleration counterstroke encourages relative sliding.
        p = (t - duration) / max(stroke_time, 0.01)
        y = direction * (distance - stroke * _smooth(p))

    u = _flat(m, 0.0, y, 0.0, PI)

    touch = obs.get("touch", {})
    ring_support = (
        float(touch.get("rh_rf_dorsal", 0.0))
        + float(touch.get("rh_lf_dorsal", 0.0))
    )
    index_support = (
        float(touch.get("rh_ff_dorsal", 0.0))
        + float(touch.get("rh_mf_dorsal", 0.0))
    )

    if direction < 0.0:
        if ring_support > 0.035:
            m["support_transfer"] = True
    elif index_support > 0.035:
        m["support_transfer"] = True

    m["launch_y"] = y
    m["launch_x"] = 0.0

    if t >= duration + stroke_time:
        if _dorsal(dom) > 0.025:
            vstate["settled_ticks"] = vstate.get("settled_ticks", 0) + 1
        else:
            vstate["settled_ticks"] = 0

        if (
            t >= duration + stroke_time + pause
            and vstate["settled_ticks"] >= 3
        ):
            return _output(obs, dom, u, "EXIT_OK")

        # Avoid waiting indefinitely on a weak or uninstrumented pad.
        if t >= duration + stroke_time + pause + 0.055:
            return _output(obs, dom, u, "EXIT_OK")

    return _output(obs, dom, u)


def pop(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
    """Accelerate the support upward and withdraw it at release velocity."""
    m = _init(obs, dom)
    t = _time(dom)

    speed = _arg(args, "speed", 1.82)
    rise = _arg(args, "rise", 0.215)
    ramp = _arg(args, "ramp", 0.095)
    withdraw = _arg(args, "withdraw", 0.095)

    if "phase" not in vstate:
        vstate["phase"] = "drive"
        vstate["z0"] = _vertical_position(obs)
        vstate["contact_seen"] = _dorsal(dom) > 0.02

        m["air_ticks"] = 0
        m["air_start"] = None
        m["peak_vz"] = 0.0
        m["samples"] = []
        m["pending_visual"] = False

        xyz = _coin(dom)
        if xyz is not None:
            m["prelaunch_xyz"] = xyz
            m["catch_xy"] = (
                _clip(xyz[0] - CATCH_X, -0.14, 0.18),
                _clip(xyz[1], -0.18, 0.18),
            )
        else:
            m["catch_xy"] = (0.050, m["launch_y"])

    vz = _vertical_velocity(obs)
    z = _vertical_position(obs)

    if _dorsal(dom) > 0.015:
        vstate["contact_seen"] = True
        m["peak_vz"] = max(m["peak_vz"], vz)

    x = m["launch_x"]
    y = m["launch_y"]

    if vstate["phase"] == "drive":
        # Position-command ramp with a small initial velocity lead.
        # Stop driving when measured slide velocity reaches the target.
        p = _clip(t / max(ramp, 0.01), 0.0, 1.0)
        zcmd = vstate["z0"] + 0.012 + rise * p

        u = _flat(m, x, y, zcmd, PI)

        if t > 0.015 and vstate["contact_seen"]:
            if _air_edge(obs, dom, m):
                vstate["phase"] = "withdraw"
                vstate["switch_t"] = t
                vstate["switch_z"] = z

        if vstate["phase"] == "drive":
            if (
                (t >= 0.025 and vz >= speed)
                or t >= ramp
                or z >= 0.175
            ):
                vstate["phase"] = "withdraw"
                vstate["switch_t"] = t
                vstate["switch_z"] = z
                m["peak_vz"] = max(m["peak_vz"], vz)
            else:
                return _output(obs, dom, u)

    elapsed = t - vstate["switch_t"]

    # A rapid downward setpoint breaks support without finger flicks
    # that would intentionally add uncontrolled lateral angular momentum.
    zcmd = max(-0.055, vstate["switch_z"] - withdraw - 1.35 * elapsed)
    u = _flat(m, x, y, zcmd, PI)

    separated = _air_edge(obs, dom, m)

    if separated:
        m["release_z"] = z
        m["withdraw_ctrl"] = zcmd
        m["release_time"] = float(obs["t_s"])
        return _output(obs, dom, u, "EXIT_OK")

    if elapsed >= 0.085:
        # Continue the pipeline while retaining the distinction between
        # measured release and an unconfirmed release.
        m["release_unconfirmed"] = True
        m["release_z"] = z
        m["withdraw_ctrl"] = zcmd
        m["release_time"] = float(obs["t_s"])
        return _output(obs, dom, u, "EXIT_OK")

    return _output(obs, dom, u)


def invert(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
    """Clear the launch surface, rotate palm-up and establish catch alignment."""
    m = _init(obs, dom)
    t = _time(dom)
    duration = _arg(args, "duration", 0.175)
    depth = _arg(args, "depth", -0.038)

    _record_visual(obs, dom)

    if "entry" not in vstate:
        vstate["entry"] = m["last_ctrl"].copy()
        vstate["start_roll"] = _roll_position(obs)

    entry = vstate["entry"]

    if m.get("air_start") is None:
        _air_edge(obs, dom, m)

    age = _flight_age(obs, m)

    # Allow a brief vertical clearance before the long-axis rotation.
    p = _smooth((t - 0.008) / max(0.01, duration - 0.008))
    roll = vstate["start_roll"] * (1.0 - p)

    if m["samples"]:
        target, remaining = _estimate_target(obs, dom, depth, 0.045)
    else:
        target = m["catch_xy"]

    tx, ty = target
    shift = _smooth(t / max(0.01, duration))

    x = entry[SX] + shift * (tx - entry[SX])
    y = entry[SY] + shift * (ty - entry[SY])
    z = entry[SZ] + _smooth(t / 0.095) * (depth - entry[SZ])

    u = _flat(m, x, y, z, roll)

    # Keep the thumb close to the hand during the rotational sweep.
    u[THJ5] = 0.10 * math.sin(PI * p)
    u[THJ4] = 0.12 * math.sin(PI * p)

    if p > 0.82:
        _cup(u, 0.10 * _smooth((p - 0.82) / 0.18))

    if m.get("air_start") is not None:
        n = m["flight_refreshes"]
        if (n == 0 and age >= 0.035) or (n == 1 and age >= 0.125):
            if _request_visual(obs, dom):
                return _output(obs, dom, u, "REFRESH_VIS")

    actual_roll = _roll_position(obs)
    up = math.cos(actual_roll) > 0.70

    if t >= duration and up:
        m["inverted"] = True
        return _output(obs, dom, u, "EXIT_OK")

    if t >= duration + 0.075:
        m["inverted"] = up
        return _output(obs, dom, u, "EXIT_OK")

    return _output(obs, dom, u)


def intercept(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
    """Translate the upturned palm underneath the predicted landing point."""
    m = _init(obs, dom)
    t = _time(dom)

    duration = _arg(args, "duration", 0.48)
    lead = _arg(args, "lead", 0.045)
    depth = _arg(args, "depth", -0.025)

    _record_visual(obs, dom)

    if "xy" not in vstate:
        last = m["last_ctrl"]
        vstate["xy"] = (float(last[SX]), float(last[SY]))
        vstate["entry_z"] = float(last[SZ])
        vstate["contact_ticks"] = 0

    if m.get("air_start") is None:
        _air_edge(obs, dom, m)

    age = _flight_age(obs, m)
    target, remaining = _estimate_target(obs, dom, depth, lead)

    old_x, old_y = vstate["xy"]
    tx, ty = target

    # Limit horizontal corrections to avoid sweeping through the coin.
    step = 0.012 if remaining > 0.08 else 0.006
    x = _approach(old_x, tx, step)
    y = _approach(old_y, ty, step)
    vstate["xy"] = (x, y)

    z = vstate["entry_z"] + (
        depth - vstate["entry_z"]
    ) * _smooth(t / 0.08)

    # Modest downward give around the predicted impact.
    if m["samples"] and remaining < 0.060:
        z -= 0.013 * _smooth((0.060 - remaining) / 0.060)

    u = _flat(m, x, y, z, 0.0)

    # Shallow receiving bowl, not a prematurely closed fist.
    cup = 0.13
    if m["samples"] and remaining < 0.09:
        cup += 0.12 * _smooth((0.09 - remaining) / 0.09)
    _cup(u, cup)

    up = math.cos(_roll_position(obs)) > 0.70
    palmar = _palmar(dom)
    contact = _hand(dom)

    valid_contact = (
        up
        and age >= 0.12
        and (
            palmar > 0.018
            or (contact > 0.040 and _dorsal(dom) < 0.012)
        )
    )

    if valid_contact:
        vstate["contact_ticks"] += 1
    else:
        vstate["contact_ticks"] = 0

    if valid_contact and (
        vstate["contact_ticks"] >= 2
        or "IMPACT_SPIKE:rh" in dom.get("events", ())
    ):
        m["caught"] = True
        m["catch_time"] = float(obs["t_s"])
        m["catch_pose"] = u.copy()
        m["catch_xy"] = (x, y)
        return _output(obs, dom, u, "EXIT_OK")

    if (
        m.get("air_start") is not None
        and m["flight_refreshes"] < 3
        and age >= 0.225
    ):
        if _request_visual(obs, dom):
            return _output(obs, dom, u, "REFRESH_VIS")

    if t >= duration:
        m["catch_pose"] = u.copy()
        return _output(obs, dom, u, "TRAP:MISSED_CONTACT")

    return _output(obs, dom, u)


def retain(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
    """Yield on impact, then maintain a partially closed receiving bowl."""
    m = _init(obs, dom)
    t = _time(dom)

    duration = _arg(args, "duration", 1.30)
    curl = _arg(args, "curl", 0.58)

    if "entry" not in vstate:
        vstate["entry"] = m.get("catch_pose", m["last_ctrl"]).copy()
        vstate["lost_ticks"] = 0
        vstate["contact_seen"] = bool(m.get("caught", False))

    entry = vstate["entry"]

    x = float(entry[SX])
    y = float(entry[SY])
    z0 = float(entry[SZ])

    if t < 0.065:
        z = z0 - 0.018 * _smooth(t / 0.065)
    else:
        z = z0 - 0.018 + 0.025 * _smooth((t - 0.065) / 0.24)

    u = _flat(m, x, y, z, 0.0)

    amount = 0.23 + (curl - 0.23) * _smooth(t / 0.20)
    _cup(u, amount)

    contact = _hand(dom)
    palmar = _palmar(dom)

    if palmar > 0.012 or contact > 0.030:
        vstate["lost_ticks"] = 0
        vstate["contact_seen"] = True
        m["caught"] = True
        m["last_supported_pose"] = u.copy()
    else:
        vstate["lost_ticks"] += 1

    if (
        t > 0.12
        and vstate["contact_seen"]
        and vstate["lost_ticks"] >= 8
        and not m.get("recovery_used", False)
    ):
        m["caught"] = False
        return _output(obs, dom, u, "TRAP:SLIP")

    if t >= duration:
        if vstate["contact_seen"] and vstate["lost_ticks"] <= 3:
            return _output(obs, dom, u, "EXIT_OK")
        return _output(obs, dom, u, "TRAP:UNSUPPORTED")

    return _output(obs, dom, u)


def recapture(obs: dict, dom: dict, args: dict, vstate: dict) -> tuple[np.ndarray, str]:
    """Reopen slightly and lower the palm for a late or bouncing arrival."""
    m = _init(obs, dom)
    t = _time(dom)

    _record_visual(obs, dom)

    if "entry" not in vstate:
        vstate["entry"] = m["last_ctrl"].copy()
        vstate["contact_ticks"] = 0
        m["recovery_used"] = True

        xyz = _coin(dom)
        if xyz is not None and xyz[2] > 0.12:
            vstate["target"] = (
                _clip(xyz[0] - CATCH_X, -0.20, 0.20),
                _clip(xyz[1], -0.20, 0.20),
            )
        else:
            vstate["target"] = m.get("catch_xy", (0.05, 0.0))

    entry = vstate["entry"]
    tx, ty = vstate["target"]

    p = _smooth(t / 0.10)
    x = entry[SX] + p * _clip(tx - entry[SX], -0.055, 0.055)
    y = entry[SY] + p * _clip(ty - entry[SY], -0.055, 0.055)
    z = entry[SZ] + p * (-0.080 - entry[SZ])

    u = _flat(m, x, y, z, 0.0)
    _cup(u, 0.20 + 0.20 * _smooth(t / 0.18))

    if _palmar(dom) > 0.012 or (
        _hand(dom) > 0.030 and _dorsal(dom) < 0.010
    ):
        vstate["contact_ticks"] += 1
    else:
        vstate["contact_ticks"] = 0

    if vstate["contact_ticks"] >= 2:
        m["caught"] = True
        m["catch_pose"] = u.copy()
        m["catch_xy"] = (x, y)
        return _output(obs, dom, u, "EXIT_OK")

    if t >= 0.23:
        m["caught"] = False
        m["catch_pose"] = u.copy()
        return _output(obs, dom, u, "TRAP:RECOVERY_EXHAUSTED")

    return _output(obs, dom, u)


CLI_VERBS = {
    "settle": settle,
    "sweep": sweep,
    "pop": pop,
    "invert": invert,
    "intercept": intercept,
    "retain": retain,
    "recapture": recapture,
}