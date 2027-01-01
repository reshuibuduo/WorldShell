import math
import numpy as np


WORLD_SHELL_SCRIPT = """
brace --duration=0.12 --strength=1.00
dock --duration=0.23 --depth=1.00 --on_trap=recage
corner_drive --duration=0.36 --gain=1.00 --on_trap=recage
inspect --duration=0.05
peel --duration=0.17 --on_trap=recage
dock --duration=0.20 --depth=1.04 --on_trap=recage
corner_drive --duration=0.35 --gain=1.00 --on_trap=recage
inspect --duration=0.05
peel --duration=0.16 --on_trap=recage
dock --duration=0.18 --depth=1.02 --on_trap=recage
corner_drive --duration=0.33 --gain=0.98 --on_trap=recage
retain --duration=3.00
"""


_HOME = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
    0.15, 1.00, 0.00, 0.33, 0.00,
    -0.32, 0.35, 0.25,
    0.01, 0.35, 0.24,
    -0.02, 0.38, 0.25,
    0.37, -0.29, 0.39, 0.25
], dtype=np.float64)


# Maximum control displacement per 10 ms tick.
_RATE = np.array([
    0.001, 0.001, 0.001, 0.008, 0.008,
    0.008, 0.008,
    0.055, 0.040, 0.035, 0.045, 0.055,
    0.040, 0.055, 0.105,
    0.048, 0.065, 0.120,
    0.048, 0.065, 0.120,
    0.040, 0.045, 0.060, 0.105
], dtype=np.float64)


_SLICES = (
    slice(7, 12),
    slice(12, 15),
    slice(15, 18),
    slice(18, 21),
    slice(21, 25)
)


def _clip(x, lo, hi):
    return min(hi, max(lo, float(x)))


def _smooth(x):
    x = _clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _wrap(x):
    return (float(x) + 180.0) % 360.0 - 180.0


def _phase(dom, args, default):
    duration = max(0.01, float(args.get("duration", default)))
    elapsed = float(dom["cmd_elapsed_s"])
    return min(1.0, elapsed / duration), elapsed >= duration


def _normalize(v):
    length = math.sqrt(float(np.dot(v, v)))
    if length < 1.0e-8:
        return None
    return v / length


def _vision(slots):
    """
    Recover relative upper/lower yaw from the four supplied landmarks.

    The red and blue patches belong to the upper layer. Green is
    the lower reference. Project all three directions onto the
    estimated local top-face plane before comparing their azimuths.
    """
    try:
        w = np.asarray(slots["white_top_xyz"], dtype=np.float64)
        r = np.asarray(slots["red_patch_xyz"], dtype=np.float64)
        b = np.asarray(slots["blue_patch_xyz"], dtype=np.float64)
        g = np.asarray(slots["green_patch_xyz"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None

    if (
        w.shape != (3,) or r.shape != (3,)
        or b.shape != (3,) or g.shape != (3,)
    ):
        return None

    if not (
        np.isfinite(w).all() and np.isfinite(r).all()
        and np.isfinite(b).all() and np.isfinite(g).all()
    ):
        return None

    rv = r - w
    bv = b - w
    gv = g - w

    rr = float(np.dot(rv, rv))
    bb = float(np.dot(bv, bv))
    rb = float(np.dot(rv, bv))

    if not (0.00015 < rr < 0.0035):
        return None
    if not (0.00015 < bb < 0.0035):
        return None

    # Solve n.rv = n.bv = -h, |n| = 1.
    # The top-side patch centers are below the white-face center.
    det = rr * bb - rb * rb
    if det < 1.0e-8:
        return None

    h = 0.0078
    a = -h * (bb - rb) / det
    c = -h * (rr - rb) / det
    n0 = a * rv + c * bv

    orth = _normalize(np.cross(rv, bv))
    if orth is None:
        return None

    if orth[2] < 0.0:
        orth = -orth

    remaining = 1.0 - float(np.dot(n0, n0))
    if remaining < 0.10:
        return None

    normal = n0 + math.sqrt(remaining) * orth
    if normal[2] < 0.66:
        return None

    rp = _normalize(rv - normal * float(np.dot(rv, normal)))
    bp = _normalize(bv - normal * float(np.dot(bv, normal)))
    gp = _normalize(gv - normal * float(np.dot(gv, normal)))

    if rp is None or bp is None or gp is None:
        return None

    # Blue is approximately +90 degrees from red.
    red2 = np.cross(bp, normal)
    if float(np.dot(rp, red2)) < 0.45:
        return None

    red = _normalize(rp + red2)
    if red is None:
        return None

    sine = float(np.dot(normal, np.cross(gp, red)))
    cosine = float(np.dot(gp, red))

    angle = _wrap(math.degrees(math.atan2(sine, cosine)) - 90.0)

    # Approximate center is used only for displacement guards.
    center = w - 0.0265 * normal

    return angle, center, float(normal[2])


def _init(obs, dom):
    m = dom["mem"]

    if "corner_initialized" in m:
        return m

    low = np.asarray(obs["ctrl_low"], dtype=np.float64)
    high = np.asarray(obs["ctrl_high"], dtype=np.float64)

    base = np.clip(_HOME, low, high)

    # Use actuator-space calibration rather than assuming that
    # coupled J0 motor coordinates are individual joint angles.
    support = base.copy()

    support[:7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.008]

    # Low index and open little finger leave the central upper
    # edge accessible, without dropping palm support.
    support[7:12] = [0.175, 1.005, 0.0, 0.325, 0.015]
    support[12:15] = [-0.320, 0.355, 0.335]
    support[15:18] = [-0.035, 0.365, 0.320]
    support[18:21] = [-0.050, 0.380, 0.330]
    support[21:25] = [0.315, -0.330, 0.365, 0.350]

    m["low"] = low.copy()
    m["high"] = high.copy()
    m["last"] = base.copy()
    m["base"] = base
    m["support"] = np.clip(support, low, high)

    m["stroke"] = 0
    m["refreshes"] = 0
    m["lost_ticks"] = 0
    m["over_ticks"] = 0
    m["aligned"] = False
    m["freeze"] = False
    m["mode"] = 0
    m["gain"] = 1.0
    m["depth_bias"] = 0.0
    m["thumb_bias"] = 0.0
    m["lateral_bias"] = 0.0
    m["direction"] = 1.0
    m["progress"] = 0.0
    m["last_change"] = 0.0
    m["authority"] = 32.0
    m["last_pair"] = 0.0
    m["last_peaks"] = (0.0, 0.0, 0.0, 0.0)
    m["recovery_count"] = 0

    vision = _vision(dom.get("vis_slots", {}))

    if vision is None:
        angle = -90.0
        center = np.array([0.354, -0.003, 0.268])
    else:
        angle, center, _ = vision

    m["initial_center"] = center.copy()
    m["last_center"] = center.copy()
    m["initial_angle"] = angle
    m["angle"] = angle

    if abs(angle) <= 10.5:
        m["aligned"] = True
    elif angle > 0.0:
        m["direction"] = -1.0

    m["corner_initialized"] = True
    return m


def _emit(m, target, status="RUNNING"):
    previous = m["last"]
    delta = np.minimum(_RATE, np.maximum(-_RATE, target - previous))
    ctrl = np.minimum(m["high"], np.maximum(m["low"], previous + delta))
    m["last"] = ctrl.copy()
    return ctrl, status


def _hold(m, status="RUNNING"):
    return m["last"].copy(), status


def _start(m, state):
    if "start" not in state:
        state["start"] = m["last"].copy()
    return state["start"]


def _forces(obs):
    t = obs.get("touch", {})

    th = float(t.get("rh_th_tip", 0.0))
    ff = float(t.get("rh_ff_tip", 0.0))
    mf = float(t.get("rh_mf_tip", 0.0))
    rf = float(t.get("rh_rf_tip", 0.0))
    lf = float(t.get("rh_lf_tip", 0.0))

    th += 0.30 * float(t.get("rh_th_palm", 0.0))
    mf += 0.25 * float(t.get("rh_mf_palm", 0.0))
    rf += 0.25 * float(t.get("rh_rf_palm", 0.0))

    palm = float(t.get("rh_palm", 0.0))

    return th, ff, mf, rf, lf, palm


def _guard(obs, dom, m, forces):
    th, ff, mf, rf, lf, palm = forces

    hand = float(dom.get("hand_touch_n", {}).get("rh", 0.0))
    tips = th + ff + mf + rf + lf

    # Dorsal readings in this hand can be hundreds of newtons
    # even at reset. They are not distal pressure measurements.
    if palm < 0.015 and tips < 0.04 and hand < 0.10:
        m["lost_ticks"] += 1
    else:
        m["lost_ticks"] = 0

    if m["lost_ticks"] >= 5:
        m["freeze"] = True
        return "TRAP:SUPPORT_LOST"

    # Sustained extreme distal pressure, not a single impact edge.
    if max(th, mf, rf) > 85.0:
        m["over_ticks"] += 1
    else:
        m["over_ticks"] = max(0, m["over_ticks"] - 1)

    if m["over_ticks"] >= 6:
        m["over_ticks"] = 0
        return "TRAP:DISTAL_OVERLOAD"

    return None


def _poses(m, depth):
    """
    Return approach, positive-turn endpoint, and unloaded reset.

    The middle finger crosses the +X rim toward +Y. Ring flexion
    pulls the +Y corner toward -X. Thumb travel on -Y contributes
    +X motion. The lower index does not follow the power stroke.
    """
    a = m["support"].copy()
    b = m["support"].copy()
    opened = m["support"].copy()

    mode = m["mode"]
    db = m["depth_bias"]
    tb = m["thumb_bias"]
    yb = m["lateral_bias"]

    # Approach on the negative-Y face.
    a[7:12] = [
        0.255 + tb,
        1.025,
        0.015,
        0.375 + 0.40 * tb,
        0.080
    ]

    # Thumb adduction is accompanied by reduced THJ3 and THJ4
    # so tangential motion is not entirely converted to squeeze.
    b[7:12] = [
        0.770 + tb,
        0.905,
        -0.175,
        0.420 + 0.35 * tb,
        0.175
    ]

    # The index remains outside the moving middle fingertip's path.
    a[12:15] = [-0.330, 0.375, 0.530]
    b[12:15] = [-0.330, 0.375, 0.530]

    # A deeply curled distal chain raises and returns the fingertip
    # toward the far upper edge instead of sweeping underneath it.
    a[15:18] = [-0.205 + yb, 0.440, 1.600 + db]
    b[15:18] = [0.280 + yb, 0.465, 2.035 + db]

    # RFJ4 has the opposite lateral sign from MFJ4.
    # Negative RFJ4 keeps the ring driver on the positive-Y side.
    a[18:21] = [-0.230, 0.435, 1.470 + db]
    b[18:21] = [-0.315, 0.535, 2.370 + db]

    # The little finger is not a primary driver in the first trial.
    # Avoid repeating the parent's dominant LF-only squeeze.
    a[21:25] = [0.315, -0.335, 0.375, 0.470]
    b[21:25] = [0.315, -0.335, 0.375, 0.470]

    if mode == 1:
        # Weak initial progress: emphasize central lateral travel,
        # use a higher hook and reduce ring intrusion.
        a[15:18] = [-0.270 + yb, 0.505, 1.720 + db]
        b[15:18] = [0.330 + yb, 0.485, 2.125 + db]

        a[18:21] = [-0.270, 0.440, 1.375 + db]
        b[18:21] = [-0.335, 0.505, 2.190 + db]

        b[7:12] = [
            0.825 + tb,
            0.935,
            -0.195,
            0.405 + 0.35 * tb,
            0.150
        ]

    elif mode == 2:
        # Poor middle-finger purchase or reversed response:
        # transfer a larger fraction of the stroke to the +Y edge.
        a[15:18] = [-0.105 + yb, 0.425, 1.180 + db]
        b[15:18] = [0.195 + yb, 0.450, 1.590 + db]

        a[18:21] = [-0.245, 0.480, 1.570 + db]
        b[18:21] = [-0.340, 0.590, 2.540 + db]

        a[21:25] = [0.325, -0.340, 0.405, 0.710]
        b[21:25] = [0.335, -0.345, 0.505, 1.295]

        b[7:12] = [
            0.805 + tb,
            0.900,
            -0.165,
            0.455 + 0.30 * tb,
            0.205
        ]

    # Reset only after normal pressure has been released.
    opened[7:12] = [0.215, 0.900, -0.035, 0.210, 0.010]
    opened[12:15] = [-0.330, 0.360, 0.390]
    opened[15:18] = [-0.155 + yb, 0.365, 0.590]
    opened[18:21] = [-0.185, 0.370, 0.580]
    opened[21:25] = [0.305, -0.340, 0.365, 0.390]

    depth = _clip(depth, 0.88, 1.10)

    # Adjust curl without shrinking the lateral stroke.
    for j in (17, 20, 24):
        a[j] = m["support"][j] + depth * (a[j] - m["support"][j])
        b[j] = m["support"][j] + depth * (b[j] - m["support"][j])

    a = np.minimum(m["high"], np.maximum(m["low"], a))
    b = np.minimum(m["high"], np.maximum(m["low"], b))

    if m["direction"] < 0.0:
        return b, a, opened

    return a, b, opened


def _relieve(target, forces, state):
    """
    Filter force relief so intermittent contact does not produce a
    large one-tick reversal of the tangential stroke.
    """
    th, ff, mf, rf, lf, palm = forces

    rt = min(0.115, max(0.0, th - 13.0) * 0.0045)
    rm = min(0.235, max(0.0, mf - 15.0) * 0.0070)
    rr = min(0.240, max(0.0, rf - 15.0) * 0.0070)
    rl = min(0.150, max(0.0, lf - 17.0) * 0.0060)

    rt = 0.65 * state.get("rt", 0.0) + 0.35 * rt
    rm = 0.65 * state.get("rm", 0.0) + 0.35 * rm
    rr = 0.65 * state.get("rr", 0.0) + 0.35 * rr
    rl = 0.65 * state.get("rl", 0.0) + 0.35 * rl

    state["rt"] = rt
    state["rm"] = rm
    state["rr"] = rr
    state["rl"] = rl

    target[10] -= rt
    target[11] -= 0.65 * rt
    target[17] -= rm
    target[20] -= rr
    target[24] -= rl

    return target


def brace(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """Seat the cube with an almost stationary horizontal wrist."""
    m = _init(obs, dom)
    start = _start(m, vstate)

    u, done = _phase(dom, args, 0.12)
    strength = _clip(args.get("strength", 1.0), 0.5, 1.1)

    goal = m["support"]
    target = start + _smooth(u) * strength * (goal - start)

    if done:
        forces = _forces(obs)
        m["palm_reference"] = forces[5]

    return _emit(m, target, "EXIT_OK" if done else "RUNNING")


def dock(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """
    Position and curl the middle/ring pair before driving laterally.
    Stop advancing an already heavily loaded digit independently.
    """
    m = _init(obs, dom)

    if m["aligned"] or m["freeze"]:
        return _hold(m, "EXIT_OK")

    forces = _forces(obs)
    trap = _guard(obs, dom, m, forces)
    if trap is not None:
        return _hold(m, trap)

    th, ff, mf, rf, lf, palm = forces

    start = _start(m, vstate)
    u, done = _phase(dom, args, 0.22)

    if "approach" not in vstate:
        depth = float(args.get("depth", 1.0))
        approach, endpoint, opened = _poses(m, depth)

        vstate["approach"] = approach
        vstate["endpoint"] = endpoint
        vstate["opened"] = opened
        vstate["pair_ticks"] = 0
        vstate["peak_mf"] = 0.0
        vstate["peak_rf"] = 0.0
        vstate["peak_th"] = 0.0

    goal = vstate["approach"]

    # Lateral prepositioning leads distal closure.
    target = start + _smooth(u) * (goal - start)

    side_phase = _smooth(u / 0.65)
    hook_phase = _smooth((u - 0.08) / 0.92)
    thumb_phase = _smooth((u - 0.12) / 0.88)

    for j in (15, 18, 22):
        target[j] = start[j] + side_phase * (goal[j] - start[j])

    for j in (17, 20, 24):
        target[j] = start[j] + hook_phase * (goal[j] - start[j])

    target[7:12] = (
        start[7:12] + thumb_phase * (goal[7:12] - start[7:12])
    )

    vstate["peak_mf"] = max(vstate["peak_mf"], mf)
    vstate["peak_rf"] = max(vstate["peak_rf"], rf)
    vstate["peak_th"] = max(vstate["peak_th"], th)

    if u >= 0.45:
        if th > 16.0 and "th_stop" not in vstate:
            vstate["th_stop"] = m["last"][7:12].copy()

        if mf > 19.0 and "mf_stop" not in vstate:
            vstate["mf_stop"] = float(m["last"][17])

        if rf > 19.0 and "rf_stop" not in vstate:
            vstate["rf_stop"] = float(m["last"][20])

    if "th_stop" in vstate:
        target[7:12] = vstate["th_stop"]

    if "mf_stop" in vstate:
        target[17] = min(target[17], vstate["mf_stop"])

    if "rf_stop" in vstate:
        target[20] = min(target[20], vstate["rf_stop"])

    paired = (
        (th > 0.15 and (mf > 0.30 or rf > 0.30))
        or (mf > 0.55 and rf > 0.55)
    )

    if paired:
        vstate["pair_ticks"] += 1
    else:
        vstate["pair_ticks"] = 0

    if u >= 0.83 and vstate["pair_ticks"] >= 3:
        done = True

    if done:
        m["drive_endpoint"] = vstate["endpoint"].copy()
        m["reset_pose"] = vstate["opened"].copy()
        m["dock_paired"] = vstate["pair_ticks"] >= 2
        m["dock_peaks"] = (
            vstate["peak_th"],
            vstate["peak_mf"],
            vstate["peak_rf"]
        )

    return _emit(m, target, "EXIT_OK" if done else "RUNNING")


def corner_drive(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """
    Apply coordinated positive-Z torque through the central digits.

    MFJ4: +Y displacement at the +X rim.
    RFJ0: -X displacement at the +Y rim.
    THJ5: +X displacement at the -Y rim.
    """
    m = _init(obs, dom)

    if m["aligned"] or m["freeze"]:
        return _hold(m, "EXIT_OK")

    forces = _forces(obs)
    trap = _guard(obs, dom, m, forces)

    if trap is not None:
        return _hold(m, trap)

    th, ff, mf, rf, lf, palm = forces
    start = _start(m, vstate)
    u, done = _phase(dom, args, 0.36)

    if "goal" not in vstate:
        if "drive_endpoint" in m:
            endpoint = m["drive_endpoint"]
        else:
            _, endpoint, _ = _poses(m, 1.0)

        gain = float(args.get("gain", 1.0)) * m["gain"]
        gain = _clip(gain, 0.16, 1.12)

        vstate["goal"] = start + gain * (endpoint - start)
        vstate["gain"] = gain
        vstate["ticks"] = 0
        vstate["paired"] = 0
        vstate["loaded"] = 0
        vstate["peaks"] = [0.0, 0.0, 0.0, 0.0]
        vstate["seek_mf"] = 0.0
        vstate["seek_rf"] = 0.0
        vstate["seek_th"] = 0.0

    goal = vstate["goal"]

    vstate["ticks"] += 1

    if th > 0.15 and max(mf, rf, lf) > 0.25:
        vstate["paired"] += 1

    if max(mf, rf) > 0.35:
        vstate["loaded"] += 1

    peaks = vstate["peaks"]
    peaks[0] = max(peaks[0], th)
    peaks[1] = max(peaks[1], mf)
    peaks[2] = max(peaks[2], rf)
    peaks[3] = max(peaks[3], lf)

    # Seek missing purchase early. Do not increase pressure
    # indefinitely or abruptly withdraw when contact appears.
    if u < 0.48:
        if mf < 0.12:
            vstate["seek_mf"] = min(
                0.155, vstate["seek_mf"] + 0.010
            )

        if rf < 0.12:
            vstate["seek_rf"] = min(
                0.155, vstate["seek_rf"] + 0.010
            )

        if th < 0.10:
            vstate["seek_th"] = min(
                0.060, vstate["seek_th"] + 0.004
            )

    target = start.copy()

    # Ring corner capture leads the lateral crossing slightly.
    ring_phase = _smooth(u / 0.95)
    middle_phase = _smooth((u - 0.045) / 0.955)
    thumb_phase = _smooth((u - 0.020) / 0.980)
    little_phase = _smooth((u - 0.120) / 0.880)

    target[7:12] = (
        start[7:12] + thumb_phase * (goal[7:12] - start[7:12])
    )

    target[15:18] = (
        start[15:18] + middle_phase * (goal[15:18] - start[15:18])
    )

    target[18:21] = (
        start[18:21] + ring_phase * (goal[18:21] - start[18:21])
    )

    target[21:25] = (
        start[21:25] + little_phase * (goal[21:25] - start[21:25])
    )

    # Keep the arm, wrist and lower index stationary during drive.
    target[:7] = m["support"][:7]
    target[12:15] = start[12:15]

    target[17] += vstate["seek_mf"]
    target[20] += vstate["seek_rf"]
    target[10] += vstate["seek_th"]

    # Mid-stroke preload maintains the hook without adding
    # additional lateral travel near the end of the movement.
    arch = 4.0 * u * (1.0 - u)

    if mf < 8.0:
        target[17] += 0.065 * arch

    if rf < 8.0:
        target[20] += 0.045 * arch

    if th < 8.0:
        target[8] += 0.025 * arch

    target = _relieve(target, forces, vstate)

    if done:
        ticks = max(1, vstate["ticks"])

        m["stroke"] += 1
        m["last_pair"] = vstate["paired"] / ticks
        m["last_loaded"] = vstate["loaded"] / ticks
        m["last_peaks"] = tuple(peaks)
        m["last_drive_gain"] = vstate["gain"]

    return _emit(m, target, "EXIT_OK" if done else "RUNNING")


def _update_strategy(m, measurement):
    """
    Adapt the next physical stroke from measured relative motion.
    A previous command finishing is not evidence of a successful turn.
    """
    angle, center, upright = measurement
    previous = m["angle"]

    change = _wrap(angle - previous)

    if abs(change) > 115.0:
        return

    offset = center - m["initial_center"]
    lateral = math.sqrt(
        float(offset[0] * offset[0] + offset[1] * offset[1])
    )

    m["last_center"] = center.copy()
    m["last_change"] = change
    m["angle"] = angle
    m["progress"] = _wrap(angle - m["initial_angle"])

    # Avoid a new large stroke after appreciable displacement,
    # even when the relative-angle estimator remains available.
    if lateral > 0.040 or upright < 0.74:
        m["freeze"] = True
        return

    if abs(angle) <= 10.5:
        m["aligned"] = True
        m["gain"] = 0.0
        return

    direction = m["direction"]
    useful = change * direction

    m["direction"] = 1.0 if angle < 0.0 else -1.0

    th, mf, rf, lf = m["last_peaks"]
    pair = m["last_pair"]
    loaded = m.get("last_loaded", 0.0)

    # Learn productive stroke authority only from correct-sign
    # motion rather than treating any cube rotation as progress.
    if useful > 7.0:
        observed = useful / max(0.20, m.get("last_drive_gain", 1.0))
        observed = _clip(observed, 12.0, 85.0)

        m["authority"] = (
            0.35 * m["authority"] + 0.65 * observed
        )

        m["depth_bias"] *= 0.65
        m["thumb_bias"] *= 0.70

    elif useful < -4.0:
        # Reversed motion is evidence against the current contact
        # geometry, not automatically evidence of a reversed target.
        if m["mode"] == 2:
            m["mode"] = 1
        else:
            m["mode"] = 2

        m["depth_bias"] = _clip(
            m["depth_bias"] - 0.045, -0.12, 0.16
        )

    else:
        # Distinguish a missed hook from a loaded but ineffective one.
        if loaded < 0.25 or max(mf, rf) < 1.5:
            m["mode"] = 1
            m["depth_bias"] = _clip(
                m["depth_bias"] + 0.105, -0.10, 0.18
            )
        elif mf > 24.0 and rf > 24.0:
            m["mode"] = 2
            m["depth_bias"] = _clip(
                m["depth_bias"] - 0.085, -0.15, 0.16
            )
        elif m["mode"] == 0:
            m["mode"] = 1
        else:
            m["mode"] = 2 if m["mode"] == 1 else 1

    if th < 1.0 or pair < 0.10:
        m["thumb_bias"] = _clip(
            m["thumb_bias"] + 0.045, -0.080, 0.100
        )
    elif th > 28.0:
        m["thumb_bias"] = _clip(
            m["thumb_bias"] - 0.040, -0.080, 0.100
        )

    # The probe gives approximately 0.075 m/rad lateral motion
    # around the middle finger's neutral posture.
    m["lateral_bias"] = _clip(
        0.55 * float(offset[1]) / 0.075, -0.065, 0.065
    )

    remaining = abs(angle)

    if remaining > 46.0 and useful < 12.0:
        gain = 1.075
    else:
        gain = (remaining - 3.0) / max(16.0, m["authority"])

    if direction != m["direction"]:
        gain = min(gain, 0.65)

    if lateral > 0.021 or upright < 0.88:
        gain = min(gain, 0.78)

    m["gain"] = _clip(gain, 0.18, 1.10)


def inspect(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """
    Request one sparse frame only while additional strokes are useful.
    Evaluate it on the following tick, then preserve the current pose.
    """
    m = _init(obs, dom)

    if m["aligned"] or m["freeze"]:
        return _hold(m, "EXIT_OK")

    if not vstate.get("requested", False):
        if m["refreshes"] >= 2:
            return _hold(m, "EXIT_OK")

        m["refreshes"] += 1
        vstate["requested"] = True

        return _hold(m, "REFRESH_VIS")

    if not vstate.get("evaluated", False):
        vstate["evaluated"] = True

        measurement = _vision(dom.get("vis_slots", {}))

        if measurement is not None:
            _update_strategy(m, measurement)
        else:
            # Remain conservative without a usable visual reference.
            m["gain"] = min(m["gain"], 0.80)

            if m["last_pair"] < 0.10:
                m["mode"] = 1
                m["depth_bias"] = min(
                    0.12, m["depth_bias"] + 0.055
                )

    _, done = _phase(dom, args, 0.05)

    return _hold(m, "EXIT_OK" if done else "RUNNING")


def peel(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """
    Separate distal pads from the rim before returning laterally.
    This is the ratchet's unloaded half-cycle.
    """
    m = _init(obs, dom)

    if m["aligned"] or m["freeze"]:
        return _hold(m, "EXIT_OK")

    forces = _forces(obs)
    trap = _guard(obs, dom, m, forces)

    if trap is not None:
        return _hold(m, trap)

    th, ff, mf, rf, lf, palm = forces

    start = _start(m, vstate)
    u, done = _phase(dom, args, 0.17)

    if "lift" not in vstate:
        lift = start.copy()

        # Preserve tangential coordinates during initial unloading.
        lift[8] = max(0.75, start[8] - 0.13)
        lift[10] = max(0.11, start[10] - 0.25)
        lift[11] = max(0.0, start[11] - 0.19)

        lift[16] = 0.355
        lift[17] = 0.715

        lift[19] = 0.365
        lift[20] = 0.700

        lift[23] = 0.365
        lift[24] = 0.445

        _, _, reset = _poses(m, 1.0)

        vstate["lift"] = lift
        vstate["reset"] = reset
        vstate["released_ticks"] = 0

    lift = vstate["lift"]
    reset = vstate["reset"]

    if max(th, mf, rf, lf) < 1.25:
        vstate["released_ticks"] += 1
    else:
        vstate["released_ticks"] = 0

    if "switch" not in vstate:
        if u >= 0.52 and vstate["released_ticks"] >= 2:
            vstate["switch"] = u
            vstate["switch_pose"] = m["last"].copy()
        elif u >= 0.70:
            vstate["switch"] = u
            vstate["switch_pose"] = m["last"].copy()

    if "switch" not in vstate:
        target = start + _smooth(u / 0.62) * (lift - start)
    else:
        switch = vstate["switch"]
        origin = vstate["switch_pose"]

        fraction = (u - switch) / max(0.08, 1.0 - switch)
        target = origin + _smooth(fraction) * (reset - origin)

        # If still loaded, finish opening without dragging the
        # middle fingertip forcefully back across the upper layer.
        if mf > 8.0:
            target[15] = m["last"][15]

        if rf > 8.0:
            target[18] = m["last"][18]

        if th > 8.0:
            target[7] = m["last"][7]

    target[:7] = m["support"][:7]
    target[12:15] = start[12:15]

    return _emit(m, target, "EXIT_OK" if done else "RUNNING")


def recage(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """
    Relieve excessive distal force and restore passive containment.
    Do not restart a stroke after genuine support loss.
    """
    m = _init(obs, dom)
    start = _start(m, vstate)
    u, done = _phase(dom, args, 0.19)

    if "goal" not in vstate:
        m["recovery_count"] += 1

        goal = m["support"].copy()

        goal[7:12] = [0.265, 1.0, 0.0, 0.345, 0.075]
        goal[12:15] = [-0.310, 0.380, 0.535]
        goal[15:18] = [-0.035, 0.390, 0.660]
        goal[18:21] = [-0.100, 0.405, 0.650]
        goal[21:25] = [0.330, -0.320, 0.395, 0.600]

        vstate["goal"] = goal

    target = start + _smooth(u) * (vstate["goal"] - start)

    if done:
        m["over_ticks"] = 0
        m["lost_ticks"] = 0
        m["gain"] = min(m["gain"], 0.65)
        m["depth_bias"] = min(m["depth_bias"], -0.06)

        if m["recovery_count"] >= 2:
            m["freeze"] = True

        # Rebuild the endpoint at the reduced preload if the shell
        # resumes at a drive rather than another docking command.
        _, endpoint, opened = _poses(m, 0.90)
        m["drive_endpoint"] = endpoint
        m["reset_pose"] = opened

    return _emit(m, target, "EXIT_OK" if done else "RUNNING")


def retain(
    obs: dict, dom: dict, args: dict, vstate: dict
) -> tuple[np.ndarray, str]:
    """
    Preserve tangential endpoint coordinates; remove excess squeeze
    without performing another reverse or speculative power stroke.
    """
    m = _init(obs, dom)
    start = _start(m, vstate)

    if "goal" not in vstate:
        goal = start.copy()

        if not m["freeze"]:
            goal[10] = max(0.13, start[10] - 0.025)
            goal[11] = max(0.0, start[11] - 0.025)
            goal[17] = max(0.30, start[17] - 0.065)
            goal[20] = max(0.30, start[20] - 0.075)
            goal[24] = max(0.30, start[24] - 0.040)

        vstate["goal"] = goal

    elapsed = float(dom["cmd_elapsed_s"])
    target = start + _smooth(elapsed / 0.22) * (
        vstate["goal"] - start
    )

    forces = _forces(obs)
    th, ff, mf, rf, lf, palm = forces

    # Small bounded pressure reduction during the terminal hold.
    if th > 24.0:
        target[10] -= min(0.055, (th - 24.0) * 0.002)

    if mf > 28.0:
        target[17] -= min(0.095, (mf - 28.0) * 0.003)

    if rf > 28.0:
        target[20] -= min(0.095, (rf - 28.0) * 0.003)

    done = elapsed >= float(args.get("duration", 3.0))

    return _emit(m, target, "EXIT_OK" if done else "RUNNING")


CLI_VERBS = {
    "brace": brace,
    "dock": dock,
    "corner_drive": corner_drive,
    "inspect": inspect,
    "peel": peel,
    "recage": recage,
    "retain": retain,
}