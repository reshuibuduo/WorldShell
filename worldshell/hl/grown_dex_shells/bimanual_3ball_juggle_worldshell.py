import math
import numpy as np


# ================================================================
# WorldShell-HL Gen-4
# Reservation-preserving three-ball cascade
#
# Probe-grounded actuator layout:
#   RH base = 0
#   LH base = 25
#
# Relative indices:
#   0,1,2 = world X,Y,Z translation
#   3,4   = pitch,roll
#   5,6   = wrist
#   7:25  = fingers
#
# RH inward = +Y; LH inward = -Y.
#
# The landing queue is independent of the occupied-ball register.
# Throwing a later ball must never erase an earlier arrival.
# ================================================================

G = 9.81

RH = "rh"
LH = "lh"
HANDS = (RH, LH)

BASE = {RH: 0, LH: 25}
SIGN = {RH: 1.0, LH: -1.0}

RED = "ball1_red_xyz"
GOLD = "ball2_gold_xyz"
CYAN = "ball3_cyan_xyz"
BALLS = (RED, GOLD, CYAN)

HOME = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
    0.45, 0.92, -0.01, 0.30, 0.0,
    -0.20, 0.50, 0.45,
    0.00, 0.50, 0.45,
    0.00, 0.50, 0.45,
    0.40, -0.20, 0.50, 0.45,
], dtype=np.float64)


# ================================================================
# Numerical and sensory primitives
# ================================================================

def _clip(x, lo, hi):
    return min(hi, max(lo, x))


def _smooth(x):
    x = _clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _other(h):
    return LH if h == RH else RH


def _force(dom, h):
    return float(dom["hand_touch_n"].get(h, 0.0))


def _palm(dom, h):
    return float(dom["palmar_touch_n"].get(h, 0.0))


def _event(dom, event, h):
    return event + ":" + h in dom["events"]


def _xyz(dom, key):
    p = dom["vis_slots"].get(key)

    if p is None:
        return None

    if isinstance(p, dict):
        p = p.get("xyz", p.get("position"))

    if p is None:
        return None

    a = np.asarray(p, dtype=np.float64).reshape(-1)

    if a.size < 3:
        return None

    x = float(a[0])
    y = float(a[1])
    z = float(a[2])

    if not (
        math.isfinite(x)
        and math.isfinite(y)
        and math.isfinite(z)
    ):
        return None

    return (x, y, z)


def _fall(z, vz, landing_z):
    d = vz * vz + 2.0 * G * (z - landing_z)

    if d <= 0.0:
        return 0.0

    return max(0.0, (vz + math.sqrt(d)) / G)


def _finish(ctrl, m, status):
    np.maximum(ctrl, m["low"], out=ctrl)
    np.minimum(ctrl, m["high"], out=ctrl)

    m["last"][:] = ctrl

    return ctrl, status


def _pose(m, h):
    b = BASE[h]
    q = m["q"]

    return (
        float(q[b]),
        float(q[b + 1]),
        float(q[b + 2]),
        float(q[b + 3]),
        float(q[b + 4]),
    )


def _head(m, h):
    queue = m["queue"][h]

    if queue:
        return queue[0]

    return None


def _fresh(m, dom, h, now):
    direct = (
        _palm(dom, h) > 0.035
        or _force(dom, h) > 0.075
    )

    recent = (
        m["occupied"][h] is not None
        and now - m["last_touch"][h] <= 0.045
        and m["air_ticks"][h] <= 4
    )

    return direct or recent


# ================================================================
# Episode initialization
# ================================================================

def _initialize(obs, dom):
    m = dom["mem"]

    if m.get("gen4_ready", False):
        return m

    m["gen4_ready"] = True

    now = float(obs["t_s"])

    q = np.asarray(
        obs["joint_pos"], dtype=np.float64
    ).reshape(-1)

    home = np.tile(HOME, 2)

    m["direct_q"] = q.size == 50

    if m["direct_q"]:
        for b in (0, 25):
            home[b + 7:b + 25] = q[b + 7:b + 25]

    m["home"] = home
    m["last"] = home.copy()

    m["low"] = np.asarray(
        obs["ctrl_low"], dtype=np.float64
    ).reshape(-1)

    m["high"] = np.asarray(
        obs["ctrl_high"], dtype=np.float64
    ).reshape(-1)

    if m["direct_q"]:
        m["q"] = q.copy()
    else:
        m["q"] = home.copy()

    m["vel"] = np.zeros(50, dtype=np.float64)

    m["last_t"] = now
    m["start_t"] = now

    red = _xyz(dom, RED)
    cyan = _xyz(dom, CYAN)
    gold = _xyz(dom, GOLD)

    m["rest"] = {
        RH: cyan if cyan is not None else
        (0.3247, -0.1544, 0.2799),

        LH: red if red is not None else
        (0.3234, 0.1547, 0.2817),
    }

    m["occupied"] = {
        RH: CYAN,
        LH: RED,
    }

    m["queue"] = {
        RH: [],
        LH: [],
    }

    m["release"] = {
        RH: None,
        LH: None,
    }

    m["air"] = {}
    m["samples"] = {}

    m["last_touch"] = {
        RH: now,
        LH: now,
    }

    m["touch_ticks"] = {
        RH: 0,
        LH: 0,
    }

    m["air_ticks"] = {
        RH: 0,
        LH: 0,
    }

    m["last_force"] = {
        RH: _force(dom, RH),
        LH: _force(dom, LH),
    }

    m["catch_t"] = {
        RH: -10.0,
        LH: -10.0,
    }

    m["impact_t"] = {
        RH: -10.0,
        LH: -10.0,
    }

    m["catch_pose"] = {
        RH: (0.0, 0.0, 0.0),
        LH: (0.0, 0.0, 0.0),
    }

    m["catch_ball"] = {
        RH: None,
        LH: None,
    }

    m["catch_velocity"] = {
        RH: (0.0, -0.50),
        LH: (0.0, 0.50),
    }

    m["filtered"] = {
        RH: [0.0, 0.0],
        LH: [0.0, 0.0],
    }

    m["throw_count"] = 0
    m["catch_count"] = 0

    m["last_throw"] = None
    m["last_release_t"] = -1.0

    m["beat"] = 0.300
    m["flight"] = 0.615
    m["next_drive"] = now

    # Practical initial estimates from the supplied parent rollout.
    # The opening stroke retains its separate parameterization.
    m["vz_goal"] = {
        RH: 2.52,
        LH: 2.52,
    }

    m["vy_goal"] = {
        RH: 0.515,
        LH: 0.505,
    }

    m["vx_goal"] = {
        RH: -0.055,
        LH: -0.055,
    }

    m["vis_count"] = 0
    m["pending"] = False
    m["request_t"] = -10.0
    m["request_tag"] = ""

    m["failed_hand"] = None
    m["failed_args"] = {}
    m["failed_t"] = -10.0
    m["failed_count"] = 0

    m["missed"] = []
    m["flight_history"] = []

    if gold is None:
        gold = (0.3253, 0.0375, 0.5520)

    initial = {
        "ball": GOLD,
        "sender": LH,
        "receiver": RH,
        "t": now,
        "origin": gold,
        "eta": now + 0.355,
        "nominal_v": (0.0, -0.50, 1.0),
        "arrival_v": (0.0, -0.50),
        "target": [0.0, 0.0],
        "confidence": 0.35,
        "number": 0,
        "initial": True,
        "learned": True,
        "terminal": False,
    }

    m["queue"][RH].append(initial)
    m["air"][GOLD] = initial
    m["samples"][GOLD] = (now, gold)

    return m


# ================================================================
# Independent reservation and occupancy management
# ================================================================

def _insert_reservation(m, rec):
    h = rec["receiver"]
    ball = rec["ball"]

    queue = m["queue"][h]

    # Remove a stale record for the same physical ball only.
    # Never discard a different pending arrival.
    for i in range(len(queue) - 1, -1, -1):
        if queue[i]["ball"] == ball:
            queue.pop(i)

    i = len(queue)

    while i > 0 and queue[i - 1]["eta"] > rec["eta"]:
        i -= 1

    queue.insert(i, rec)

    m["air"][ball] = rec
    m["samples"].pop(ball, None)


def _remove_reservation(m, rec):
    h = rec["receiver"]
    ball = rec["ball"]

    queue = m["queue"][h]

    for i in range(len(queue)):
        if queue[i] is rec:
            queue.pop(i)
            break

    if m["air"].get(ball) is rec:
        m["air"].pop(ball, None)

    m["samples"].pop(ball, None)


def _reserve(m, rec, x, y, eta, vx, vy, weight):
    h = rec["receiver"]
    rest = m["rest"][h]

    # Small momentum-following component, with no large preload.
    dx = _clip(
        x - rest[0] + 0.008 * vx,
        -0.145,
        0.145,
    )

    dy = _clip(
        y - rest[1] + 0.012 * vy,
        -0.175,
        0.175,
    )

    target = rec["target"]
    w = _clip(weight, 0.0, 1.0)

    target[0] += w * (dx - target[0])
    target[1] += w * (dy - target[1])

    rec["eta"] = eta
    rec["arrival_v"] = (vx, vy)
    rec["confidence"] = max(rec["confidence"], w)

    # Later forecasts may adjust ordering, never occupancy.
    queue = m["queue"][h]

    if len(queue) > 1:
        if queue[0]["eta"] > queue[1]["eta"]:
            queue[0], queue[1] = queue[1], queue[0]


def _accept_contact(m, h, rec, now):
    if m["occupied"][h] is not None:
        return False

    if rec is None:
        return False

    ball = rec["ball"]

    p = _pose(m, h)

    m["occupied"][h] = ball
    m["catch_ball"][h] = ball
    m["catch_t"][h] = now

    m["catch_pose"][h] = (
        p[0],
        p[1],
        p[2],
    )

    m["catch_velocity"][h] = rec["arrival_v"]

    m["last_touch"][h] = now
    m["air_ticks"][h] = 0

    m["catch_count"] += 1

    if not rec["initial"]:
        duration = now - rec["t"]

        if 0.450 < duration < 0.800:
            m["flight_history"].append(duration)

            if len(m["flight_history"]) > 5:
                m["flight_history"].pop(0)

            m["flight"] = (
                0.78 * m["flight"]
                + 0.22 * duration
            )

            desired = _clip(
                0.5 * m["flight"],
                0.285,
                0.315,
            )

            m["beat"] = (
                0.85 * m["beat"]
                + 0.15 * desired
            )

    _remove_reservation(m, rec)

    return True


def _contact_update(dom, m, h, now):
    f = _force(dom, h)
    p = _palm(dom, h)

    credible = (
        p > 0.035
        or f > 0.075
    )

    if credible:
        m["last_touch"][h] = now
        m["touch_ticks"][h] += 1
        m["air_ticks"][h] = 0
    else:
        m["touch_ticks"][h] = 0
        m["air_ticks"][h] += 1

    rel = m["release"][h]

    if rel is not None:
        age = now - rel["t"]

        if not rel["cleared"]:
            if (
                m["air_ticks"][h] >= 2
                or (
                    age >= 0.040
                    and _event(dom, "AIRBORNE", h)
                )
            ):
                rel["cleared"] = True

        eligible = (
            rel["cleared"]
            and age >= 0.095
        )
    else:
        eligible = False

    impact = (
        _event(dom, "IMPACT_SPIKE", h)
        or _event(dom, "CONTACT_GAINED", h)
        or (
            f > 0.85
            and m["last_force"][h] < 0.14
        )
    )

    if eligible and impact:
        m["impact_t"][h] = now

    rec = _head(m, h)

    if (
        eligible
        and credible
        and rec is not None
        and m["occupied"][h] is None
    ):
        near = (
            now >= rec["eta"] - 0.165
            and now <= rec["eta"] + 0.230
        )

        support = (
            m["touch_ticks"][h] >= 2
            or p > 0.28
            or f > 1.1
        )

        if near and support:
            _accept_contact(m, h, rec, now)

    # An occupancy lock survives brief contact interruptions.
    # Persistent absence, however, must not authorize a throw.
    if m["occupied"][h] is not None:
        if (
            now - m["last_touch"][h] > 0.145
            and m["air_ticks"][h] >= 12
        ):
            m["missed"].append(
                (now, h, m["occupied"][h])
            )

            m["occupied"][h] = None

    m["last_force"][h] = f


def _observe(obs, dom):
    m = _initialize(obs, dom)

    now = float(obs["t_s"])
    dt = now - m["last_t"]

    if dt > 0.0001:
        if m["direct_q"]:
            q = np.asarray(
                obs["joint_pos"], dtype=np.float64
            ).reshape(-1)

            old = m["q"]
            vel = m["vel"]

            inv_dt = 1.0 / dt

            for j in (0, 1, 2, 4, 25, 26, 27, 29):
                speed = (
                    float(q[j]) - float(old[j])
                ) * inv_dt

                vel[j] = (
                    0.20 * vel[j]
                    + 0.80 * speed
                )

            old[:] = q

        else:
            # Preserve parent-compatible position fallback when
            # joint positions are not actuator-aligned.
            m["q"][:] = m["last"]

        m["last_t"] = now

        _contact_update(dom, m, RH, now)
        _contact_update(dom, m, LH, now)

    if (
        m["pending"]
        and now > m["request_t"] + 0.0001
    ):
        _consume_visual(dom, m, now)

    return m


# ================================================================
# Sparse visual forecasting
# ================================================================

def _request(m, now, tag):
    if m["pending"] or m["vis_count"] >= 5:
        return False

    if now - m["request_t"] < 0.075:
        return False

    m["pending"] = True
    m["vis_count"] += 1
    m["request_t"] = now
    m["request_tag"] = tag

    return True


def _learn_landing(m, rec, x, y, eta, vx, vy, paired):
    if rec["initial"] or rec["learned"]:
        return

    flight = eta - rec["t"]

    if not 0.420 < flight < 0.790:
        return

    if rec["terminal"]:
        return

    sender = rec["sender"]
    receiver = rec["receiver"]

    inward = SIGN[sender]

    if inward * vy < 0.18:
        return

    rec["learned"] = True

    rest = m["rest"][receiver]

    ex = rest[0] - x

    # Aim for a modest outward landing rather than an edge strike.
    desired_y = (
        rest[1] - SIGN[receiver] * 0.010
    )

    ey = (desired_y - y) * inward

    gain = 0.29 if paired else 0.16

    if rec["number"] == 1:
        gain *= 0.35

    m["vx_goal"][sender] = _clip(
        m["vx_goal"][sender]
        + gain * ex / flight,
        -0.155,
        0.105,
    )

    m["vy_goal"][sender] = _clip(
        m["vy_goal"][sender]
        + gain * ey / flight,
        0.385,
        0.640,
    )

    if rec["number"] > 1:
        m["vz_goal"][sender] = _clip(
            m["vz_goal"][sender]
            + gain * 1.65 * (0.615 - flight),
            2.35,
            2.74,
        )


def _project_ball(m, ball, p, now):
    rec = m["air"].get(ball)

    if rec is None:
        return

    age = now - rec["t"]

    if age < 0.040 or p[2] < 0.165:
        return

    h = rec["receiver"]

    previous = m["samples"].get(ball)

    paired = (
        previous is not None
        and now - previous[0] >= 0.080
    )

    m["samples"][ball] = (now, p)

    nominal = rec["nominal_v"]

    if paired:
        t0, p0 = previous
        dt = now - t0

        vx = (p[0] - p0[0]) / dt
        vy = (p[1] - p0[1]) / dt

        vz = (
            (p[2] - p0[2]) / dt
            - 0.5 * G * dt
        )

    else:
        origin = rec["origin"]
        dt = max(0.060, age)

        vx_raw = (p[0] - origin[0]) / dt
        vy_raw = (p[1] - origin[1]) / dt

        vz_raw = (
            (p[2] - origin[2]) / dt
            - 0.5 * G * dt
        )

        # Late single-point observations are much better
        # conditioned than measurements immediately after release.
        trust = _clip(
            0.40 + 1.15 * age,
            0.46,
            0.94,
        )

        vx = (
            trust * vx_raw
            + (1.0 - trust) * nominal[0]
        )

        vy = (
            trust * vy_raw
            + (1.0 - trust) * nominal[1]
        )

        vz = (
            trust * vz_raw
            + (1.0 - trust)
            * (nominal[2] - G * age)
        )

    if (
        abs(vx) > 1.50
        or abs(vy) > 2.10
        or abs(vz) > 6.0
    ):
        return

    landing_z = m["rest"][h][2] + 0.002

    # A low, already-contacting ball is not a new ballistic
    # observation. Tactile ownership has priority.
    if p[2] <= landing_z + 0.012:
        return

    remaining = _fall(
        p[2],
        vz,
        landing_z,
    )

    if not 0.002 < remaining < 0.850:
        return

    eta = now + remaining

    if not rec["initial"]:
        duration = eta - rec["t"]

        if not 0.350 < duration < 0.850:
            return

    vx = _clip(vx, -1.0, 1.0)
    vy = _clip(vy, -1.55, 1.55)

    x = p[0] + vx * remaining
    y = p[1] + vy * remaining

    if rec["initial"]:
        weight = 0.985 if paired else 0.80
    elif paired:
        weight = 0.97
    elif remaining < 0.180:
        weight = 0.92
    else:
        weight = 0.74

    _reserve(
        m,
        rec,
        x,
        y,
        eta,
        vx,
        vy,
        weight,
    )

    if paired or remaining < 0.185:
        _learn_landing(
            m,
            rec,
            x,
            y,
            eta,
            vx,
            vy,
            paired,
        )


def _consume_visual(dom, m, now):
    m["pending"] = False

    # Every frame serves all currently airborne reservations.
    for ball in BALLS:
        if ball in m["air"]:
            p = _xyz(dom, ball)

            if p is not None:
                _project_ball(m, ball, p, now)

    # An occupied palm may be visually re-registered, but a
    # later incoming reservation cannot move its hold position.
    for h in HANDS:
        ball = m["occupied"][h]

        if ball is None or m["catch_t"][h] < 0.0:
            continue

        p = _xyz(dom, ball)

        if p is None:
            continue

        rest = m["rest"][h]
        pose = _pose(m, h)

        dx = p[0] - rest[0] - pose[0]
        dy = p[1] - rest[1] - pose[1]

        dz = p[2] - rest[2] - pose[2]

        if (
            abs(dx) < 0.050
            and abs(dy) < 0.055
            and abs(dz) < 0.045
        ):
            old = m["catch_pose"][h]

            m["catch_pose"][h] = (
                old[0] + _clip(
                    0.30 * dx, -0.006, 0.006
                ),
                old[1] + _clip(
                    0.30 * dy, -0.006, 0.006
                ),
                old[2],
            )


# ================================================================
# Finger shaping and compliant receiving motion
# ================================================================

def _cup(ctrl, m, h, strength):
    b = BASE[h]
    home = m["home"]

    a = _clip(strength, 0.0, 1.0)

    for j in (13, 16, 19):
        ctrl[b + j] = (
            home[b + j] + 0.115 * a
        )

    for j in (14, 17, 20):
        ctrl[b + j] = (
            home[b + j] + 0.115 * a
        )

    ctrl[b + 23] = home[b + 23] + 0.080 * a
    ctrl[b + 24] = home[b + 24] + 0.095 * a

    ctrl[b + 8] = home[b + 8] + 0.025 * a
    ctrl[b + 10] = home[b + 10] + 0.020 * a


def _hold_loaded(ctrl, m, dom, h, now):
    b = BASE[h]
    inward = SIGN[h]

    catch_t = m["catch_t"][h]

    if catch_t < 0.0:
        # Preserve the initially calibrated load.
        ctrl[b:b + 7] = 0.0
        _cup(ctrl, m, h, 0.0)
        return

    age = now - catch_t

    p = m["catch_pose"][h]
    arrival = m["catch_velocity"][h]

    straighten = _smooth(
        (age - 0.040) / 0.105
    )

    follow = (
        _smooth((age + 0.010) / 0.045)
        * (1.0 - _smooth((age - 0.050) / 0.100))
    )

    # Use impact coordinates, not the targets of a future ball.
    ctrl[b] = (
        p[0]
        + _clip(
            arrival[0] * 0.013,
            -0.004,
            0.004,
        ) * follow
    )

    ctrl[b + 1] = (
        p[1]
        + _clip(
            arrival[1] * 0.012,
            -0.008,
            0.008,
        ) * follow
    )

    ctrl[b + 2] = (
        -0.023 * (1.0 - straighten)
        - 0.004 * straighten
    )

    ctrl[b + 3] = 0.0

    ctrl[b + 4] = (
        -inward * 0.045 * (1.0 - straighten)
    )

    _cup(
        ctrl,
        m,
        h,
        0.70 - 0.25 * straighten,
    )

    if _force(dom, h) > 3.0 and age < 0.050:
        ctrl[b + 2] -= 0.008

    # A brief rebound should not cause a sudden home transition.
    absent = now - m["last_touch"][h]

    if 0.020 < absent < 0.115:
        ctrl[b + 2] -= (
            0.006 * _smooth(absent / 0.060)
        )

        _cup(ctrl, m, h, 0.68)


def _receive_hand(ctrl, m, dom, h, now):
    b = BASE[h]
    inward = SIGN[h]

    if m["occupied"][h] is not None:
        _hold_loaded(ctrl, m, dom, h, now)
        return

    rel = m["release"][h]
    rec = _head(m, h)

    if rel is None:
        ctrl[b:b + 7] = 0.0
        _cup(ctrl, m, h, 0.35)
        return

    age = now - rel["t"]

    if rec is None:
        # No known arrival: retract without chasing a stale target.
        u = _smooth(age / 0.165)

        p = rel["pose"]

        ctrl[b] = p[0] * (1.0 - u)
        ctrl[b + 1] = p[1] * (1.0 - u)

        ctrl[b + 2] = (
            max(0.0, p[2] - 0.040)
            * (1.0 - u)
        )

        ctrl[b + 3] = p[3] * (1.0 - u)
        ctrl[b + 4] = p[4] * (1.0 - u)

        _cup(ctrl, m, h, 0.28)
        return

    until = rec["eta"] - now
    target = rec["target"]
    filtered = m["filtered"][h]

    step = 0.012 if until < 0.160 else 0.008

    filtered[0] += _clip(
        target[0] - filtered[0],
        -step,
        step,
    )

    filtered[1] += _clip(
        target[1] - filtered[1],
        -step,
        step,
    )

    tx = filtered[0]
    ty = filtered[1]

    available = rec["eta"] - rel["t"]

    recovery = _clip(
        available - 0.065,
        0.105,
        0.175,
    )

    if age < recovery:
        p = rel["pose"]
        u = _smooth(age / recovery)

        ctrl[b] = p[0] * (1.0 - u) + tx * u

        ctrl[b + 1] = (
            p[1] * (1.0 - u) + ty * u
        )

        z0 = max(0.0, p[2] - 0.040)

        ctrl[b + 2] = (
            z0 * (1.0 - u)
            - 0.006 * u
        )

        ctrl[b + 3] = p[3] * (1.0 - u)
        ctrl[b + 4] = p[4] * (1.0 - u)

        _cup(ctrl, m, h, 0.08 + 0.30 * u)

        return

    ctrl[b] = tx
    ctrl[b + 1] = ty
    ctrl[b + 2] = 0.0

    ctrl[b + 3] = 0.0
    ctrl[b + 4] = 0.0

    _cup(ctrl, m, h, 0.36)

    if -0.110 < until < 0.150:
        approach = _smooth(
            (0.150 - until) / 0.085
        )

        yielding = _smooth(
            (0.045 - until) / 0.090
        )

        follow = _smooth(
            (0.030 - until) / 0.065
        )

        # Outside rim rises against incoming lateral momentum.
        ctrl[b + 4] = (
            -inward * 0.058 * approach
        )

        ctrl[b + 2] = (
            0.014 * approach
            - 0.038 * yielding
        )

        velocity = rec["arrival_v"]

        ctrl[b] += _clip(
            velocity[0] * 0.014,
            -0.009,
            0.009,
        ) * follow

        ctrl[b + 1] += _clip(
            velocity[1] * 0.016,
            -0.014,
            0.014,
        ) * follow

        _cup(
            ctrl,
            m,
            h,
            0.53 + 0.12 * yielding,
        )

    impact_age = now - m["impact_t"][h]

    if 0.0 <= impact_age < 0.080:
        cushion = (
            _smooth((impact_age + 0.010) / 0.035)
            * (
                1.0
                - _smooth((impact_age - 0.040) / 0.040)
            )
        )

        ctrl[b + 2] -= 0.012 * cushion
        _cup(ctrl, m, h, 0.72)

    if until <= -0.110:
        ctrl[b + 2] = -0.012
        ctrl[b + 4] = -inward * 0.025

        _cup(ctrl, m, h, 0.60)


def _receive_control(obs, dom, m):
    now = float(obs["t_s"])

    ctrl = m["home"].copy()

    _receive_hand(ctrl, m, dom, RH, now)
    _receive_hand(ctrl, m, dom, LH, now)

    return ctrl


# ================================================================
# Release registration and ballistic priors
# ================================================================

def _register_release(obs, m, h, vs):
    now = float(obs["t_s"])

    b = BASE[h]
    receiver = _other(h)

    pose = _pose(m, h)
    ball = m["occupied"][h]

    m["throw_count"] += 1
    number = m["throw_count"]

    velocity = m["vel"]

    measured_z = float(velocity[b + 2])
    measured_y = float(velocity[b + 1])
    measured_x = float(velocity[b])

    m["release"][h] = {
        "t": now,
        "pose": pose,
        "ball": ball,
        "number": number,
        "cleared": vs.get("air", 0) >= 2,
        "measured_vz": measured_z,
        "measured_vy": measured_y,
    }

    vx_goal = vs["vx"]
    vy_goal = vs["vy"]
    vz_goal = vs["vz"]

    if 1.0 < measured_z < 4.5:
        vz_est = (
            0.55 * measured_z
            + 0.45 * vz_goal
        )
    else:
        vz_est = vz_goal

    if m["direct_q"]:
        vy_est = (
            0.35 * measured_y
            + 0.65 * vy_goal
        )

        vx_est = (
            0.45 * measured_x
            + 0.55 * vx_goal
        )
    else:
        vy_est = vy_goal
        vx_est = 0.55 * vx_goal

    rest = m["rest"][h]

    if m["direct_q"]:
        origin = (
            rest[0] + pose[0],
            rest[1] + pose[1],
            rest[2] + pose[2],
        )
    else:
        # A position command includes feedforward displacement.
        # Do not treat the servo lead as a physical ball offset.
        start = vs["start"]

        origin = (
            rest[0] + start[0] + 0.045 * vx_goal,
            rest[1] + start[1] + 0.042 * vy_goal,
            rest[2] + start[2] + vs["height"],
        )

    flight = _fall(
        origin[2],
        vz_est,
        m["rest"][receiver][2] + 0.004,
    )

    flight = _clip(flight, 0.450, 0.780)

    if not vs["terminal"]:
        flight = (
            0.60 * flight
            + 0.40 * m["flight"]
        )

    # The first three priors are grounded in the measured parent
    # arrivals, before late RGB-D correction:
    #   cyan -> LH near 0.75 s
    #   red  -> RH near 1.00 s
    #   gold -> LH near 1.26 s
    if number == 1:
        flight = 0.655
        nominal_target = [-0.023, 0.015]

    elif number == 2:
        flight = 0.610
        nominal_target = [-0.012, -0.018]

    elif number == 3:
        flight = 0.600
        nominal_target = [-0.009, 0.020]

    else:
        nominal_target = [
            -0.008,
            -SIGN[receiver] * 0.012,
        ]

    if ball is not None:
        rec = {
            "ball": ball,
            "sender": h,
            "receiver": receiver,
            "t": now,
            "origin": origin,
            "eta": now + flight,
            "nominal_v": (
                vx_est,
                vy_est,
                vz_est,
            ),
            "arrival_v": (vx_est, vy_est),
            "target": nominal_target,
            "confidence": 0.35,
            "number": number,
            "initial": False,
            "learned": False,
            "terminal": vs["terminal"],
        }

        if number >= 4:
            predicted_x = (
                origin[0] + vx_est * flight
            )

            predicted_y = (
                origin[1] + vy_est * flight
            )

            rr = m["rest"][receiver]

            # The learned model remains a soft prior. Large
            # unobserved corrections cannot displace the palm.
            ex = _clip(
                predicted_x - rr[0],
                -0.050,
                0.050,
            )

            ey = _clip(
                predicted_y - rr[1],
                -0.065,
                0.065,
            )

            rec["target"][0] = (
                0.65 * nominal_target[0]
                + 0.35 * ex
            )

            rec["target"][1] = (
                0.65 * nominal_target[1]
                + 0.35 * ey
            )

        _insert_reservation(m, rec)

    # Only the throwing hand loses its occupied-ball register.
    # The receiver's previous reservation remains intact.
    m["occupied"][h] = None

    m["touch_ticks"][h] = 0
    m["air_ticks"][h] = 0
    m["last_touch"][h] = -10.0

    m["impact_t"][h] = -10.0

    m["filtered"][h][0] = pose[0]
    m["filtered"][h][1] = pose[1]

    m["last_throw"] = h
    m["last_release_t"] = now

    beat = 0.300 if number <= 3 else m["beat"]

    m["next_drive"] = now + beat - 0.100


# ================================================================
# Powered launch primitive
# ================================================================

def _begin_stroke(obs, dom, m, h, args, vs, opening):
    now = float(obs["t_s"])
    inward = SIGN[h]

    pose = _pose(m, h)

    sx = _clip(pose[0], -0.170, 0.170)
    sy = _clip(pose[1], -0.185, 0.185)
    sz = _clip(pose[2], -0.055, 0.075)
    sr = _clip(pose[4], -0.22, 0.22)

    terminal = float(args.get("terminal", 0.0)) > 0.5

    if opening:
        vz = float(args.get("speed", 2.78))
        lateral = float(args.get("cross", 0.410))
        vx = float(args.get("xtrim", -0.095))

    else:
        vz = (
            m["vz_goal"][h]
            + float(args.get("boost", 0.0))
        )

        lateral = (
            m["vy_goal"][h]
            + float(args.get("cross_bias", 0.0))
        )

        # Compensate the actual held-ball launch position,
        # without moving a loaded palm before acceleration.
        lateral += _clip(
            -0.65 * inward * sy
            / max(0.45, m["flight"]),
            -0.125,
            0.145,
        )

        vx = m["vx_goal"][h] + _clip(
            -0.75 * sx
            / max(0.45, m["flight"]),
            -0.140,
            0.140,
        )

        if terminal:
            # Longer flight needs less cross-hand velocity.
            lateral *= float(
                args.get("loft_scale", 0.88)
            )

    vs["start_t"] = now
    vs["start"] = (sx, sy, sz, sr)

    vs["vz"] = _clip(vz, 2.10, 3.20)

    vs["vy"] = inward * _clip(
        lateral, 0.30, 0.78
    )

    vs["vx"] = _clip(vx, -0.24, 0.20)

    vs["height"] = float(
        args.get("height", 0.128)
    )

    vs["peak"] = _force(dom, h)
    vs["air"] = 0
    vs["opening"] = opening
    vs["terminal"] = terminal


def _trap(ctrl, m, h, args, reason, now):
    m["failed_hand"] = h
    m["failed_t"] = now
    m["failed_args"] = dict(args)
    m["failed_count"] += 1

    # The kernel may allocate a frame to a recovery transition.
    # Reserve that cost before further explicit visual requests.
    if m["vis_count"] < 5:
        m["vis_count"] += 1
        m["pending"] = True
        m["request_t"] = now
        m["request_tag"] = "recovery"

    return _finish(ctrl, m, "TRAP:" + reason)


def _powered_stroke(
    obs,
    dom,
    m,
    h,
    args,
    vs,
    ctrl,
    allow_trap=True,
):
    now = float(obs["t_s"])
    dt = float(obs.get("dt", 0.01))

    b = BASE[h]
    inward = SIGN[h]

    opening = vs["opening"]

    stroke = float(args.get("stroke", 0.100))
    height = vs["height"]

    lead = float(args.get("lead", 0.043))
    tilt = float(args.get("tilt", 0.085))
    share = float(args.get("share", 0.88))

    local = now - vs["start_t"]

    sx, sy, sz, sr = vs["start"]

    vx = vs["vx"]
    vy = vs["vy"]
    vz = vs["vz"]

    f = _force(dom, h)

    vs["peak"] = max(vs["peak"], f)

    if f < 0.035:
        vs["air"] += 1
    else:
        vs["air"] = 0

    u = _clip(
        (local + dt) / max(0.065, stroke),
        0.0,
        1.0,
    )

    if opening:
        lateral_u = _clip(
            (u - 0.13) / 0.87,
            0.0,
            1.0,
        )
    else:
        lateral_u = u

    vx_ref = vx * u
    vy_ref = share * vy * lateral_u
    vz_ref = vz * u

    x_ref = sx + 0.5 * vx * stroke * u * u

    lateral_time = (
        stroke * (0.87 if opening else 1.0)
    )

    y_ref = (
        sy
        + 0.5 * share * vy
        * lateral_time
        * lateral_u * lateral_u
    )

    displacement = (
        0.55 * height
        + 0.45 * (0.5 * vz * stroke)
    )

    z_ref = sz + displacement * u * u

    velocity = m["vel"]

    measured_x = float(velocity[b])
    measured_y = float(velocity[b + 1])
    measured_z = float(velocity[b + 2])

    ex = _clip(
        vx_ref - measured_x,
        -0.60,
        0.60,
    )

    ey = _clip(
        vy_ref - measured_y,
        -0.85,
        0.85,
    )

    ez = _clip(
        vz_ref - measured_z,
        -1.70,
        1.70,
    )

    ctrl[b] = (
        x_ref + 0.035 * vx_ref + 0.012 * ex
    )

    ctrl[b + 1] = (
        y_ref + lead * vy_ref + 0.016 * ey
    )

    ctrl[b + 2] = (
        z_ref
        + lead * vz_ref
        + 0.021 * ez
        + 0.007
    )

    ctrl[b + 3] = 0.0

    roll_u = _smooth(
        (u - (0.12 if opening else 0.0))
        / 0.78
    )

    ctrl[b + 4] = (
        sr * (1.0 - roll_u)
        - inward * tilt * roll_u
    )

    _cup(ctrl, m, h, 0.18 * (1.0 - u))

    ctrl[b] = _clip(
        ctrl[b], -0.205, 0.205
    )

    ctrl[b + 1] = _clip(
        ctrl[b + 1], -0.225, 0.225
    )

    ctrl[b + 2] = _clip(
        ctrl[b + 2], -0.050, 0.295
    )

    minimum = 0.065 if opening else 0.075

    tactile_release = (
        local >= minimum
        and vs["peak"] > 0.20
        and (
            _event(dom, "AIRBORNE", h)
            or vs["air"] >= 2
        )
    )

    velocity_ready = (
        local >= max(minimum, stroke - 0.018)
        and measured_z >= 0.99 * vz
    )

    complete = local >= stroke - 0.003

    stall = (
        local > 0.070
        and "JOINT_STALL" in dom["events"]
        and abs(measured_z) < 0.08
        and vs["peak"] < 0.22
    )

    if stall and allow_trap:
        return _trap(
            ctrl, m, h, args, "STALL", now
        )

    if tactile_release or velocity_ready or complete:
        _register_release(obs, m, h, vs)

        pose = m["release"][h]["pose"]

        # Immediate unloading preserves the parent's working
        # release mechanism and avoids a second upward impulse.
        ctrl[b] = pose[0]
        ctrl[b + 1] = pose[1]

        ctrl[b + 2] = _clip(
            pose[2] - 0.020,
            -0.040,
            0.210,
        )

        ctrl[b + 4] = 0.65 * pose[4]

        return _finish(ctrl, m, "EXIT_OK")

    return _finish(ctrl, m, "RUNNING")


# ================================================================
# CLI VERB 1: vault
# ================================================================

def vault(
    obs: dict,
    dom: dict,
    args: dict,
    vstate: dict,
) -> tuple[np.ndarray, str]:
    """
    Immediate opening launch without loaded-hand translation.

    --hand     initially occupied hand
    --speed    opening vertical velocity
    --cross    opening inward velocity
    --xtrim    transverse velocity
    --stroke   powered duration
    --height   displacement reference
    --tilt     inward roll
    --lead     servo feedforward
    --share    translation fraction
    """
    m = _observe(obs, dom)

    h = str(args.get("hand", RH))

    now = float(obs["t_s"])
    elapsed = float(dom["cmd_elapsed_s"])

    ctrl = _receive_control(obs, dom, m)

    if "start_t" not in vstate:
        initial = (
            m["throw_count"] == 0
            and m["occupied"][h] is not None
            and elapsed <= 0.011
        )

        if not initial and not _fresh(m, dom, h, now):
            if elapsed < 0.025:
                return _finish(ctrl, m, "RUNNING")

            return _trap(
                ctrl,
                m,
                h,
                args,
                "NO_INITIAL_LOAD",
                now,
            )

        _begin_stroke(
            obs, dom, m, h, args, vstate, True
        )

    return _powered_stroke(
        obs, dom, m, h, args, vstate, ctrl
    )


# ================================================================
# CLI VERB 2: forecast
# ================================================================

def forecast(
    obs: dict,
    dom: dict,
    args: dict,
    vstate: dict,
) -> tuple[np.ndarray, str]:
    """
    Retract and track both landing queues while waiting for an
    absolute sparse visual observation.

    --at       episode-relative sampling time
    --tag      calibration label
    --limit    maximum local waiting interval
    """
    m = _observe(obs, dom)

    now = float(obs["t_s"])
    elapsed = float(dom["cmd_elapsed_s"])

    target = m["start_t"] + float(
        args.get("at", 0.210)
    )

    limit = float(args.get("limit", 0.190))

    ctrl = _receive_control(obs, dom, m)

    if vstate.get("requested", False):
        if not m["pending"] or elapsed >= limit:
            return _finish(ctrl, m, "EXIT_OK")

        return _finish(ctrl, m, "RUNNING")

    if m["vis_count"] >= 5:
        return _finish(ctrl, m, "EXIT_OK")

    if now >= target - 0.0001:
        if _request(
            m,
            now,
            str(args.get("tag", "flight")),
        ):
            vstate["requested"] = True
            return _finish(ctrl, m, "REFRESH_VIS")

    if elapsed >= limit:
        return _finish(ctrl, m, "EXIT_OK")

    return _finish(ctrl, m, "RUNNING")


# ================================================================
# CLI VERB 3: settle
# ================================================================

def settle(
    obs: dict,
    dom: dict,
    args: dict,
    vstate: dict,
) -> tuple[np.ndarray, str]:
    """
    Concurrent impact absorption and launch-slot synchronization.

    --hand      next throwing hand
    --minimum   minimum settling command duration
    --dwell     minimum age of the caught load
    --late      additional arrival tolerance
    --maximum   command time bound
    --at        optional absolute launch-start reference
    """
    m = _observe(obs, dom)

    now = float(obs["t_s"])
    elapsed = float(dom["cmd_elapsed_s"])

    h = str(args.get("hand", LH))

    minimum = float(args.get("minimum", 0.010))
    dwell = float(args.get("dwell", 0.055))

    late = float(args.get("late", 0.055))
    maximum = float(args.get("maximum", 0.235))

    ctrl = _receive_control(obs, dom, m)

    if elapsed < minimum:
        return _finish(ctrl, m, "RUNNING")

    deadline = m["next_drive"]

    if "at" in args:
        scheduled = (
            m["start_t"] + float(args["at"])
        )

        # Prevent accumulated command-latency drift while
        # retaining a minimum interval after the last launch.
        if m["last_release_t"] >= 0.0:
            deadline = max(
                m["last_release_t"] + 0.165,
                scheduled,
            )
        else:
            deadline = scheduled

    caught = m["catch_t"][h]

    if caught >= 0.0:
        deadline = max(deadline, caught + dwell)

    ready = (
        m["occupied"][h] is not None
        and _fresh(m, dom, h, now)
    )

    if ready and now >= deadline - 0.009:
        return _finish(ctrl, m, "EXIT_OK")

    if not ready:
        rec = _head(m, h)

        if rec is not None:
            until = rec["eta"] - now

            if -0.060 < until < 0.160:
                deadline = max(
                    deadline,
                    min(
                        rec["eta"] + 0.035,
                        m["next_drive"] + late,
                    ),
                )

        if now >= deadline + late:
            return _finish(ctrl, m, "EXIT_OK")

    if elapsed >= maximum:
        return _finish(ctrl, m, "EXIT_OK")

    return _finish(ctrl, m, "RUNNING")


# ================================================================
# CLI VERB 4: exchange
# ================================================================

def exchange(
    obs: dict,
    dom: dict,
    args: dict,
    vstate: dict,
) -> tuple[np.ndarray, str]:
    """
    Contact-qualified regular or terminal cascade launch.

    --hand        loaded throwing hand
    --stroke      powered duration
    --height      vertical displacement reference
    --tilt        launch roll
    --lead        feedforward
    --share       translational drive fraction
    --boost       vertical velocity increment
    --cross_bias  lateral velocity adjustment
    --wait        tactile qualification bound
    --terminal    extend terminal flight
    --loft_scale  cross velocity multiplier for terminal loft
    """
    m = _observe(obs, dom)

    h = str(args.get("hand", LH))

    now = float(obs["t_s"])
    elapsed = float(dom["cmd_elapsed_s"])

    wait = float(args.get("wait", 0.065))
    dwell = float(args.get("dwell", 0.035))

    ctrl = _receive_control(obs, dom, m)

    if "start_t" not in vstate:
        qualified = _fresh(m, dom, h, now)

        if qualified and m["occupied"][h] is None:
            rec = _head(m, h)
            rel = m["release"][h]

            if (
                rec is not None
                and rel is not None
                and rel["cleared"]
                and now - rel["t"] >= 0.110
                and now >= rec["eta"] - 0.165
                and (
                    m["touch_ticks"][h] >= 2
                    or _palm(dom, h) > 0.20
                )
            ):
                _accept_contact(m, h, rec, now)

        if (
            not qualified
            or m["occupied"][h] is None
        ):
            if elapsed < wait:
                return _finish(ctrl, m, "RUNNING")

            return _trap(
                ctrl,
                m,
                h,
                args,
                "EMPTY_PALM",
                now,
            )

        catch_age = now - m["catch_t"][h]

        if 0.0 <= catch_age < dwell:
            if elapsed < wait:
                return _finish(ctrl, m, "RUNNING")

        _begin_stroke(
            obs, dom, m, h, args, vstate, False
        )

    return _powered_stroke(
        obs, dom, m, h, args, vstate, ctrl
    )


# ================================================================
# CLI VERB 5: recover_load
# ================================================================

def recover_load(
    obs: dict,
    dom: dict,
    args: dict,
    vstate: dict,
) -> tuple[np.ndarray, str]:
    """
    Restore a late/rebounding load and retry the interrupted
    exchange rather than advancing with an unthrown ball.

    --duration  bounded tactile search interval
    --depth     extra compliance
    --dwell     minimum recovered contact age
    """
    m = _observe(obs, dom)

    now = float(obs["t_s"])
    elapsed = float(dom["cmd_elapsed_s"])

    h = m["failed_hand"]

    ctrl = _receive_control(obs, dom, m)

    if h is None:
        return _finish(ctrl, m, "EXIT_OK")

    b = BASE[h]

    duration = float(args.get("duration", 0.095))
    depth = float(args.get("depth", 0.010))
    dwell = float(args.get("dwell", 0.025))

    original = m["failed_args"]

    if "start_t" in vstate:
        return _powered_stroke(
            obs,
            dom,
            m,
            h,
            original,
            vstate,
            ctrl,
            False,
        )

    if "entry" not in vstate:
        vstate["entry"] = m["last"].copy()

    entry = vstate["entry"]
    u = _smooth(elapsed / 0.035)

    for j in range(5):
        ctrl[b + j] = (
            entry[b + j] * (1.0 - u)
            + ctrl[b + j] * u
        )

    if m["occupied"][h] is None:
        ctrl[b + 2] -= (
            depth * _smooth(elapsed / 0.040)
        )

    _cup(ctrl, m, h, 0.68)

    credible = (
        _palm(dom, h) > 0.040
        or _force(dom, h) > 0.085
    )

    if credible:
        if m["occupied"][h] is None:
            rec = _head(m, h)
            rel = m["release"][h]

            if (
                rec is not None
                and rel is not None
                and rel["cleared"]
                and now >= rec["eta"] - 0.180
                and m["touch_ticks"][h] >= 2
            ):
                _accept_contact(m, h, rec, now)

        if (
            m["occupied"][h] is not None
            and elapsed >= 0.020
            and now - m["catch_t"][h] >= dwell
        ):
            _begin_stroke(
                obs,
                dom,
                m,
                h,
                original,
                vstate,
                m["throw_count"] == 0,
            )

            return _powered_stroke(
                obs,
                dom,
                m,
                h,
                original,
                vstate,
                ctrl,
                False,
            )

    if elapsed >= duration:
        # No invented release or inferred catch. Keep the queue
        # available to the next receive operator.
        m["next_drive"] = now + 0.035

        return _finish(ctrl, m, "EXIT_OK")

    return _finish(ctrl, m, "RUNNING")


# ================================================================
# CLI VERB 6: cradle
# ================================================================

def cradle(
    obs: dict,
    dom: dict,
    args: dict,
    vstate: dict,
) -> tuple[np.ndarray, str]:
    """
    Maintain confirmed loads and finish pending receptions without
    starting another unnecessary release.

    --duration  terminal holding interval
    --strength  final cup strength
    """
    m = _observe(obs, dom)

    elapsed = float(dom["cmd_elapsed_s"])

    duration = float(args.get("duration", 0.700))
    strength = float(args.get("strength", 0.65))

    ctrl = _receive_control(obs, dom, m)

    for h in HANDS:
        if m["occupied"][h] is not None:
            _cup(ctrl, m, h, strength)

    if elapsed >= duration:
        return _finish(ctrl, m, "EXIT_OK")

    return _finish(ctrl, m, "RUNNING")


# ================================================================
# Registered modular WorldShell verbs
# ================================================================

CLI_VERBS = {
    "vault": vault,
    "forecast": forecast,
    "settle": settle,
    "exchange": exchange,
    "recover_load": recover_load,
    "cradle": cradle,
}


# ================================================================
# Gen-4 explicit .wsh pipeline
#
# Nominal release schedule:
#
#   0.09  RH cyan -> LH
#   0.39  LH red  -> RH
#   0.69  RH gold -> LH
#   0.99  LH cyan -> RH
#   1.29  RH red  -> LH
#   1.59  LH gold -> RH, elevated terminal flight
#   1.89  RH cyan -> LH, elevated terminal flight
#
# Nominal catch schedule:
#
#   0.35  RH catches gold
#   0.74  LH catches cyan
#   1.00  RH catches red
#   1.28  LH catches gold
#   1.60  RH catches cyan
#   1.90  LH catches red
#
# All are planning references, not claims of actual catches.
# Physical occupancy is acquired from contact-qualified events.
#
# Each visual request updates every airborne ball simultaneously.
# The second frame is delayed toward cyan descent. The following
# frames target red, gold and the returning cyan, respectively.
#
# The 0.69 s release reserves gold behind cyan on the LH queue.
# Consequently cyan can still be accepted, locked and launched.
# ================================================================

WORLD_SHELL_SCRIPT = """
vault --hand=rh --stroke=0.095 --height=0.132 --speed=2.78 --cross=0.410 --xtrim=-0.095 --tilt=0.060 --lead=0.045 --share=0.88 --timeout=0.16 --on_trap=recover_load

forecast --at=0.210 --tag=gold_descent --limit=0.165 --timeout=0.20
settle --hand=lh --at=0.300 --minimum=0.010 --dwell=0.035 --late=0.040 --maximum=0.145 --timeout=0.19

exchange --hand=lh --stroke=0.100 --height=0.128 --tilt=0.082 --lead=0.043 --share=0.88 --boost=0.040 --cross_bias=0.015 --wait=0.035 --timeout=0.19 --on_trap=recover_load

forecast --at=0.570 --tag=cyan_descent --limit=0.190 --timeout=0.23
settle --hand=rh --at=0.600 --minimum=0.000 --dwell=0.050 --late=0.060 --maximum=0.145 --timeout=0.19

exchange --hand=rh --stroke=0.100 --height=0.128 --tilt=0.080 --lead=0.043 --share=0.88 --boost=0.000 --cross_bias=0.010 --wait=0.065 --timeout=0.22 --on_trap=recover_load

forecast --at=0.850 --tag=red_descent --limit=0.185 --timeout=0.22
settle --hand=lh --at=0.900 --minimum=0.010 --dwell=0.055 --late=0.065 --maximum=0.160 --timeout=0.20

exchange --hand=lh --stroke=0.100 --height=0.129 --tilt=0.080 --lead=0.043 --share=0.88 --boost=0.025 --cross_bias=0.000 --wait=0.065 --timeout=0.22 --on_trap=recover_load

forecast --at=1.150 --tag=gold_return --limit=0.185 --timeout=0.22
settle --hand=rh --at=1.200 --minimum=0.010 --dwell=0.055 --late=0.065 --maximum=0.160 --timeout=0.20

exchange --hand=rh --stroke=0.100 --height=0.129 --tilt=0.080 --lead=0.043 --share=0.88 --boost=0.025 --cross_bias=0.000 --wait=0.065 --timeout=0.22 --on_trap=recover_load

forecast --at=1.450 --tag=cyan_return --limit=0.185 --timeout=0.22
settle --hand=lh --at=1.500 --minimum=0.010 --dwell=0.055 --late=0.065 --maximum=0.160 --timeout=0.20

exchange --hand=lh --stroke=0.105 --height=0.145 --tilt=0.072 --lead=0.044 --share=0.88 --boost=0.340 --cross_bias=0.000 --terminal=1 --loft_scale=0.87 --wait=0.065 --timeout=0.23 --on_trap=recover_load

settle --hand=rh --at=1.800 --minimum=0.095 --dwell=0.055 --late=0.055 --maximum=0.255 --timeout=0.30

exchange --hand=rh --stroke=0.105 --height=0.142 --tilt=0.072 --lead=0.044 --share=0.88 --boost=0.260 --cross_bias=0.000 --terminal=1 --loft_scale=0.89 --wait=0.065 --timeout=0.23 --on_trap=recover_load

cradle --duration=0.750 --strength=0.65 --timeout=0.85
"""