"""Generation 3: clearance-aware geometry, grasping and wrist dynamics."""

import math
import numpy as np
from typing import Any, Dict, List, Optional, Tuple


def extract_3d_factors(
    pts_world: np.ndarray, ee_pos: np.ndarray, ee_rot: np.ndarray, role: str
) -> Dict[str, Any]:
    """Separate foreground, recover support and identify accessible rim walls."""
    pts = np.asarray(pts_world, dtype=float)
    ee = np.asarray(ee_pos, dtype=float)
    rot = np.asarray(ee_rot, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        pts = np.empty((0, 3))
    pts = pts[np.all(np.isfinite(pts), axis=1)]

    # Reject the robot's own fingers in the measured TCP frame.
    rel = pts - ee
    fwd_tcp = rot[:, 2]
    self_mask = (np.linalg.norm(rel, axis=1) < 0.130) & ((rel @ fwd_tcp) < 0.024)
    masked_count = int(np.count_nonzero(self_mask))
    pts = pts[~self_mask]

    if not len(pts):
        return {
            "pos": ee - np.array([0.0, 0.0, 0.125]),
            "extent": np.array([0.05, 0.05, 0.05]),
            "z_bot": float(ee[2] - 0.150), "z_top": float(ee[2] - 0.100),
            "cavity_drop_m": 0.0, "is_hollow": False, "solid_lid": False,
            "span_fit": "direct", "rim_point": None, "rim_radial_xy": None,
            "minor_axis_xy": np.array([0.0, 1.0]),
            "masked_point_count": masked_count, "point_count": 0,
        }

    scene = pts
    median_xy = np.median(pts[:, :2], axis=0)
    overhead = np.linalg.norm(ee[:2] - median_xy) <= 0.100
    support_z = None
    basal_pts = np.empty((0, 3))

    # Remove broad support sheets before connected-component segmentation.
    if role == "object" and len(pts) >= 24:
        floor = float(np.percentile(pts[:, 2], 4))
        basal = np.abs(pts[:, 2] - floor) <= 0.0035
        elevated = pts[:, 2] > floor + 0.006
        if np.count_nonzero(basal) >= 8 and np.count_nonzero(elevated) >= 8:
            bb = np.percentile(pts[basal, :2], [3, 97], axis=0)
            hb = np.percentile(pts[elevated, :2], [3, 97], axis=0)
            bs, hs = bb[1] - bb[0], hb[1] - hb[0]
            outside = np.any(
                (pts[basal, :2] < hb[0] - 0.008)
                | (pts[basal, :2] > hb[1] + 0.008), axis=1
            )
            broad = np.all(bs > 1.15 * hs + 0.006) or (
                np.max(bs) > 0.115 and np.mean(outside) > 0.18
                and np.prod(bs) > 1.20 * np.prod(hs)
            )
            if broad:
                basal_pts = pts[basal]
                support_z = float(np.median(basal_pts[:, 2]))
                pts = pts[pts[:, 2] > support_z + 0.004]

    # Anisotropic radius graph, indexed by sorted X to bound memory usage.
    if len(pts) >= 8 and (overhead or role == "object"):
        scaled = pts * np.array([1.0, 1.0, 1.5])
        radius = 0.026
        order = np.argsort(scaled[:, 0])
        sx = scaled[order, 0]
        left = np.searchsorted(sx, scaled[:, 0] - radius)
        right = np.searchsorted(sx, scaled[:, 0] + radius, side="right")
        unseen = np.ones(len(pts), dtype=bool)
        components = []

        for seed in order:
            if not unseen[seed]:
                continue
            stack, members = [int(seed)], []
            unseen[seed] = False
            while stack:
                i = stack.pop()
                members.append(i)
                ids = order[left[i]:right[i]]
                ids = ids[unseen[ids]]
                if len(ids):
                    delta = scaled[ids] - scaled[i]
                    near = ids[np.sum(delta * delta, axis=1) <= radius**2]
                    unseen[near] = False
                    stack.extend(near.tolist())
            if len(members) >= 8:
                components.append(np.asarray(members, dtype=int))

        if components:
            bounds = np.asarray([
                np.percentile(pts[idx, :2], [3, 97], axis=0)
                for idx in components
            ])
            centers = np.mean(bounds, axis=1)
            sizes = bounds[:, 1] - bounds[:, 0]
            anchor = ee[:2] if overhead else np.median(pts[:, :2], axis=0)
            primary = int(np.argmin(np.linalg.norm(centers - anchor, axis=1)))
            selected = [components[primary]]

            # Retain concentric floor, lid and wall components, not neighbors.
            for j, idx in enumerate(components):
                if j == primary:
                    continue
                separation = np.linalg.norm(centers[j] - centers[primary])
                outer_size = np.maximum(sizes[j], sizes[primary])
                nested = (
                    np.all(sizes[j] <= sizes[primary] + 0.010)
                    or np.all(sizes[primary] <= sizes[j] + 0.010)
                )
                tolerance = min(0.022, 0.008 + 0.13 * np.min(outer_size))
                if nested and separation <= tolerance:
                    selected.append(idx)
            pts = pts[np.concatenate(selected)]

    low, high = np.percentile(pts, [2, 98], axis=0)
    center_xy = 0.5 * (low[:2] + high[:2])
    extent = np.maximum(high - low, 0.001)
    z_bot, z_top = float(low[2]), float(high[2])
    z = pts[:, 2]

    # A visible planar top is not evidence of a millimeter-thick payload.
    if support_z is not None:
        local = np.abs(basal_pts[:, :2] - center_xy)
        under = np.all(local <= 0.5 * extent[:2] + 0.008, axis=1)
        nearby = np.all(local <= 0.5 * extent[:2] + 0.025, axis=1)
        supported = np.count_nonzero(under) >= 3 or (
            np.count_nonzero(nearby) >= 8 and z_top - z_bot < 0.008
        )
        if supported and 0.004 < z_top - support_z < 0.200:
            z_bot = min(z_bot, support_z)
            extent[2] = max(0.001, z_top - z_bot)

    xy = pts[:, :2] - center_xy
    minor_axis = np.array([0.0, 1.0])
    principal_center = center_xy.copy()
    anisotropy = 1.0

    if len(pts) >= 3:
        centered = xy - np.mean(xy, axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered / (len(pts) - 1))
        if values[1] > 1e-10:
            minor_axis = vectors[:, 0].copy()
            if minor_axis[1] < 0:
                minor_axis = -minor_axis
            anisotropy = float(values[1] / max(values[0], 1e-10))
            projected = xy @ vectors
            pb = np.percentile(projected, [3, 97], axis=0)
            principal_center += vectors @ np.mean(pb, axis=0)

    half = np.maximum(0.5 * extent[:2], 0.005)
    rho = np.linalg.norm(xy / half, axis=1)
    core, outer = rho <= 0.52, rho >= 0.74
    cavity_drop, hollow, solid_lid = 0.0, False, False
    rim_point, rim_radial = None, None
    rim_candidates, rim_scores = [], []

    if np.count_nonzero(outer) >= 5:
        wall_z = float(np.percentile(z[outer], 80))
        core_z = z[core]
        if len(core_z) < 3 and support_z is not None and np.min(extent[:2]) > 0.055:
            ring = outer & (z >= wall_z - 0.010)
            angles = np.arctan2(xy[ring, 1], xy[ring, 0])
            sectors = np.floor((angles + math.pi) * 4 / math.pi).astype(int) % 8
            if len(np.unique(sectors)) >= 6:
                basal_rho = np.linalg.norm(
                    (basal_pts[:, :2] - center_xy) / half, axis=1
                )
                core_z = basal_pts[basal_rho <= 0.45, 2]

        if len(core_z) >= 3:
            cavity_drop = max(0.0, wall_z - float(np.percentile(core_z, 30)))
            high_count = np.count_nonzero(core_z >= wall_z - 0.007)
            solid_lid = bool(
                np.percentile(core_z, 85) >= wall_z - 0.007
                and high_count >= max(2, math.ceil(0.15 * len(core_z)))
            )
            hollow = bool(
                cavity_drop >= 0.016 and np.min(extent[:2]) > 0.055
                and not solid_lid
            )

    if hollow:
        # Upper annulus is less biased by asymmetric handles and lower walls.
        band = outer & (z >= z_top - 0.012)
        if np.count_nonzero(band) >= 12:
            rb = np.percentile(pts[band, :2], [4, 96], axis=0)
            candidate = np.mean(rb, axis=0)
            if (np.all(rb[1] - rb[0] >= 0.65 * extent[:2])
                    and np.linalg.norm(candidate - center_xy) <= 0.015):
                center_xy = candidate
                xy = pts[:, :2] - center_xy

        if not np.any(band):
            band = outer
        angles = np.arctan2(xy[:, 1], xy[:, 0])
        sectors = np.floor((angles + math.pi) * 12 / math.pi).astype(int) % 24
        obstacles = scene[
            (scene[:, 2] > z_top + 0.012)
            & (scene[:, 2] < z_top + 0.175)
        ]
        radial_dist = np.linalg.norm(xy, axis=1)
        nominal_radius = float(np.median(radial_dist[band]))

        # Score observed contacts rather than synthesizing an unseen rim.
        for sector in np.unique(sectors[band]):
            ids = np.flatnonzero(band & (sectors == sector))
            contact = np.median(pts[ids, :2], axis=0)
            radial = contact - center_xy
            radius = float(np.linalg.norm(radial))
            if radius < 0.015:
                continue
            radial /= radius
            tangent = np.array([-radial[1], radial[0]])
            delta = pts[:, :2] - contact
            wall = (
                (np.abs(delta @ radial) < 0.009)
                & (np.abs(delta @ tangent) < 0.014)
                & (z >= z_top - 0.025)
            )
            clearance = 0.075
            if len(obstacles):
                od = obstacles[:, :2] - contact
                clearance = min(clearance, float(np.min(np.linalg.norm(od, axis=1))))
            obstruction = max(0.0, 0.048 - clearance)
            score = 3.0 * obstruction + 0.60 * abs(radius - nominal_radius)
            score += 0.008 / math.sqrt(max(1, np.count_nonzero(wall)))
            score += 0.35 * abs(float(np.median(z[ids])) - z_top)
            rim_candidates.append(contact)
            rim_scores.append(score)

        if rim_candidates:
            contacts = np.asarray(rim_candidates)
            scores = np.asarray(rim_scores)
            travel = np.linalg.norm(contacts - ee[:2], axis=1)
            k = int(np.argmin(scores + 0.10 * travel))
            contact = contacts[k]
        else:
            ids = np.flatnonzero(band)
            contact = pts[ids[np.argmax(z[ids])], :2]
        rim_radial = contact - center_xy
        rim_radial /= max(1e-9, float(np.linalg.norm(rim_radial)))
        rim_point = np.array([contact[0], contact[1], z_top])

    elif anisotropy > 1.6 and np.linalg.norm(principal_center - center_xy) < 0.008:
        center_xy = principal_center

    return {
        "pos": np.array([center_xy[0], center_xy[1], 0.5 * (z_bot + z_top)]),
        "extent": extent, "z_bot": z_bot, "z_top": z_top,
        "cavity_drop_m": float(cavity_drop), "is_hollow": hollow,
        "solid_lid": solid_lid,
        "span_fit": "rim_required" if hollow and np.max(extent[:2]) > 0.075 else "direct",
        "rim_point": rim_point, "rim_radial_xy": rim_radial,
        "rim_candidates_xy": np.asarray(rim_candidates, dtype=float).reshape(-1, 2),
        "rim_scores": np.asarray(rim_scores, dtype=float),
        "minor_axis_xy": minor_axis, "masked_point_count": masked_count,
        "point_count": int(len(pts)),
    }


def solve_grasp_plan(
    entity: Dict[str, Any], ee_pos: np.ndarray, default_top_rot: np.ndarray
) -> Dict[str, Any]:
    """Choose a clearance-aware radial pinch or minor-axis center grasp."""
    pos = np.asarray(entity["pos"], dtype=float)
    ee = np.asarray(ee_pos, dtype=float)
    extent = np.asarray(entity.get("extent", [0.05, 0.05, 0.05]), dtype=float)
    base = np.asarray(default_top_rot, dtype=float)
    top = float(entity.get("z_top", pos[2] + 0.5 * extent[2]))
    bot = float(entity.get("z_bot", pos[2] - 0.5 * extent[2]))
    rim = bool(entity.get("is_hollow", False) and np.max(extent[:2]) > 0.075)

    if rim:
        contact = entity.get("rim_point")
        radial = entity.get("rim_radial_xy")
        candidates = np.asarray(entity.get("rim_candidates_xy", []), dtype=float)
        scores = np.asarray(entity.get("rim_scores", []), dtype=float)
        wrist = ee[:2] - pos[:2]
        separation = float(np.linalg.norm(wrist))

        # Re-evaluate visibility when the wrist moved after the depth probe.
        if candidates.ndim == 2 and len(candidates) == len(scores) and len(scores) >= 3:
            travel = np.linalg.norm(candidates - ee[:2], axis=1)
            cost = scores + 0.10 * travel
            if separation > 0.100:
                directions = candidates - pos[:2]
                directions /= np.maximum(np.linalg.norm(directions, axis=1)[:, None], 1e-9)
                facing = directions @ (wrist / separation)
                # Avoid the directly wrist-facing wall after lateral engagement.
                cost += 0.014 * np.maximum(facing - 0.35, 0.0)
            contact = candidates[int(np.argmin(cost))]
            radial = contact - pos[:2]

        if radial is not None:
            axis = np.asarray(radial, dtype=float)[:2].copy()
        elif contact is not None:
            axis = np.asarray(contact, dtype=float)[:2] - pos[:2]
        else:
            axis = wrist.copy()
        if np.linalg.norm(axis) < 1e-9:
            axis = np.array([0.0, 1.0])
        axis /= np.linalg.norm(axis)
        if contact is None:
            radius = 0.5 / np.linalg.norm(axis / np.maximum(extent[:2], 0.001))
            grasp_xy = pos[:2] + radius * axis
        else:
            grasp_xy = np.asarray(contact, dtype=float)[:2].copy()
        bite, jaw, approach = 0.018, 0.044, 0.120
    else:
        axis = np.asarray(entity.get("minor_axis_xy", [0.0, 1.0]), dtype=float)
        grasp_xy = pos[:2].copy()
        bite, jaw = 0.022, 0.078
        approach = 0.085 if top - bot < 0.032 else 0.120

    # Parallel jaw symmetry permits the minimum equivalent Z rotation.
    current = base[:2, 1]
    yaw = math.atan2(axis[1], axis[0]) - math.atan2(current[1], current[0])
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    c, s = math.cos(yaw), math.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    grasp_z = max(bot + 0.010, top - bite)

    return {
        "site_used": "rim" if rim else "center",
        "pre_jaw_m": jaw,
        "pre_pos": np.array([grasp_xy[0], grasp_xy[1], top + approach]),
        "grasp_pos": np.array([grasp_xy[0], grasp_xy[1], grasp_z]),
        "lift_pos": np.array([grasp_xy[0], grasp_xy[1], top + 0.140]),
        "rot_mat": rz @ base,
    }


def solve_place_plan(
    dest: Dict[str, Any], held_entity: Optional[Dict[str, Any]],
    ee_pos: np.ndarray, ee_rot: np.ndarray, default_top_rot: np.ndarray,
    depth_pts: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Place the payload center with measured base and grasp-offset clearance."""
    pos = np.asarray(dest["pos"], dtype=float)
    held = held_entity or {}
    held_dz_base = float((held_entity or {}).get("held_dz_base", 0.025))
    top = float(dest.get("z_top", pos[2] + 0.020))
    bot = float(dest.get("z_bot", pos[2] - 0.020))
    kind = dest.get("cli_class", "flat_support")
    front, flat = kind == "enclosed_cavity", kind == "flat_support"
    rotation = np.asarray(default_top_rot, dtype=float).copy()
    target_xy = pos[:2].copy()
    site = "center"

    if flat:
        drop_z = top + held_dz_base + 0.015
    elif front:
        drop_z = bot + held_dz_base + 0.025
    else:
        drop_z = max(bot + held_dz_base + 0.025, top + 0.015)

    # Search only observed interior regions; missing returns are not free space.
    if not flat and depth_pts is not None:
        cloud = np.asarray(depth_pts, dtype=float)
        if cloud.ndim == 2 and cloud.shape[1] == 3:
            cloud = cloud[np.all(np.isfinite(cloud), axis=1)]
            delta = cloud[:, :2] - pos[:2]
            inside = np.linalg.norm(delta, axis=1) <= 0.045
            if np.count_nonzero(inside) >= 4:
                delta, heights = delta[inside], cloud[inside, 2]
                quadrants = (
                    (delta[:, 0] >= 0).astype(int)
                    + 2 * (delta[:, 1] >= 0).astype(int)
                )
                scores = np.full(4, np.inf)
                for q in range(4):
                    samples = heights[quadrants == q]
                    if len(samples):
                        scores[q] = np.percentile(samples, 75)
                best = int(np.argmin(scores))
                direction = np.array([
                    1.0 if best & 1 else -1.0,
                    1.0 if best & 2 else -1.0,
                ])
                target_xy += direction * (0.026 / math.sqrt(2.0))
                site = "free_slot"

    # Transform the measured grasp-world offset into the release-world frame.
    tcp_offset = np.zeros(2)
    if held.get("held_grasp_dxy") is not None and held.get("held_grasp_rot") is not None:
        dxy = np.asarray(held["held_grasp_dxy"], dtype=float)
        grasp_rot = np.asarray(held["held_grasp_rot"], dtype=float)
        offset = np.array([dxy[0], dxy[1], 0.0])
        tcp_offset = ((rotation @ grasp_rot.T) @ offset)[:2]

    drop_xy = target_xy + tcp_offset
    drop_pos = np.array([drop_xy[0], drop_xy[1], drop_z])
    pre_pos = drop_pos.copy()
    if front:
        outward = np.asarray(ee_pos, dtype=float)[:2] - pos[:2]
        if np.linalg.norm(outward) < 1e-9:
            outward = np.array([0.0, -1.0])
        pre_pos[:2] += 0.150 * outward / np.linalg.norm(outward)
    else:
        pre_pos[2] = max(drop_z + 0.110, top + 0.140)

    return {
        "site_used": site, "approach": "front" if front else "top",
        "pre_pos": pre_pos, "drop_pos": drop_pos, "rot_mat": rotation,
    }


def solve_articulation_plan(
    entity: Dict[str, Any], action_dir: np.ndarray, dist_m: float,
    ee_pos: np.ndarray, default_top_rot: np.ndarray
) -> Dict[str, Any]:
    """Clamp above and below a horizontal bar using a pitched inward tool."""
    pos = np.asarray(entity["pos"], dtype=float)
    direction = np.asarray(action_dir, dtype=float).copy()
    default_rot = np.asarray(default_top_rot, dtype=float)
    direction /= max(1e-12, float(np.linalg.norm(direction)))
    up = np.array([0.0, 0.0, 1.0])

    d_xy = np.array([direction[0], direction[1], 0.0])
    if np.linalg.norm(d_xy) < 1e-9:
        d_xy = np.asarray(ee_pos, dtype=float) - pos
        d_xy[2] = 0.0
    if np.linalg.norm(d_xy) < 1e-9:
        d_xy = np.array([0.0, 1.0, 0.0])
    d_xy /= np.linalg.norm(d_xy)

    inward = -d_xy
    pitch = math.radians(15.0)
    z_ax = math.cos(pitch) * inward - math.sin(pitch) * up
    z_ax /= np.linalg.norm(z_ax)
    y_ax = up - np.dot(up, z_ax) * z_ax
    y_ax /= np.linalg.norm(y_ax)
    x_ax = np.cross(y_ax, z_ax)

    # Simultaneous X/Y reversal preserves handedness and forward direction.
    alignment = np.dot(x_ax, default_rot[:, 0]) + np.dot(y_ax, default_rot[:, 1])
    if alignment < 0:
        x_ax, y_ax = -x_ax, -y_ax
    rotation = np.column_stack((x_ax, y_ax, z_ax))
    engage = pos + 0.014 * z_ax

    return {
        "pre_jaw_m": 0.068,
        "pre_pos": pos - 0.120 * z_ax,
        "engage_pos": engage,
        "pull_end_pos": engage + direction * float(dist_m),
        "rot_mat": rotation,
    }


def solve_continuum_transport(
    fz_trace: np.ndarray, ty_trace: np.ndarray, tare_fz: float,
    dt_s: float, dist_m: float
) -> Dict[str, Any]:
    """Identify payload and slosh resonance from non-privileged wrist F/T."""
    fz = np.asarray(fz_trace, dtype=float).reshape(-1)
    ty = np.asarray(ty_trace, dtype=float).reshape(-1)
    dt = float(dt_s)

    # Exclude the pickup impulse; use a conservative fallback for invalid F/T.
    settled = fz[len(fz) // 3:]
    settled = settled[np.isfinite(settled)]
    mass_kg = 0.500
    if len(settled) and np.isfinite(tare_fz):
        mass_kg = abs(float(np.mean(settled)) - float(tare_fz)) / 9.81

    if mass_kg >= 0.500:
        fill, coaster = 90, "coaster_high"
        velocity, acceleration, jerk, bank = 0.34, 0.68, 5.5, 0.90
    elif mass_kg >= 0.375:
        fill, coaster = 75, "coaster_mid"
        velocity, acceleration, jerk, bank = 0.38, 0.85, 7.0, 0.85
    else:
        fill, coaster = 50, "coaster_low"
        velocity, acceleration, jerk, bank = 0.42, 1.15, 9.0, 0.70

    fn_hz = 2.925
    valid = np.isfinite(ty)
    if np.count_nonzero(valid) >= 8 and np.isfinite(dt) and dt > 0:
        nfft = 16384
        samples = np.arange(len(ty), dtype=float)
        signal = np.interp(samples, samples[valid], ty[valid])[:nfft]
        time = np.arange(len(signal), dtype=float)
        time -= np.mean(time)
        signal -= np.mean(signal)
        slope = np.dot(time, signal) / max(1e-12, float(np.dot(time, time)))
        residual = signal - slope * time
        window = np.hanning(len(residual))

        frequencies = np.fft.rfftfreq(nfft, d=dt)
        band = np.flatnonzero((frequencies >= 2.05) & (frequencies <= 3.80))
        raw = np.abs(np.fft.rfft(residual * window, n=nfft))

        if len(band) >= 3 and np.max(raw[band]) > 1e-12:
            spectrum = raw
            peak = int(band[np.argmax(raw[band])])
            low_band = (frequencies >= 0.30) & (frequencies < 2.05)
            low_power = float(np.max(raw[low_band])) if np.any(low_band) else 0.0
            edge = peak <= band[0] + 1 or peak >= band[-1] - 1

            # Torque curvature suppresses slow wrist motion, but can amplify
            # noise. Accept a replacement only with independent peak support.
            if edge or low_power > 1.5 * raw[peak]:
                curvature_trace = np.gradient(np.gradient(residual, dt), dt)
                derivative = np.abs(np.fft.rfft(curvature_trace * window, n=nfft))
                alt = int(band[np.argmax(derivative[band])])
                interior = band[0] + 1 < alt < band[-1] - 1
                boundary = max(derivative[band[0]], derivative[band[-1]])
                if (interior and derivative[alt] > 1e-12
                        and derivative[alt] > 1.03 * boundary
                        and raw[alt] >= 0.15 * raw[peak]):
                    spectrum, peak = derivative, alt

            fn_hz = float(frequencies[peak])
            if 0 < peak < len(spectrum) - 1:
                a, b, c = np.log(np.maximum(spectrum[peak - 1:peak + 2], 1e-18))
                curvature = a - 2.0 * b + c
                if curvature < -1e-12:
                    shift = float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))
                    fn_hz += shift / (nfft * dt)

    fn_hz = float(np.clip(fn_hz, 2.05, 3.80))
    return {
        "est_fill_pct": fill,
        "target_coaster": coaster,
        "slosh_fn_hz": fn_hz,
        "vel_limit": velocity,
        "acc_limit": acceleration,
        "jerk_limit": jerk,
        "shaper": f"ZV@{fn_hz:.2f}Hz",
        "bank_gain": bank,
    }