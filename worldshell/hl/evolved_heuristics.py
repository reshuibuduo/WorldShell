"""evolved_heuristics.py - Generation 2 corrected geometric heuristics.

Uses observed point-cloud geometry, structural classifications, and robot
proprioception only. All distances are in metres.
"""

import math
import numpy as np
from typing import Any, Dict, List, Optional, Tuple


def extract_3d_factors(
    pts_world: np.ndarray, ee_pos: np.ndarray, ee_rot: np.ndarray, role: str
) -> Dict[str, Any]:
    """Isolate target geometry and distinguish solid tops from hollow rims."""
    tcp = np.asarray(ee_pos, dtype=float).reshape(3)
    rot = np.asarray(ee_rot, dtype=float).reshape(3, 3)
    pts = np.asarray(pts_world, dtype=float)

    fallback = {
        "pos": tcp - np.array([0.0, 0.0, 0.125]),
        "extent": np.full(3, 0.05),
        "z_bot": float(tcp[2] - 0.15),
        "z_top": float(tcp[2] - 0.10),
        "cavity_drop_m": 0.0,
        "is_hollow": False,
        "span_fit": "direct",
        "rim_point": None,
        "rim_radial_xy": None,
        "minor_axis_xy": np.array([0.0, 1.0]),
        "minor_width_m": 0.05,
        "geometry_valid": False,
        "point_count": 0,
        "masked_point_count": 0,
        "clutter_point_count": 0,
        "radial_void": False,
        "distributed_wall": False,
        "observed_core": False,
        "solid_lid": False,
    }

    if pts.ndim != 2 or pts.shape[1] != 3:
        return fallback

    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return fallback

    # Remove fingers and knuckles using the TCP forward direction.
    forward = rot[:, 2].copy()
    norm = float(np.linalg.norm(forward))
    if norm > 1e-9:
        relative = pts - tcp
        axial = relative @ (forward / norm)
        nearby = np.sum(relative * relative, axis=1) < 0.13**2
        self_mask = nearby & (axial < 0.024)
        fallback["masked_point_count"] = int(np.count_nonzero(self_mask))
        pts = pts[~self_mask]

    if not len(pts):
        return fallback

    # Isolate connected surfaces before computing bounds or cavity relief.
    # Vertical separation is weighted more strongly than lateral separation.
    original_count = len(pts)
    median_xy = np.median(pts[:, :2], axis=0)
    overhead = np.linalg.norm(tcp[:2] - median_xy) <= 0.10

    if overhead and len(pts) >= 16 and role in {"object", "container"}:
        scaled = pts * np.array([1.0, 1.0, 1.5])
        radius = 0.026
        cells = np.floor(scaled / radius).astype(np.int64)
        buckets = {}

        for i, cell in enumerate(cells):
            buckets.setdefault(tuple(cell), set()).add(i)

        offsets = [(a, b, c) for a in (-1, 0, 1)
                   for b in (-1, 0, 1) for c in (-1, 0, 1)]
        visited = np.zeros(len(pts), dtype=bool)
        components = []

        for seed in range(len(pts)):
            if visited[seed]:
                continue

            visited[seed] = True
            buckets[tuple(cells[seed])].discard(seed)
            component = [seed]
            cursor = 0

            while cursor < len(component):
                i = component[cursor]
                cursor += 1
                x, y, zc = cells[i]

                for a, b, c in offsets:
                    bucket = buckets.get((x + a, y + b, zc + c))
                    if not bucket:
                        continue

                    indices = np.fromiter(bucket, dtype=np.int64)
                    diff = scaled[indices] - scaled[i]
                    hits = indices[np.sum(diff * diff, axis=1) <= radius**2]

                    if len(hits):
                        visited[hits] = True
                        bucket.difference_update(hits.tolist())
                        component.extend(hits.tolist())

            if len(component) >= 8:
                indices = np.asarray(component, dtype=np.int64)
                cloud = pts[indices]
                lo, hi = np.percentile(cloud[:, :2], [2, 98], axis=0)
                center = 0.5 * (lo + hi)
                distance = float(np.linalg.norm(center - tcp[:2]))
                components.append((distance, indices, lo, hi, center))

        if components:
            distances = np.array([item[0] for item in components])
            nearest = float(np.min(distances))
            choices = np.flatnonzero(distances <= nearest + 0.003)
            sizes = [len(components[i][1]) for i in choices]
            best = int(choices[np.argmax(sizes)])
            _, selected, lo, hi, center = components[best]
            keep = [selected]

            # Preserve concentric floor/rim surfaces separated by missing
            # depth returns, without merging neighboring object footprints.
            for j, (_, indices, other_lo, other_hi, other_center) in enumerate(components):
                if j == best:
                    continue

                separation = float(np.linalg.norm(other_center - center))
                size = hi - lo
                other_size = other_hi - other_lo
                nested = (
                    (np.all(other_lo >= lo - 0.006) and np.all(other_hi <= hi + 0.006))
                    or (np.all(lo >= other_lo - 0.006) and np.all(hi <= other_hi + 0.006))
                )

                if separation <= 0.012 and nested and np.min(np.maximum(size, other_size)) > 0.055:
                    keep.append(indices)

            pts = pts[np.concatenate(keep)]

    count = len(pts)
    xy, z = pts[:, :2], pts[:, 2]
    trim = 1.0 if count >= 40 else 0.0

    lo, hi = np.percentile(xy, [trim, 100.0 - trim], axis=0)
    z_bot = float(np.percentile(z, 2.0 * trim))
    z_top = float(np.percentile(z, 100.0 - trim))
    center = 0.5 * (lo + hi)
    extent_xy = np.maximum(hi - lo, 0.015)
    min_xy = float(np.min(extent_xy))
    max_xy = float(np.max(extent_xy))
    delta = xy - center

    # Principal footprint direction determines the narrow jaw-closing axis.
    valid = np.all((xy >= lo - 0.003) & (xy <= hi + 0.003), axis=1)
    footprint = xy[valid] if np.count_nonzero(valid) >= 3 else xy
    minor = np.eye(2)[int(np.argmin(extent_xy))]

    if len(footprint) >= 3:
        centered = footprint - np.mean(footprint, axis=0)
        covariance = centered.T @ centered / len(footprint)
        values, vectors = np.linalg.eigh(covariance)

        if values[1] > 1e-10 and values[0] < 0.95 * values[1]:
            minor = vectors[:, 0].copy()

    if minor[0] < -1e-9 or (abs(minor[0]) <= 1e-9 and minor[1] < 0):
        minor = -minor

    projection = (footprint - center) @ minor
    bounds = np.percentile(projection, [trim, 100.0 - trim])
    minor_width = max(0.015, float(bounds[1] - bounds[0]))

    # Measure radial relief. The lower core percentile alone is insufficient:
    # a solid lid can coexist with bottom or table returns in the same crop.
    radii = np.linalg.norm(delta, axis=1)
    r_max = max(float(np.percentile(radii, 100.0 - 0.5 * trim)), 1e-9)
    r = radii / r_max
    core = r <= 0.38
    inner = r <= 0.55
    annulus = (r >= 0.58) & (r <= 0.98)
    outer = (r >= 0.58) & (r <= 1.06)
    shell = (r >= 0.78) & (r <= 1.06)

    observed_core = bool(np.any(core))
    wall_z = z_top
    drop = 0.0
    distributed = False
    radial_void = False
    solid_lid = False
    recessed_core = False

    if count >= 6 and r_max > 0.012 and np.count_nonzero(outer) >= 3:
        wall_z = float(np.percentile(z[outer], 80))

        if np.count_nonzero(annulus) >= 3:
            wall_z = max(wall_z, float(np.percentile(z[annulus], 80)))
        if np.count_nonzero(shell) >= 3:
            wall_z = max(wall_z, float(np.percentile(z[shell], 85)))

        angles = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2.0 * math.pi)
        sectors = np.floor(angles * 12.0 / (2.0 * math.pi)).astype(int)
        reference = core if observed_core else inner

        if np.any(reference):
            floor_z = float(np.percentile(z[reference], 30))
            elevated = outer & (z >= floor_z + 0.016)
            distributed = bool(
                np.count_nonzero(elevated) >= 4
                and len(np.unique(sectors[elevated])) >= 4
            )

            if distributed:
                wall_z = max(wall_z, float(np.percentile(z[elevated], 65)))

            raw_drop = max(0.0, wall_z - floor_z)
            core_upper = float(np.percentile(z[reference], 80))
            upper_drop = max(0.0, wall_z - core_upper)

            # A genuine opening has a recessed upper interior surface.
            # A box instead presents a populated top plane across its center,
            # even when lower returns make its apparent relief substantial.
            high_core = reference & (z >= wall_z - 0.009)
            high_inner = inner & (z >= wall_z - 0.009)
            core_count = int(np.count_nonzero(reference))
            high_count = int(np.count_nonzero(high_core))
            high_fraction = high_count / max(core_count, 1)
            high_coverage = len(np.unique(sectors[high_inner]))

            solid_lid = bool(
                (high_count >= 2 and high_fraction >= 0.18)
                or (high_count >= 3 and high_coverage >= 4)
                or (core_count >= 3 and upper_drop < 0.012)
            )

            recessed_core = bool(
                raw_drop >= 0.016 and upper_drop >= 0.012 and not solid_lid
            )

            # Suppress the false cavity measurement itself, not just the
            # classification, so downstream consumers cannot revive it.
            drop = min(raw_drop, upper_drop) if solid_lid else raw_drop

        # A well-sampled empty circular opening can be recognized even when
        # the camera cannot see a floor. A populated lid vetoes this path.
        p20, p80 = np.percentile(radii, [20, 80])
        radial_void = bool(
            not solid_lid
            and np.count_nonzero(shell) >= 8
            and len(np.unique(sectors[shell])) >= 7
            and np.mean(core) < 0.035
            and np.mean(shell) >= 0.50
            and p20 >= 0.65 * p80
            and min_xy >= 0.65 * max_xy
        )

    hollow = bool(
        role not in {"handle", "button", "switch", "knob"}
        and min_xy > 0.055
        and not solid_lid
        and (radial_void or (recessed_core and distributed))
    )

    # Select an actual elevated wall point, biased toward the approaching TCP.
    rim_point = None
    rim_radial = None

    if hollow:
        near = tcp[:2] - center
        length = float(np.linalg.norm(near))
        near = near / length if length > 0.005 else np.array([0.0, -1.0])
        half = 0.5 * extent_xy
        ellipse_r = np.linalg.norm(delta / half, axis=1)

        mask = (
            (ellipse_r >= 0.72) & (ellipse_r <= 1.12)
            & (radii >= 0.35 * min_xy) & (z >= wall_z - 0.010)
        )
        candidates = np.flatnonzero(mask)

        if len(candidates):
            directions = delta[candidates] / radii[candidates, None]
            scores = (
                0.50 * (directions @ near)
                - 0.35 * np.abs(ellipse_r[candidates] - 0.94)
                - 0.15 * np.minimum(np.abs(z[candidates] - wall_z) / 0.012, 2.0)
            )
            index = int(candidates[np.argmax(scores)])
            rim_point = pts[index].copy()
            rim_radial = delta[index] / radii[index]
        else:
            rim_radial = near
            radius = 0.92 / np.linalg.norm(near / half)
            rim_point = np.r_[center + radius * near, wall_z]

        z_top = max(z_top, wall_z)

    return {
        "pos": np.r_[center, 0.5 * (z_bot + z_top)],
        "extent": np.r_[extent_xy, max(0.015, z_top - z_bot)],
        "z_bot": float(z_bot),
        "z_top": float(z_top),
        "cavity_drop_m": float(drop),
        "is_hollow": hollow,
        "span_fit": "rim_required" if hollow and max_xy > 0.075 else "direct",
        "rim_point": rim_point,
        "rim_radial_xy": rim_radial,
        "minor_axis_xy": minor,
        "minor_width_m": minor_width,
        "geometry_valid": bool(count >= 3),
        "point_count": int(count),
        "masked_point_count": fallback["masked_point_count"],
        "clutter_point_count": int(original_count - count),
        "radial_void": radial_void,
        "distributed_wall": distributed,
        "observed_core": observed_core,
        "solid_lid": solid_lid,
    }


def solve_grasp_plan(
    entity: Dict[str, Any], ee_pos: np.ndarray, default_top_rot: np.ndarray
) -> Dict[str, Any]:
    """Plan a center grasp or radial rim pinch with sidewall engagement."""
    pos = np.asarray(entity["pos"], dtype=float).reshape(3)
    tcp = np.asarray(ee_pos, dtype=float).reshape(3)
    top_rot = np.asarray(default_top_rot, dtype=float).reshape(3, 3)
    extent = np.asarray(entity.get("extent", [0.05] * 3), dtype=float).reshape(3)

    z_bot, z_top = sorted([
        float(entity.get("z_bot", pos[2] - 0.02)),
        float(entity.get("z_top", pos[2] + 0.02)),
    ])
    min_xy = float(np.min(extent[:2]))
    max_xy = float(np.max(extent[:2]))
    drop = float(entity.get("cavity_drop_m", 0.0))
    kind = entity.get("cli_class", "")
    declared_rim = entity.get("span_fit") == "rim_required"
    measured = drop >= 0.016 and min_xy > 0.055

    if "distributed_wall" in entity and not entity["distributed_wall"]:
        measured = False

    hollow = bool(
        measured or entity.get("is_hollow", False)
        or entity.get("radial_void", False) or declared_rim
        or kind in {"rimmed_hollow", "handled_vessel"}
    )

    # Solid surface evidence overrides apparent relief from mixed returns.
    if kind in {"compact_solid", "flat_support"} or entity.get("solid_lid", False):
        hollow = False
    if drop < 0.014 and entity.get("observed_core", False) and not entity.get("radial_void", False):
        hollow = False

    use_rim = hollow and (declared_rim or max_xy > 0.075)
    target = pos[:2].copy()
    contact_top = z_top

    axis = entity.get("minor_axis_xy")
    if axis is None:
        axis = np.eye(2)[int(np.argmin(extent[:2]))]
    desired = np.asarray(axis, dtype=float).reshape(2).copy()

    if use_rim:
        half = np.maximum(0.5 * extent[:2], 0.008)
        radial = tcp[:2] - pos[:2]

        if entity.get("rim_radial_xy") is not None:
            supplied = np.asarray(entity["rim_radial_xy"], dtype=float).reshape(2)
            if np.all(np.isfinite(supplied)) and np.linalg.norm(supplied) > 1e-9:
                radial = supplied.copy()

        length = float(np.linalg.norm(radial))
        radial = radial / length if length > 1e-6 else np.array([0.0, -1.0])
        observed_radius = None

        if entity.get("rim_point") is not None:
            rim = np.asarray(entity["rim_point"], dtype=float).reshape(3)
            offset = rim[:2] - pos[:2]
            radius = float(np.linalg.norm(offset))
            normalized = float(np.linalg.norm(offset / half))

            if (np.all(np.isfinite(rim)) and radius >= 0.35 * min_xy
                    and 0.70 <= normalized <= 1.15 and rim[2] >= z_top - 0.020):
                radial = offset / radius
                observed_radius = radius
                contact_top = float(np.clip(rim[2], z_top - 0.012, z_top))

        outer_radius = 1.0 / float(np.linalg.norm(radial / half))
        radius = 0.92 * outer_radius if observed_radius is None else float(
            np.clip(observed_radius, 0.78 * outer_radius, outer_radius)
        )

        target = pos[:2] + radial * radius
        desired = radial
        site, jaw, bite = "rim", 0.044, 0.018
    else:
        width = float(entity.get("minor_width_m", min_xy))
        site = "center"
        jaw = float(np.clip(width + 0.018, 0.040, 0.078))
        bite = 0.022

    # Engage vertical sidewalls rather than closing at the visible lid.
    grasp_z = min(contact_top, max(contact_top - bite, z_bot + 0.010))

    # Panda column 1 is the jaw-opening axis. Parallel jaws have pi symmetry.
    initial = top_rot[:2, 1]
    rotation = top_rot.copy()

    if (np.all(np.isfinite(desired)) and np.linalg.norm(desired) > 1e-9
            and np.linalg.norm(initial) > 1e-9):
        theta = math.atan2(desired[1], desired[0])
        theta0 = math.atan2(initial[1], initial[0])
        yaw = (theta - theta0 + math.pi / 2) % math.pi - math.pi / 2
        c, s = math.cos(yaw), math.sin(yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        rotation = rz @ top_rot

    return {
        "site_used": site,
        "pre_jaw_m": float(jaw),
        "pre_pos": np.r_[target, z_top + 0.12],
        "grasp_pos": np.r_[target, grasp_z],
        "lift_pos": np.r_[target, z_top + 0.14],
        "rot_mat": rotation,
    }


def solve_place_plan(
    dest: Dict[str, Any], held_entity: Optional[Dict[str, Any]],
    ee_pos: np.ndarray, ee_rot: np.ndarray, default_top_rot: np.ndarray,
    depth_pts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Place the held object's center with obstacle and base clearance."""
    pos = np.asarray(dest["pos"], dtype=float).reshape(3)
    tcp = np.asarray(ee_pos, dtype=float).reshape(3)
    current = np.asarray(ee_rot, dtype=float).reshape(3, 3)
    top_rot = np.asarray(default_top_rot, dtype=float).reshape(3, 3)

    z_bot, z_top = sorted([
        float(dest.get("z_bot", pos[2] - 0.02)),
        float(dest.get("z_top", pos[2] + 0.02)),
    ])
    extent = np.asarray(dest.get("extent", [0.14, 0.14, 0.10]), dtype=float).reshape(3)
    held = held_entity or {}
    base = float(held.get("held_dz_base", 0.025))
    base = max(0.0, base) if np.isfinite(base) else 0.025

    kind = dest.get("cli_class", "")
    flat = kind == "flat_support"
    enclosed = kind == "enclosed_cavity"
    deep = bool(
        kind == "deep_receptacle"
        or (not flat and not enclosed and z_top - z_bot >= 0.045
            and not dest.get("solid_lid", False)
            and (dest.get("is_hollow", False)
                 or float(dest.get("cavity_drop_m", 0.0)) >= 0.016))
    )

    rotation = top_rot.copy()
    if np.all(np.isfinite(current)) and np.dot(current[:, 2], top_rot[:, 2]) > 0.95:
        rotation = current.copy()

    target = pos[:2].copy()
    site = "center"
    approach = "front" if enclosed else "top"

    # Compare observed interior quadrants. Missing observations are not
    # evidence of free space; prefer low, measured regions.
    if depth_pts is not None and not flat and not enclosed:
        pts = np.asarray(depth_pts, dtype=float)

        if pts.ndim == 2 and pts.shape[1] == 3:
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            delta = pts[:, :2] - pos[:2]
            inside = (np.linalg.norm(delta, axis=1) <= 0.045) & (pts[:, 2] >= z_bot - 0.025)
            delta, heights = delta[inside], pts[inside, 2]

            if len(heights) >= 4:
                directions = np.array([[1., 1.], [-1., 1.], [1., -1.], [-1., -1.]])
                directions /= math.sqrt(2.0)
                quadrant = (delta[:, 0] < 0).astype(int) + 2 * (delta[:, 1] < 0).astype(int)
                scores = np.full(4, np.inf)

                for i in range(4):
                    samples = heights[quadrant == i]
                    if len(samples):
                        scores[i] = float(np.percentile(samples, 75))

                valid = np.isfinite(scores)
                if np.count_nonzero(valid) >= 2 and np.ptp(scores[valid]) >= 0.006:
                    lowest = float(np.min(scores[valid]))
                    options = np.flatnonzero(valid & (scores <= lowest + 0.002))
                    weights = np.where(valid, scores - lowest, 0.0)
                    occupied = weights @ directions
                    chosen = int(options[np.argmin(directions[options] @ occupied)])
                    direction = directions[chosen]
                    shift = min(0.028, 0.24 * float(np.min(extent[:2])))

                    if held.get("extent") is not None:
                        size = np.asarray(held["extent"], dtype=float).reshape(3)
                        clearance = 0.5 * (extent[:2] - size[:2]) - 0.005
                        shift = min(shift, float(np.min(clearance / np.abs(direction))))

                    if shift > 0.001:
                        target += shift * direction
                        site = "free_slot"

    # Release above the support surface or receptacle mouth as appropriate.
    if enclosed:
        drop_z = z_bot + base + 0.025
    elif deep:
        drop_z = max(z_bot + base + 0.025, z_top + 0.015)
    else:
        drop_z = z_top + base + 0.015

    # Transform the measured TCP-minus-object-center offset from the grasp
    # frame to the planned release frame before positioning the TCP.
    tcp_offset = np.zeros(2)

    if held.get("held_grasp_dxy") is not None:
        dxy = np.asarray(held["held_grasp_dxy"], dtype=float).reshape(-1)

        if len(dxy) >= 2 and np.all(np.isfinite(dxy[:2])):
            tcp_offset = dxy[:2].copy()

            if held.get("held_grasp_rot") is not None:
                grasp_rot = np.asarray(held["held_grasp_rot"], dtype=float)

                if grasp_rot.size == 9 and np.all(np.isfinite(grasp_rot)):
                    transform = rotation @ grasp_rot.reshape(3, 3).T
                    tcp_offset = (transform @ np.r_[dxy[:2], 0.0])[:2]

    drop_xy = target + tcp_offset
    drop_pos = np.r_[drop_xy, drop_z]

    # Stage enclosed insertions horizontally to avoid overhead obstruction.
    if enclosed:
        outward = tcp[:2] - target
        length = float(np.linalg.norm(outward))
        outward = outward / length if length > 0.01 else np.array([0.0, -1.0])
        half = 0.5 * np.maximum(extent[:2], 0.02)
        boundary = float(np.min(half / np.maximum(np.abs(outward), 1e-9)))
        staging = max(0.12, boundary + 0.055)
        pre_pos = np.r_[drop_xy + staging * outward, drop_z]
    else:
        pre_z = max(drop_z + 0.10, z_top + base + 0.12)
        pre_pos = np.r_[drop_xy, pre_z]

    return {
        "site_used": site,
        "approach": approach,
        "pre_pos": pre_pos,
        "drop_pos": drop_pos,
        "rot_mat": rotation,
    }