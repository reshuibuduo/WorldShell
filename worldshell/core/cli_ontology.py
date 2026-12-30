#!/usr/bin/env python3
"""cli_ontology.py - WorldShell Extensible Multi-Factor CLI Class Table, Sub-Anchor Geometry,
Fundamental CLI Atomic Units, and Self-Growing Class/Skill Registry.

Three Core Capabilities:
1. Rich Multi-Dimensional Physical CLI Factors (`CLIClassSpec`):
   - `span_fit` (`direct` vs `rim_required` when horizontal object diameter exceeds parallel-jaw span),
   - `pre_jaw_m` (pre-shaped jaw aperture so fingers never collide with neighbors or container rims),
   - `sites` (addressable 3D geometric sub-anchors: `.center`, `.rim`, `.handle`, `.cavity`, `.free_slot`, `.side`),
   - `approach`, `pitch_deg`, `roll_deg`, `yaw_mode` (`auto`, `minor_axis`, `radial`, `fixed`),
   - `stiffness` (`soft`, `med`, `stiff`), `force` (`gentle`, `firm`, `max`),
   - `compliance` (`none`, `hinge_arc`, `linear_rail`, `probe_contact`, `surface_slide`), `clear_z_m`.
2. Fundamental Composable CLI Atomic Units (`ATOMIC_CLI_UNITS`, chainable via `;`):
   - `jaw_unit`, `pose_unit`, `wrist_unit`, `compliance_unit`, `sense_unit`, `base_unit`
   - Plus runtime meta-primitives `def_class` and `def_cli`!
3. Bidirectional Self-Growing CLI Class & Verb Registry (`CLIOntologyEngine`):
   - Both `Vis2CLI` (from vision JSON patches) and the pure-text LLM (via `def_class` / `def_cli`) can define
     new physical object/mechanism classes and composite multi-unit CLI commands at runtime.
   - Templates containing zero hardcoded absolute scene coordinates (`--pos=`) that achieve verified
     non-privileged physical state transitions (real jaw grasp contact or real compliant displacement)
     are persisted with `flock` concurrency safety across episodes!
"""
import fcntl
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


ATOMIC_CLI_UNITS = [
    "pose_unit",
    "jaw_unit",
    "wrist_unit",
    "compliance_unit",
    "sense_unit",
    "base_unit",
    "def_class",
    "def_cli",
]

VALID_COMPOSITE_SEGMENT_HEADS = set(ATOMIC_CLI_UNITS) | {
    "grasp_vec",
    "carry_vec",
    "pull_vec",
    "push_vec",
    "turn_vec",
    "move_vec",
    "release_vec",
    "nav_vec",
    "park",
    "probe_contact",
    "grasp_rim",
    "place_free_slot",
    "insert_cavity",
}


def is_valid_composite_cli_body(body: str) -> bool:
    """Reject hallucinated Python/method syntax (e.g. `pose_unit.approach(...)`) so only valid shell CLI pipelines enter ontology."""
    segs = split_cli_pipeline(body)
    if not segs:
        return False
    for seg in segs:
        toks = seg.strip().split()
        if not toks:
            return False
        head = toks[0].lower()
        if "." in head or "(" in head or head not in VALID_COMPOSITE_SEGMENT_HEADS:
            return False
    return True


SEED_CLI_CLASSES: Dict[str, Dict[str, Any]] = {
    "compact_solid": {
        "base": "entity",
        "role_hint": "object",
        "grasp_site": "center",
        "sites": ["center", "side"],
        "pre_jaw_m": 0.068,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "minor_axis",
        "stiffness": "med",
        "force": "firm",
        "compliance": "none",
        "clear_z_m": 0.12,
        "keywords": ["can", "soup", "sauce", "box", "cheese", "butter", "block", "cube", "milk", "juice", "ketchup", "fruit", "bread"],
    },
    "rimmed_hollow": {
        "base": "compact_solid",
        "role_hint": "object",
        "grasp_site": "rim",
        "sites": ["rim", "center", "free_slot"],
        "pre_jaw_m": 0.052,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "radial",
        "stiffness": "med",
        "force": "firm",
        "compliance": "none",
        "clear_z_m": 0.14,
        "keywords": ["bowl", "pot", "pan", "colander", "skillet", "kettle", "pitcher"],
    },
    "handled_vessel": {
        "base": "rimmed_hollow",
        "role_hint": "object",
        "grasp_site": "rim",
        "sites": ["rim", "handle", "center"],
        "pre_jaw_m": 0.056,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "radial",
        "stiffness": "med",
        "force": "firm",
        "compliance": "none",
        "clear_z_m": 0.13,
        "keywords": ["mug", "cup", "moka", "teapot"],
    },
    "elongated_item": {
        "base": "compact_solid",
        "role_hint": "object",
        "grasp_site": "center",
        "sites": ["center"],
        "pre_jaw_m": 0.054,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "minor_axis",
        "stiffness": "med",
        "force": "firm",
        "compliance": "none",
        "clear_z_m": 0.12,
        "keywords": ["spoon", "fork", "knife", "utensil", "carrot", "eggplant", "cucumber", "banana", "bottle", "sandwich", "kebab", "waffle"],
    },
    "deep_receptacle": {
        "base": "entity",
        "role_hint": "container",
        "grasp_site": "free_slot",
        "sites": ["free_slot", "center", "rim"],
        "pre_jaw_m": 0.078,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "auto",
        "stiffness": "med",
        "force": "gentle",
        "compliance": "none",
        "clear_z_m": 0.16,
        "keywords": ["basket", "caddy", "bin", "sink", "basin", "tray"],
    },
    "flat_support": {
        "base": "entity",
        "role_hint": "container",
        "grasp_site": "free_slot",
        "sites": ["free_slot", "center"],
        "pre_jaw_m": 0.078,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "auto",
        "stiffness": "med",
        "force": "gentle",
        "compliance": "none",
        "clear_z_m": 0.12,
        "keywords": ["plate", "stove", "burner", "coaster", "mat", "counter", "table"],
    },
    "enclosed_cavity": {
        "base": "entity",
        "role_hint": "container",
        "grasp_site": "cavity",
        "sites": ["cavity", "free_slot", "center"],
        "pre_jaw_m": 0.075,
        "approach": "front",
        "pitch_deg": 18.0,
        "yaw_mode": "auto",
        "stiffness": "soft",
        "force": "gentle",
        "compliance": "none",
        "clear_z_m": 0.10,
        "keywords": ["interior", "microwave_interior", "drawer_interior", "cabinet_interior", "shelf", "oven_interior", "fridge_interior", "toaster"],
    },
    "prismatic_drawer": {
        "base": "entity",
        "role_hint": "handle",
        "grasp_site": "handle",
        "sites": ["handle", "center"],
        "pre_jaw_m": 0.062,
        "approach": "front",
        "pitch_deg": 20.0,
        "yaw_mode": "auto",
        "stiffness": "soft",
        "force": "firm",
        "compliance": "linear_rail",
        "clear_z_m": 0.08,
        "keywords": ["drawer", "rack", "slider", "sliding"],
    },
    "revolute_door_z": {
        "base": "entity",
        "role_hint": "handle",
        "grasp_site": "handle",
        "sites": ["handle", "center"],
        "pre_jaw_m": 0.062,
        "approach": "front",
        "pitch_deg": 20.0,
        "yaw_mode": "auto",
        "stiffness": "soft",
        "force": "firm",
        "compliance": "hinge_arc",
        "clear_z_m": 0.08,
        "keywords": ["cabinet", "fridge", "microwave_door", "door_handle"],
    },
    "revolute_door_xy": {
        "base": "entity",
        "role_hint": "handle",
        "grasp_site": "handle",
        "sites": ["handle", "center"],
        "pre_jaw_m": 0.062,
        "approach": "front",
        "pitch_deg": 22.0,
        "yaw_mode": "auto",
        "stiffness": "soft",
        "force": "firm",
        "compliance": "hinge_arc",
        "clear_z_m": 0.10,
        "keywords": ["oven_door", "toaster_oven", "dishwasher_door", "lid", "blender_lid", "mixer_head"],
    },
    "press_actuator": {
        "base": "entity",
        "role_hint": "button",
        "grasp_site": "center",
        "sites": ["center"],
        "pre_jaw_m": 0.004,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "auto",
        "stiffness": "soft",
        "force": "firm",
        "compliance": "probe_contact",
        "clear_z_m": 0.08,
        "keywords": ["button", "switch", "led", "lightbulb", "lever", "start_button"],
    },
    "rotary_actuator": {
        "base": "entity",
        "role_hint": "knob",
        "grasp_site": "center",
        "sites": ["center"],
        "pre_jaw_m": 0.048,
        "approach": "top",
        "pitch_deg": 0.0,
        "yaw_mode": "auto",
        "stiffness": "med",
        "force": "firm",
        "compliance": "none",
        "clear_z_m": 0.09,
        "keywords": ["knob", "dial", "faucet"],
    },
}


SEED_COMPOSITE_VERBS: Dict[str, Dict[str, Any]] = {
    "grasp_rim": {
        "params": ["target"],
        "body": "jaw_unit --width=0.052 ; pose_unit --anchor=$target.rim --rel=(0,0,0.11) --yaw=radial ; sense_unit --target=$target --cam=wrist ; pose_unit --anchor=$target.rim --rel=(0,0,-0.018) --yaw=radial --speed=0.16 ; jaw_unit --state=close --force=firm ; pose_unit --rel=(0,0,0.12)",
        "description": "Pinch the thin outer wall (.rim) of a wide bowl/pot/pan/mug radially",
        "source": "seed",
    },
    "place_free_slot": {
        "params": ["dest"],
        "body": "pose_unit --rel=(0,0,0.10) ; pose_unit --anchor=$dest.free_slot --rel=(0,0,0.15) ; pose_unit --anchor=$dest.free_slot --rel=(0,0,0.03) --speed=0.16 ; jaw_unit --state=open ; pose_unit --rel=(0,0,0.12)",
        "description": "Place held item into an unoccupied low-depth slot inside a basket/plate/container",
        "source": "seed",
    },
    "insert_cavity": {
        "params": ["dest"],
        "body": "pose_unit --anchor=$dest.cavity --approach=front --offset=(-0.14,0,0.02) --speed=0.18 ; pose_unit --anchor=$dest.cavity --approach=front --offset=(0,0,0.02) --speed=0.14 ; jaw_unit --state=open ; pose_unit --anchor=$dest.cavity --approach=front --offset=(-0.16,0,0.03)",
        "description": "Horizontally insert held item into an open drawer/microwave/cabinet cavity without hitting upper overhang",
        "source": "seed",
    },
}


def compute_jaw_align_yaw(desired_open_xy: np.ndarray, default_top_rot: Optional[np.ndarray]) -> float:
    """Compute minimal wrist Z-yaw delta in [-pi/2, +pi/2] so `(rot_z(dyaw) @ default_top_rot)[:2, 1]`
    (Franka Panda parallel-jaw finger-sliding axis) aligns with `desired_open_xy` on ANY robot base frame.
    """
    if default_top_rot is None:
        return 0.0
    y0 = np.asarray(default_top_rot[:2, 1], dtype=np.float64)
    dxy = np.asarray(desired_open_xy[:2], dtype=np.float64)
    if float(np.linalg.norm(y0)) < 1e-4 or float(np.linalg.norm(dxy)) < 1e-4:
        return 0.0
    th0 = math.atan2(float(y0[1]), float(y0[0]))
    thd = math.atan2(float(dxy[1]), float(dxy[0]))
    # Parallel jaws are 180-deg symmetric; wrap into [-pi/2, +pi/2] to avoid joint-7 lock!
    return float((thd - th0 + math.pi * 0.5) % math.pi - math.pi * 0.5)


def measure_3d_physical_factors(
    frame: Any,
    cx: float,
    cy: float,
    bbox: Optional[Sequence[float]],
    pos3: np.ndarray,
    ext3: np.ndarray,
) -> Dict[str, float]:
    """Measure non-privileged 3D physical CLI factors from RGB-D geometry & robot proprioception:
    - `min_xy_m`, `max_xy_m`, `height_m`, `aspect_xy`
    - `cavity_drop_m`: outer-ring Z minus inner-core Z (detects hollow bowls/mugs/baskets/cavities vs solid blocks!)
    - `reach_xy_m`, `reach_3d_m`: distance from robot EE / mobile base.
    """
    min_xy = float(min(ext3[0], ext3[1]))
    max_xy = float(max(ext3[0], ext3[1]))
    height_m = float(ext3[2])
    aspect_xy = float(max_xy / max(0.015, min_xy))
    reach_xy = float(np.linalg.norm(pos3[:2] - frame.ee_pos[:2]))
    reach_3d = float(np.linalg.norm(pos3 - frame.ee_pos))

    cavity_drop_m = 0.0
    if bbox is not None and len(bbox) == 4 and getattr(frame, "depth", None) is not None:
        H, W = frame.depth.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        ux1, ux2 = max(0, x1), min(W, x2)
        uy1, uy2 = max(0, y1), min(H, y2)
        bw, bh = ux2 - ux1, uy2 - uy1
        if bw >= 8 and bh >= 8:
            core_z: List[float] = []
            ring_z: List[float] = []
            uc = 0.5 * (ux1 + ux2)
            vc = 0.5 * (uy1 + uy2)
            rx = max(4.0, 0.5 * bw)
            ry = max(4.0, 0.5 * bh)
            sx = max(1, bw // 14)
            sy = max(1, bh // 14)
            for v in range(uy1, uy2, sy):
                for u in range(ux1, ux2, sx):
                    z = float(frame.depth[v, u])
                    if not (np.isfinite(z) and 0.05 < z < 5.5):
                        continue
                    nr = math.hypot((u - uc) / rx, (v - vc) / ry)
                    if nr > 0.96:
                        continue
                    p3 = frame.deproject_fn(u, v, z)
                    if p3 is None:
                        continue
                    if nr <= 0.36:
                        core_z.append(float(p3[2]))
                    elif 0.58 <= nr <= 0.95:
                        ring_z.append(float(p3[2]))
            if len(core_z) >= 3 and len(ring_z) >= 4:
                cavity_drop_m = max(0.0, float(np.percentile(ring_z, 80) - np.percentile(core_z, 30)))

    return {
        "min_xy_m": round(min_xy, 4),
        "max_xy_m": round(max_xy, 4),
        "height_m": round(height_m, 4),
        "aspect_xy": round(aspect_xy, 2),
        "cavity_drop_m": round(cavity_drop_m, 4),
        "reach_xy_m": round(reach_xy, 4),
        "reach_3d_m": round(reach_3d, 4),
    }


def split_cli_pipeline(cmd_line: str) -> List[str]:
    """Split a `;`-chained CLI unit pipeline while respecting quotes and `--body="..."`."""
    parts: List[str] = []
    buf: List[str] = []
    in_s = False
    in_d = False
    paren = 0
    for ch in cmd_line:
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif not in_s and not in_d:
            if ch in "([":
                paren += 1
            elif ch in ")]":
                paren = max(0, paren - 1)
            elif ch == ";" and paren == 0:
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


class CLIOntologyEngine:
    """Extensible & Self-Growing CLI Class Table + Atomic-Unit Macro Expander."""

    def __init__(self, persist_path: Optional[str] = None) -> None:
        self.persist_path = persist_path or os.environ.get(
            "WORLDSHELL_ONTOLOGY_PATH", "/tmp/worldshell_cli_ontology_grown.json"
        )
        self.classes: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in SEED_CLI_CLASSES.items()
        }
        self.composite_verbs: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in SEED_COMPOSITE_VERBS.items()
        }
        self.grown_classes_session: List[str] = []
        self.grown_verbs_session: List[str] = []
        self._pending_unverified_classes: List[str] = []
        self._pending_unverified_verbs: List[str] = []
        self._load_persisted()

    def _load_persisted(self) -> None:
        if not self.persist_path or not os.path.exists(self.persist_path):
            return
        try:
            with open(self.persist_path, "r", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                try:
                    data = json.load(f)
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            for cname, cspec in (data.get("grown_classes") or {}).items():
                if isinstance(cspec, dict):
                    self.classes[cname] = cspec
            for vname, vspec in (data.get("grown_verbs") or {}).items():
                if isinstance(vspec, dict) and vspec.get("body"):
                    self.composite_verbs[vname] = vspec
        except Exception:
            pass

    def promote_verified_growth(self, executed_verbs: Optional[Sequence[str]] = None) -> int:
        """Persist newly defined classes and ONLY those newly defined composite verbs that were ACTUALLY
        executed on this turn and achieved a verified non-privileged physical transition (zero bystander pollution!).
        """
        exec_set = set(v.lower() for v in (executed_verbs or []))
        ready_verbs = [vn for vn in self._pending_unverified_verbs if vn in exec_set]
        if not self._pending_unverified_classes and not ready_verbs:
            return 0
        if not self.persist_path:
            self._pending_unverified_classes.clear()
            for vn in ready_verbs:
                self._pending_unverified_verbs.remove(vn)
            return 0
        promoted = 0
        try:
            os.makedirs(os.path.dirname(self.persist_path) or "/tmp", exist_ok=True)
            with open(self.persist_path, "a+", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    f.seek(0)
                    raw = f.read().strip()
                    data = json.loads(raw) if raw else {"grown_classes": {}, "grown_verbs": {}}
                    gc = data.setdefault("grown_classes", {})
                    gv = data.setdefault("grown_verbs", {})
                    for cn in self._pending_unverified_classes:
                        if cn in self.classes:
                            gc[cn] = self.classes[cn]
                            promoted += 1
                    for vn in ready_verbs:
                        vspec = self.composite_verbs.get(vn)
                        body_s = str((vspec or {}).get("body", ""))
                        # Strict non-privileged invariant: forbid persisting absolute --pos= or hardcoded world --dir=
                        if vspec and "--pos=" not in body_s and "--dir=(" not in body_s:
                            gv[vn] = vspec
                            promoted += 1
                    f.seek(0)
                    f.truncate()
                    json.dump(data, f, indent=2)
                    f.flush()
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        self._pending_unverified_classes.clear()
        for vn in ready_verbs:
            if vn in self._pending_unverified_verbs:
                self._pending_unverified_verbs.remove(vn)
        return promoted

    def register_class(self, class_name: str, spec: Dict[str, Any], source: str = "runtime") -> str:
        cname = re.sub(r"[^a-z0-9_]+", "_", str(class_name).strip().lower()).strip("_")
        if not cname:
            return ""
        base_name = str(spec.get("base") or "compact_solid").strip().lower()
        merged = dict(self.classes.get(base_name, SEED_CLI_CLASSES["compact_solid"]))
        for k in (
            "role_hint", "grasp_site", "pre_jaw_m", "approach", "pitch_deg",
            "yaw_mode", "stiffness", "force", "compliance", "clear_z_m",
        ):
            if k in spec and spec[k] is not None:
                merged[k] = spec[k]
        if isinstance(spec.get("sites"), list) and spec["sites"]:
            merged["sites"] = [str(s).strip().lstrip(".") for s in spec["sites"]]
        elif merged.get("grasp_site") and merged["grasp_site"] not in merged.get("sites", []):
            merged["sites"] = [merged["grasp_site"]] + list(merged.get("sites", ["center"]))
        if isinstance(spec.get("keywords"), list):
            merged["keywords"] = [str(x).strip().lower() for x in spec["keywords"] if str(x).strip()]
        merged["base"] = base_name
        merged["source"] = source
        self.classes[cname] = merged
        if cname not in SEED_CLI_CLASSES:
            if cname not in self.grown_classes_session:
                self.grown_classes_session.append(cname)
            if cname not in self._pending_unverified_classes:
                self._pending_unverified_classes.append(cname)
        return cname

    def register_composite_verb(
        self, verb_name: str, body: str, params: Optional[List[str]] = None, description: str = "", source: str = "runtime"
    ) -> str:
        vname = re.sub(r"[^a-z0-9_]+", "_", str(verb_name).strip().lower()).strip("_")
        body_clean = (body or "").strip().strip('"').strip("'")
        if not vname or not body_clean or vname in ATOMIC_CLI_UNITS or not is_valid_composite_cli_body(body_clean):
            return ""
        if not params:
            # Auto-infer $param placeholders in order of first appearance
            found = []
            for m in re.finditer(r"\$([a-zA-Z_][a-zA-Z0-9_]*)", body_clean):
                p = m.group(1)
                if p not in found:
                    found.append(p)
            params = found or ["target"]
        self.composite_verbs[vname] = {
            "params": list(params),
            "body": body_clean,
            "description": description[:120] or f"Composite atomic-unit skill ({len(split_cli_pipeline(body_clean))} units)",
            "source": source,
        }
        if vname not in SEED_COMPOSITE_VERBS:
            if vname not in self.grown_verbs_session:
                self.grown_verbs_session.append(vname)
            if "--pos=" not in body_clean and vname not in self._pending_unverified_verbs:
                self._pending_unverified_verbs.append(vname)
        return vname

    def apply_vision_ontology_growth(self, parsed: Dict[str, Any]) -> List[str]:
        """Ingest `define_classes` and `define_cli_verbs` emitted by Vis2CLI visual compilation/audits."""
        if not isinstance(parsed, dict):
            return []
        notes: List[str] = []
        patch = parsed.get("cli_patch") if isinstance(parsed.get("cli_patch"), dict) else {}
        for src_dict in (parsed, patch):
            dc = src_dict.get("define_classes")
            if isinstance(dc, dict):
                for cname, cspec in list(dc.items())[:6]:
                    if isinstance(cspec, dict):
                        reg = self.register_class(cname, cspec, source="vis2cli")
                        if reg:
                            notes.append(f"+class:{reg}")
            dv = src_dict.get("define_cli_verbs")
            if isinstance(dv, dict):
                for vname, vspec in list(dv.items())[:6]:
                    if isinstance(vspec, str):
                        reg = self.register_composite_verb(vname, vspec, source="vis2cli")
                    elif isinstance(vspec, dict) and vspec.get("body"):
                        reg = self.register_composite_verb(
                            vname,
                            str(vspec["body"]),
                            params=vspec.get("params"),
                            description=str(vspec.get("description", "")),
                            source="vis2cli",
                        )
                    else:
                        reg = ""
                    if reg:
                        notes.append(f"+cli:{reg}")
        return notes

    def classify_entity(
        self,
        eid: str,
        role: str,
        extent: np.ndarray,
        explicit_class: str = "",
        physical_factors: Optional[Dict[str, float]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Assign an entity to its best CLI Class and compute instance-specific physical CLI factors."""
        ec = re.sub(r"[^a-z0-9_]+", "_", (explicit_class or "").strip().lower()).strip("_")
        pf = physical_factors or {}
        min_xy = float(pf.get("min_xy_m", min(extent[0], extent[1])))
        max_xy = float(pf.get("max_xy_m", max(extent[0], extent[1])))
        cav_drop = float(pf.get("cavity_drop_m", 0.0))
        chosen = ""
        hollow_kws = ("bowl", "mug", "cup", "pot", "pan", "colander", "skillet", "pitcher", "kettle", "teapot")
        if ec and ec in self.classes:
            # Geometric cross-check: a narrow sealed can/box (min_xy <= 0.068m and cavity_drop < 0.014m) is solid, not hollow!
            if (
                ec in ("rimmed_hollow", "handled_vessel")
                and (role or "object").lower() == "object"
                and min_xy <= 0.068
                and cav_drop < 0.014
                and not any(hk in eid.lower() for hk in hollow_kws)
            ):
                chosen = "compact_solid"
            else:
                chosen = ec
        else:
            # Match grown classes first so runtime specializations take precedence over generic seeds!
            ordered_names = [k for k in self.classes if k not in SEED_CLI_CLASSES] + list(SEED_CLI_CLASSES.keys())
            eid_l = eid.lower()
            role_l = (role or "object").lower()
            for cname in ordered_names:
                cspec = self.classes[cname]
                kws = cspec.get("keywords") or []
                if any(kw in eid_l for kw in kws):
                    # Disambiguate handle vs interior cavity
                    if "interior" in eid_l or "cavity" in eid_l or ("shelf" in eid_l and role_l == "container"):
                        if cname in ("prismatic_drawer", "revolute_door_z", "revolute_door_xy"):
                            continue
                    if "handle" in eid_l and cspec.get("role_hint") == "container":
                        continue
                    chosen = cname
                    break

            if not chosen:
                if role_l == "container":
                    chosen = "deep_receptacle" if (float(extent[2]) > 0.055 or cav_drop >= 0.025) else "flat_support"
                elif role_l == "handle":
                    chosen = "prismatic_drawer" if ("drawer" in eid_l or "rack" in eid_l or "slide" in eid_l) else "revolute_door_z"
                elif role_l in ("button", "switch"):
                    chosen = "press_actuator"
                elif role_l == "knob":
                    chosen = "rotary_actuator"
                else:
                    if min_xy > 0.074 or (cav_drop >= 0.018 and min_xy > 0.052):
                        chosen = "rimmed_hollow"
                    elif max_xy / max(0.015, min_xy) > 2.2:
                        chosen = "elongated_item"
                    else:
                        chosen = "compact_solid"

        spec = dict(self.classes[chosen])
        # Geometry & hollow-relief driven span_fit factor: ONLY require .rim on genuinely hollow vessels (or objects >8.0cm exceeding max Panda jaw opening)!
        is_truly_hollow = (cav_drop >= 0.016 and min_xy > 0.055) or any(hk in eid.lower() for hk in hollow_kws)
        span_fit = "direct"
        if chosen in ("rimmed_hollow", "handled_vessel") and is_truly_hollow:
            span_fit = "rim_required"
            spec["grasp_site"] = "rim"
            spec["yaw_mode"] = "radial"
            if "rim" not in spec.get("sites", []):
                spec["sites"] = ["rim"] + list(spec.get("sites", ["center"]))
            spec["pre_jaw_m"] = min(float(spec.get("pre_jaw_m", 0.054)), 0.056)
        elif spec.get("role_hint") == "object" and min_xy > 0.082 and is_truly_hollow:
            span_fit = "rim_required"
            spec["grasp_site"] = "rim"
            spec["yaw_mode"] = "radial"
            if "rim" not in spec.get("sites", []):
                spec["sites"] = ["rim"] + list(spec.get("sites", ["center"]))
            spec["pre_jaw_m"] = 0.054
        elif spec.get("role_hint") == "object":
            # Solid box/book/can/block: grasp .center across minor_axis with pre-shaped jaw aperture!
            if chosen in ("rimmed_hollow", "handled_vessel") and not is_truly_hollow:
                chosen = "compact_solid"
                spec = dict(self.classes[chosen])
            spec["grasp_site"] = "center"
            spec["yaw_mode"] = "minor_axis"
            spec["pre_jaw_m"] = float(np.clip(min_xy + 0.026, 0.040, 0.078))
        spec["span_fit"] = span_fit
        spec["cavity_drop_m"] = round(cav_drop, 4)
        return chosen, spec

    def expand_composite_call(self, verb: str, pos_args: List[str], flags: Dict[str, str]) -> Optional[List[str]]:
        vspec = self.composite_verbs.get(verb.lower())
        if not vspec:
            return None
        body = str(vspec["body"])
        params = vspec.get("params") or []
        bindings: Dict[str, str] = {}
        for idx, pname in enumerate(params):
            if pname in flags:
                bindings[pname] = flags[pname]
            elif idx < len(pos_args):
                bindings[pname] = pos_args[idx]
        if "to" in flags and "dest" not in bindings:
            bindings["dest"] = flags["to"]
        if "target" in flags and "target" not in bindings:
            bindings["target"] = flags["target"]
        for pname, val in bindings.items():
            clean_v = val if val.startswith("#") or pname not in ("target", "dest", "obj", "handle") else f"#{val}"
            body = body.replace(f"${pname}", clean_v)
        # Never allow unresolved $var placeholders to leak into execution
        if re.search(r"\$[a-zA-Z_]", body):
            return None
        return split_cli_pipeline(body)

    def format_ontology_header(self) -> str:
        grown_c = [k for k in self.classes if k not in SEED_CLI_CLASSES]
        verb_summaries = []
        for vn, vs in self.composite_verbs.items():
            ps = ",".join(f"${p}" for p in (vs.get("params") or []))
            tag = "*grown*" if vn not in SEED_COMPOSITE_VERBS else "macro"
            verb_summaries.append(f"{vn}({ps})[{tag}]")
        lines = [
            f"ATOMIC_CLI_UNITS (`;`-composable): {', '.join(ATOMIC_CLI_UNITS)}",
            f"COMPOSITE_CLI_VERBS: {' | '.join(verb_summaries[:10])}",
        ]
        if grown_c:
            lines.append(f"SELF_GROWN_CLASSES: {', '.join(grown_c[:12])}")
        return "\n".join(lines)


def update_entity_from_wrist_probe(
    ent: Dict[str, Any],
    frame: Any,
    ontology: CLIOntologyEngine,
    is_top: bool = True,
) -> bool:
    """Zero-contact Phase-0 / `sense_unit` Eye-in-Hand wrist RGB-D 3D probe:
    Measures zero-parallax 3D extent, hollow cavity relief (`cavity_drop_m`), minor-axis yaw,
    and exact `.rim` 3D wall point (`probed_rim_pos`), then updates the entity's CLI Class & physical factors!
    """
    if getattr(frame, "wrist_depth", None) is None or getattr(frame, "wrist_deproject_fn", None) is None:
        return False
    est = np.asarray(ent["pos"], dtype=np.float64)
    fg = frame.deproject_wrist_foreground(est, radius_m=0.115, is_top=is_top)
    if fg is None:
        return False

    fg_pos = np.asarray(fg["pos"], dtype=np.float64)
    if is_top and float(np.linalg.norm(fg_pos[:2] - est[:2])) <= 0.085:
        ent["pos"] = np.array([fg_pos[0], fg_pos[1], float(0.5 * (fg["z_top"] + fg["z_bot"]))], dtype=np.float64)
        ent["z_top"] = float(fg["z_top"])
        ent["z_bot"] = float(fg["z_bot"])
        if float(fg.get("spread_m", 0.0)) > 0.030:
            ent["yaw_deg"] = float(fg.get("yaw_deg", ent.get("yaw_deg", 0.0)))
    elif (not is_top) and float(np.linalg.norm(fg_pos - est)) <= 0.090:
        ent["pos"] = 0.20 * est + 0.80 * fg_pos

    # Sample dense wrist point cloud around entity (strictly ahead of TCP fingertips!) to measure true XY diameter, cavity relief & rim wall!
    if is_top:
        wd = frame.wrist_depth
        Hw, Ww = wd.shape[:2]
        c_pos = np.asarray(ent["pos"], dtype=np.float64)
        z_floor = float(ent["z_bot"])
        fwd_tcp = frame.ee_rot[:, 2]
        pts = []
        step = max(1, min(Hw, Ww) // 56)
        for v in range(0, Hw, step):
            for u in range(0, Ww, step):
                z = float(wd[v, u])
                if np.isfinite(z) and 0.035 < z < 0.65:
                    pw = frame.wrist_deproject_fn(u, v, z)
                    if pw is None:
                        continue
                    rel_ee = pw - frame.ee_pos
                    if float(np.dot(rel_ee, fwd_tcp)) < 0.024 and float(np.linalg.norm(rel_ee)) < 0.13:
                        continue
                    if pw[2] >= z_floor + 0.006 and float(np.linalg.norm(pw[:2] - c_pos[:2])) <= 0.115:
                        pts.append(pw)
        if len(pts) >= 12:
            arr = np.asarray(pts, dtype=np.float64)
            ext_xy = np.percentile(arr[:, :2], 95, axis=0) - np.percentile(arr[:, :2], 5, axis=0)
            ext_z = max(0.015, float(np.percentile(arr[:, 2], 96) - z_floor))
            ent["extent"] = np.array([max(0.02, float(ext_xy[0])), max(0.02, float(ext_xy[1])), ext_z], dtype=np.float64)
            c_xy = np.median(arr[:, :2], axis=0)
            r_all = np.linalg.norm(arr[:, :2] - c_xy, axis=1)
            r_max = max(0.025, float(np.percentile(r_all, 95)))
            core = arr[r_all <= 0.38 * r_max]
            ring = arr[(r_all >= 0.60 * r_max) & (r_all <= 0.98 * r_max)]
            cav_drop = 0.0
            if len(core) >= 4 and len(ring) >= 6:
                cav_drop = max(0.0, float(np.percentile(ring[:, 2], 82) - np.percentile(core[:, 2], 28)))
            pf = dict(ent.get("physical_factors") or {})
            pf["min_xy_m"] = round(float(min(ent["extent"][0], ent["extent"][1])), 4)
            pf["max_xy_m"] = round(float(max(ent["extent"][0], ent["extent"][1])), 4)
            pf["height_m"] = round(float(ent["extent"][2]), 4)
            pf["cavity_drop_m"] = round(cav_drop, 4)
            pf["probed_wrist"] = 1.0
            ent["physical_factors"] = pf

            # Extract high-Z rim point on the side facing the robot approach ray for millimeter-accurate .rim pinch!
            high_ring = arr[(r_all >= 0.55 * r_max) & (arr[:, 2] >= float(ent["z_top"]) - 0.022)]
            if len(high_ring) >= 4:
                ray_xy = np.asarray(ent.get("ray_xy", [1.0, 0.0]), dtype=np.float64)
                pref_dir = -ray_xy if float(np.linalg.norm(ray_xy)) > 0.3 else np.array([-1.0, 0.0], dtype=np.float64)
                pref_dir = pref_dir / max(1e-4, float(np.linalg.norm(pref_dir)))
                scores = (high_ring[:, :2] - c_xy) @ pref_dir
                top_k = high_ring[np.argsort(scores)[-max(3, len(high_ring) // 6):]]
                rim_xy = np.median(top_k[:, :2], axis=0)
                rdir = rim_xy - c_xy
                if float(np.linalg.norm(rdir)) > 1e-3:
                    rdir = rdir / float(np.linalg.norm(rdir))
                else:
                    rdir = pref_dir
                z_rim = max(z_floor + 0.012, float(ent["z_top"]) - 0.014)
                ent["probed_rim_pos"] = np.array([float(rim_xy[0]), float(rim_xy[1]), z_rim], dtype=np.float64)
                ent["probed_rim_radial_xy"] = np.array([float(rdir[0]), float(rdir[1])], dtype=np.float64)

            cname, cspec = ontology.classify_entity(
                ent["id"], ent["role"], ent["extent"], explicit_class=ent.get("cli_class", ""), physical_factors=pf
            )
            ent["cli_class"] = cname
            ent["class_spec"] = cspec

    ent["probed"] = True
    return True


def resolve_entity_sub_anchor(
    ent: Dict[str, Any],
    site: str,
    frame: Any,
    anchor_offset: np.ndarray,
    default_top_rot: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute exact 3D sub-anchor coordinates & rotational factors (`.center`, `.rim`, `.handle`, `.cavity`, `.free_slot`, `.side`)
    using ONLY non-privileged 3D RGB-D geometry and robot proprioception!
    """
    base_pos = np.asarray(ent["pos"], dtype=np.float64).copy() + anchor_offset
    ext = np.asarray(ent.get("extent", [0.05, 0.05, 0.05]), dtype=np.float64)
    cspec = ent.get("class_spec") or {}
    st = (site or "").strip().lower().lstrip(".")
    if not st or st == "auto":
        st = str(cspec.get("grasp_site") or "center")

    info: Dict[str, Any] = {
        "site": st,
        "yaw_rad": None,
        "pre_jaw_m": float(cspec.get("pre_jaw_m", 0.075)),
        "used_rim": False,
        "used_freeslot": False,
    }

    if st == "rim":
        # Prefer zero-parallax wrist-probed 3D rim wall point when available!
        if ent.get("probed_rim_pos") is not None and ent.get("probed_rim_radial_xy") is not None:
            p_rim = np.asarray(ent["probed_rim_pos"], dtype=np.float64).copy() + anchor_offset
            radial_dir = np.asarray(ent["probed_rim_radial_xy"], dtype=np.float64)
            info["yaw_rad"] = compute_jaw_align_yaw(radial_dir, default_top_rot)
            info["pre_jaw_m"] = min(info["pre_jaw_m"], 0.054)
            info["used_rim"] = True
            return p_rim, info

        # Fallback: compute thin outer rim point on the side facing the robot EE / camera, with radial jaw orientation!
        r_xy = float(np.clip(0.45 * max(ext[0], ext[1]), 0.032, 0.095))
        ray_xy = np.asarray(ent.get("ray_xy", [-1.0, 0.0]), dtype=np.float64)
        to_ee = frame.ee_pos[:2] - base_pos[:2]
        n_ee = float(np.linalg.norm(to_ee))
        if n_ee > 0.05:
            radial_dir = to_ee / n_ee
        elif float(np.linalg.norm(ray_xy)) > 1e-3:
            radial_dir = -ray_xy / float(np.linalg.norm(ray_xy))
        else:
            radial_dir = np.array([-1.0, 0.0], dtype=np.float64)
        rim_xy = base_pos[:2] + radial_dir * r_xy
        bbox = ent.get("bbox")
        if bbox is not None and len(bbox) == 4 and frame.depth is not None:
            H, W = frame.depth.shape[:2]
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            ux1, ux2 = max(0, x1), min(W, x2)
            uy1, uy2 = max(0, y1), min(H, y2)
            rim_pts = []
            sx = max(1, (ux2 - ux1) // 16)
            sy = max(1, (uy2 - uy1) // 16)
            for v in range(uy1, uy2, sy):
                for u in range(ux1, ux2, sx):
                    z = float(frame.depth[v, u])
                    if np.isfinite(z) and 0.05 < z < 5.5:
                        p3 = frame.deproject_fn(u, v, z)
                        if p3 is not None and p3[2] >= float(ent.get("z_top", base_pos[2])) - 0.025:
                            d_rad = float(np.linalg.norm(p3[:2] - base_pos[:2]))
                            if 0.025 <= d_rad <= 0.12:
                                rim_pts.append(p3)
            if len(rim_pts) >= 4:
                rarr = np.asarray(rim_pts, dtype=np.float64)
                scores = (rarr[:, :2] - base_pos[:2]) @ radial_dir
                best_idx = int(np.argmax(scores))
                rim_xy = rarr[best_idx, :2] + anchor_offset[:2]
                rd = rim_xy - base_pos[:2]
                if float(np.linalg.norm(rd)) > 1e-3:
                    radial_dir = rd / float(np.linalg.norm(rd))
        info["yaw_rad"] = compute_jaw_align_yaw(radial_dir, default_top_rot)
        info["pre_jaw_m"] = min(info["pre_jaw_m"], 0.054)
        info["used_rim"] = True
        z_rim = max(float(ent.get("z_bot", base_pos[2] - 0.02)) + 0.014, float(ent.get("z_top", base_pos[2])) - 0.014)
        return np.array([rim_xy[0], rim_xy[1], z_rim], dtype=np.float64), info

    if st == "free_slot":
        # Non-privileged depth-valley finder inside a receptacle so 2nd/3rd placed items avoid already-occupied peaks!
        bbox = ent.get("bbox")
        slot_pos = base_pos.copy()
        if bbox is not None and len(bbox) == 4 and frame.depth is not None:
            H, W = frame.depth.shape[:2]
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            bw, bh = max(8, x2 - x1), max(8, y2 - y1)
            ux1, ux2 = max(0, x1 + int(bw * 0.20)), min(W, x2 - int(bw * 0.20))
            uy1, uy2 = max(0, y1 + int(bh * 0.20)), min(H, y2 - int(bh * 0.20))
            if (ux2 - ux1) >= 6 and (uy2 - uy1) >= 6:
                # Evaluate 4 interior sub-quadrants and pick the one with lowest 75th-percentile world Z (least occupied!)
                mx = (ux1 + ux2) // 2
                my = (uy1 + uy2) // 2
                quads = [(ux1, uy1, mx, my), (mx, uy1, ux2, my), (ux1, my, mx, uy2), (mx, my, ux2, uy2)]
                best_z = 1e9
                best_xy = None
                for qx1, qy1, qx2, qy2 in quads:
                    qpts = []
                    for v in range(qy1, qy2, max(1, (qy2 - qy1) // 6)):
                        for u in range(qx1, qx2, max(1, (qx2 - qx1) // 6)):
                            z = float(frame.depth[v, u])
                            if np.isfinite(z) and 0.05 < z < 5.5:
                                p3 = frame.deproject_fn(u, v, z)
                                if p3 is not None and float(np.linalg.norm(p3[:2] - base_pos[:2])) <= max(0.14, 0.65 * max(ext[0], ext[1])):
                                    qpts.append(p3)
                    if len(qpts) >= 3:
                        qarr = np.asarray(qpts, dtype=np.float64)
                        qz = float(np.percentile(qarr[:, 2], 75))
                        if qz < best_z:
                            best_z = qz
                            best_xy = np.median(qarr[:, :2], axis=0)
                if best_xy is not None:
                    # Clamp shift from volumetric container center to <=2.8cm (or 24% of min width) so oblique wall pixels never drop onto container rim!
                    raw_delta = best_xy - base_pos[:2]
                    d_norm = float(np.linalg.norm(raw_delta))
                    max_shift = min(0.028, 0.24 * float(min(ext[0], ext[1])))
                    if d_norm > 1e-4:
                        slot_pos[:2] = base_pos[:2] + raw_delta * (min(d_norm, max_shift) / d_norm)
                        info["used_freeslot"] = True
        return slot_pos, info

    if st == "cavity":
        # Shift slightly inward along viewing ray into the open drawer / microwave / cabinet interior
        ray_xy = np.asarray(ent.get("ray_xy", [0.0, 0.0]), dtype=np.float64)
        if float(np.linalg.norm(ray_xy)) > 0.5:
            p_cav = base_pos.copy()
            p_cav[:2] = p_cav[:2] + 0.035 * ray_xy
            return p_cav, info
        return base_pos, info

    if st == "side":
        to_ee = frame.ee_pos[:2] - base_pos[:2]
        n_ee = float(np.linalg.norm(to_ee))
        side_xy = base_pos[:2] + (to_ee / n_ee) * (0.35 * min(ext[0], ext[1])) if n_ee > 1e-3 else base_pos[:2]
        return np.array([side_xy[0], side_xy[1], base_pos[2]], dtype=np.float64), info

    return base_pos, info
