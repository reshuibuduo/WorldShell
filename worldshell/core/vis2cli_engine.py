#!/usr/bin/env python3
"""vis2cli_engine.py - WorldShell v4 Bidirectional Vision<->CLI (`Vis2CLI`) & Confidence-Gated Sparse Vision Engine.

Core Paradigm (`WorldShell v4`):
1. Every routine pure-text CLI turn emits BOTH a parameterized vector command AND a self-confidence score:
       grasp_vec #carrot --vel=0.22 | conf=0.92
2. `VisionGatePolicy` (the TOOL / OS kernel — NOT blind guessing!) decides whether to open 1 sparse visual frame:
   - Before execution: intercepts if `model_conf < conf_threshold` OR on unverified `done` (Pre-`done` Self-Audit).
   - After execution: triggers if real physical telemetry reports `[TRAP_BLOCKED]` (`track_err > 35mm`),
     3D depth-diff outside spill (`[TRAP_SPILL_3D]`), or `2-TRAP` consecutive failures.
3. When opened, `VisualOverlayRenderer` projects current `#entity` boxes, `X last_cmd`, and `O actual_ee`
   (with tracking-error arrow) onto the single live RGB frame using generic camera intrinsics/extrinsics.
4. Local `Qwen/Qwen4-35B-A3B` (native Vision Encoder ON via vLLM, ~0.9s, $0.00 API cost) inspects the single
   annotated frame and emits a structured `cli_patch` that REVERSE-MUTATES the active CLI itself:
   - `rebind_anchor`: persistent 3D target anchor offsets per entity
   - `entity_schema`: live affordances, physical constraints, and drop-margin scales
   - `guardrails`: live motion/force curve scaling (`vel_scale`, `acc_scale`, `jerk_scale`, `clear_z_add`, `grip_delta`, `require_park_ee`)
   - `verbs_enable` / `verbs_disable`: dynamic action-surface pruning/highlighting
   - `define_alias`: scene-scoped temporary shell macros
5. Image tokens are NEVER kept in the pure-text CLI conversation history; the next turn immediately resumes
   at ~80ms TTFT with 0 runtime vision tokens!

NOTE: Intentionally avoids `from __future__ import annotations` and `@dataclass` for LADDER dynamic module loading.
"""
import base64
import io
import json
import math
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openai
import PIL.Image
import PIL.ImageDraw

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from llm_clients import AstraSparseCompiler, extract_json_payload


def parse_cli_and_confidence(raw_line: str, default_conf: float = 0.80) -> Tuple[str, float, str]:
    """Parse `<cli_cmd> | conf=0.85 [| reason]` -> `(clean_cmd, conf in [0,1], reason)`."""
    s = (raw_line or "").strip()
    reason = ""
    conf = float(default_conf)

    # Check pipe-delimited `| conf=0.xx` first
    m = re.search(r"\|\s*conf\s*=\s*([0-9]*\.?[0-9]+)(?:\s*\|\s*(.*))?$", s, flags=re.IGNORECASE)
    if m:
        try:
            conf = float(m.group(1))
        except ValueError:
            conf = default_conf
        reason = (m.group(2) or "").strip()
        s = s[: m.start()].strip()
    else:
        # Also accept `--conf=0.xx` or `conf=0.xx` at end of command
        m2 = re.search(r"(?:--)?conf\s*=\s*([0-9]*\.?[0-9]+)\b", s, flags=re.IGNORECASE)
        if m2:
            try:
                conf = float(m2.group(1))
            except ValueError:
                conf = default_conf
            s = (s[: m2.start()] + " " + s[m2.end() :]).strip()

    if conf > 1.0 and conf <= 100.0:
        conf = conf / 100.0
    conf = float(max(0.0, min(1.0, conf)))
    return s, conf, reason


class VisionGatePolicy:
    """Tool-side Confidence & Physical-Telemetry Gate deciding when to open 1 sparse visual frame."""

    def __init__(
        self,
        conf_threshold: float = 0.72,
        max_sparse_calls: int = 5,
        min_conf_cooldown_turns: int = 1,
    ) -> None:
        self.conf_threshold = float(conf_threshold)
        self.max_sparse_calls = int(max_sparse_calls)
        self.min_conf_cooldown_turns = int(min_conf_cooldown_turns)

        self.sparse_calls_used = 0
        self.last_vision_turn = -99
        self.verified_since_last_action = True
        self.pre_done_audits = 0
        self.max_pre_done_audits = 2

        # Detailed trigger accounting
        self.calls_t0 = 0
        self.calls_conf_gate = 0
        self.calls_blocked = 0
        self.calls_spill = 0
        self.calls_2trap = 0
        self.calls_audit = 0
        self.calls_explicit = 0
        self.conf_history: List[float] = []

    @property
    def budget_remaining(self) -> int:
        return max(0, self.max_sparse_calls - self.sparse_calls_used)

    def mark_physical_action(self) -> None:
        self.verified_since_last_action = False

    def record_conf(self, conf: float) -> None:
        self.conf_history.append(float(conf))

    def should_open_before_exec(
        self, model_conf: float, turn_idx: int, cmd_verb: str
    ) -> Tuple[bool, str]:
        """Decide BEFORE executing a CLI command whether the tool should intercept & open 1 sparse visual frame."""
        if self.budget_remaining <= 0:
            return False, ""
        v = cmd_verb.strip().lower()
        if v in ("cal_vision", "recompile_dom"):
            return True, "explicit_cal_vision"
        if v in ("done", "exit", "quit"):
            if (not self.verified_since_last_action) and (self.pre_done_audits < self.max_pre_done_audits):
                return True, "pre_done_audit"
            return False, ""
        if v in ("status", "ls", "probe_vec", "probe_contact", "park"):
            return False, ""
        # Confidence-gated pre-action interception: prevent blind mistakes when LLM itself is uncertain!
        if (
            self.conf_threshold > 0.0
            and model_conf < self.conf_threshold
            and (turn_idx - self.last_vision_turn) > self.min_conf_cooldown_turns
        ):
            return True, f"low_confidence({model_conf:.2f}<{self.conf_threshold:.2f})"
        return False, ""

    def should_open_after_exec(
        self, anomaly_tag: str, consecutive_traps: int
    ) -> Tuple[bool, str]:
        """Decide AFTER executing a CLI command whether physical telemetry requires 1 sparse visual calibration."""
        if self.budget_remaining <= 0:
            return False, ""
        if anomaly_tag == "TRAP_BLOCKED":
            return True, "trap_blocked"
        if anomaly_tag == "TRAP_PLACE_SPILL_3D":
            return True, "trap_spill_3d"
        if consecutive_traps >= 2:
            return True, f"double_trap({consecutive_traps})"
        return False, ""

    def record_sparse_call(self, reason: str, turn_idx: int) -> None:
        self.sparse_calls_used += 1
        self.last_vision_turn = turn_idx
        self.verified_since_last_action = True
        if reason.startswith("low_confidence"):
            self.calls_conf_gate += 1
        elif reason == "trap_blocked":
            self.calls_blocked += 1
        elif reason == "trap_spill_3d":
            self.calls_spill += 1
        elif reason.startswith("double_trap"):
            self.calls_2trap += 1
        elif reason == "pre_done_audit":
            self.calls_audit += 1
            self.pre_done_audits += 1
        else:
            self.calls_explicit += 1

    def telemetry(self) -> Dict[str, Any]:
        return {
            "conf_threshold": self.conf_threshold,
            "max_sparse_calls": self.max_sparse_calls,
            "sparse_calls_used": self.sparse_calls_used,
            "calls_t0": self.calls_t0,
            "calls_conf_gate": self.calls_conf_gate,
            "calls_blocked": self.calls_blocked,
            "calls_spill": self.calls_spill,
            "calls_2trap": self.calls_2trap,
            "calls_audit": self.calls_audit,
            "calls_explicit": self.calls_explicit,
            "mean_model_conf": round(float(np.mean(self.conf_history)), 3) if self.conf_history else 1.0,
            "min_model_conf": round(float(np.min(self.conf_history)), 3) if self.conf_history else 1.0,
        }


class VisualOverlayRenderer:
    """Purely generic 3D->2D camera projection overlay drawing #DOM boxes, X last_cmd, and O actual_ee."""

    @staticmethod
    def render_annotated_frame(
        rgb: np.ndarray,
        project_fn: Optional[Callable[[np.ndarray], Optional[Tuple[int, int]]]] = None,
        entities_3d: Optional[Dict[str, Dict[str, Any]]] = None,
        last_cmd_xyz: Optional[np.ndarray] = None,
        actual_ee_map: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        img = PIL.Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
        if project_fn is None:
            return np.asarray(img, dtype=np.uint8)
        W, H = img.size
        draw = PIL.ImageDraw.Draw(img)

        def _in_img(uv: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
            if uv is None:
                return None
            u, v = int(round(uv[0])), int(round(uv[1]))
            if 0 <= u < W and 0 <= v < H:
                return (u, v)
            return None

        # 1) Project known World-DOM entities
        if entities_3d:
            for hid, info in entities_3d.items():
                pos = info.get("pos")
                if pos is None:
                    continue
                uv = _in_img(project_fn(np.asarray(pos, dtype=np.float64)))
                if uv is None:
                    continue
                u, v = uv
                col = (50, 220, 120) if info.get("role") == "container" else (255, 215, 0)
                r = 7
                draw.ellipse((u - r, v - r, u + r, v + r), outline=col, width=2)
                draw.text((min(W - 60, u + 8), max(2, v - 10)), f"#{hid}", fill=col)

        # 2) Project last_cmd target (`X` in red)
        cmd_uv = _in_img(project_fn(np.asarray(last_cmd_xyz, dtype=np.float64))) if last_cmd_xyz is not None else None
        if cmd_uv is not None:
            u, v = cmd_uv
            s = 8
            draw.line((u - s, v - s, u + s, v + s), fill=(255, 60, 60), width=3)
            draw.line((u - s, v + s, u + s, v - s), fill=(255, 60, 60), width=3)
            draw.text((min(W - 70, u + 9), min(H - 14, v + 4)), "X_cmd", fill=(255, 80, 80))

        # 3) Project actual end-effector(s) (`O` in cyan) + error vector line to `X_cmd`
        if actual_ee_map:
            for label, ee_xyz in actual_ee_map.items():
                if ee_xyz is None:
                    continue
                ee_uv = _in_img(project_fn(np.asarray(ee_xyz, dtype=np.float64)))
                if ee_uv is None:
                    continue
                u, v = ee_uv
                r = 8
                draw.ellipse((u - r, v - r, u + r, v + r), outline=(0, 235, 255), width=2)
                draw.text((max(2, u - 26), max(2, v - 16)), f"O_{label}", fill=(0, 235, 255))
                if cmd_uv is not None and math.hypot(cmd_uv[0] - u, cmd_uv[1] - v) > 12:
                    draw.line((u, v, cmd_uv[0], cmd_uv[1]), fill=(255, 120, 40), width=2)

        return np.asarray(img, dtype=np.uint8)


class DynamicCLIRuntime:
    """Vis2CLI Runtime State: holds live visually-mutated anchors, guardrails, entity schemas, verbs & aliases."""

    def __init__(self, base_verbs: Sequence[str]) -> None:
        self.base_verbs = list(base_verbs)
        self.enabled_verbs: List[str] = list(base_verbs)
        self.disabled_verbs: List[str] = []

        # Visually-tunable global motion/force profile guardrails
        self.vel_scale = 1.0
        self.acc_scale = 1.0
        self.jerk_scale = 1.0
        self.clear_z_add = 0.0
        self.grip_delta = 0.0
        self.require_park_ee: List[str] = []

        # Per-entity visually bound anchors, affordances, constraints & drop-margin scales
        self.anchor_offsets: Dict[str, np.ndarray] = {}
        self.entity_affordances: Dict[str, str] = {}
        self.entity_constraints: Dict[str, List[str]] = {}
        self.entity_margin_scale: Dict[str, float] = {}

        # Scene-scoped temporary shell aliases defined by vision
        self.aliases: Dict[str, str] = {}
        self.patches_applied = 0
        self.last_visual_diagnosis = ""

    def get_anchor_offset(self, hid: str) -> np.ndarray:
        return self.anchor_offsets.get(hid, np.zeros(3, dtype=np.float64)).copy()

    def clear_entity_anchor(self, hid: str) -> None:
        """Expire stale grasp/target offset whenever a movable entity physically relocates or changes state."""
        self.anchor_offsets.pop(hid, None)

    def get_margin_scale(self, hid: str) -> float:
        return float(self.entity_margin_scale.get(hid, 1.0))

    def expand_alias(self, cmd_line: str) -> str:
        parts = cmd_line.strip().split(None, 1)
        if not parts:
            return cmd_line
        first = parts[0].lstrip("+$ ")
        if first in self.aliases:
            rest = (" " + parts[1]) if len(parts) > 1 else ""
            return (self.aliases[first] + rest).strip()
        return cmd_line

    def is_verb_disabled(self, verb: str) -> bool:
        return verb.lower() in self.disabled_verbs

    def apply_vis2cli_patch(self, parsed: Any, known_ids: Sequence[str]) -> List[str]:
        """Apply structured `cli_patch` + entity affordances from a sparse visual frame -> returns human-readable diff."""
        if not isinstance(parsed, dict):
            return []
        notes: List[str] = []
        diag = str(parsed.get("visual_diagnosis", "") or "").strip()
        if diag:
            self.last_visual_diagnosis = diag

        # 1) Entity-level affordances / constraints from `entities` list
        raw_ents = parsed.get("entities")
        if isinstance(raw_ents, list):
            for it in raw_ents:
                if not isinstance(it, dict):
                    continue
                hid = str(it.get("id", "")).strip().lstrip("#").lower().replace(" ", "_")
                if not hid:
                    continue
                aff = str(it.get("affordance", "") or "").strip()
                if aff:
                    self.entity_affordances[hid] = aff[:48]
                c_list = it.get("constraints")
                if isinstance(c_list, str) and c_list.strip():
                    c_list = [c_list.strip()]
                if isinstance(c_list, list) and c_list:
                    self.entity_constraints[hid] = [str(c).strip()[:48] for c in c_list[:4] if str(c).strip()]

        patch = parsed.get("cli_patch")
        if not isinstance(patch, dict):
            return notes

        self.patches_applied += 1

        # 2) Persistent target anchor re-binding (`rebind_anchor`)
        rebind = patch.get("rebind_anchor")
        if isinstance(rebind, dict):
            for raw_id, vec in rebind.items():
                hid = str(raw_id).strip().lstrip("#").lower().replace(" ", "_")
                if isinstance(vec, (list, tuple)) and len(vec) >= 2:
                    try:
                        dx = float(vec[0])
                        dy = float(vec[1])
                        dz = float(vec[2]) if len(vec) >= 3 else 0.0
                        cur = self.anchor_offsets.get(hid, np.zeros(3, dtype=np.float64))
                        # Clamp cumulative anchor offset safely to +-5cm XY, +-3cm Z
                        nxt = np.array(
                            [
                                float(np.clip(cur[0] + dx, -0.05, 0.05)),
                                float(np.clip(cur[1] + dy, -0.05, 0.05)),
                                float(np.clip(cur[2] + dz, -0.03, 0.03)),
                            ],
                            dtype=np.float64,
                        )
                        self.anchor_offsets[hid] = nxt
                        notes.append(f"rebind #{hid}+=({dx:+.3f},{dy:+.3f},{dz:+.3f})->({nxt[0]:+.3f},{nxt[1]:+.3f},{nxt[2]:+.3f})")
                    except (TypeError, ValueError):
                        pass

        # 3) Dynamic entity schema & drop margin tightening (`entity_schema`)
        es = patch.get("entity_schema")
        if isinstance(es, dict):
            for raw_id, cfg in es.items():
                hid = str(raw_id).strip().lstrip("#").lower().replace(" ", "_")
                if not isinstance(cfg, dict):
                    continue
                if cfg.get("affordance"):
                    self.entity_affordances[hid] = str(cfg["affordance"]).strip()[:48]
                if isinstance(cfg.get("constraints"), list):
                    self.entity_constraints[hid] = [str(c).strip()[:48] for c in cfg["constraints"][:4] if str(c).strip()]
                if "margin_scale" in cfg:
                    try:
                        ms = float(np.clip(float(cfg["margin_scale"]), 0.10, 1.0))
                        self.entity_margin_scale[hid] = min(self.entity_margin_scale.get(hid, 1.0), ms)
                        notes.append(f"#{hid}.margin_scale={self.entity_margin_scale[hid]:.2f}")
                    except (TypeError, ValueError):
                        pass

        # 4) Global motion/force/clearance curve guardrails (`guardrails`)
        gr = patch.get("guardrails")
        if isinstance(gr, dict):
            for k, attr, lo, hi in (
                ("vel_scale", "vel_scale", 0.45, 1.30),
                ("acc_scale", "acc_scale", 0.45, 1.30),
                ("jerk_scale", "jerk_scale", 0.45, 1.30),
                ("clear_z_add", "clear_z_add", -0.02, 0.10),
                ("grip_delta", "grip_delta", -0.10, 0.14),
            ):
                if k in gr and gr[k] is not None:
                    try:
                        val = float(np.clip(float(gr[k]), lo, hi))
                        setattr(self, attr, val)
                        notes.append(f"{k}={val:+.3f}" if k in ("clear_z_add", "grip_delta") else f"{k}={val:.2f}")
                    except (TypeError, ValueError):
                        pass
            rpe = gr.get("require_park_ee")
            if isinstance(rpe, list):
                self.require_park_ee = [str(x).strip().lower() for x in rpe if str(x).strip().lower() in ("left", "right", "arm")]
                if self.require_park_ee:
                    notes.append(f"require_park={self.require_park_ee}")

        # 5) Dynamic CLI verb surface pruning / enabling (`verbs_enable`, `verbs_disable`)
        # Reset transient verb disables on each fresh visual frame; never disable core universal primitives!
        _CORE_PROTECTED = {
            "grasp_vec", "move_vec", "carry_vec", "release_vec", "twist_vec",
            "done", "status", "park", "probe_vec", "probe_contact", "cal_vision",
        }
        self.disabled_verbs = []
        v_dis = patch.get("verbs_disable")
        if isinstance(v_dis, list):
            for v in v_dis:
                vn = str(v).strip().lower()
                if vn in self.base_verbs and vn not in _CORE_PROTECTED:
                    if vn not in self.disabled_verbs:
                        self.disabled_verbs.append(vn)
                        notes.append(f"-verb:{vn}")
        v_en = patch.get("verbs_enable")
        if isinstance(v_en, list):
            for v in v_en:
                vn = str(v).strip().lower()
                if vn in self.disabled_verbs:
                    self.disabled_verbs.remove(vn)
                    notes.append(f"+verb:{vn}")
        self.enabled_verbs = [v for v in self.base_verbs if v not in self.disabled_verbs]

        # 6) Scene-scoped temporary CLI aliases (`define_alias`)
        al = patch.get("define_alias")
        if isinstance(al, dict):
            for ak, aval in list(al.items())[:4]:
                name = re.sub(r"[^a-z0-9_\-]", "", str(ak).strip().lower())
                cmd_t = str(aval or "").strip()
                if name and cmd_t and name not in self.base_verbs:
                    first_t = cmd_t.split()[0].lstrip("+$ ").lower()
                    if first_t in self.base_verbs:
                        self.aliases[name] = cmd_t
                        notes.append(f"alias:{name}='{cmd_t}'")

        return notes

    def format_cli_surface_header(self) -> str:
        parts = [
            f"ACTIVE_VERBS: {', '.join(self.enabled_verbs)}",
            f"GUARDRAILS: vel_x={self.vel_scale:.2f} acc_x={self.acc_scale:.2f} clear_z_add={self.clear_z_add:+.3f}m grip_delta={self.grip_delta:+.2f}"
            + (f" require_park={self.require_park_ee}" if self.require_park_ee else ""),
        ]
        if self.aliases:
            al_str = " | ".join(f"{k}=`{v}`" for k, v in self.aliases.items())
            parts.append(f"SCENE_ALIASES: {al_str}")
        if self.last_visual_diagnosis:
            parts.append(f"LAST_VISUAL_DIAGNOSIS: {self.last_visual_diagnosis[:180]}")
        return "\n".join(parts)

    def format_entity_tags(self, hid: str) -> str:
        tags: List[str] = []
        if hid in self.entity_affordances:
            tags.append(f"aff={self.entity_affordances[hid]}")
        if hid in self.entity_constraints:
            tags.append("constraints=" + ",".join(self.entity_constraints[hid]))
        if hid in self.anchor_offsets and float(np.linalg.norm(self.anchor_offsets[hid])) > 1e-4:
            ao = self.anchor_offsets[hid]
            tags.append(f"anchor_off=({ao[0]:+.3f},{ao[1]:+.3f},{ao[2]:+.3f})")
        if hid in self.entity_margin_scale and self.entity_margin_scale[hid] < 0.99:
            tags.append(f"drop_margin={self.entity_margin_scale[hid]:.2f}")
        return " | ".join(tags)


class Vis2CLIVisionBackend:
    """Switchable Vision Backend supporting:
    - `qwen4_local`: 100% local `Qwen/Qwen4-35B-A3B` Vision Encoder on vLLM :8001 ($0.00 API cost, ~0.9s/frame!)
    - `astra_t0_qwen4_sparse`: frontier `gpt-6.3-astra` at t=0 once, local `Qwen4-35B-A3B` for ALL runtime Vis2CLI!
    - `astra_all`: `gpt-6.3-astra` for both t=0 and runtime sparse Vis2CLI.
    """

    def __init__(
        self,
        backend: str = "qwen4_local",
        vllm_base_url: str = "http://127.0.0.1:8001/v1",
        vllm_model: str = "Qwen/Qwen4-35B-A3B",
        astra_model: str = "gpt-6.3-astra",
    ) -> None:
        self.backend = backend.strip().lower()
        self.vllm_model = vllm_model
        self._vllm = openai.OpenAI(base_url=vllm_base_url, api_key="EMPTY", timeout=60.0)
        self._astra: Optional[AstraSparseCompiler] = None
        if self.backend in ("astra_t0_qwen4_sparse", "astra_all"):
            self._astra = AstraSparseCompiler(model=astra_model, max_sparse_recompiles=16)

        self.total_vision_calls = 0
        self.local_qwen4_vision_calls = 0
        self.astra_vision_calls = 0
        self.total_vision_ms = 0.0
        self.total_api_cost_usd = 0.0

    @staticmethod
    def _rescale_qwen4_norm_coords(parsed: Any, width: int, height: int) -> Any:
        """Convert Qwen4's native [0..1000] normalized coordinates into exact image pixel coords."""
        if not isinstance(parsed, dict):
            return parsed

        def _scale_pt(pt: Any) -> Any:
            if isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt):
                return [round(float(pt[0]) * width / 1000.0, 1), round(float(pt[1]) * height / 1000.0, 1)]
            return pt

        def _scale_box(bb: Any) -> Any:
            if isinstance(bb, (list, tuple)) and len(bb) == 4 and all(isinstance(v, (int, float)) for v in bb):
                return [
                    round(float(bb[0]) * width / 1000.0, 1),
                    round(float(bb[1]) * height / 1000.0, 1),
                    round(float(bb[2]) * width / 1000.0, 1),
                    round(float(bb[3]) * height / 1000.0, 1),
                ]
            return bb

        ents = parsed.get("entities")
        if isinstance(ents, list):
            for it in ents:
                if not isinstance(it, dict):
                    continue
                if "center" in it:
                    it["center"] = _scale_pt(it["center"])
                if "bbox" in it:
                    it["bbox"] = _scale_box(it["bbox"])
        # Also handle DexArena flat dict schema (bolt / bolt_goal_disc / nut)
        for k in ("bolt", "bolt_goal_disc", "nut"):
            obj = parsed.get(k)
            if isinstance(obj, dict):
                for pk in ("center", "head_uv", "tip_uv"):
                    if pk in obj:
                        obj[pk] = _scale_pt(obj[pk])
                if "bbox" in obj:
                    obj["bbox"] = _scale_box(obj["bbox"])
        return parsed

    @staticmethod
    def _recover_truncated_entities_json(raw_text: str) -> Dict[str, Any]:
        """Salvage complete entity objects if a huge 10+ object scene ever gets cut off mid-JSON."""
        ents: List[Dict[str, Any]] = []
        for m in re.finditer(r"\{[^{}]*\"id\"\s*:[^{}]*\"center\"\s*:[^{}]*\}", raw_text):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and obj.get("id") and obj.get("center"):
                    ents.append(obj)
            except Exception:
                pass
        return {"entities": ents, "raw_fallback": raw_text[:300]} if ents else {"raw_fallback": raw_text[:300]}

    def _call_qwen4_vision(self, image_rgb: np.ndarray, prompt_norm1000: str, max_tokens: int = 2048) -> Dict[str, Any]:
        H, W = image_rgb.shape[:2]
        buf = io.BytesIO()
        PIL.Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"

        t0 = time.perf_counter()
        resp = self._vllm.chat.completions.create(
            model=self.vllm_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_norm1000},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body={
                "chat_template_kwargs": {
                    "reasoning_effort": "off",
                    "preserve_thinking": False,
                    "enable_thinking": False,
                }
            },
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = (resp.choices[0].message.content or "").strip()
        try:
            parsed = extract_json_payload(raw_text)
        except Exception:
            parsed = self._recover_truncated_entities_json(raw_text)
        parsed = self._rescale_qwen4_norm_coords(parsed, W, H)

        self.total_vision_calls += 1
        self.local_qwen4_vision_calls += 1
        self.total_vision_ms += lat_ms
        return {
            "raw_text": raw_text,
            "parsed": parsed,
            "latency_ms": round(lat_ms, 2),
            "backend": "qwen4_local",
            "cost_usd": 0.0,
        }

    def _call_astra_vision(self, image_rgb: np.ndarray, prompt_px: str, is_t0: bool) -> Dict[str, Any]:
        assert self._astra is not None
        if is_t0 and self._astra.calls_made == 0:
            res = self._astra.compile_t0_scene(image_rgb, prompt_px)
        else:
            res = self._astra.compile_sparse_audit(image_rgb, prompt_px)
        self.total_vision_calls += 1
        self.astra_vision_calls += 1
        self.total_vision_ms += float(res.get("latency_ms", 0.0))
        self.total_api_cost_usd = float(self._astra.total_cost_usd)
        res["backend"] = "astra"
        return res

    def compile_t0(self, image_rgb: np.ndarray, prompt_px: str, prompt_norm1000: str) -> Dict[str, Any]:
        if self.backend in ("astra_t0_qwen4_sparse", "astra_all") and self._astra is not None:
            return self._call_astra_vision(image_rgb, prompt_px, is_t0=True)
        return self._call_qwen4_vision(image_rgb, prompt_norm1000, max_tokens=2048)

    def sparse_vis2cli(self, image_rgb: np.ndarray, prompt_px: str, prompt_norm1000: str) -> Dict[str, Any]:
        if self.backend == "astra_all" and self._astra is not None:
            return self._call_astra_vision(image_rgb, prompt_px, is_t0=False)
        return self._call_qwen4_vision(image_rgb, prompt_norm1000, max_tokens=2048)

    def telemetry(self) -> Dict[str, Any]:
        return {
            "vision_backend": self.backend,
            "vlm_calls": self.total_vision_calls,
            "local_qwen4_vision_calls": self.local_qwen4_vision_calls,
            "astra_vision_calls": self.astra_vision_calls,
            "total_vlm_ms": round(self.total_vision_ms, 2),
            "vlm_cost_usd": round(self.total_api_cost_usd, 6),
        }
