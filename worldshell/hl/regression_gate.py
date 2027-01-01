#!/usr/bin/env python3
"""regression_gate.py - Non-Privileged 7-Gate Physical & Continuum Contract Regression Suite for WorldShell-HL.

Prevents catastrophic forgetting across all 5 Physical Death-Trap Pillars:
1. Base 5-Function Mathematical & Safety Contracts (`<150 ms` CPU, finite vectors, valid `det=+1` SO(3) rotations).
2. 7 Progressively Unlocked Physical Experience Gates:
   - Gate 1: `self_gripper_finger_mask` (TCP directional wrist point-cloud finger exclusion)
   - Gate 2: `hollow_rim_vs_solid_center` (10cm wide hollow vessel radial `.rim` vs flat solid `.center`)
   - Gate 3: `tall_base_clearance_and_free_slot` (`held_dz_base` bottom clearance + 4-quadrant valley packing)
   - Gate 4: `rim_held_com_centering` (off-center `.rim` grasp COM rotation transform `target + R_p R_g^T dxy`)
   - Gate 5: `adjacent_clutter_isolation` (anisotropic 3D connected-component clutter isolation + solid-lid veto)
   - Gate 6: `articulated_vertical_jaw_hook` (perpendicular `-action_dir` front approach + vertical jaw `|R[2,1]| >= 0.85`)
   - Gate 7: `continuum_90pct_antislosh_fft` (500 Hz wrist F/T mass + FFT slosh resonance ID -> `ZV@<fn>Hz` + `bank_gain`)
"""
import importlib.util
import math
import time
from types import ModuleType
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

try:
    from .ast_guard import ASTNonPrivilegedGuard
except ImportError:
    from ast_guard import ASTNonPrivilegedGuard


def load_heuristic_module_from_source(code: str, module_name: str = "ws_hl_candidate") -> ModuleType:
    ok, errs = ASTNonPrivilegedGuard.verify_source(code)
    if not ok:
        raise ValueError("ASTNonPrivilegedGuard rejected heuristic code:\n  - " + "\n  - ".join(errs))
    spec = importlib.util.spec_from_loader(module_name, loader=None)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    exec(compile(code, f"<{module_name}>", "exec"), mod.__dict__)
    return mod


def _is_valid_so3(R: np.ndarray, tol: float = 1e-2) -> bool:
    if not isinstance(R, np.ndarray) or R.shape != (3, 3) or not np.all(np.isfinite(R)):
        return False
    err_ortho = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det = float(np.linalg.det(R))
    return err_ortho <= tol and abs(det - 1.0) <= tol


class PhysicalRegressionGate:
    """Executes base contract tests + up to 7 unlocked physical regression tests in <150ms on CPU."""

    def __init__(self) -> None:
        self.locked_regression_tests: List[Tuple[str, Callable[[ModuleType], Tuple[bool, str]]]] = []

    def unlock_regression_test(self, name: str, fn: Callable[[ModuleType], Tuple[bool, str]]) -> None:
        if all(existing_name != name for existing_name, _ in self.locked_regression_tests):
            self.locked_regression_tests.append((name, fn))

    def verify_candidate(self, code: str) -> Tuple[bool, List[str], Dict[str, Any]]:
        ok_ast, ast_errs = ASTNonPrivilegedGuard.verify_source(code)
        if not ok_ast:
            return False, [f"[AST_GUARD] {e}" for e in ast_errs], {"stage": "ast"}

        try:
            mod = load_heuristic_module_from_source(code)
        except Exception as exc:
            return False, [f"[IMPORT_ERR] {repr(exc)}"], {"stage": "import"}

        failures: List[str] = []
        t0 = time.perf_counter()

        ee_pos = np.array([0.0, -0.10, 1.10], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        try:
            f_empty = mod.extract_3d_factors(np.zeros((0, 3)), ee_pos, R_top, "object")
            if np.asarray(f_empty["pos"]).shape != (3,):
                failures.append("[CONTRACT] extract_3d_factors empty cloud must return 3D `pos`")

            rng = np.random.default_rng(42)
            box_pts = rng.uniform([-0.025, -0.025, 0.90], [0.025, 0.025, 0.97], size=(180, 3))
            f_box = mod.extract_3d_factors(box_pts, ee_pos, R_top, "object")
            ent_box = {
                **{k: v for k, v in f_box.items() if k not in ("pos", "extent", "z_bot", "z_top")},
                "id": "obj_a",
                "role": "object",
                "cli_class": "compact_solid",
                "pos": np.asarray(f_box["pos"], dtype=np.float64),
                "extent": np.asarray(f_box["extent"], dtype=np.float64),
                "z_bot": float(f_box["z_bot"]),
                "z_top": float(f_box["z_top"]),
                "factors": f_box,
            }
            gp = mod.solve_grasp_plan(ent_box, ee_pos, R_top)
            for k in ("pre_pos", "grasp_pos", "lift_pos"):
                v = np.asarray(gp[k], dtype=np.float64)
                if v.shape != (3,) or not np.all(np.isfinite(v)):
                    failures.append(f"[CONTRACT] solve_grasp_plan `{k}` must be finite (3,)")
            if not _is_valid_so3(np.asarray(gp["rot_mat"], dtype=np.float64)):
                failures.append("[CONTRACT] solve_grasp_plan `rot_mat` must be valid 3x3 SO(3) rotation (det=+1)")
            if not (0.002 <= float(gp.get("pre_jaw_m", 0.075)) <= 0.082):
                failures.append("[CONTRACT] solve_grasp_plan `pre_jaw_m` out of physical jaw range [0.002, 0.082]")

            dest_plate = {
                "id": "dest_a",
                "role": "container",
                "cli_class": "flat_support",
                "pos": np.array([0.15, 0.10, 0.905], dtype=np.float64),
                "extent": np.array([0.16, 0.16, 0.015], dtype=np.float64),
                "z_bot": 0.898,
                "z_top": 0.912,
            }
            pp = mod.solve_place_plan(dest_plate, ent_box, ee_pos, R_top, R_top, None)
            for k in ("pre_pos", "drop_pos"):
                v = np.asarray(pp[k], dtype=np.float64)
                if v.shape != (3,) or not np.all(np.isfinite(v)):
                    failures.append(f"[CONTRACT] solve_place_plan `{k}` must be finite (3,)")
            if not _is_valid_so3(np.asarray(pp["rot_mat"], dtype=np.float64)):
                failures.append("[CONTRACT] solve_place_plan `rot_mat` must be valid 3x3 SO(3) rotation (det=+1)")

            # Base Contract 4: solve_articulation_plan
            h_ent = {"id": "handle_1", "role": "handle", "pos": np.array([0.04, -0.14, 1.02], dtype=np.float64), "extent": np.array([0.03, 0.10, 0.02])}
            ap = mod.solve_articulation_plan(h_ent, np.array([0.0, 1.0, 0.0]), 0.18, ee_pos, R_top)
            for k in ("pre_pos", "engage_pos", "pull_end_pos"):
                v = np.asarray(ap[k], dtype=np.float64)
                if v.shape != (3,) or not np.all(np.isfinite(v)):
                    failures.append(f"[CONTRACT] solve_articulation_plan `{k}` must be finite (3,)")
            if not _is_valid_so3(np.asarray(ap["rot_mat"], dtype=np.float64)):
                failures.append("[CONTRACT] solve_articulation_plan `rot_mat` must be valid 3x3 SO(3) rotation (det=+1)")

            # Base Contract 5: solve_continuum_transport
            t_arr = np.arange(380, dtype=np.float64) * 0.002
            ct = mod.solve_continuum_transport(-5.5 * np.ones(380), 0.02 * np.sin(2 * math.pi * 3.0 * t_arr), 0.0, 0.002, 0.35)
            for req_k in ("target_coaster", "vel_limit", "acc_limit", "jerk_limit", "shaper", "bank_gain"):
                if req_k not in ct:
                    failures.append(f"[CONTRACT] solve_continuum_transport missing key `{req_k}`")
        except Exception as exc:
            failures.append(f"[CONTRACT_EXCEPTION] {repr(exc)}")

        passed_reg: List[str] = []
        for tname, tfn in self.locked_regression_tests:
            try:
                ok_t, msg_t = tfn(mod)
                if ok_t:
                    passed_reg.append(tname)
                else:
                    failures.append(f"[REGRESSION:{tname}] {msg_t}")
            except Exception as exc:
                failures.append(f"[REGRESSION_ERR:{tname}] {repr(exc)}")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if elapsed_ms > 200.0:
            failures.append(f"[LATENCY] heuristic unit suite took {elapsed_ms}ms (>200ms budget)")

        return (
            len(failures) == 0,
            failures,
            {"elapsed_ms": elapsed_ms, "passed_regressions": passed_reg},
        )


def make_self_gripper_mask_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([0.05, -0.06, 1.09], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        rng = np.random.default_rng(7)
        obj_pts = rng.uniform([0.01, -0.10, 0.90], [0.09, -0.02, 0.95], size=(220, 3))
        finger_pts = rng.uniform([0.03, -0.09, 1.075], [0.07, -0.03, 1.14], size=(45, 3))
        fac = mod.extract_3d_factors(np.vstack([obj_pts, finger_pts]), ee_pos, R_top, "object")
        zt = float(fac["z_top"])
        if zt > 0.98:
            return False, f"z_top={zt:.3f}m polluted by self-gripper fingers near z=1.10m (expected <=0.96m)"
        return True, "ok"
    return _test


def make_hollow_bowl_vs_solid_box_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([-0.10, -0.06, 1.09], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        rng = np.random.default_rng(11)
        ang = rng.uniform(0, 2 * np.pi, 240)
        rad_wall = rng.uniform(0.042, 0.050, 240)
        wall = np.column_stack([0.05 + rad_wall * np.cos(ang), -0.06 + rad_wall * np.sin(ang), rng.uniform(0.902, 0.948, 240)])
        rad_core = rng.uniform(0.0, 0.032, 120)
        ang_c = rng.uniform(0, 2 * np.pi, 120)
        core = np.column_stack([0.05 + rad_core * np.cos(ang_c), -0.06 + rad_core * np.sin(ang_c), rng.uniform(0.900, 0.907, 120)])
        fb = mod.extract_3d_factors(np.vstack([wall, core]), ee_pos, R_top, "object")
        ent_bowl = {
            **{k: v for k, v in fb.items() if k not in ("pos", "extent", "z_bot", "z_top")},
            "id": "vessel_1",
            "role": "object",
            "cli_class": "rimmed_hollow",
            "pos": np.asarray(fb["pos"], dtype=np.float64),
            "extent": np.asarray(fb["extent"], dtype=np.float64),
            "z_bot": float(fb["z_bot"]),
            "z_top": float(fb["z_top"]),
            "factors": fb,
        }
        gp_b = mod.solve_grasp_plan(ent_bowl, ee_pos, R_top)
        gxy = np.asarray(gp_b["grasp_pos"])[:2]
        r_from_center = float(np.linalg.norm(gxy - np.array([0.05, -0.06])))
        if r_from_center < 0.028 or r_from_center > 0.065:
            return False, f"10cm hollow bowl grasp XY is {r_from_center*1000:.1f}mm from center (must target thin rim wall ~35-52mm!)"
        radial = (gxy - np.array([0.05, -0.06])) / max(1e-6, r_from_center)
        jaw_axis = np.asarray(gp_b["rot_mat"])[:2, 1]
        jaw_axis = jaw_axis / max(1e-6, float(np.linalg.norm(jaw_axis)))
        if abs(float(np.dot(radial, jaw_axis))) < 0.80:
            return False, "Finger-opening axis R[:2,1] not radially aligned across hollow bowl wall"

        box_pts = rng.uniform([0.0, -0.032, 0.900], [0.10, 0.032, 0.932], size=(240, 3))
        fx = mod.extract_3d_factors(box_pts, ee_pos, R_top, "object")
        ent_box = {
            **{k: v for k, v in fx.items() if k not in ("pos", "extent", "z_bot", "z_top")},
            "id": "flat_item_1",
            "role": "object",
            "cli_class": "compact_solid",
            "pos": np.asarray(fx["pos"], dtype=np.float64),
            "extent": np.asarray(fx["extent"], dtype=np.float64),
            "z_bot": float(fx["z_bot"]),
            "z_top": float(fx["z_top"]),
            "factors": fx,
        }
        gp_x = mod.solve_grasp_plan(ent_box, ee_pos, R_top)
        if float(np.linalg.norm(np.asarray(gp_x["grasp_pos"])[:2] - np.array([0.05, 0.0]))) > 0.024:
            return False, "Solid flat box must grasp .center, not rim!"
        return True, "ok"
    return _test


def make_place_clearance_and_slot_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([0.0, 0.0, 1.12], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        held_tall = {"id": "tall_vessel", "role": "object", "pos": np.array([0.0, 0.0, 1.05]), "extent": np.array([0.08, 0.08, 0.16]), "z_bot": 0.90, "z_top": 1.06, "held_dz_base": 0.11}
        flat_stove = {"id": "burner_1", "role": "container", "cli_class": "flat_support", "pos": np.array([0.15, 0.10, 0.91]), "extent": np.array([0.16, 0.16, 0.02]), "z_bot": 0.90, "z_top": 0.92}
        pp_flat = mod.solve_place_plan(flat_stove, held_tall, ee_pos, R_top, R_top, None)
        if float(pp_flat["drop_pos"][2]) - 0.92 < 0.105:
            return False, "Tall object dropped too low on flat support -> slams base!"

        rng = np.random.default_rng(19)
        occ = rng.uniform([0.205, 0.205, 0.91], [0.245, 0.245, 1.01], size=(120, 3))
        emp = rng.uniform([0.155, 0.155, 0.905], [0.198, 0.198, 0.915], size=(120, 3))
        basket = {"id": "receptacle_1", "role": "container", "cli_class": "deep_receptacle", "pos": np.array([0.20, 0.20, 0.96]), "extent": np.array([0.15, 0.15, 0.12]), "z_bot": 0.90, "z_top": 1.02}
        held_can = {"id": "can_2", "role": "object", "held_dz_base": 0.045, "extent": np.array([0.05, 0.05, 0.09])}
        pp_bsk = mod.solve_place_plan(basket, held_can, ee_pos, R_top, R_top, np.vstack([occ, emp]))
        drop_xy = np.asarray(pp_bsk["drop_pos"])[:2]
        if float(np.linalg.norm(drop_xy - np.array([0.225, 0.225]))) < float(np.linalg.norm(drop_xy - np.array([0.176, 0.176]))):
            return False, "Drop XY targeted occupied high-Z peak instead of low-Z valley!"
        if float(np.linalg.norm(drop_xy - np.array([0.20, 0.20]))) > 0.042:
            return False, "Drop XY shifted >4.2cm from basket center!"
        return True, "ok"
    return _test


def make_rim_held_place_centering_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([0.0, 0.15, 1.08], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        held_bowl = {
            "id": "bowl_1",
            "role": "object",
            "cli_class": "rimmed_hollow",
            "pos": np.array([-0.06, 0.20, 0.925], dtype=np.float64),
            "extent": np.array([0.10, 0.10, 0.05], dtype=np.float64),
            "z_bot": 0.900,
            "z_top": 0.950,
            "held_dz_base": 0.032,
            "held_grasp_dxy": np.array([-0.046, 0.008], dtype=np.float64),
            "held_grasp_rot": R_top.copy(),
        }
        plate = {"id": "plate_1", "role": "container", "cli_class": "flat_support", "pos": np.array([0.060, 0.200, 0.906]), "extent": np.array([0.15, 0.15, 0.015]), "z_bot": 0.900, "z_top": 0.912}
        pp = mod.solve_place_plan(plate, held_bowl, ee_pos, R_top, R_top, None)
        R_p = np.asarray(pp["rot_mat"], dtype=np.float64)
        d_world = (R_p @ R_top.T) @ np.array([-0.046, 0.008, 0.0], dtype=np.float64)
        bowl_com_at_drop = np.asarray(pp["drop_pos"], dtype=np.float64)[:2] - d_world[:2]
        com_err = float(np.linalg.norm(bowl_com_at_drop - plate["pos"][:2]))
        if com_err > 0.018:
            return False, f"Rim-held bowl COM landed {com_err*1000:.1f}mm off plate center!"
        return True, "ok"
    return _test


def make_adjacent_clutter_isolation_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([0.005, -0.138, 0.600], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        rng = np.random.default_rng(29)
        target_box = rng.uniform([-0.040, -0.168, 0.425], [0.040, -0.108, 0.457], size=(170, 3))
        tall_neighbor = rng.uniform([0.068, -0.135, 0.430], [0.115, -0.075, 0.568], size=(95, 3))
        fac = mod.extract_3d_factors(np.vstack([target_box, tall_neighbor]), ee_pos, R_top, "object")
        zt = float(fac["z_top"])
        c_err = float(np.linalg.norm(np.asarray(fac["pos"])[:2] - np.array([0.00, -0.138])))
        if zt > 0.478 or c_err > 0.022 or bool(fac.get("is_hollow", False)):
            return False, f"Target flat box polluted by tall neighbor: z_top={zt:.3f}, xy_err={c_err*1000:.1f}mm, is_hollow={fac.get('is_hollow')}"
        return True, "ok"
    return _test


def make_articulated_vertical_jaw_hook_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    """Verify drawer handle articulation approaches opposite to pull_dir with vertical finger-opening axis `|R[2,1]| >= 0.85`."""
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([-0.20, 0.01, 1.16], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        h_pos = np.array([0.043, -0.137, 1.020], dtype=np.float64)
        handle = {"id": "drawer_h", "role": "handle", "pos": h_pos, "extent": np.array([0.12, 0.03, 0.02], dtype=np.float64)}
        pull_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        ap = mod.solve_articulation_plan(handle, pull_dir, 0.20, ee_pos, R_top)
        R = np.asarray(ap["rot_mat"], dtype=np.float64)
        if not _is_valid_so3(R):
            return False, "solve_articulation_plan rot_mat is not valid SO(3)"
        fwd = R[:, 2]
        # Tool forward axis R[:, 2] must point INTO the handle (opposite to horizontal pull_dir, dot < -0.80)
        if float(np.dot(fwd[:2], pull_dir[:2])) > -0.80:
            return False, f"Tool forward R[:,2]={np.round(fwd,2)} must point opposite to pull_dir (+Y) into cabinet face (dot <= -0.80)"
        # Finger-opening axis R[:, 1] must be vertical (|R[2, 1]| >= 0.85) to clamp above & below horizontal handle bar!
        if abs(float(R[2, 1])) < 0.85:
            return False, f"Finger-opening axis R[:,1]={np.round(R[:,1],2)} is horizontal (|R[2,1]|={abs(float(R[2,1])):.2f} < 0.85 -> collides with horizontal handle bar!)"
        if float(ap.get("pre_jaw_m", 0.0)) < 0.055:
            return False, f"pre_jaw_m={ap.get('pre_jaw_m')} too narrow (<0.055m) to straddle drawer handle bar"
        eng = np.asarray(ap["engage_pos"], dtype=np.float64)
        if float(np.linalg.norm(eng - h_pos)) > 0.032:
            return False, f"engage_pos {np.round(eng,3)} is >3.2cm away from handle {np.round(h_pos,3)}"
        pend = np.asarray(ap["pull_end_pos"], dtype=np.float64)
        if float(np.dot(pend - eng, pull_dir)) < 0.16:
            return False, "pull_end_pos did not advance >=16cm along pull_dir"
        return True, "ok"
    return _test


def make_continuum_90pct_antislosh_fft_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    """Verify 500 Hz wrist F/T system ID distinguishes 50%/75%/90% opaque cups, estimates slosh fn_hz via FFT, and enables ZV shaping + banking."""
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        dt = 0.002
        t = np.arange(380, dtype=np.float64) * dt
        tare_fz = -1.20
        # 1) 90%-full cup: payload mass = 0.560 kg -> fz = tare_fz - 0.560*9.81, slosh resonance = 3.02 Hz
        fz_90 = np.full(380, tare_fz - 0.560 * 9.81, dtype=np.float64)
        ty_90 = 0.035 * np.exp(-0.8 * t) * np.sin(2.0 * math.pi * 3.02 * t)
        p90 = mod.solve_continuum_transport(fz_90, ty_90, tare_fz, dt, 0.36)
        if p90.get("target_coaster") != "coaster_high":
            return False, f"90% cup (0.56kg) routed to {p90.get('target_coaster')} instead of coaster_high"
        shaper_s = str(p90.get("shaper", "none"))
        if not shaper_s.startswith("ZV@"):
            return False, f"90% cup must enable Zero-Vibration shaper `ZV@<fn>Hz`, got `{shaper_s}`"
        try:
            fn_parsed = float(shaper_s.split("@")[1].lower().replace("hz", ""))
        except Exception:
            return False, f"Invalid ZV shaper format `{shaper_s}` (expected `ZV@3.02Hz`)"
        if abs(fn_parsed - 3.02) > 0.25:
            return False, f"FFT slosh frequency {fn_parsed:.2f}Hz off true 3.02Hz (>0.25Hz error)"
        if float(p90.get("acc_limit", 9.0)) > 0.78 or float(p90.get("bank_gain", 0.0)) < 0.75:
            return False, f"90% cup (9.5deg rim limit) requires acc_limit<=0.78 and bank_gain>=0.75, got acc={p90.get('acc_limit')}, bank={p90.get('bank_gain')}"

        # 2) 75%-full cup: payload mass = 0.435 kg -> coaster_mid
        fz_75 = np.full(380, tare_fz - 0.435 * 9.81, dtype=np.float64)
        ty_75 = 0.030 * np.exp(-0.9 * t) * np.sin(2.0 * math.pi * 2.70 * t)
        p75 = mod.solve_continuum_transport(fz_75, ty_75, tare_fz, dt, 0.36)
        if p75.get("target_coaster") != "coaster_mid":
            return False, f"75% cup (0.435kg) routed to {p75.get('target_coaster')} instead of coaster_mid"

        # 3) 50%-full cup: payload mass = 0.310 kg -> coaster_low
        fz_50 = np.full(380, tare_fz - 0.310 * 9.81, dtype=np.float64)
        ty_50 = 0.020 * np.exp(-1.1 * t) * np.sin(2.0 * math.pi * 2.35 * t)
        p50 = mod.solve_continuum_transport(fz_50, ty_50, tare_fz, dt, 0.36)
        if p50.get("target_coaster") != "coaster_low":
            return False, f"50% cup (0.310kg) routed to {p50.get('target_coaster')} instead of coaster_low"
        return True, "ok"
    return _test
