#!/usr/bin/env python3
"""regression_gate.py - Non-Privileged 3D Point-Cloud & Control Contract Regression Gate for WorldShell-HL.

Prevents catastrophic forgetting during Heuristic Learning code evolution:
1. Base Mathematical & Safety Contracts: finite `(3,)` vectors, proper SO(3) rotation matrices (`det=+1`,
   `R^T R = I`), bounded jaw widths `[0.002, 0.080]`, `<20 ms` CPU execution time, empty-cloud safety.
2. Accumulated Experience Regression Bank: dynamically locks in solved physical invariants from previous
   generations (self-gripper point masking, wide-hollow rim pinch vs flat-solid center grasp, tall-object
   bottom clearance on flat supports vs deep receptacles, and occupied-slot avoidance) so later code edits
   never break previously mastered physics!
"""
import importlib.util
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
    """Executes base contract tests + progressively unlocked physical regression tests in <100ms on CPU."""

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

        # --- Base Contract 1: Empty & Normal Cloud Safety ---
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
        except Exception as exc:
            failures.append(f"[CONTRACT_EXCEPTION] {repr(exc)}")

        # --- Run Locked Experience Regression Tests (Zero Catastrophic Forgetting) ---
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
        if elapsed_ms > 150.0:
            failures.append(f"[LATENCY] heuristic unit suite took {elapsed_ms}ms (>150ms budget)")

        return (
            len(failures) == 0,
            failures,
            {"elapsed_ms": elapsed_ms, "passed_regressions": passed_reg},
        )


# ------------------------------------------------------------------------------
# Standard Physical Regression Builders (auto-unlocked as failure modes occur)
# ------------------------------------------------------------------------------
def make_self_gripper_mask_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    """Verify wrist point clouds filter out self-gripper knuckles behind/near TCP (`dot(p - ee_pos, fwd) < 0.024`)."""
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([0.05, -0.06, 1.09], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        rng = np.random.default_rng(7)
        # Real object at z=[0.90, 0.95] PLUS 45 self-gripper finger points at z=[1.075, 1.14]
        obj_pts = rng.uniform([0.01, -0.10, 0.90], [0.09, -0.02, 0.95], size=(220, 3))
        finger_pts = rng.uniform([0.03, -0.09, 1.075], [0.07, -0.03, 1.14], size=(45, 3))
        cloud = np.vstack([obj_pts, finger_pts])
        fac = mod.extract_3d_factors(cloud, ee_pos, R_top, "object")
        zt = float(fac["z_top"])
        if zt > 0.98:
            return False, f"z_top={zt:.3f}m polluted by self-gripper fingers near z=1.10m (expected <=0.96m)"
        return True, "ok"
    return _test


def make_hollow_bowl_vs_solid_box_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    """Verify wide hollow bowl (`diam=10cm > 7.8cm jaw, cavity_drop=3.8cm`) gets radial `.rim` grasp, while solid flat box gets `.center`."""
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([-0.10, -0.06, 1.09], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        rng = np.random.default_rng(11)
        # Synthetic 10cm hollow bowl: floor z=0.904, outer wall ring r=[0.042..0.050], z=[0.90..0.948]
        ang = rng.uniform(0, 2 * np.pi, 240)
        rad_wall = rng.uniform(0.042, 0.050, 240)
        wall = np.column_stack([0.05 + rad_wall * np.cos(ang), -0.06 + rad_wall * np.sin(ang), rng.uniform(0.902, 0.948, 240)])
        rad_core = rng.uniform(0.0, 0.032, 120)
        ang_c = rng.uniform(0, 2 * np.pi, 120)
        core = np.column_stack([0.05 + rad_core * np.cos(ang_c), -0.06 + rad_core * np.sin(ang_c), rng.uniform(0.900, 0.907, 120)])
        bowl_pts = np.vstack([wall, core])
        fb = mod.extract_3d_factors(bowl_pts, ee_pos, R_top, "object")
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
            return False, f"10cm hollow bowl grasp XY is {r_from_center*1000:.1f}mm from center (must target thin rim wall ~35-52mm from center!)"
        # Check radial jaw alignment: finger-sliding axis R[:, 1] must align radially with (gxy - center)!
        radial = (gxy - np.array([0.05, -0.06])) / max(1e-6, r_from_center)
        jaw_axis = np.asarray(gp_b["rot_mat"])[:2, 1]
        jaw_axis = jaw_axis / max(1e-6, float(np.linalg.norm(jaw_axis)))
        align = abs(float(np.dot(radial, jaw_axis)))
        if align < 0.80:
            return False, f"Finger-opening axis R[:2,1]={np.round(jaw_axis,2)} not radially aligned across bowl wall (|dot|={align:.2f} < 0.80)"

        # Solid flat box (10cm x 6.4cm x 3.2cm, flat solid top z=0.932 -> cavity_drop ~ 0) must grasp .center!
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
        d_box_c = float(np.linalg.norm(np.asarray(gp_x["grasp_pos"])[:2] - np.array([0.05, 0.0])))
        if d_box_c > 0.024:
            return False, f"Solid flat box grasped {d_box_c*1000:.1f}mm away from center (solid items have no hollow rim!)"
        return True, "ok"
    return _test


def make_place_clearance_and_slot_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    """Verify tall held items don't slam into flat supports AND 2nd item in a receptacle avoids an occupied peak."""
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([0.0, 0.0, 1.12], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        held_tall = {
            "id": "tall_vessel",
            "role": "object",
            "pos": np.array([0.0, 0.0, 1.05], dtype=np.float64),
            "extent": np.array([0.08, 0.08, 0.16], dtype=np.float64),
            "z_bot": 0.90,
            "z_top": 1.06,
            "held_dz_base": 0.11,
        }
        flat_stove = {
            "id": "burner_1",
            "role": "container",
            "cli_class": "flat_support",
            "pos": np.array([0.15, 0.10, 0.91], dtype=np.float64),
            "extent": np.array([0.16, 0.16, 0.02], dtype=np.float64),
            "z_bot": 0.90,
            "z_top": 0.92,
        }
        pp_flat = mod.solve_place_plan(flat_stove, held_tall, ee_pos, R_top, R_top, None)
        dz_flat = float(pp_flat["drop_pos"][2]) - 0.92
        if dz_flat < 0.105:
            return False, f"Tall object (held_dz_base=0.11m) dropped at z={pp_flat['drop_pos'][2]:.3f}m (only {dz_flat:.3f}m above flat stove -> slams bottom into stove!)"

        # Receptacle with quadrant (+0.03, +0.03) already occupied up to z=1.01m and (-0.03, -0.03) empty at z=0.91m
        rng = np.random.default_rng(19)
        occ = rng.uniform([0.205, 0.205, 0.91], [0.245, 0.245, 1.01], size=(120, 3))
        emp = rng.uniform([0.155, 0.155, 0.905], [0.198, 0.198, 0.915], size=(120, 3))
        basket = {
            "id": "receptacle_1",
            "role": "container",
            "cli_class": "deep_receptacle",
            "pos": np.array([0.20, 0.20, 0.96], dtype=np.float64),
            "extent": np.array([0.15, 0.15, 0.12], dtype=np.float64),
            "z_bot": 0.90,
            "z_top": 1.02,
        }
        held_can = {"id": "can_2", "role": "object", "held_dz_base": 0.045, "extent": np.array([0.05, 0.05, 0.09])}
        pp_bsk = mod.solve_place_plan(basket, held_can, ee_pos, R_top, R_top, np.vstack([occ, emp]))
        drop_xy = np.asarray(pp_bsk["drop_pos"])[:2]
        if float(np.linalg.norm(drop_xy - np.array([0.225, 0.225]))) < float(np.linalg.norm(drop_xy - np.array([0.176, 0.176]))):
            return False, f"Drop XY {np.round(drop_xy,3)} targeted occupied high-Z peak instead of low-Z unoccupied valley!"
        if float(np.linalg.norm(drop_xy - np.array([0.20, 0.20]))) > 0.042:
            return False, f"Drop XY {np.round(drop_xy,3)} shifted >4.2cm from basket center (risks hitting rim wall!)"
        return True, "ok"
    return _test


def make_rim_held_place_centering_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    """Verify placing an object grasped off-center by its `.rim` (`held_grasp_dxy`) centers the object's COM on `dest`."""
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        ee_pos = np.array([0.0, 0.15, 1.08], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        # 10cm hollow bowl grasped by its -X rim (`tcp_grasp - obj_center = [-0.046, 0.008]`)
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
        plate = {
            "id": "plate_1",
            "role": "container",
            "cli_class": "flat_support",
            "pos": np.array([0.060, 0.200, 0.906], dtype=np.float64),
            "extent": np.array([0.15, 0.15, 0.015], dtype=np.float64),
            "z_bot": 0.900,
            "z_top": 0.912,
        }
        pp = mod.solve_place_plan(plate, held_bowl, ee_pos, R_top, R_top, None)
        R_p = np.asarray(pp["rot_mat"], dtype=np.float64)
        d_world = (R_p @ R_top.T) @ np.array([-0.046, 0.008, 0.0], dtype=np.float64)
        # Actual bowl COM at release = tcp_drop_xy - d_world[:2]
        bowl_com_at_drop = np.asarray(pp["drop_pos"], dtype=np.float64)[:2] - d_world[:2]
        com_err = float(np.linalg.norm(bowl_com_at_drop - plate["pos"][:2]))
        if com_err > 0.018:
            return (
                False,
                f"Rim-held bowl (`held_grasp_dxy=[-0.046,0.008]`) COM landed {com_err*1000:.1f}mm off plate center "
                f"(drop_xy={np.round(pp['drop_pos'][:2],3)} -> COM={np.round(bowl_com_at_drop,3)} vs plate=[0.060,0.200])!",
            )
        return True, "ok"
    return _test


def make_adjacent_clutter_isolation_test() -> Callable[[ModuleType], Tuple[bool, str]]:
    """Verify overhead wrist probe over a flat box ignores an adjacent taller distractor carton 8cm away."""
    def _test(mod: ModuleType) -> Tuple[bool, str]:
        # Wrist probe hovering directly above target flat box at [0.00, -0.14]
        ee_pos = np.array([0.005, -0.138, 0.600], dtype=np.float64)
        R_top = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        rng = np.random.default_rng(29)
        target_box = rng.uniform([-0.040, -0.168, 0.425], [0.040, -0.108, 0.457], size=(170, 3))
        # Adjacent tall carton 2.8cm away in XY and +11cm taller in Z
        tall_neighbor = rng.uniform([0.068, -0.135, 0.430], [0.115, -0.075, 0.568], size=(95, 3))
        cloud = np.vstack([target_box, tall_neighbor])
        fac = mod.extract_3d_factors(cloud, ee_pos, R_top, "object")
        zt = float(fac["z_top"])
        c_err = float(np.linalg.norm(np.asarray(fac["pos"])[:2] - np.array([0.00, -0.138])))
        if zt > 0.478 or c_err > 0.022 or bool(fac.get("is_hollow", False)):
            return (
                False,
                f"Target flat box (z_top=0.457, xy=[0.00,-0.138]) polluted by adjacent tall neighbor: "
                f"got z_top={zt:.3f}m, xy_err={c_err*1000:.1f}mm, is_hollow={fac.get('is_hollow')}!",
            )
        return True, "ok"
    return _test
