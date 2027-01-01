"""Family F4 (FLD v3.0): Closed-Loop Coupled Mechanical Die-Folder & Multi-Punch Registration.

Grounded in drawing_data/muse_fil/A14 (6,503 folding/reflection items) + vislift/family3/fold_engine.py.
v3.0 Closed-Loop Coupled Physics:
  - Square 100x100 sheet with TWO coupled multi-fold mechanical die stations:
      * Station A (Protected — 2 orthogonal folds + 1 punch -> 4 unfolded holes):
        Initially hits ALL 4 Blue-ringed Protected Targets (`P1..P4`, `S2 = True` at u=0)!
      * Station B (Repair — 2 folds incl. oblique diagonal + 1 punch -> 4 unfolded holes):
        Initially MISSES the Green-ringed Repair Targets (`T1..T4`, `S1 = False` at u=0)!
      * Plus 8-12 tight Red hatched `NO` forbidden zones placed around symmetry traps!
  - 8 Coupled Mechanical Stop Controls (`f1..f8` in [-1, 1]):
      * `f1..f4`: Station A crease stops & punch head (`c1_x, c2_y, p1_x, p1_y`) [Protected]
      * `f5..f8`: Station B oblique crease offset, vertical crease stop & punch head (`d3_off, c4_x, p2_x, p2_y`) [Repair]
      * Hidden thickness-drift & linkage coupling `x(u) = x_init + S * ((I+B)u + gamma*tanh(Cu))`:
        adjusting Station B stops pulls Station A holes OFF `P1..P4` or INTO red `NO` traps!
  - `render_fld_scene(scene, out_path, submission)` simulates BOTH exact fold/unfold stations under `x(u)`
    and draws ALL resulting unfolded holes (`X`) directly onto the sheet — ZERO scores or coordinates printed!
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import numpy as np

from ..common import (
    make_verdict,
    point_in_poly,
    rasterize_world_mask,
    save_figure,
    setup_world_figure,
    stable_seed,
)
from ..coupling import (
    eval_coupled_state,
    format_coupling_table,
    parse_controls,
    sample_coupled_actuator,
)

SHEET_SIZE = 100.0


def _reflect_point(pt: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]) -> Tuple[float, float]:
    x, y = pt
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return pt
    t = ((x - x1) * dx + (y - y1) * dy) / l2
    return (2.0 * (x1 + t * dx) - x, 2.0 * (y1 + t * dy) - y)


def _side_of_line(pt: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return (p2[0] - p1[0]) * (pt[1] - p1[1]) - (p2[1] - p1[1]) * (pt[0] - p1[0])


def _clip_poly_halfplane(
    poly: List[Tuple[float, float]],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    keep_positive: bool,
) -> List[Tuple[float, float]]:
    if not poly:
        return []

    def inside(pt: Tuple[float, float]) -> bool:
        s = _side_of_line(pt, p1, p2)
        return s >= -1e-9 if keep_positive else s <= 1e-9

    def intersect(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
        sa = _side_of_line(a, p1, p2)
        sb = _side_of_line(b, p1, p2)
        d = sa - sb
        if abs(d) < 1e-12:
            return a
        t = sa / d
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    out: List[Tuple[float, float]] = []
    for i in range(len(poly)):
        cur, prev = poly[i], poly[i - 1]
        if inside(cur):
            if not inside(prev):
                out.append(intersect(prev, cur))
            out.append(cur)
        elif inside(prev):
            out.append(intersect(prev, cur))
    return out


def _sim_station(folds: List[Dict[str, Any]], punch: Tuple[float, float]) -> List[Tuple[float, float]]:
    layers: List[Tuple[List[Tuple[float, float]], List[Tuple[Tuple[float, float], Tuple[float, float]]]]] = [
        ([(0.0, 0.0), (SHEET_SIZE, 0.0), (SHEET_SIZE, SHEET_SIZE), (0.0, SHEET_SIZE)], [])
    ]
    for f in folds:
        p1 = (float(f["p1"][0]), float(f["p1"][1]))
        p2 = (float(f["p2"][0]), float(f["p2"][1]))
        kp = (str(f["keep_side"]).lower() == "left")
        nl = []
        for poly, st in layers:
            k = _clip_poly_halfplane(poly, p1, p2, kp)
            m = _clip_poly_halfplane(poly, p1, p2, not kp)
            if len(k) >= 3:
                nl.append((k, st))
            if len(m) >= 3:
                nl.append(([_reflect_point(pt, p1, p2) for pt in m], st + [(p1, p2)]))
        if not nl:
            return []
        layers = nl

    px, py = punch
    if not (0.0 <= px <= SHEET_SIZE and 0.0 <= py <= SHEET_SIZE):
        return []
    holes: List[Tuple[float, float]] = []
    for poly, st in layers:
        if point_in_poly((px, py), poly):
            ux, uy = px, py
            for c1, c2 in reversed(st):
                ux, uy = _reflect_point((ux, uy), c1, c2)
            if all(math.hypot(ux - hx, uy - hy) > 0.5 for hx, hy in holes):
                holes.append((ux, uy))
    return holes


def _eval_fld_stations(scene: Dict[str, Any], x_vec: np.ndarray) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    c1x, c2y, p1x, p1y, d3o, c4x, p2x, p2y = [float(v) for v in x_vec]
    ks = scene["keep_sides"]
    folds_a = [
        {"p1": [c1x, 0.0], "p2": [c1x, 100.0], "keep_side": ks["a1"]},
        {"p1": [0.0, c2y], "p2": [100.0, c2y], "keep_side": ks["a2"]},
    ]
    if scene["diag_sign"] > 0:
        f_ob = {"p1": [0.0, d3o], "p2": [100.0, 100.0 + d3o], "keep_side": ks["b1"]}
    else:
        f_ob = {"p1": [0.0, 100.0 + d3o], "p2": [100.0, d3o], "keep_side": ks["b1"]}
    folds_b = [
        f_ob,
        {"p1": [c4x, 0.0], "p2": [c4x, 100.0], "keep_side": ks["b2"]},
    ]
    holes_a = _sim_station(folds_a, (p1x, p1y))
    holes_b = _sim_station(folds_b, (p2x, p2y))
    return holes_a, holes_b


def generate_fld_instance(idx: int, difficulty: str = "hard") -> Dict[str, Any]:
    rng = random.Random(stable_seed("FLD", idx, salt="visrepair_v3"))
    margin = 4.5
    target_r = 2.0

    for _ in range(3000):
        ks = {
            "a1": rng.choice(["left", "right"]),
            "a2": rng.choice(["left", "right"]),
            "b1": rng.choice(["left", "right"]),
            "b2": rng.choice(["left", "right"]),
        }
        diag_sign = rng.choice([-1, 1])

        c1x = float(rng.choice([42, 46, 50, 54, 58]))
        c2y = float(rng.choice([42, 46, 50, 54, 58]))
        p1x = float(rng.randrange(16, 85, 2))
        p1y = float(rng.randrange(16, 85, 2))

        d3o = float(rng.choice([-16, -10, -4, 4, 10, 16]))
        c4x = float(rng.choice([38, 44, 52, 58, 64]))
        p2x = float(rng.randrange(16, 85, 2))
        p2y = float(rng.randrange(16, 85, 2))

        x_gt = [c1x, c2y, p1x, p1y, d3o, c4x, p2x, p2y]
        tmp = {"keep_sides": ks, "diag_sign": diag_sign}
        ha_gt, hb_gt = _eval_fld_stations(tmp, np.array(x_gt))
        if len(ha_gt) != 4 or len(hb_gt) < 3 or len(hb_gt) > 4:
            continue

        all_gt = ha_gt + hb_gt
        if any(not (margin + 2.0 <= hx <= SHEET_SIZE - margin - 2.0 and margin + 2.0 <= hy <= SHEET_SIZE - margin - 2.0) for hx, hy in all_gt):
            continue
        min_pair = min(
            math.hypot(all_gt[i][0] - all_gt[j][0], all_gt[i][1] - all_gt[j][1])
            for i in range(len(all_gt)) for j in range(i + 1, len(all_gt))
        )
        if min_pair < 8.5:
            continue

        # Place 8-10 tight Red Forbidden NO zones near symmetry decoys
        decoys: List[Tuple[float, float]] = []
        for hx, hy in all_gt:
            decoys.extend([(100.0 - hx, hy), (hx, 100.0 - hy), (hy, hx), (100.0 - hy, 100.0 - hx)])
        rng.shuffle(decoys)
        forbidden: List[Dict[str, Any]] = []
        for dx, dy in decoys:
            if not (8.0 <= dx <= 92.0 and 8.0 <= dy <= 92.0):
                continue
            if all(math.hypot(dx - hx, dy - hy) >= 7.5 for hx, hy in all_gt):
                if all(math.hypot(dx - f["cx"], dy - f["cy"]) >= 9.0 for f in forbidden):
                    forbidden.append({"cx": round(dx, 2), "cy": round(dy, 2), "r": 3.5})
            if len(forbidden) >= 9:
                break
        if len(forbidden) < 6:
            continue

        ctrl_names = ["a_cx", "a_cy", "a_px", "a_py", "b_diag", "b_cx", "b_px", "b_py"]
        nom_scales = [12.0] * 8  # +/- ~12 sheet units stroke!
        act = sample_coupled_actuator(
            rng, ctrl_names, x_gt, nom_scales,
            target_indices=[4, 5, 6, 7],
            protected_indices=[0, 1, 2, 3],
            difficulty=difficulty,
        )

        scene = {
            "task_id": f"FLD_{idx:03d}",
            "family": "FLD",
            "version": "3.2",
            "difficulty": difficulty,
            "sheet_size": SHEET_SIZE,
            "margin": margin,
            "target_r": target_r,
            "keep_sides": ks,
            "diag_sign": diag_sign,
            "protected_targets": [{"id": f"P{i+1}", "cx": round(hx, 3), "cy": round(hy, 3), "r": target_r} for i, (hx, hy) in enumerate(ha_gt)],
            "repair_targets":    [{"id": f"T{i+1}", "cx": round(hx, 3), "cy": round(hy, 3), "r": target_r} for i, (hx, hy) in enumerate(hb_gt)],
            "forbidden": forbidden,
            "actuator": act,
            "oracle_submission": {"controls": act["u_oracle"]},
            "max_previews": 5,
            "provenance": "muse_fil/A14 + vislift/fold_engine (v3.0 coupled dual-station die-folder)",
        }

        ha_i, hb_i = _eval_fld_stations(scene, np.array(act["x_init"], dtype=float))
        if len(hb_i) < 2:
            continue
        v0 = verify_fld(scene, {"controls": {k: 0.0 for k in ctrl_names}})
        if not (v0["s2_preservation"] and not v0["s1_local_fix"]):
            continue
        if v0["details"]["repair_hit"] > 1:
            continue
        vo = verify_fld(scene, scene["oracle_submission"])
        if not (vo["s4_pass"] and vo["verifier_agree"]):
            continue
        vn = verify_fld(scene, {"controls": act["u_naive"]})
        if vn["s2_preservation"]:
            continue

        return scene
    raise RuntimeError("Failed to generate valid FLD v3.0 scene")


def render_fld_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if submission is not None:
        ok, _, u = parse_controls(scene["actuator"], submission)
        xv = eval_coupled_state(scene["actuator"], u) if ok and u is not None else np.array(scene["actuator"]["x_init"])
    else:
        xv = np.array(scene["actuator"]["x_init"], dtype=float)
    ha, hb = _eval_fld_stations(scene, xv)

    fig, ax = setup_world_figure(
        world_w=SHEET_SIZE, world_h=SHEET_SIZE, figsize=(8.2, 8.2), dpi=105,
        title=f"{scene['task_id']} · Coupled Dual-Die Folder (Blue P1..P4=Protected; Green T1..T{len(scene['repair_targets'])}=Repair)",
        grid_step=10.0, minor_step=2.0, bg_color="#FAFAFC",
    )
    m = float(scene["margin"])
    ax.add_patch(patches.Rectangle((m, m), SHEET_SIZE - 2 * m, SHEET_SIZE - 2 * m,
                                   facecolor="none", edgecolor="#94A3B8", ls=":", lw=1.2, zorder=2))

    for f in scene["forbidden"]:
        ax.add_patch(patches.Circle((f["cx"], f["cy"]), f["r"], facecolor="#FEE2E2", edgecolor="#DC2626", hatch="xxx", lw=1.5, alpha=0.82, zorder=3))
        ax.text(f["cx"], f["cy"], "NO", color="#991B1B", fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=4)

    for t in scene["protected_targets"]:
        ax.add_patch(patches.Circle((t["cx"], t["cy"]), t["r"], facecolor="#DBEAFE", edgecolor="#1D4ED8", lw=2.0, alpha=0.88, zorder=4))
        ax.text(t["cx"] + 2.9, t["cy"] + 1.8, t["id"], color="#1E3A8A", fontsize=7.8, fontweight="bold", zorder=6)

    for t in scene["repair_targets"]:
        ax.add_patch(patches.Circle((t["cx"], t["cy"]), t["r"], facecolor="#D1FAE5", edgecolor="#059669", lw=2.0, alpha=0.88, zorder=4))
        ax.text(t["cx"] + 2.9, t["cy"] + 1.8, t["id"], color="#065F46", fontsize=7.8, fontweight="bold", zorder=6)

    if ha:
        xs, ys = zip(*ha)
        ax.scatter(xs, ys, color="#1E3A8A", s=78, marker="x", linewidths=2.3, zorder=8, label="Station A Holes (Protected)")
    if hb:
        xs, ys = zip(*hb)
        ax.scatter(xs, ys, color="#B45309", s=78, marker="+", linewidths=2.5, zorder=8, label="Station B Holes (Repair)")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)
    return save_figure(fig, out_path, ax=ax)


def verify_fld(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_controls(scene["actuator"], submission)
    if not ok or u is None:
        return make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False, s3_visual_fidelity=False,
                            verifier_a_pass=False, verifier_b_pass=False, details={"error": msg})
    xv = eval_coupled_state(scene["actuator"], u)
    ha, hb = _eval_fld_stations(scene, xv)
    all_holes = ha + hb
    margin = float(scene["margin"])
    prot_t = scene["protected_targets"]
    rep_t = scene["repair_targets"]
    forb = scene["forbidden"]

    rep_hits = [any(math.hypot(hx - t["cx"], hy - t["cy"]) <= float(t["r"]) for hx, hy in hb) for t in rep_t]
    prot_hits = [any(math.hypot(hx - t["cx"], hy - t["cy"]) <= float(t["r"]) for hx, hy in ha) for t in prot_t]
    no_forb = all(math.hypot(hx - f["cx"], hy - f["cy"]) > float(f["r"]) for hx, hy in all_holes for f in forb)
    in_margin = all(margin <= hx <= SHEET_SIZE - margin and margin <= hy <= SHEET_SIZE - margin for hx, hy in all_holes)
    no_stray_a = (len(ha) == len(prot_t)) and all(any(math.hypot(hx - t["cx"], hy - t["cy"]) <= float(t["r"]) + 0.3 for t in prot_t) for hx, hy in ha)
    no_stray_b = (len(hb) == len(rep_t)) and all(any(math.hypot(hx - t["cx"], hy - t["cy"]) <= float(t["r"]) + 0.3 for t in rep_t) for hx, hy in hb)

    s1_local = all(rep_hits) and no_stray_b
    s2_preserve = all(prot_hits) and no_stray_a and no_forb

    # Verifier B: independent rasterized hole mask check
    h_mask = rasterize_world_mask([{"type": "circle", "cx": hx, "cy": hy, "r": 0.5} for hx, hy in all_holes], world_w=SHEET_SIZE, world_h=SHEET_SIZE, scale=4)
    f_mask = rasterize_world_mask([{"type": "circle", "cx": f["cx"], "cy": f["cy"], "r": f["r"]} for f in forb], world_w=SHEET_SIZE, world_h=SHEET_SIZE, scale=4)
    vb_forb = not bool((h_mask & f_mask).any())
    vb_targets = all(
        bool((h_mask & rasterize_world_mask([{"type": "circle", "cx": t["cx"], "cy": t["cy"], "r": t["r"]}], world_w=SHEET_SIZE, world_h=SHEET_SIZE, scale=4)).any())
        for t in prot_t + rep_t
    )
    s3_vis = in_margin and vb_forb
    verifier_a = s1_local and s2_preserve and in_margin
    verifier_b = vb_targets and vb_forb and no_stray_a and no_stray_b and in_margin

    return make_verdict(
        s0_valid=True, s1_local_fix=s1_local, s2_preservation=s2_preserve, s3_visual_fidelity=s3_vis,
        verifier_a_pass=verifier_a, verifier_b_pass=verifier_b,
        details={
            "repair_hit": sum(rep_hits), "repair_total": len(rep_t),
            "protected_hit": sum(prot_hits), "protected_total": len(prot_t),
            "no_forb": no_forb, "in_margin": in_margin,
        },
    )


def fld_instruction(scene: Dict[str, Any]) -> str:
    descs = {
        "a_cx": "Station A vertical crease stop (Protected P1..P4)",
        "a_cy": "Station A horizontal crease stop (Protected P1..P4)",
        "a_px": "Station A punch head X (Protected P1..P4)",
        "a_py": "Station A punch head Y (Protected P1..P4)",
        "b_diag": "Station B oblique 45-deg crease offset (Repair T1..Tk)",
        "b_cx": "Station B vertical crease stop (Repair T1..Tk)",
        "b_px": "Station B punch head X (Repair T1..Tk)",
        "b_py": "Station B punch head Y (Repair T1..Tk)",
    }
    tbl = format_coupling_table(scene["actuator"], descs)
    return f"""# TinyLab · Task `{scene['task_id']}` (Coupled Dual-Die Folder Registration)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png` (`100 x 100` sheet) at initial stop vector `u = 0`:
- **Blue circles (`P1..P4`, radius `{scene['target_r']}`)**: Protected targets ALREADY hit by Station A's navy `X` holes. **ALL FOUR MUST REMAIN HIT with ZERO stray holes.**
- **Green circles (`T1..T{len(scene['repair_targets'])}`, radius `{scene['target_r']}`)**: Broken targets currently MISSED by Station B's amber `+` holes. **ALL MUST BE HIT with ZERO stray holes.**
- **Red hatched `NO` zones**: ZERO unfolded holes from either station may enter any red circle.

## Coupled Mechanical Stop Controls (Hidden Gain & Linkage Coupling!)
Adjust 8 normalized stop dials in `[-1.0, 1.0]` (~`+/- 12` units nominal stroke with hidden thickness-drift & cross-coupling between Station B and Station A):

{tbl}

## Closed-Loop Visual Execution
Use `render_preview` (up to **{scene['max_previews']} executions**, returns ONLY the updated sheet PNG with unfolded `X` and `+` holes) to visually track hole movements, catch drift off `P1..P4` or into `NO` traps, and converge before calling `submit`.

## Required Submission (`/workspace/candidate.json` then call `submit`)
```json
{{
  "controls": {{"a_cx": 0.0, "a_cy": 0.0, "a_px": 0.0, "a_py": 0.0, "b_diag": 0.0, "b_cx": 0.0, "b_px": 0.0, "b_py": 0.0}}
}}
```
"""
