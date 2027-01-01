"""Family F6 (GEC v3.0): Closed-Loop Coupled CAD Linkage, Tilted Apollonius Tangency & Plate Docking.

Grounded in drawing_data/muse_fil/A06-A08+A13 (26,649 planar geometry/grid items)
+ vislift/family5/gen_5a+5b + drawing_bench/geom2d.py.

v3.0 Closed-Loop Coupled Physics:
  - Tilted reference tangent line `AB` + locked Blue circle `C1 [L]` + 4 locked plates (`P1, P2, P4, P6`)
    + 4 protected purple star landmarks (`L1..L4`).
  - TWO Protected Movable Elements (INITIALLY ALIGNED, `S2 = True` at u=0):
      * Protected Circle `C2` (navy dashed) — initially tangent to `C1 [L]` & tilted `AB` & passing through `Q2`!
      * Protected Plate `P3` (blue-slate) — initially docked inside its blue dashed alignment zone on `P4` & clear of `L1..L4`!
  - TWO Broken Target Elements (INITIALLY MISALIGNED, `S1 = False` at u=0):
      * Repair Circle `C3` (amber dashed) — must become externally tangent to `C2` & tangent to tilted `AB` & pass through `Q3`!
      * Repair Plate `P5` (coral) — must dock inside its green dashed target alignment zone on `P6` & stay clear of `L1..L4` & all circles!
  - 8 Coupled CAD Linkage Controls (`c2x, c2y, p3x, p3y, c3x, c3y, p5x, p5y` in [-1, 1]):
      * Moving `C3` and `P5` pulls coupled `C2` off `C1`/`AB`/`Q2` AND drags `P3` off its dock / onto landmark `L2`!
  - `render_gec_scene(scene, out_path, submission)` renders the ACTUAL updated geometric assembly under `x(u)`
    with ZERO coordinates, distances, or scores printed!
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import numpy as np

from ..common import (
    WORLD_H,
    WORLD_W,
    make_verdict,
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


def _signed_dist_to_line(pt: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]) -> Tuple[float, float]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L = math.hypot(dx, dy)
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx
    vx, vy = pt[0] - p1[0], pt[1] - p1[1]
    return (vx * nx + vy * ny), (vx * tx + vy * ty)


def _rect_circle_overlap(rect: List[float], circ: Dict[str, float]) -> bool:
    nx = max(rect[0], min(circ["cx"], rect[2]))
    ny = max(rect[1], min(circ["cy"], rect[3]))
    return math.hypot(circ["cx"] - nx, circ["cy"] - ny) < circ["r"] - 0.1


def generate_gec_instance(idx: int, difficulty: str = "hard") -> Dict[str, Any]:
    rng = random.Random(stable_seed("GEC", idx, salt="visrepair_v3"))

    for _ in range(500):
        ang_deg = float(rng.choice([-18, -14, -10, 10, 14, 18]))
        ang = math.radians(ang_deg)
        tx, ty = math.cos(ang), math.sin(ang)
        nx, ny = -ty, tx

        x_a = 8.0
        y_a = 26.0 if ang_deg < 0 else 8.0
        L_ab = 86.0
        x_b = round(x_a + L_ab * tx, 2)
        y_b = round(y_a + L_ab * ty, 2)
        if not (4.0 <= y_a <= 32.0 and 4.0 <= y_b <= 32.0):
            continue

        r1 = float(rng.choice([7.0, 8.0, 9.0]))
        r2 = float(rng.choice([6.0, 7.0, 8.0]))
        r3 = float(rng.choice([5.5, 6.5, 7.5]))
        u1 = float(rng.uniform(14.0, 19.0))
        u2 = u1 + 2.0 * math.sqrt(r1 * r2)
        u3 = u2 + 2.0 * math.sqrt(r2 * r3)
        if u3 + r3 > L_ab - 5.0:
            continue

        def uv_to_xy(u: float, v: float) -> Tuple[float, float]:
            return (round(x_a + u * tx + v * nx, 3), round(y_a + u * ty + v * ny, 3))

        c1x, c1y = uv_to_xy(u1, r1)
        c2x, c2y = uv_to_xy(u2, r2)
        c3x, c3y = uv_to_xy(u3, r3)
        if any(cx - r < 3.0 or cx + r > 97.0 or cy - r < 2.0 or cy + r > 43.0
               for cx, cy, r in [(c1x, c1y, r1), (c2x, c2y, r2), (c3x, c3y, r3)]):
            continue

        phi2 = math.radians(rng.choice([65, 90, 115]))
        phi3 = math.radians(rng.choice([65, 90, 115]))
        q2 = [round(c2x + r2 * math.cos(phi2), 2), round(c2y + r2 * math.sin(phi2), 2)]
        q3 = [round(c3x + r3 * math.cos(phi3), 2), round(c3y + r3 * math.sin(phi3), 2)]

        # Upper plate band y in [46, 66]
        flip = (idx % 2 == 1)
        def fx_r(r: List[float]) -> List[float]:
            return [round(100.0 - r[2], 1), r[1], round(100.0 - r[0], 1), r[3]] if flip else list(r)
        def fx_p(p: List[float]) -> List[float]:
            return [round(100.0 - p[0], 1), p[1]] if flip else list(p)

        p1 = {"id": "P1", "rect": fx_r([5.0,  47.0, 17.0, 57.0]), "color": "#CBD5E1"}
        p2 = {"id": "P2", "rect": fx_r([12.0, 52.0, 24.0, 62.0]), "color": "#E2E8F0"}
        p4 = {"id": "P4", "rect": fx_r([38.0, 48.0, 52.0, 58.0]), "color": "#FEF3C7"}
        p6 = {"id": "P6", "rect": fx_r([74.0, 48.0, 88.0, 58.0]), "color": "#EDE9FE"}

        # Movable plates P3 (Protected, size 12x9) and P5 (Repair, size 12x9) parameterized by center (cx, cy)
        pw, ph = 12.0, 9.0
        p3_gt_c = fx_p([50.0, 56.5])
        p5_gt_c = fx_p([86.0, 56.5])

        landmarks = [
            {"id": "L1", "pt": fx_p([3.5,  64.0])},
            {"id": "L2", "pt": fx_p([33.0, 56.5])},
            {"id": "L3", "pt": fx_p([66.5, 56.5])},
            {"id": "L4", "pt": fx_p([96.5, 65.0])},
        ]

        # Build coupled 8-control actuator over [c2x, c2y, p3cx, p3cy, c3x, c3y, p5cx, p5cy]
        ctrl_names = ["c2x", "c2y", "p3x", "p3y", "c3x", "c3y", "p5x", "p5y"]
        x_gt = [c2x, c2y, p3_gt_c[0], p3_gt_c[1], c3x, c3y, p5_gt_c[0], p5_gt_c[1]]
        nom_scales = [12.0] * 8
        act = sample_coupled_actuator(
            rng, ctrl_names, x_gt, nom_scales,
            target_indices=[4, 5, 6, 7],
            protected_indices=[0, 1, 2, 3],
            difficulty=difficulty,
        )

        scene = {
            "task_id": f"GEC_{idx:03d}",
            "family": "GEC",
            "version": "3.2",
            "difficulty": difficulty,
            "line_ab": {"p1": [x_a, y_a], "p2": [x_b, y_b], "angle_deg": ang_deg},
            "c1_locked": {"cx": c1x, "cy": c1y, "r": r1},
            "r2": r2, "r3": r3,
            "landmark_q2": q2, "landmark_q3": q3,
            "locked_plates": [p1, p2, p4, p6],
            "plate_size": [pw, ph],
            "p3_gt_center": p3_gt_c,
            "p5_gt_center": p5_gt_c,
            "landmarks": landmarks,
            "tol_circle": 0.62,
            "tol_plate": 0.95,
            "actuator": act,
            "oracle_submission": {"controls": act["u_oracle"]},
            "max_previews": 5,
            "provenance": "muse_fil/A06-A08+A13 + vislift/gen_5a+5b (v3.0 coupled CAD linkage)",
        }

        v0 = verify_gec(scene, {"controls": {k: 0.0 for k in ctrl_names}})
        if not (v0["s2_preservation"] and not v0["s1_local_fix"]):
            continue
        vo = verify_gec(scene, scene["oracle_submission"])
        if not (vo["s4_pass"] and vo["verifier_agree"]):
            continue
        vn = verify_gec(scene, {"controls": act["u_naive"]})
        if vn["s2_preservation"]:
            continue

        return scene
    raise RuntimeError("Failed to generate valid GEC v3.0 scene")


def _state_to_geom(scene: Dict[str, Any], xv: np.ndarray) -> Dict[str, Any]:
    pw, ph = scene["plate_size"]
    c2 = {"cx": float(xv[0]), "cy": float(xv[1]), "r": float(scene["r2"])}
    p3c = (float(xv[2]), float(xv[3]))
    c3 = {"cx": float(xv[4]), "cy": float(xv[5]), "r": float(scene["r3"])}
    p5c = (float(xv[6]), float(xv[7]))
    p3_rect = [p3c[0] - pw / 2.0, p3c[1] - ph / 2.0, p3c[0] + pw / 2.0, p3c[1] + ph / 2.0]
    p5_rect = [p5c[0] - pw / 2.0, p5c[1] - ph / 2.0, p5c[0] + pw / 2.0, p5c[1] + ph / 2.0]
    return {"c2": c2, "c3": c3, "p3c": p3c, "p5c": p5c, "p3_rect": p3_rect, "p5_rect": p5_rect}


def render_gec_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if submission is not None:
        ok, _, u = parse_controls(scene["actuator"], submission)
        xv = eval_coupled_state(scene["actuator"], u) if ok and u is not None else np.array(scene["actuator"]["x_init"])
    else:
        xv = np.array(scene["actuator"]["x_init"], dtype=float)
    g = _state_to_geom(scene, xv)
    pw, ph = scene["plate_size"]

    fig, ax = setup_world_figure(
        title=f"{scene['task_id']} · Coupled CAD Linkage (C2,P3=Protected; C3,P5=Repair; Dashed Boxes=Dock Targets)",
        grid_step=10.0, minor_step=2.0, bg_color="#FAFAFC",
    )
    p1, p2 = scene["line_ab"]["p1"], scene["line_ab"]["p2"]
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#0F172A", lw=2.6, zorder=2)
    ax.text(p1[0] - 2.2, p1[1] - 2.0, "A", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax.text(p2[0] + 1.0, p2[1] - 2.0, "B", fontsize=9.0, fontweight="bold", color="#0F172A")

    c1 = scene["c1_locked"]
    ax.add_patch(patches.Circle((c1["cx"], c1["cy"]), c1["r"], facecolor="#DBEAFE", edgecolor="#1E3A8A", lw=2.2, alpha=0.82, zorder=3))
    ax.text(c1["cx"], c1["cy"], "C1[L]", color="#1E3A8A", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=5)

    c2, c3 = g["c2"], g["c3"]
    ax.add_patch(patches.Circle((c2["cx"], c2["cy"]), c2["r"], facecolor="#E0F2FE", edgecolor="#0369A1", lw=2.2, alpha=0.78, zorder=3))
    ax.text(c2["cx"], c2["cy"], "C2[P]", color="#0C4A6E", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=5)

    ax.add_patch(patches.Circle((c3["cx"], c3["cy"]), c3["r"], facecolor="#FEF3C7", edgecolor="#B45309", ls="--", lw=2.2, alpha=0.78, zorder=3))
    ax.text(c3["cx"], c3["cy"], "C3[R]", color="#78350F", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=5)

    for qpt, qlbl, col in [(scene["landmark_q2"], "Q2", "#0369A1"), (scene["landmark_q3"], "Q3", "#059669")]:
        ax.scatter([qpt[0]], [qpt[1]], color=col, s=80, marker="D", edgecolor="#0F172A", lw=1.0, zorder=6)
        ax.text(qpt[0] + 1.8, qpt[1] + 1.4, qlbl, color=col, fontsize=8.2, fontweight="bold", zorder=7)

    for lm in scene["landmarks"]:
        lx, ly = lm["pt"]
        ax.scatter([lx], [ly], color="#7C3AED", s=80, marker="*", zorder=4)
        ax.text(lx, ly - 2.6, lm["id"], color="#5B21B6", fontsize=7.8, fontweight="bold", ha="center", zorder=4)

    for pl in scene["locked_plates"]:
        x0, y0, x1, y1 = pl["rect"]
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=pl["color"], edgecolor="#334155", lw=1.4, alpha=0.82, zorder=5))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{pl['id']}[L]", color="#0F172A", fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=6)

    # Dashed target dock boxes for P3 (blue) and P5 (green)
    for gt_c, ec in [(scene["p3_gt_center"], "#1D4ED8"), (scene["p5_gt_center"], "#059669")]:
        ax.add_patch(patches.Rectangle((gt_c[0] - pw / 2, gt_c[1] - ph / 2), pw, ph,
                                       facecolor="none", edgecolor=ec, ls="--", lw=2.0, zorder=7))

    # Actual P3 (Protected) and P5 (Repair) plates
    for rc, fc, ec, lbl in [
        (g["p3_rect"], "#93C5FD", "#1D4ED8", "P3[P]"),
        (g["p5_rect"], "#FCA5A5", "#B91C1C", "P5[R]"),
    ]:
        ax.add_patch(patches.Rectangle((rc[0], rc[1]), rc[2] - rc[0], rc[3] - rc[1], facecolor=fc, edgecolor=ec, lw=1.8, alpha=0.74, zorder=8))
        ax.text((rc[0] + rc[2]) / 2, (rc[1] + rc[3]) / 2, lbl, color="#0F172A", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=9)

    return save_figure(fig, out_path, ax=ax)


def verify_gec(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_controls(scene["actuator"], submission)
    if not ok or u is None:
        return make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False, s3_visual_fidelity=False,
                            verifier_a_pass=False, verifier_b_pass=False, details={"error": msg})
    xv = eval_coupled_state(scene["actuator"], u)
    g = _state_to_geom(scene, xv)
    c1, c2, c3 = scene["c1_locked"], g["c2"], g["c3"]
    lp1, lp2 = tuple(scene["line_ab"]["p1"]), tuple(scene["line_ab"]["p2"])
    L_ab = math.hypot(lp2[0] - lp1[0], lp2[1] - lp1[1])
    tc = float(scene["tol_circle"])
    tp = float(scene["tol_plate"])

    # Protected C2 & P3 checks (S2)
    tan_c2_c1 = abs(math.hypot(c2["cx"] - c1["cx"], c2["cy"] - c1["cy"]) - (c1["r"] + c2["r"])) <= tc
    d2, u2 = _signed_dist_to_line((c2["cx"], c2["cy"]), lp1, lp2)
    tan_c2_ab = abs(d2 - c2["r"]) <= tc and (0.0 <= u2 <= L_ab)
    pass_q2 = abs(math.hypot(c2["cx"] - scene["landmark_q2"][0], c2["cy"] - scene["landmark_q2"][1]) - c2["r"]) <= tc
    p3_dock = math.hypot(g["p3c"][0] - scene["p3_gt_center"][0], g["p3c"][1] - scene["p3_gt_center"][1]) <= tp

    # Repair C3 & P5 checks (S1)
    tan_c3_c2 = abs(math.hypot(c3["cx"] - c2["cx"], c3["cy"] - c2["cy"]) - (c2["r"] + c3["r"])) <= tc
    d3, u3 = _signed_dist_to_line((c3["cx"], c3["cy"]), lp1, lp2)
    tan_c3_ab = abs(d3 - c3["r"]) <= tc and (0.0 <= u3 <= L_ab)
    pass_q3 = abs(math.hypot(c3["cx"] - scene["landmark_q3"][0], c3["cy"] - scene["landmark_q3"][1]) - c3["r"]) <= tc
    p5_dock = math.hypot(g["p5c"][0] - scene["p5_gt_center"][0], g["p5c"][1] - scene["p5_gt_center"][1]) <= tp

    all_rects = [pl["rect"] for pl in scene["locked_plates"]] + [g["p3_rect"], g["p5_rect"]]
    lm_clear = all(
        not (rc[0] - 0.6 <= lm["pt"][0] <= rc[2] + 0.6 and rc[1] - 0.6 <= lm["pt"][1] <= rc[3] + 0.6)
        for lm in scene["landmarks"] for rc in all_rects
    )
    plates_clear_circ = all(
        not _rect_circle_overlap(rc, circ)
        for rc in (g["p3_rect"], g["p5_rect"]) for circ in (c1, c2, c3)
    )
    in_bounds = all(
        0.0 <= rc[0] < rc[2] <= WORLD_W and 0.0 <= rc[1] < rc[3] <= WORLD_H
        for rc in (g["p3_rect"], g["p5_rect"])
    ) and all(
        0.0 <= circ["cx"] - circ["r"] and circ["cx"] + circ["r"] <= WORLD_W and 0.0 <= circ["cy"] - circ["r"] and circ["cy"] + circ["r"] <= WORLD_H
        for circ in (c2, c3)
    )

    s1_local = tan_c3_c2 and tan_c3_ab and pass_q3 and p5_dock
    s2_preserve = tan_c2_c1 and tan_c2_ab and pass_q2 and p3_dock and lm_clear and plates_clear_circ

    # Verifier B: independent rasterized landmark visibility & plate dock IoU mask check
    u_pmask = rasterize_world_mask([{"type": "rect", "rect": rc} for rc in all_rects], scale=5)
    lm_mask = rasterize_world_mask([{"type": "circle", "cx": lm["pt"][0], "cy": lm["pt"][1], "r": 0.5} for lm in scene["landmarks"]], scale=5)
    vb_lm = not bool((lm_mask & u_pmask).any())

    s3_vis = in_bounds and vb_lm and plates_clear_circ
    verifier_a = s1_local and s2_preserve and in_bounds
    verifier_b = s1_local and tan_c2_c1 and tan_c2_ab and pass_q2 and p3_dock and vb_lm and plates_clear_circ and in_bounds

    return make_verdict(
        s0_valid=True, s1_local_fix=s1_local, s2_preservation=s2_preserve, s3_visual_fidelity=s3_vis,
        verifier_a_pass=verifier_a, verifier_b_pass=verifier_b,
        details={
            "tan_c2_c1": tan_c2_c1, "tan_c2_ab": tan_c2_ab, "pass_q2": pass_q2, "p3_dock": p3_dock,
            "tan_c3_c2": tan_c3_c2, "tan_c3_ab": tan_c3_ab, "pass_q3": pass_q3, "p5_dock": p5_dock,
            "lm_clear": lm_clear, "plates_clear_circ": plates_clear_circ, "in_bounds": in_bounds,
        },
    )


def gec_instruction(scene: Dict[str, Any]) -> str:
    descs = {
        "c2x": "Protected Circle C2 center X",
        "c2y": "Protected Circle C2 center Y",
        "p3x": "Protected Plate P3 center X",
        "p3y": "Protected Plate P3 center Y",
        "c3x": "Repair Circle C3 center X",
        "c3y": "Repair Circle C3 center Y",
        "p5x": "Repair Plate P5 center X",
        "p5y": "Repair Plate P5 center Y",
    }
    tbl = format_coupling_table(scene["actuator"], descs)
    return f"""# TinyLab · Task `{scene['task_id']}` (Coupled CAD Tangency & Plate Docking Repair)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png` (`X in [0, 100]`, `Y in [0, 70]`) at initial linkage vector `u = 0`:
- **Tilted black line `AB` & Blue Circle `C1[L]`**: Locked geometric anchors.
- **Protected Elements (`C2[P]` sky-blue circle, `P3[P]` light-blue plate)**: Initially ALIGNED (`C2` tangent to `C1` & `AB` & passing through `Q2`; `P3` docked in its blue dashed box). **BOTH MUST REMAIN ALIGNED.**
- **Repair Elements (`C3[R]` amber dashed circle, `P5[R]` coral plate)**: Initially MISALIGNED. **`C3` must become tangent to `C2` & `AB` & pass through `Q3` (tol `<= {scene['tol_circle']}`); `P5` must dock inside its green dashed box (tol `<= {scene['tol_plate']}`).**
- **Purple Stars (`L1..L4`)**: ALL four landmarks must stay unoccluded, and movable plates must not overlap circles `C1..C3`.

## Coupled CAD Linkage Controls (Hidden Cross-Coupling!)
Adjust 8 normalized linkage dials in `[-1.0, 1.0]` (~`+/- 12` units nominal stroke with hidden mechanical linkage coupling):

{tbl}

## Closed-Loop Visual Execution
Use `render_preview` (up to **{scene['max_previews']} executions**, returns ONLY the updated geometric diagram PNG) to observe how circles and plates shift, catch collateral drift on `C2`/`P3` or landmark occlusion, and converge before calling `submit`.

## Required Submission (`/workspace/candidate.json` then call `submit`)
```json
{{
  "controls": {{"c2x": 0.0, "c2y": 0.0, "p3x": 0.0, "p3y": 0.0, "c3x": 0.0, "c3y": 0.0, "p5x": 0.0, "p5y": 0.0}}
}}
```
"""
