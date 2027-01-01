"""Family F5 (GEO v3.0): Closed-Loop Coupled RF Relay Mast Positioning & 3D Terrain LOS Network.

Grounded in drawing_data/muse_fil/E01-E03 (1,680 topographic contour/visibility/watershed items)
+ vislift/family1/gen_1d.py + drawing_bench contour scenes.

v3.0 Closed-Loop Coupled Physics:
  - Non-Gaussian composite topographic DEM (rotated central ridge + sinusoidal undulations + tanh cliff)
    rendered as a clean **monochrome sepia contour map** (NO flat RGB contourf bands!).
  - 6 observation peaks (`P1..P6`), 4 red landslide hazards (`HZ1..HZ4`), 2 blue watersheds (`WS1..WS2`),
    and **4 guy-wired RF Relay Masts (`R1..R4`)**:
      * Protected Masts (`R1`, `R2`): initially clear of hazards/watersheds with active 3D terrain LOS to
        Protected Peaks `P1, P2, P3` AND mutual link `R1 <-> R2` (`S2 = True` at u=0)!
      * Repair Masts (`R3`, `R4`): initially blocked by terrain ridges from Repair Peaks `P4, P5, P6`
        (`S1 = False` at u=0)!
  - 8 Coupled Winch Controls (`r1x, r1y, r2x, r2y, r3x, r3y, r4x, r4y` in [-1, 1]):
      * Moving `R3`/`R4` to clear terrain ridges pulls guy-wired neighbors `R1`/`R2` via hidden coupling,
        breaking protected links `P1..P3` or dragging masts into `HZ`/`WS` (real Collateral Damage!).
  - `render_geo_scene(scene, out_path, submission)` renders ACTUAL mast positions + visual 3D LOS rays
    (solid green if clear; dashed red ending with an `X` at exact terrain blocking point if occluded!).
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


def eval_dem(terrain: Dict[str, Any], x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
    z = float(terrain["base_elev"])
    for p in terrain["bumps"]:
        dx = x - p["cx"]
        dy = y - p["cy"]
        c = math.cos(p["theta"])
        s = math.sin(p["theta"])
        u = c * dx + s * dy
        v = -s * dx + c * dy
        z = z + p["amp"] * np.exp(-(u * u) / (2.0 * p["su"] ** 2) - (v * v) / (2.0 * p["sv"] ** 2))
    wv = terrain["wave"]
    z = z + wv["amp"] * np.sin(wv["kx"] * x + wv["ky"] * y + wv["phase"])
    sh = terrain["shelf"]
    proj = sh["nx"] * (x - sh["x0"]) + sh["ny"] * (y - sh["y0"])
    z = z + sh["amp"] * 0.5 * (1.0 + np.tanh(proj / sh["width"]))
    return z


def trace_los_3d(
    terrain: Dict[str, Any],
    a: Tuple[float, float],
    b: Tuple[float, float],
    tower_h: float = 8.0,
    n_samples: int = 160,
) -> Tuple[bool, Optional[Tuple[float, float]]]:
    """Return (is_clear, first_blocking_point_or_None)."""
    ts = np.linspace(0.0, 1.0, n_samples)
    xs = a[0] + ts * (b[0] - a[0])
    ys = a[1] + ts * (b[1] - a[1])
    terr = eval_dem(terrain, xs, ys)
    za = float(eval_dem(terrain, a[0], a[1])) + tower_h
    zb = float(eval_dem(terrain, b[0], b[1])) + tower_h
    ray = za + ts * (zb - za)
    blocked = np.where(ray[2:-2] <= terr[2:-2] + 0.5)[0]
    if len(blocked) == 0:
        return True, None
    idx_b = int(blocked[0]) + 2
    return False, (float(xs[idx_b]), float(ys[idx_b]))


def _mast_clear(pt: Tuple[float, float], hazards: List[Dict[str, Any]], watersheds: List[Dict[str, Any]], pad: float = 0.0) -> bool:
    x, y = pt
    if not (2.0 <= x <= WORLD_W - 2.0 and 2.0 <= y <= WORLD_H - 2.0):
        return False
    for h in hazards:
        if math.hypot(x - h["cx"], y - h["cy"]) <= h["r"] + pad:
            return False
    for w in watersheds:
        x0, y0, x1, y1 = w["rect"]
        if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
            return False
    return True


def generate_geo_instance(idx: int, difficulty: str = "hard") -> Dict[str, Any]:
    rng = random.Random(stable_seed("GEO", idx, salt="visrepair_v3"))

    for _ in range(400):
        # Central tall ridge + two flank ridges creating sharp 3D LOS shadow boundaries!
        cx_mid = round(rng.uniform(45.0, 55.0), 1)
        cy_mid = round(rng.uniform(32.0, 38.0), 1)
        th_mid = round(math.radians(rng.choice([25, 45, 70, 115, 140, 160])), 4)

        # 6 Observation Peaks (3 Protected P1..P3 on West/North; 3 Repair P4..P6 on East/South)
        p1 = [round(rng.uniform(8.0, 15.0), 1),  round(rng.uniform(54.0, 62.0), 1)]
        p2 = [round(rng.uniform(8.0, 15.0), 1),  round(rng.uniform(10.0, 18.0), 1)]
        p3 = [round(rng.uniform(36.0, 44.0), 1), round(rng.uniform(58.0, 64.0), 1)]
        p4 = [round(rng.uniform(85.0, 92.0), 1), round(rng.uniform(54.0, 62.0), 1)]
        p5 = [round(rng.uniform(85.0, 92.0), 1), round(rng.uniform(10.0, 18.0), 1)]
        p6 = [round(rng.uniform(56.0, 64.0), 1), round(rng.uniform(7.0, 13.0), 1)]

        # Add flank ridges inboard of the mast corridors so inward drift triggers terrain LOS occlusion!
        bumps = [
            {"cx": cx_mid, "cy": cy_mid, "amp": round(rng.uniform(200.0, 235.0), 1), "su": 13.0, "sv": 8.0, "theta": th_mid},
            {"cx": round(rng.uniform(33.0, 39.0), 1), "cy": round(rng.uniform(32.0, 40.0), 1), "amp": round(rng.uniform(120.0, 150.0), 1), "su": 6.5, "sv": 6.5, "theta": 0.0},
            {"cx": round(rng.uniform(61.0, 67.0), 1), "cy": round(rng.uniform(30.0, 38.0), 1), "amp": round(rng.uniform(125.0, 155.0), 1), "su": 6.5, "sv": 6.5, "theta": 0.0},
            {"cx": p1[0], "cy": p1[1], "amp": 125.0, "su": 8.0, "sv": 8.0, "theta": 0.0},
            {"cx": p2[0], "cy": p2[1], "amp": 125.0, "su": 8.0, "sv": 8.0, "theta": 0.0},
            {"cx": p3[0], "cy": p3[1], "amp": 130.0, "su": 8.0, "sv": 8.0, "theta": 0.0},
            {"cx": p4[0], "cy": p4[1], "amp": 125.0, "su": 8.0, "sv": 8.0, "theta": 0.0},
            {"cx": p5[0], "cy": p5[1], "amp": 125.0, "su": 8.0, "sv": 8.0, "theta": 0.0},
            {"cx": p6[0], "cy": p6[1], "amp": 130.0, "su": 8.0, "sv": 8.0, "theta": 0.0},
        ]
        wave = {
            "amp": round(rng.uniform(8.0, 13.0), 2),
            "kx": round(rng.uniform(0.06, 0.10), 4),
            "ky": round(rng.uniform(0.06, 0.10) * rng.choice([-1.0, 1.0]), 4),
            "phase": round(rng.uniform(0.0, 6.28), 3),
        }
        sh_ang = math.radians(rng.uniform(15.0, 165.0))
        shelf = {
            "amp": round(rng.uniform(22.0, 35.0), 1),
            "x0": 50.0, "y0": 35.0,
            "nx": round(math.cos(sh_ang), 4), "ny": round(math.sin(sh_ang), 4), "width": 11.0,
        }
        terrain = {"base_elev": 100.0, "bumps": bumps, "wave": wave, "shelf": shelf}

        # GT Relay positions placed near elevated shoulders with crisp LOS AND tight proximity to hazards/shadows!
        # R1 (Protected) covers P1 & P3; R2 (Protected) covers P2 & R1<->R2;
        # R3 (Repair) covers P4 & P6; R4 (Repair) covers P5 & R3<->R4!
        # Find crisp GT spots via fast local sampling
        def pick_spot(xr, yr, req_pts):
            for _s in range(60):
                px = round(rng.uniform(xr[0], xr[1]), 1)
                py = round(rng.uniform(yr[0], yr[1]), 1)
                if all(trace_los_3d(terrain, (px, py), tuple(q))[0] for q in req_pts):
                    return [px, py]
            return None

        r1_gt = pick_spot((18.0, 32.0), (46.0, 58.0), [p1, p3])
        r2_gt = pick_spot((16.0, 30.0), (16.0, 28.0), [p2])
        if r1_gt is None or r2_gt is None or not trace_los_3d(terrain, tuple(r1_gt), tuple(r2_gt))[0]:
            continue
        r3_gt = pick_spot((68.0, 82.0), (46.0, 58.0), [p4])
        r4_gt = pick_spot((68.0, 82.0), (14.0, 26.0), [p5, p6])
        if r3_gt is None or r4_gt is None or not trace_los_3d(terrain, tuple(r3_gt), tuple(r4_gt))[0]:
            continue

        # Place 4 tight hazards right beside R1..R4 (~5.5-7.5 units away!) so coupled drift drags masts into hazards!
        hazards = []
        for hi, (rx, ry) in enumerate([r1_gt, r2_gt, r3_gt, r4_gt], start=1):
            ang_h = rng.uniform(0.0, 2.0 * math.pi)
            hr = 4.2
            hx = round(max(7.0, min(93.0, rx + (hr + 2.4) * math.cos(ang_h))), 1)
            hy = round(max(7.0, min(63.0, ry + (hr + 2.4) * math.sin(ang_h))), 1)
            hazards.append({"id": f"HZ{hi}", "cx": hx, "cy": hy, "r": hr})
        watersheds = [
            {"id": "WS1", "rect": [42.0, 2.0, 52.0, 12.0]},
            {"id": "WS2", "rect": [46.0, 58.0, 56.0, 68.0]},
        ]
        if any(not _mast_clear(tuple(r), hazards, watersheds, pad=0.8) for r in (r1_gt, r2_gt, r3_gt, r4_gt)):
            continue

        # Build coupled 8-control actuator over [r1x, r1y, r2x, r2y, r3x, r3y, r4x, r4y]
        ctrl_names = ["r1x", "r1y", "r2x", "r2y", "r3x", "r3y", "r4x", "r4y"]
        x_gt = [r1_gt[0], r1_gt[1], r2_gt[0], r2_gt[1], r3_gt[0], r3_gt[1], r4_gt[0], r4_gt[1]]
        nom_scales = [16.0] * 8  # +/- ~16 world units!
        act = sample_coupled_actuator(
            rng, ctrl_names, x_gt, nom_scales,
            target_indices=[4, 5, 6, 7],
            protected_indices=[0, 1, 2, 3],
            difficulty=difficulty,
        )

        # Target dock zones around R3_gt, R4_gt? No — pure 3D terrain LOS + hazard/watershed + range!
        # Add tight link range limit (<= 38 units for R1<->R2 and R3<->R4) AND tight hazard/LOS gates!
        scene = {
            "task_id": f"GEO_{idx:03d}",
            "family": "GEO",
            "version": "3.2",
            "difficulty": difficulty,
            "terrain": terrain,
            "peaks": [
                {"id": "P1", "pt": p1, "mast": 0, "protected": True},
                {"id": "P2", "pt": p2, "mast": 1, "protected": True},
                {"id": "P3", "pt": p3, "mast": 0, "protected": True},
                {"id": "P4", "pt": p4, "mast": 2, "protected": False},
                {"id": "P5", "pt": p5, "mast": 3, "protected": False},
                {"id": "P6", "pt": p6, "mast": 3, "protected": False},
            ],
            "hazards": hazards,
            "watersheds": watersheds,
            "target_zones": [
                {"id": "Z3", "mast": 2, "cx": r3_gt[0], "cy": r3_gt[1], "r": 2.5},
                {"id": "Z4", "mast": 3, "cx": r4_gt[0], "cy": r4_gt[1], "r": 2.5},
            ],
            "protected_zones": [
                {"id": "Z1", "mast": 0, "cx": r1_gt[0], "cy": r1_gt[1], "r": 2.7},
                {"id": "Z2", "mast": 1, "cx": r2_gt[0], "cy": r2_gt[1], "r": 2.7},
            ],
            "actuator": act,
            "oracle_submission": {"controls": act["u_oracle"]},
            "max_previews": 5,
            "provenance": "muse_fil/E01-E03 + vislift/gen_1d (v3.0 coupled 4-mast RF terrain network)",
        }

        v0 = verify_geo(scene, {"controls": {k: 0.0 for k in ctrl_names}})
        if not (v0["s2_preservation"] and not v0["s1_local_fix"]):
            continue
        vo = verify_geo(scene, scene["oracle_submission"])
        if not (vo["s4_pass"] and vo["verifier_agree"]):
            continue
        vn = verify_geo(scene, {"controls": act["u_naive"]})
        if vn["s2_preservation"]:
            continue

        return scene
    raise RuntimeError("Failed to generate valid GEO v3.0 scene")


def render_geo_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if submission is not None:
        ok, _, u = parse_controls(scene["actuator"], submission)
        xv = eval_coupled_state(scene["actuator"], u) if ok and u is not None else np.array(scene["actuator"]["x_init"])
    else:
        xv = np.array(scene["actuator"]["x_init"], dtype=float)
    masts = [(float(xv[2 * i]), float(xv[2 * i + 1])) for i in range(4)]

    fig, ax = setup_world_figure(
        title=f"{scene['task_id']} · Coupled 4-Mast RF Terrain Network (R1,R2=Protected; R3,R4=Repair)",
        grid_step=10.0, minor_step=2.0, bg_color="#FCFBF7",
    )
    xs = np.linspace(0.0, WORLD_W, 181)
    ys = np.linspace(0.0, WORLD_H, 127)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = eval_dem(scene["terrain"], XX, YY)

    # Monochrome sepia contour lines (NO flat RGB contourf bands!)
    zmin = int(math.floor(float(ZZ.min()) / 18.0) * 18)
    zmax = int(math.ceil(float(ZZ.max()) / 18.0) * 18) + 18
    levels = np.arange(zmin, zmax, 18)
    cs = ax.contour(XX, YY, ZZ, levels=levels, colors="#78716C", linewidths=0.85, alpha=0.85, zorder=2)
    ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d m")

    for hz in scene["hazards"]:
        ax.add_patch(patches.Circle((hz["cx"], hz["cy"]), hz["r"], facecolor="#FCA5A5", edgecolor="#DC2626", hatch="///", lw=1.6, alpha=0.68, zorder=3))
        ax.text(hz["cx"], hz["cy"], hz["id"], color="#7F1D1D", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4)
    for ws in scene["watersheds"]:
        x0, y0, x1, y1 = ws["rect"]
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#93C5FD", edgecolor="#1D4ED8", hatch="\\\\\\", lw=1.6, alpha=0.65, zorder=3))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, ws["id"], color="#1E3A8A", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=4)

    # Draw protected pads (blue dashed circles) & repair pads (green dashed circles)
    for z in scene["protected_zones"]:
        ax.add_patch(patches.Circle((z["cx"], z["cy"]), z["r"], facecolor="#DBEAFE", edgecolor="#1D4ED8", ls="--", lw=1.8, alpha=0.55, zorder=4))
    for z in scene["target_zones"]:
        ax.add_patch(patches.Circle((z["cx"], z["cy"]), z["r"], facecolor="#D1FAE5", edgecolor="#059669", ls="--", lw=1.8, alpha=0.55, zorder=4))

    # Peaks and visual 3D LOS rays
    for pk in scene["peaks"]:
        pt = pk["pt"]
        m_pt = masts[pk["mast"]]
        ok_los, blk = trace_los_3d(scene["terrain"], m_pt, tuple(pt))
        if ok_los:
            ax.plot([m_pt[0], pt[0]], [m_pt[1], pt[1]], color="#16A34A", lw=1.7, ls="-", alpha=0.85, zorder=5)
        else:
            ax.plot([m_pt[0], pt[0]], [m_pt[1], pt[1]], color="#DC2626", lw=1.4, ls="--", alpha=0.75, zorder=5)
            if blk is not None:
                ax.scatter([blk[0]], [blk[1]], color="#DC2626", marker="x", s=55, linewidths=2.0, zorder=7)
        ax.scatter([pt[0]], [pt[1]], color="#0F172A", s=65, marker="^", zorder=6)
        ax.text(pt[0], pt[1] + 2.3, pk["id"], color="#0F172A", fontsize=7.6, fontweight="bold", ha="center", zorder=7)

    # Backbone links R1<->R2 and R3<->R4
    for (i, j) in [(0, 1), (2, 3)]:
        ok_b, blk = trace_los_3d(scene["terrain"], masts[i], masts[j])
        ax.plot([masts[i][0], masts[j][0]], [masts[i][1], masts[j][1]],
                color="#0284C7" if ok_b else "#DC2626", lw=1.6, ls=":" if ok_b else "--", zorder=5)
        if not ok_b and blk is not None:
            ax.scatter([blk[0]], [blk[1]], color="#DC2626", marker="x", s=55, linewidths=2.0, zorder=7)

    # Masts R1..R4
    for mi, (mx, my) in enumerate(masts):
        col = "#1E3A8A" if mi < 2 else "#B45309"
        ax.scatter([mx], [my], color=col, s=95, marker="D", edgecolor="white", lw=1.3, zorder=8)
        ax.text(mx + 2.0, my + 1.8, f"R{mi+1}", color=col, fontsize=8.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor=col, alpha=0.90, lw=0.6), zorder=9)

    return save_figure(fig, out_path, ax=ax)


def verify_geo(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_controls(scene["actuator"], submission)
    if not ok or u is None:
        return make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False, s3_visual_fidelity=False,
                            verifier_a_pass=False, verifier_b_pass=False, details={"error": msg})
    xv = eval_coupled_state(scene["actuator"], u)
    masts = [(float(xv[2 * i]), float(xv[2 * i + 1])) for i in range(4)]

    # S1 (Repair): R3, R4 inside their green target survey pads, clear 3D LOS to P4, P5, P6 AND mutual R3<->R4 LOS!
    rep_pads = all(math.hypot(masts[z["mast"]][0] - z["cx"], masts[z["mast"]][1] - z["cy"]) <= z["r"] for z in scene["target_zones"])
    rep_los = all(trace_los_3d(scene["terrain"], masts[pk["mast"]], tuple(pk["pt"]))[0] for pk in scene["peaks"] if not pk["protected"])
    rep_bb = trace_los_3d(scene["terrain"], masts[2], masts[3])[0]
    s1_local = rep_pads and rep_los and rep_bb

    # S2 (Preservation): R1, R2 stay inside their blue protected pads, clear 3D LOS to P1..P3, mutual R1<->R2 LOS, AND all 4 masts clear of HZ/WS!
    prot_pads = all(math.hypot(masts[z["mast"]][0] - z["cx"], masts[z["mast"]][1] - z["cy"]) <= z["r"] for z in scene["protected_zones"])
    prot_los = all(trace_los_3d(scene["terrain"], masts[pk["mast"]], tuple(pk["pt"]))[0] for pk in scene["peaks"] if pk["protected"])
    prot_bb = trace_los_3d(scene["terrain"], masts[0], masts[1])[0]
    all_clear = all(_mast_clear(m, scene["hazards"], scene["watersheds"]) for m in masts)
    s2_preserve = prot_pads and prot_los and prot_bb and all_clear

    # Verifier B: independent rasterized pad & hazard/watershed mask check
    m_masks = [rasterize_world_mask([{"type": "circle", "cx": m[0], "cy": m[1], "r": 0.45}], scale=5) for m in masts]
    forb_m = rasterize_world_mask(
        [{"type": "circle", "cx": h["cx"], "cy": h["cy"], "r": h["r"] - 0.2} for h in scene["hazards"]] +
        [{"type": "rect", "rect": [w["rect"][0] + 0.2, w["rect"][1] + 0.2, w["rect"][2] - 0.2, w["rect"][3] - 0.2]} for w in scene["watersheds"]],
        scale=5,
    )
    vb_clear = all(not bool((mm & forb_m).any()) for mm in m_masks)
    vb_pads = all(
        bool((m_masks[z["mast"]] & rasterize_world_mask([{"type": "circle", "cx": z["cx"], "cy": z["cy"], "r": z["r"]}], scale=5)).any())
        for z in scene["protected_zones"] + scene["target_zones"]
    )

    s3_vis = all_clear and vb_clear
    verifier_a = s1_local and s2_preserve
    verifier_b = vb_clear and vb_pads and rep_los and rep_bb and prot_los and prot_bb

    return make_verdict(
        s0_valid=True, s1_local_fix=s1_local, s2_preservation=s2_preserve, s3_visual_fidelity=s3_vis,
        verifier_a_pass=verifier_a, verifier_b_pass=verifier_b,
        details={"rep_pads": rep_pads, "rep_los": rep_los, "rep_bb": rep_bb,
                 "prot_pads": prot_pads, "prot_los": prot_los, "prot_bb": prot_bb, "all_clear": all_clear},
    )


def geo_instruction(scene: Dict[str, Any]) -> str:
    descs = {
        "r1x": "Protected Mast R1 X-position (Blue Pad + P1, P3)",
        "r1y": "Protected Mast R1 Y-position (Blue Pad + P1, P3)",
        "r2x": "Protected Mast R2 X-position (Blue Pad + P2)",
        "r2y": "Protected Mast R2 Y-position (Blue Pad + P2)",
        "r3x": "Repair Mast R3 X-position (Green Pad + P4)",
        "r3y": "Repair Mast R3 Y-position (Green Pad + P4)",
        "r4x": "Repair Mast R4 X-position (Green Pad + P5, P6)",
        "r4y": "Repair Mast R4 Y-position (Green Pad + P5, P6)",
    }
    tbl = format_coupling_table(scene["actuator"], descs)
    return f"""# TinyLab · Task `{scene['task_id']}` (Coupled 4-Mast RF Terrain Network)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, a topographic contour map with 4 guy-wired RF Relay Masts (`R1..R4`) and 6 peaks (`P1..P6`) at `u = 0`:
- **Protected Masts (`R1, R2` navy diamonds)**: Initially inside their blue dashed survey pads with solid green 3D LOS to `P1, P2, P3` and backbone `R1 <-> R2`. **ALL MUST STAY PRESERVED.**
- **Repair Masts (`R3, R4` amber diamonds)**: Currently displaced outside their green dashed survey pads and/or blocked (red dashed lines with `X` at terrain obstruction). **BOTH MUST REACH THEIR GREEN PADS WITH CLEAR SOLID-GREEN 3D LOS TO `P4, P5, P6` AND MUTUAL `R3 <-> R4`.**
- **Red `HZ1..HZ4` & Blue `WS1..WS2`**: Strictly forbidden for all 4 masts.

## Coupled Guy-Wire Winch Controls (Hidden Tension Cross-Coupling!)
Adjust 8 normalized winch dials in `[-1.0, 1.0]` (~`+/- 16` units nominal stroke with hidden cable tension coupling):

{tbl}

## Closed-Loop Visual Execution
Use `render_preview` (up to **{scene['max_previews']} executions**, returns ONLY the updated contour map with actual mast positions & solid/blocked LOS rays) to observe terrain blocking, detect collateral drift on `R1`/`R2`, and converge before calling `submit`.

## Required Submission (`/workspace/candidate.json` then call `submit`)
```json
{{
  "controls": {{"r1x": 0.0, "r1y": 0.0, "r2x": 0.0, "r2y": 0.0, "r3x": 0.0, "r3y": 0.0, "r4x": 0.0, "r4y": 0.0}}
}}
```
"""
