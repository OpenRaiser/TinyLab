"""Family 12 (LPX) Linear-Programming Polytope Repair.

Heterogeneous Hidden Dynamics (ZERO dependency on legacy coupling.py):
  - 6 typed controls: 5 continuous signed resource transfers (`t1..t5` in [-1, 1]) between
    linked inequality constraints + 1 BINARY routing switch `route in {0, 1}` that redirects
    transfer `t5` and flips one constraint normal!
  - Physics (Combinatorial Convex Geometry & Active-Set Switching):
      P(u, route) = { z in [0, 100] x [0, 70] : a_i(route)^T z <= b_i(u, route), i=1..5 }
      z*(u, route) = argmax_{z in P} c^T z
    Inactive constraints have ZERO local derivative on z*; shifting a constraint causes
    abrupt active-set vertex switches! And resource transfers conserve/couple constraint
    budgets with hidden efficiencies eta_k (tightening one line loosens/tightens neighbors!).
  - Protected: 2 blue mandatory feasible landmarks (`P1, P2` MUST stay strictly inside P)
    and 1 red forbidden landmark (`F1` MUST stay strictly outside P).
  - Repair: Move the optimal vertex z* (gold star) inside the green target disk `OPT_DISK`
    while keeping polygon area within the specified target band!
  - Dual Verification:
      V_A (Exact Computational Geometry): exact Sutherland-Hodgman half-plane polygon clipping,
                                          landmark containment, area check, optimal vertex distance.
      V_B (Independent Raster): pixel-level inequality mask directly from a_i^T z <= b_i verifying
                                protected pixels inside, forbidden pixels outside, and extreme
                                objective pixel inside target disk!
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..common import save_figure, setup_world_figure, stable_seed
from ..controls import default_controls_from_schema, parse_typed_controls

LPX_SCHEMA: List[Dict[str, Any]] = [
    {"name": "t1", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "t2", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "t3", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "t4", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "t5", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "route", "type": "binary", "choices": [0, 1], "default": 0},
]


def _clip_polygon_halfplane(poly: List[Tuple[float, float]], a: float, b: float, rhs: float) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clipping of convex polygon against a*x + b*y <= rhs."""
    if not poly:
        return []
    out: List[Tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        v1 = a * p1[0] + b * p1[1] - rhs
        v2 = a * p2[0] + b * p2[1] - rhs
        in1 = v1 <= 1e-9
        in2 = v2 <= 1e-9
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            t = v1 / (v1 - v2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        elif not in1 and in2:
            t = v1 / (v1 - v2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            out.append(p2)
    return out


def _poly_area(poly: List[Tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(0.5 * s)


def _compute_halfplanes(scene: Dict[str, Any], u: Dict[str, Any]) -> List[Tuple[float, float, float]]:
    h = scene["hidden"]
    route = int(u["route"])
    normals = [list(n) for n in h["normals_0"]]
    if route == 1:
        normals[3] = list(h["normal3_route1"])
        normals[4] = list(h["normal4_route1"])

    b = list(h["b0"])
    t_vals = [float(u[f"t{k}"]) for k in range(1, 6)]
    # Directed resource transfers between linked inequality pairs with hidden efficiencies eta
    transfers = h["transfers_route1"] if route == 1 else h["transfers_route0"]
    for k in range(5):
        src, dst, gain, eta = transfers[k]
        amt = float(gain) * t_vals[k]
        b[int(src)] -= amt
        b[int(dst)] += float(eta) * amt

    # Route-1 fixed offset on redirected constraints
    if route == 1:
        b[3] += float(h["b3_route1_shift"])
        b[4] += float(h["b4_route1_shift"])

    return [(float(normals[i][0]), float(normals[i][1]), float(b[i])) for i in range(5)]


def simulate_lpx(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    hps = _compute_halfplanes(scene, u)
    poly = [(0.0, 0.0), (100.0, 0.0), (100.0, 70.0), (0.0, 70.0)]
    for a, b, rhs in hps:
        poly = _clip_polygon_halfplane(poly, a, b, rhs)
    area = _poly_area(poly)
    cx, cy = scene["obj_c"]
    opt_pt = None
    opt_val = None
    if poly:
        best = max(poly, key=lambda p: cx * p[0] + cy * p[1])
        opt_pt = (float(best[0]), float(best[1]))
        opt_val = float(cx * best[0] + cy * best[1])
    return {"halfplanes": hps, "poly": poly, "area": area, "opt_pt": opt_pt, "opt_val": opt_val}


def _point_feasible(hps: List[Tuple[float, float, float]], pt: Tuple[float, float], margin: float = 0.0) -> bool:
    x, y = pt
    if not (0.0 <= x <= 100.0 and 0.0 <= y <= 70.0):
        return False
    for a, b, rhs in hps:
        norm = math.hypot(a, b)
        if a * x + b * y > rhs - margin * norm:
            return False
    return True


def _raster_verify_lpx(scene: Dict[str, Any], sim: Dict[str, Any], scale: int = 4) -> Tuple[bool, Dict[str, Any]]:
    """Independent pixel-level feasibility mask computed directly from half-plane inequalities."""
    W, H = int(100 * scale), int(70 * scale)
    xs = (np.arange(W) + 0.5) / float(scale)
    ys = (np.arange(H) + 0.5) / float(scale)
    X, Y = np.meshgrid(xs, ys)
    mask = np.ones((H, W), dtype=bool)
    for a, b, rhs in sim["halfplanes"]:
        mask &= (a * X + b * Y <= rhs)

    if not np.any(mask):
        return False, {"raster_nonempty": False}

    # Check protected points inside mask, forbidden point outside mask
    p_ok = True
    for pt in scene["protected_pts"]:
        px = min(W - 1, max(0, int(pt[0] * scale)))
        py = min(H - 1, max(0, int(pt[1] * scale)))
        if not mask[py, px]:
            p_ok = False
    fx = min(W - 1, max(0, int(scene["forbidden_pt"][0] * scale)))
    fy = min(H - 1, max(0, int(scene["forbidden_pt"][1] * scale)))
    f_ok = not bool(mask[fy, fx])

    # Find extreme objective pixel directly on mask
    cx, cy = scene["obj_c"]
    obj_grid = np.where(mask, cx * X + cy * Y, -1e18)
    best_flat = int(np.argmax(obj_grid))
    by, bx = divmod(best_flat, W)
    ox, oy = (bx + 0.5) / float(scale), (by + 0.5) / float(scale)
    tx, ty = scene["opt_target"]
    dist = math.hypot(ox - tx, oy - ty)
    opt_ok = dist <= float(scene["opt_tol"]) + 0.35
    area_r = float(np.sum(mask)) / float(scale * scale)
    area_ok = area_r >= float(scene["min_area"])
    return (p_ok and f_ok and opt_ok and area_ok), {
        "raster_p_ok": p_ok, "raster_f_ok": f_ok, "raster_opt_dist": round(dist, 3), "raster_area": round(area_r, 1)
    }


def verify_lpx(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_typed_controls(LPX_SCHEMA, submission)
    if not ok:
        return {
            "reward": 0.0, "s0_valid": False, "s1_local_fix": False, "s2_preservation": False,
            "s3_visual_fidelity": False, "s4_pass": False, "verifier_a_executed": True,
            "verifier_b_executed": False, "verifier_a_pass": False, "verifier_b_pass": False,
            "verifier_agree": None, "collateral_damage": False, "error_kind": "invalid_controls",
            "details": {"parse_error": msg},
        }
    sim = simulate_lpx(scene, u)
    hps = sim["halfplanes"]
    p_in = all(_point_feasible(hps, tuple(pt), margin=0.35) for pt in scene["protected_pts"])
    f_out = not _point_feasible(hps, tuple(scene["forbidden_pt"]), margin=-0.35)
    area_ok = sim["area"] >= float(scene["min_area"])

    opt_dist = None
    opt_ok = False
    if sim["opt_pt"] is not None:
        tx, ty = scene["opt_target"]
        opt_dist = math.hypot(sim["opt_pt"][0] - tx, sim["opt_pt"][1] - ty)
        opt_ok = opt_dist <= float(scene["opt_tol"])

    s2_preserve = bool(p_in and f_out)
    s1_local = bool(opt_ok and area_ok)
    va_pass = s1_local and s2_preserve
    vb_pass, vb_info = _raster_verify_lpx(scene, sim, scale=4)
    s4_pass = va_pass and vb_pass

    return {
        "reward": 1.0 if s4_pass else 0.0,
        "s0_valid": True,
        "s1_local_fix": s1_local,
        "s2_preservation": s2_preserve,
        "s3_visual_fidelity": vb_pass,
        "s4_pass": s4_pass,
        "verifier_a_executed": True,
        "verifier_b_executed": True,
        "verifier_a_pass": va_pass,
        "verifier_b_pass": vb_pass,
        "verifier_agree": (va_pass == vb_pass),
        "collateral_damage": bool(s1_local and not s2_preserve),
        "error_kind": None,
        "details": {"p_in": p_in, "f_out": f_out, "area": round(sim["area"], 1),
                    "opt_dist": round(opt_dist, 3) if opt_dist is not None else None, **vb_info},
    }


def render_lpx_scene(scene: Dict[str, Any], out_path: pathlib.Path | str, submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if submission is None:
        u = default_controls_from_schema(LPX_SCHEMA)
    else:
        ok, _, parsed = parse_typed_controls(LPX_SCHEMA, submission)
        u = parsed if ok else default_controls_from_schema(LPX_SCHEMA)

    sim = simulate_lpx(scene, u)
    fig, ax = setup_world_figure(
        title=f"TinyLab-LPX ({scene['task_id']}) · Linear-Programming Active-Set Polytope Repair",
        bg_color="#FAFAFC",
    )

    # Shaded feasible polygon
    if len(sim["poly"]) >= 3:
        poly_patch = mpatches.Polygon(sim["poly"], closed=True, facecolor="#BFDBFE",
                                      edgecolor="#1D4ED8", linewidth=2.0, alpha=0.52, zorder=3)
        ax.add_patch(poly_patch)

    # Draw 5 labeled constraint boundary lines L1..L5
    line_cols = ["#334155", "#0369A1", "#7C3AED", "#B45309", "#0F766E"]
    xs_l = np.linspace(0.0, 100.0, 200)
    for i, (a, b, rhs) in enumerate(sim["halfplanes"]):
        if abs(b) > 1e-6:
            ys_l = (rhs - a * xs_l) / b
            ax.plot(xs_l, ys_l, color=line_cols[i], linewidth=1.35, linestyle="--", alpha=0.82, zorder=4)
            # Place label near visible midpoint
            vis = np.where((ys_l >= 4.0) & (ys_l <= 66.0))[0]
            if len(vis) > 0:
                mid = vis[len(vis) // 2]
                ax.text(xs_l[mid], ys_l[mid], f"L{i+1}", fontsize=8.0, fontweight="bold",
                        color=line_cols[i], bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.75), zorder=6)
        elif abs(a) > 1e-6:
            xv = rhs / a
            ax.axvline(xv, color=line_cols[i], linewidth=1.35, linestyle="--", alpha=0.82, zorder=4)
            ax.text(xv + 0.8, 35.0, f"L{i+1}", fontsize=8.0, fontweight="bold", color=line_cols[i], zorder=6)

    # Target disk for optimal vertex z*
    tx, ty = scene["opt_target"]
    disk = mpatches.Circle((tx, ty), float(scene["opt_tol"]), facecolor="#86EFAC",
                           edgecolor="#15803D", linewidth=1.8, alpha=0.68, zorder=5)
    ax.add_patch(disk)
    ax.text(tx, ty + float(scene["opt_tol"]) + 1.4, "Target z* Disk [R]", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#15803D", zorder=8)

    # Protected feasible landmarks P1, P2
    for i, pt in enumerate(scene["protected_pts"]):
        ax.scatter([pt[0]], [pt[1]], s=75, marker="D", color="#1D4ED8", edgecolor="#FFFFFF", linewidth=1.1, zorder=8)
        ax.text(pt[0] + 1.5, pt[1] + 1.0, f"P{i+1}[In]", fontsize=8.0, fontweight="bold", color="#1D4ED8", zorder=9)

    # Forbidden landmark F1
    fx, fy = scene["forbidden_pt"]
    ax.scatter([fx], [fy], s=85, marker="X", color="#DC2626", edgecolor="#FFFFFF", linewidth=0.9, zorder=8)
    ax.text(fx + 1.5, fy + 1.0, "F1[Out]", fontsize=8.0, fontweight="bold", color="#DC2626", zorder=9)

    # Objective support line & current optimal vertex z*
    cx, cy = scene["obj_c"]
    if sim["opt_pt"] is not None:
        ox, oy = sim["opt_pt"]
        ax.scatter([ox], [oy], s=140, marker="*", color="#F59E0B", edgecolor="#0F172A", linewidth=1.0, zorder=10)
        ax.text(ox + 1.6, oy - 2.2, "z* (Opt)", fontsize=8.0, fontweight="bold", color="#B45309", zorder=10)
        # Draw objective level line through z*
        if abs(cy) > 1e-6:
            ys_o = (cx * ox + cy * oy - cx * xs_l) / cy
            ax.plot(xs_l, ys_o, color="#F59E0B", linewidth=1.6, linestyle="-.", alpha=0.85, zorder=5)

    # Objective direction arrow in upper-left corner
    cn = math.hypot(cx, cy)
    ax.annotate("", xy=(10.0 + 7.5 * cx / cn, 58.0 + 7.5 * cy / cn), xytext=(10.0, 58.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#D97706", lw=2.2), zorder=9)
    ax.text(10.0, 54.0, f"max c·z | route={int(u['route'])}", fontsize=7.8, fontweight="bold", color="#B45309",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec="#FDE68A", alpha=0.92), zorder=9)

    return save_figure(fig, out_path, ax=ax)


def generate_lpx_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    rng = random.Random(stable_seed("LPX", idx, salt=f"visrepair_v4c_{difficulty}"))
    opt_tol = {"moderate": 2.4, "hard": 1.85, "extreme": 1.45}[difficulty]
    # Cryptographically seeded route (eliminates task-ID parity leak!)
    need_route1 = bool(rng.random() < 0.5)

    for _ in range(500):
        # 5 diverse half-planes a_i*x + b_i*y <= rhs_i forming a bounded polygon in [12,88]x[10,60]
        # L1: left/lower bound, L2: bottom/lower-right, L3: upper-left, L4: upper-right (active near opt!), L5: right/top
        th = [
            math.radians(rng.uniform(195, 225)),   # L1 lower-left
            math.radians(rng.uniform(255, 290)),   # L2 bottom
            math.radians(rng.uniform(105, 138)),   # L3 upper-left
            math.radians(rng.uniform(25, 58)),     # L4 upper-right (rotates on route=1!)
            math.radians(rng.uniform(345, 375)),   # L5 right (rotates on route=1!)
        ]
        normals_0 = [[round(math.cos(a), 4), round(math.sin(a), 4)] for a in th]
        th3_r1 = th[3] + math.radians(rng.uniform(22.0, 36.0)) * rng.choice([-1.0, 1.0])
        th4_r1 = th[4] + math.radians(rng.uniform(18.0, 30.0)) * rng.choice([-1.0, 1.0])
        normal3_r1 = [round(math.cos(th3_r1), 4), round(math.sin(th3_r1), 4)]
        normal4_r1 = [round(math.cos(th4_r1), 4), round(math.sin(th4_r1), 4)]

        # Center polygon around (cx0, cy0) with random support distances
        cx0, cy0 = rng.uniform(44.0, 56.0), rng.uniform(30.0, 40.0)
        b0 = []
        for nx, ny in normals_0:
            dist = rng.uniform(18.0, 28.0)
            b0.append(round(nx * cx0 + ny * cy0 + dist, 3))

        # Re-anchor route-1 normals around the same center so polygon stays well-formed
        b3_r1_target = normal3_r1[0] * cx0 + normal3_r1[1] * cy0 + rng.uniform(19.0, 27.0)
        b4_r1_target = normal4_r1[0] * cx0 + normal4_r1[1] * cy0 + rng.uniform(19.0, 27.0)
        b3_shift = round(b3_r1_target - b0[3], 3)
        b4_shift = round(b4_r1_target - b0[4], 3)

        # Coupled resource transfers (src, dst, gain, eta): shifting upper/right constraints couples to left/bottom!
        transfers_0 = [
            [0, 3, round(rng.uniform(8.0, 13.0), 2), round(rng.uniform(0.75, 1.25), 2)],
            [1, 4, round(rng.uniform(8.0, 13.0), 2), round(rng.uniform(0.75, 1.25), 2)],
            [2, 3, round(rng.uniform(8.0, 13.0), 2), round(rng.uniform(0.75, 1.25), 2)],
            [3, 4, round(rng.uniform(8.0, 13.0), 2), round(rng.uniform(0.75, 1.25), 2)],
            [0, 2, round(rng.uniform(7.0, 12.0), 2), round(rng.uniform(0.75, 1.25), 2)],
        ]
        transfers_1 = [
            transfers_0[0], transfers_0[1], transfers_0[2],
            [4, 2, round(rng.uniform(8.0, 13.0), 2), round(rng.uniform(0.75, 1.25), 2)],
            [1, 3, round(rng.uniform(8.0, 13.0), 2), round(rng.uniform(0.75, 1.25), 2)],
        ]

        obj_ang = math.radians(rng.uniform(18.0, 62.0))
        obj_c = [round(math.cos(obj_ang), 4), round(math.sin(obj_ang), 4)]

        u_star = {
            "t1": round(rng.uniform(-0.72, 0.72), 4),
            "t2": round(rng.uniform(-0.72, 0.72), 4),
            "t3": round(rng.uniform(-0.72, 0.72), 4),
            "t4": round(rng.uniform(-0.72, 0.72), 4),
            "t5": round(rng.uniform(-0.72, 0.72), 4),
            "route": 1 if need_route1 else 0,
        }

        scene: Dict[str, Any] = {
            "task_id": f"LPX_{idx:03d}",
            "family": "LPX",
            "version": "4.0.0",
            "difficulty": difficulty,
            "max_previews": max_previews,
            "provenance": "muse/A09_数学_不等式_线性规划.jsonl",
            "control_schema": LPX_SCHEMA,
            "obj_c": obj_c,
            "opt_tol": opt_tol,
            "min_area": 320.0,
            "hidden": {
                "normals_0": normals_0, "normal3_route1": normal3_r1, "normal4_route1": normal4_r1,
                "b0": b0, "b3_route1_shift": b3_shift, "b4_route1_shift": b4_shift,
                "transfers_route0": transfers_0, "transfers_route1": transfers_1,
            },
            "protected_pts": [],
            "forbidden_pt": [],
            "opt_target": [],
        }

        u_def = default_controls_from_schema(LPX_SCHEMA)
        sim_def = simulate_lpx(scene, u_def)
        sim_star = simulate_lpx(scene, u_star)

        if sim_def["area"] < 420.0 or sim_star["area"] < 420.0:
            continue
        if sim_def["opt_pt"] is None or sim_star["opt_pt"] is None:
            continue
        ox0, oy0 = sim_def["opt_pt"]
        oxs, oys = sim_star["opt_pt"]
        if not (10.0 <= oxs <= 90.0 and 10.0 <= oys <= 62.0):
            continue
        if math.hypot(ox0 - oxs, oy0 - oys) < 2.6 * opt_tol:
            continue

        # Find 2 protected interior points inside BOTH default & oracle polygons (near L1/L2 boundary so naive shift breaks them!)
        hps_def = sim_def["halfplanes"]
        hps_star = sim_star["halfplanes"]
        # Pick 2 well-spaced interior points feasible in both
        both_pts = []
        for _k in range(120):
            px, py = rng.uniform(12.0, 88.0), rng.uniform(10.0, 60.0)
            if _point_feasible(hps_def, (px, py), margin=1.8) and _point_feasible(hps_star, (px, py), margin=1.8):
                # Prefer points close to L1/L2/L3 so collateral damage occurs if uncompensated
                d_l12 = min(abs(hps_star[i][2] - (hps_star[i][0] * px + hps_star[i][1] * py)) for i in (0, 1, 2))
                both_pts.append((d_l12, (round(px, 2), round(py, 2))))
        if len(both_pts) < 4:
            continue
        both_pts.sort(key=lambda z: z[0])
        p1 = both_pts[0][1]
        p2 = next((pt for _, pt in both_pts[1:] if math.hypot(pt[0] - p1[0], pt[1] - p1[1]) >= 10.0), None)
        if p2 is None:
            continue

        # Find 1 forbidden point outside BOTH default & oracle polygons near the boundary
        forb = None
        for _k in range(120):
            fx, fy = rng.uniform(12.0, 88.0), rng.uniform(10.0, 60.0)
            if (not _point_feasible(hps_def, (fx, fy), margin=-1.8)) and (not _point_feasible(hps_star, (fx, fy), margin=-1.8)):
                if min(math.hypot(fx - p1[0], fy - p1[1]), math.hypot(fx - p2[0], fy - p2[1]), math.hypot(fx - oxs, fy - oys)) >= 8.0:
                    forb = [round(fx, 2), round(fy, 2)]
                    break
        if forb is None:
            continue

        scene["protected_pts"] = [list(p1), list(p2)]
        scene["forbidden_pt"] = forb
        scene["opt_target"] = [round(oxs, 2), round(oys, 2)]

        v_star = verify_lpx(scene, {"controls": u_star})
        v_def = verify_lpx(scene, {"controls": u_def})
        if not (v_star["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        # Gate 3: Collateral damage test — zeroing out t1,t2 or t5 while keeping t3,t4,route breaks protection or fails
        # Specifically require that a single-side uncompensated edit breaks preservation P1/P2/F1!
        cd_triggered = False
        for subset in (("t1", "t2"), ("t1", "t5"), ("t2", "t5")):
            u_naive = dict(u_star)
            for k in subset:
                u_naive[k] = 0.0
            if not verify_lpx(scene, {"controls": u_naive})["s2_preservation"]:
                cd_triggered = True
                break
        if not cd_triggered:
            continue

        # Gate 4: Flipping binary route switch away from oracle must fail S4!
        u_wrong_r = dict(u_star)
        u_wrong_r["route"] = 1 - int(u_star["route"])
        if verify_lpx(scene, {"controls": u_wrong_r})["s4_pass"]:
            continue

        # Gate 5: Perturbation robustness (±0.005)
        robust = True
        for ck in ("t1", "t2", "t3", "t4", "t5"):
            for delta in (-0.005, 0.005):
                u_p = dict(u_star)
                u_p[ck] = max(-1.0, min(1.0, u_p[ck] + delta))
                if not verify_lpx(scene, {"controls": u_p})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        return scene

    raise RuntimeError(f"Failed to generate valid LPX instance for idx={idx}, difficulty={difficulty}")


def lpx_instruction(scene: Dict[str, Any]) -> str:
    return f"""# TinyLab · Task `{scene['task_id']}` (Linear-Programming Polytope Repair)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing a shaded feasible polygon bounded by 5 linear inequalities (`L1..L5`), an objective direction arrow (`max c·z`), and the current optimal vertex `z*` (gold star):
- **Protected Landmarks (`P1[In], P2[In]` blue diamonds & `F1[Out]` red X)**: `P1` and `P2` MUST remain strictly inside the shaded feasible region, while `F1` MUST remain strictly outside.
- **Repair Target (`Target z* Disk [R]`, green circle)**: Move the optimal LP vertex `z*` inside the green disk while keeping feasible area ≥ `{int(scene['min_area'])}` square units.

## Heterogeneous Hybrid Controls (5 Continuous Transfers + 1 Binary Routing Switch!)
- `t1..t5` in `[-1.0, 1.0]`: Signed resource transfers between coupled constraint lines (loosening one line tightens a linked neighbor with hidden efficiency).
- `route` in `{{0, 1}}` (discrete binary switch, default `0`): Switches constraint normals (`L4, L5`) and redirects transfer routing!

## Closed-Loop Visual Execution
You have at most **{scene.get('max_previews', 3)} visual previews** (`render_preview`). Because inactive constraints have zero effect on `z*` until an active-set vertex switch occurs, probe adaptively, determine whether `route` must be switched, preserve `P1/P2/F1`, and submit via `submit`.
"""
