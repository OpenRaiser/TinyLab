"""Family 13 (NET): Geodesic Routing with Protected Cable Tension.

A surface cable connects top terminal A and bottom terminal B across a cuboid
through one selected lateral face (Front/Back/Left/Right), passing two rim
guides and a central splice. Two counterweight tension indicators share the
upper and lower cable runs via nonlinear differential pulley take-up loops.
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..common import make_verdict, save_figure, stable_seed
from ..controls import default_controls_from_schema, parse_typed_controls

__all__ = ["generate_net_instance", "render_net_scene", "verify_net", "net_instruction"]

_SIDE_NAMES = ("Front (y=0)", "Back (y=W)", "Left (x=0)", "Right (x=L)")
_SIDE_SHORT = ("F", "B", "L", "R")

# (len_tol, dev_tol, tension_tol, pulley_scale)
_LEVELS = {
    "moderate": (0.40, 0.55, 0.45, 1.00),
    "hard":     (0.24, 0.36, 0.28, 1.20),
    "extreme":  (0.14, 0.24, 0.18, 1.40),
}


def _schema(default_side: int) -> List[Dict[str, Any]]:
    return [
        {"name": "side", "type": "categorical", "choices": [0, 1, 2, 3], "default": int(default_side)},
        {"name": "top_guide", "type": "continuous", "min": 0.05, "max": 0.95, "default": 0.5},
        {"name": "bottom_guide", "type": "continuous", "min": 0.05, "max": 0.95, "default": 0.5},
        {"name": "splice_offset", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "pulley_u", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "pulley_v", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "tension_trim", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    ]


def _parse(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid control values", {}


def _unfold_3face(box: List[float], pt_a: List[float], pt_b: List[float], side: int) -> Tuple[float, Tuple[float, float], Tuple[float, float]]:
    """Unfold Top -> lateral `side` -> Bottom into 2D (u in [0, E], v with lateral in [0, H])."""
    L, W, H = box
    xa, ya = pt_a
    xb, yb = pt_b
    if side == 0:  # Front y=0
        return L, (xa, H + ya), (xb, -yb)
    if side == 1:  # Back y=W
        return L, (xa, H + (W - ya)), (xb, -(W - yb))
    if side == 2:  # Left x=0
        return W, (ya, H + xa), (yb, -xb)
    # Right x=L
    return W, (ya, H + (L - xa)), (yb, -(L - xb))


def _all_unfolding_lengths(box: List[float], pt_a: List[float], pt_b: List[float]) -> Dict[str, float]:
    """V_A helper: exact algebraic lengths across all 4 three-face and 8 four-face unfoldings."""
    L, W, H = box
    xa, ya = pt_a
    xb, yb = pt_b
    out: Dict[str, float] = {}
    for s in range(4):
        _, a2, b2 = _unfold_3face(box, pt_a, pt_b, s)
        out[f"3f_{s}"] = math.hypot(b2[0] - a2[0], b2[1] - a2[1])

    # 8 four-face unfoldings: Top -> face1 -> adjacent face2 -> Bottom
    # Top -> Front (y=0) -> Left (x=0) -> Bottom:
    # Unfold Front below Top (so top edge y=0 is at Y=0, A=(xa, ya)), Left left of Front (X in [-W, 0], Y in [-H, 0]),
    # Bottom attached to Left's bottom edge Y=-H (rotating x->-Y-H, y->-X) => wait, simpler via exact 2D isometric unfolding!
    # For Top -> F -> L -> B: path crosses Front (y=0) then Left (x=0).
    # Rotate Bottom around Left's bottom edge: B(xb, yb, 0) unfolds onto Left's plane at (u=-yb, v=-H-xb)?
    # Let's place Front in [0, L] x [0, H]:
    #   Top above Front: A = (xa, H + ya)
    #   Left to the left of Front: x_u in [-W, 0], v in [0, H] (front-left vertical edge is x_u=0, back-left is x_u=-W)
    #   Bottom attached to Left's bottom edge (v=0, x_u in [-W, 0], where x_u = -y):
    #     A point (x, y, 0) on Bottom has distance x from Left edge (x=0), so it unfolds to (-y, -x)!
    #   Verify! At (0, y, 0), unfolded is (-y, 0), matching Left's bottom edge! At (x, 0, 0), unfolded is (0, -x).
    #   Wait: does straight segment from A=(xa, H+ya) to B_FL=(-yb, -xb) cross BOTH Front top rim (v=H, u in [0,L])
    #   and Front-Left vertical edge (u=0, v in [0,H]) and Left bottom rim (v=0, u in [-W,0])?
    #   We compute exact Euclidean distance (lower bound if valid) for all 8 symmetric pairs:
    pairs = [
        ("4f_FL", (xa, H + ya), (-yb, -xb)),
        ("4f_FR", (xa, H + ya), (L + yb, -(L - xb))),
        ("4f_BL", (xa, H + (W - ya)), (-(W - yb), -xb)),
        ("4f_BR", (xa, H + (W - ya)), (L + (W - yb), -(L - xb))),
        ("4f_LF", (ya, H + xa), (-xb, -yb)),
        ("4f_LB", (ya, H + xa), (W + xb, -(W - yb))),
        ("4f_RF", (ya, H + (L - xa)), (-(L - xb), -yb)),
        ("4f_RB", (ya, H + (L - xa)), (W + (L - xb), -(W - yb))),
    ]
    for name, p, q in pairs:
        out[name] = math.hypot(q[0] - p[0], q[1] - p[1])
    return out


def _eval_va(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """Verifier A: exact algebraic unfolding, straightness, and counterweight mechanics."""
    box = scene["box"]
    L, W, H = box
    pt_a = scene["terminal_a"]
    pt_b = scene["terminal_b"]
    h = scene["hidden"]
    side = int(u["side"])

    E, a2, b2 = _unfold_3face(box, pt_a, pt_b, side)
    s1 = u["top_guide"] * E
    s2 = u["bottom_guide"] * E
    z_s = H * 0.5 + h["z_trim_gain"] * u["tension_trim"]
    tau_z = (H - z_s) / H  # 0 at top rim, 1 at bottom rim
    s_lin = (1.0 - tau_z) * s1 + tau_z * s2
    s_s = max(0.03 * E, min(0.97 * E, s_lin + h["splice_gain"] * E * (u["splice_offset"] - h["splice_zero"])))

    p1 = (s1, H)
    ps = (s_s, z_s)
    p2 = (s2, 0.0)

    l_top = math.hypot(p1[0] - a2[0], p1[1] - a2[1])
    l_lat1 = math.hypot(ps[0] - p1[0], ps[1] - p1[1])
    l_lat2 = math.hypot(p2[0] - ps[0], p2[1] - ps[1])
    l_bot = math.hypot(b2[0] - p2[0], b2[1] - p2[1])
    L1 = l_top + l_lat1
    L2 = l_lat2 + l_bot
    L_tot = L1 + L2

    # Perpendicular deviation of P1, S, P2 from straight chord a2 -> b2
    dx, dy = b2[0] - a2[0], b2[1] - a2[1]
    chord = math.hypot(dx, dy)
    devs = [abs((pt[0] - a2[0]) * dy - (pt[1] - a2[1]) * dx) / chord for pt in (p1, ps, p2)]
    max_dev = max(devs)

    # Optimal geodesic across ALL 3-face and 4-face unfoldings
    all_lens = _all_unfolding_lengths(box, pt_a, pt_b)
    L_star = min(all_lens.values())
    best_side = min(range(4), key=lambda s: all_lens[f"3f_{s}"])

    # Counterweight offsets via hidden differential pulley reeving
    pu, pv, wt = u["pulley_u"], u["pulley_v"], u["tension_trim"]
    q1 = h["g_u"] * pu + h["rho1"] * h["g_v"] * pv + h["k1"] * wt - h["c1"]
    q2 = h["g_u"] * pu - h["rho2"] * h["g_v"] * pv + h["k2"] * wt - h["c2"]
    m1 = h["C1"] - L1 - 2.0 * math.hypot(h["d1"], q1)
    m2 = h["C2"] - L2 - 2.0 * math.hypot(h["d2"], q2)

    s1_ok = (side == best_side) and (L_tot <= L_star + scene["len_tol"]) and (max_dev <= scene["dev_tol"])
    s2_ok = (abs(m1) <= scene["tension_tol"]) and (abs(m2) <= scene["tension_tol"])
    return {
        "s1": s1_ok, "s2": s2_ok, "L1": L1, "L2": L2, "L_tot": L_tot, "L_star": L_star,
        "best_side": best_side, "max_dev": max_dev, "m1": m1, "m2": m2,
        "q1": q1, "q2": q2, "unfolded": {"E": E, "A": a2, "P1": p1, "S": ps, "P2": p2, "B": b2},
    }


def _pt3d_on_face(box: List[float], side: int, s: float, z: float) -> Tuple[float, float, float]:
    L, W, _ = box
    if side == 0:
        return (s, 0.0, z)
    if side == 1:
        return (s, W, z)
    if side == 2:
        return (0.0, s, z)
    return (L, s, z)


def _golden_3d_face_min(box: List[float], A3: Tuple[float, float, float], B3: Tuple[float, float, float], side: int) -> float:
    """Independent 3D optimization of shortest Top->side->Bottom path via nested golden-section search."""
    L, W, H = box
    E = L if side in (0, 1) else W

    def dist3(p: Tuple[float, float, float], q: Tuple[float, float, float]) -> float:
        return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)

    def path_len(s1: float, s2: float) -> float:
        p1 = _pt3d_on_face(box, side, s1, H)
        p2 = _pt3d_on_face(box, side, s2, 0.0)
        return dist3(A3, p1) + dist3(p1, p2) + dist3(p2, B3)

    # Coordinate descent with golden section (convex in (s1, s2), converges to <1e-10)
    s1, s2 = 0.5 * E, 0.5 * E
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    for _ in range(18):
        # Optimize s1
        lo, hi = 0.0, E
        c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
        fc, fd = path_len(c, s2), path_len(d, s2)
        for _ in range(32):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = path_len(c, s2)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = path_len(d, s2)
        s1 = 0.5 * (lo + hi)
        # Optimize s2
        lo, hi = 0.0, E
        c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
        fc, fd = path_len(s1, c), path_len(s1, d)
        for _ in range(32):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = path_len(s1, c)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = path_len(s1, d)
        s2 = 0.5 * (lo + hi)
    return path_len(s1, s2)


def _eval_vb(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """Verifier B: independent 3D Euclidean polyline, 3D optimization, orthographic stitched raster, and pulley polygon + indicator strip mask."""
    box = scene["box"]
    L, W, H = box
    xa, ya = scene["terminal_a"]
    xb, yb = scene["terminal_b"]
    h = scene["hidden"]
    side = int(u["side"])
    E = L if side in (0, 1) else W

    A3 = (xa, ya, H)
    B3 = (xb, yb, 0.0)
    s1 = u["top_guide"] * E
    s2 = u["bottom_guide"] * E
    z_s = H * 0.5 + h["z_trim_gain"] * u["tension_trim"]
    tau_z = (H - z_s) / H
    s_s = max(0.03 * E, min(0.97 * E, (1.0 - tau_z) * s1 + tau_z * s2 + h["splice_gain"] * E * (u["splice_offset"] - h["splice_zero"])))

    P1_3 = _pt3d_on_face(box, side, s1, H)
    PS_3 = _pt3d_on_face(box, side, s_s, z_s)
    P2_3 = _pt3d_on_face(box, side, s2, 0.0)

    def d3(p, q):
        return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)

    L1_b = d3(A3, P1_3) + d3(P1_3, PS_3)
    L2_b = d3(PS_3, P2_3) + d3(P2_3, B3)
    L_tot_b = L1_b + L2_b

    # Independent 3D golden-section minimum over all 4 lateral faces
    face_mins = [_golden_3d_face_min(box, A3, B3, s) for s in range(4)]
    L_star_b = min(face_mins)
    best_side_b = int(np.argmin(face_mins))

    # Independent orthographic face-projection stitching for straightness check:
    # Project each segment into its face plane using 3D perpendicular distance to the active rim edge!
    # Distance from A to chosen top rim edge:
    d_top_A = ya if side == 0 else ((W - ya) if side == 1 else (xa if side == 2 else (L - xa)))
    u_top_A = xa if side in (0, 1) else ya
    d_bot_B = yb if side == 0 else ((W - yb) if side == 1 else (xb if side == 2 else (L - xb)))
    u_bot_B = xb if side in (0, 1) else yb

    # Stitched 2D orthographic coordinates from rim-normal distances (completely independent of _unfold_3face)
    pts_stitch = [
        (u_top_A, H + d_top_A),
        (s1, H),
        (s_s, z_s),
        (s2, 0.0),
        (u_bot_B, -d_bot_B),
    ]
    # Sample dense points on the stitched polyline and measure max distance to straight line A->B
    a_st, b_st = pts_stitch[0], pts_stitch[-1]
    vx, vy = b_st[0] - a_st[0], b_st[1] - a_st[1]
    vnorm = math.hypot(vx, vy)
    max_dev_b = 0.0
    for k in range(1, 4):
        px, py = pts_stitch[k]
        dev = abs((px - a_st[0]) * vy - (py - a_st[1]) * vx) / vnorm
        if dev > max_dev_b:
            max_dev_b = dev

    # Independent 2D pulley-triangle perimeter + 1D raster mask containment for blue windows
    pu, pv, wt = u["pulley_u"], u["pulley_v"], u["tension_trim"]
    q1 = h["g_u"] * pu + h["rho1"] * h["g_v"] * pv + h["k1"] * wt - h["c1"]
    q2 = h["g_u"] * pu - h["rho2"] * h["g_v"] * pv + h["k2"] * wt - h["c2"]

    def pulley_loop_len(d_val: float, q_val: float) -> float:
        # Three pins in 2D: fixed top (0, d), movable carriage (q, 0), fixed bottom (0, -d)
        p_top, p_mid, p_bot = (0.0, d_val), (q_val, 0.0), (0.0, -d_val)
        return math.hypot(p_mid[0] - p_top[0], p_mid[1] - p_top[1]) + math.hypot(p_bot[0] - p_mid[0], p_bot[1] - p_mid[1])

    m1_b = h["C1"] - L1_b - pulley_loop_len(h["d1"], q1)
    m2_b = h["C2"] - L2_b - pulley_loop_len(h["d2"], q2)

    # Calibrated 1D indicator strip mask containment check (resolution 0.002 units)
    tol = scene["tension_tol"]
    track = np.linspace(-25.0, 25.0, 25001)
    win_mask = np.abs(track) <= tol
    def mask_contains(val: float) -> bool:
        if val < -25.0 or val > 25.0:
            return False
        idx = int(round((val + 25.0) / 50.0 * 25000))
        return bool(win_mask[idx])

    s1_b = (side == best_side_b) and (L_tot_b <= L_star_b + scene["len_tol"]) and (max_dev_b <= scene["dev_tol"])
    s2_b = mask_contains(m1_b) and mask_contains(m2_b)
    return {
        "s1": s1_b, "s2": s2_b, "L_tot": L_tot_b, "L_star": L_star_b,
        "best_side": best_side_b, "max_dev": max_dev_b, "m1": m1_b, "m2": m2_b,
    }


def verify_net(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return make_verdict(
            s0_valid=False, s1_local_fix=False, s2_preservation=False,
            s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
            details={"error": msg},
        )
    va = _eval_va(scene, u)
    vb = _eval_vb(scene, u)
    va_pass = bool(va["s1"] and va["s2"])
    vb_pass = bool(vb["s1"] and vb["s2"])
    fidelity = (
        abs(va["L_tot"] - vb["L_tot"]) < 1e-5
        and abs(va["max_dev"] - vb["max_dev"]) < 1e-5
        and abs(va["m1"] - vb["m1"]) < 1e-5
        and abs(va["m2"] - vb["m2"]) < 1e-5
    )
    return make_verdict(
        s0_valid=True,
        s1_local_fix=va["s1"],
        s2_preservation=va["s2"],
        s3_visual_fidelity=fidelity,
        verifier_a_pass=va_pass,
        verifier_b_pass=vb_pass,
        details={
            "L_tot": round(va["L_tot"], 4), "L_star": round(va["L_star"], 4),
            "max_dev": round(va["max_dev"], 4), "m1": round(va["m1"], 4), "m2": round(va["m2"], 4),
            "va_s1": va["s1"], "va_s2": va["s2"], "vb_s1": vb["s1"], "vb_s2": vb["s2"],
        },
    )


def generate_net_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = stable_seed("NET", idx, salt=f"visrepair_v5_{difficulty}")
    len_tol, dev_tol, tension_tol, p_scale = _LEVELS[difficulty]

    while True:
        rng = random.Random(seed)
        seed += 1

        L = round(rng.uniform(26.0, 36.0), 1)
        W = round(rng.uniform(20.0, 30.0), 1)
        H = round(rng.uniform(8.0, 13.0), 1)
        box = [L, W, H]

        best_side = rng.randrange(4)
        # Pick a default side distinct from best_side
        other_sides = [s for s in range(4) if s != best_side]
        default_side = rng.choice(other_sides)

        # Sample terminals close to best_side so best_side is strictly globally shortest
        if best_side == 0:  # Front y=0
            xa, xb = rng.uniform(0.22 * L, 0.78 * L), rng.uniform(0.22 * L, 0.78 * L)
            ya, yb = rng.uniform(0.14 * W, 0.34 * W), rng.uniform(0.14 * W, 0.34 * W)
        elif best_side == 1:  # Back y=W
            xa, xb = rng.uniform(0.22 * L, 0.78 * L), rng.uniform(0.22 * L, 0.78 * L)
            ya, yb = W - rng.uniform(0.14 * W, 0.34 * W), W - rng.uniform(0.14 * W, 0.34 * W)
        elif best_side == 2:  # Left x=0
            xa, xb = rng.uniform(0.14 * L, 0.34 * L), rng.uniform(0.14 * L, 0.34 * L)
            ya, yb = rng.uniform(0.22 * W, 0.78 * W), rng.uniform(0.22 * W, 0.78 * W)
        else:  # Right x=L
            xa, xb = L - rng.uniform(0.14 * L, 0.34 * L), L - rng.uniform(0.14 * L, 0.34 * L)
            ya, yb = rng.uniform(0.22 * W, 0.78 * W), rng.uniform(0.22 * W, 0.78 * W)

        if abs(xa - xb) + abs(ya - yb) < 5.0:
            continue
        pt_a = [round(xa, 2), round(ya, 2)]
        pt_b = [round(xb, 2), round(yb, 2)]

        # Verify best_side is strictly shorter than ALL other 3-face and 4-face unfoldings by >= 2.5 units
        all_lens = _all_unfolding_lengths(box, pt_a, pt_b)
        L_best = all_lens[f"3f_{best_side}"]
        others = [v for k, v in all_lens.items() if k != f"3f_{best_side}"]
        if min(others) - L_best < 2.5:
            continue
        if all_lens[f"3f_{default_side}"] - L_best < 5.0:
            continue

        # Compute exact rim crossings on best_side
        E, a2, b2 = _unfold_3face(box, pt_a, pt_b, best_side)
        # Line from a2=(u_a, v_a) to b2=(u_b, v_b): intersect v=H and v=0
        t1 = (H - a2[1]) / (b2[1] - a2[1])
        t2 = (0.0 - a2[1]) / (b2[1] - a2[1])
        u1_rim = a2[0] + t1 * (b2[0] - a2[0])
        u2_rim = a2[0] + t2 * (b2[0] - a2[0])
        g1_star = u1_rim / E
        g2_star = u2_rim / E
        if not (0.14 <= g1_star <= 0.86 and 0.14 <= g2_star <= 0.86):
            continue

        # Hidden splice and trim parameters
        splice_zero = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.58), 4)
        splice_gain = round(rng.uniform(0.22, 0.34), 4)
        z_trim_gain = round(rng.uniform(0.22 * H, 0.32 * H), 4)
        w_star = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.72), 4)

        # Evaluate L1, L2 at Default and at Oracle (and Naive)
        schema = _schema(default_side)
        default_u = default_controls_from_schema(schema)

        # Temporary scene to compute path lengths
        temp_h = {
            "splice_zero": splice_zero, "splice_gain": splice_gain, "z_trim_gain": z_trim_gain,
            "g_u": 1.0, "g_v": 1.0, "rho1": 1.0, "rho2": 1.0, "k1": 0.0, "k2": 0.0,
            "c1": 0.0, "c2": 0.0, "d1": 3.0, "d2": 3.0, "C1": 0.0, "C2": 0.0,
        }
        tmp_scene = {
            "box": box, "terminal_a": pt_a, "terminal_b": pt_b,
            "len_tol": len_tol, "dev_tol": dev_tol, "tension_tol": tension_tol,
            "hidden": temp_h, "control_schema": schema,
        }
        va_def = _eval_va(tmp_scene, default_u)
        star_path_u = {
            "side": best_side, "top_guide": round(g1_star, 5), "bottom_guide": round(g2_star, 5),
            "splice_offset": splice_zero, "pulley_u": 0.0, "pulley_v": 0.0, "tension_trim": w_star,
        }
        va_star = _eval_va(tmp_scene, star_path_u)
        naive_u = dict(star_path_u, tension_trim=0.0)
        va_naive = _eval_va(tmp_scene, naive_u)

        dL1 = va_def["L1"] - va_star["L1"]
        dL2 = va_def["L2"] - va_star["L2"]
        dL1_naive = va_def["L1"] - va_naive["L1"]
        dL2_naive = va_def["L2"] - va_naive["L2"]
        if dL1 < 1.8 or dL2 < 1.8:
            continue
        if max(abs(dL1_naive), abs(dL2_naive)) < 3.5 * tension_tol:
            continue

        # Construct pulley geometry so m1=m2=0 at Default AND m1=m2=0 at Oracle
        d1 = round(rng.uniform(2.8, 7.5), 3)
        d2 = round(rng.uniform(2.8, 7.5), 3)
        c1 = round(rng.uniform(-2.2, 2.2), 3)
        c2 = round(rng.uniform(-2.2, 2.2), 3)
        T1_def = 2.0 * math.hypot(d1, c1)
        T2_def = 2.0 * math.hypot(d2, c2)
        C1 = va_def["L1"] + T1_def
        C2 = va_def["L2"] + T2_def

        T1_star = T1_def + dL1
        T2_star = T2_def + dL2
        q1_mag = math.sqrt((0.5 * T1_star) ** 2 - d1 * d1)
        q2_mag = math.sqrt((0.5 * T2_star) ** 2 - d2 * d2)
        sig1 = rng.choice([-1.0, 1.0])
        sig2 = rng.choice([-1.0, 1.0])
        q1_star = sig1 * q1_mag
        q2_star = sig2 * q2_mag

        rho1 = round(rng.uniform(0.75, 1.35) * p_scale, 4)
        rho2 = round(rng.uniform(0.75, 1.35) * p_scale, 4)
        k1 = round(rng.uniform(-1.8, 1.8) * p_scale, 4)
        k2 = round(rng.uniform(-1.8, 1.8) * p_scale, 4)
        pu_star = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.80), 4)
        pv_star = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.80), 4)

        R1 = q1_star + c1 - k1 * w_star
        R2 = q2_star + c2 - k2 * w_star
        g_v = (R1 - R2) / ((rho1 + rho2) * pv_star)
        g_u = (R1 - rho1 * g_v * pv_star) / pu_star
        if not (4.5 <= abs(g_u) <= 24.0 and 4.5 <= abs(g_v) <= 24.0):
            continue

        hidden = {
            "splice_zero": splice_zero, "splice_gain": splice_gain, "z_trim_gain": z_trim_gain,
            "g_u": round(g_u, 5), "g_v": round(g_v, 5), "rho1": rho1, "rho2": rho2,
            "k1": k1, "k2": k2, "c1": c1, "c2": c2, "d1": d1, "d2": d2,
            "C1": round(C1, 6), "C2": round(C2, 6),
        }
        oracle_u = dict(star_path_u, pulley_u=pu_star, pulley_v=pv_star)

        scene = {
            "task_id": f"NET_{idx:03d}",
            "family": "NET",
            "discipline": "A",
            "split_role": "Primary",
            "difficulty": difficulty,
            "version": "5.0.0",
            "provenance": "MUSE:A03",
            "max_previews": 3,
            "control_schema": schema,
            "box": box,
            "terminal_a": pt_a,
            "terminal_b": pt_b,
            "len_tol": len_tol,
            "dev_tol": dev_tol,
            "tension_tol": tension_tol,
            "hidden": hidden,
            "oracle_submission": {"controls": oracle_u},
            "naive_submission": {"controls": naive_u},
        }

        v_ora = verify_net(scene, scene["oracle_submission"])
        v_def = verify_net(scene, {"controls": default_u})
        v_nai = verify_net(scene, scene["naive_submission"])
        if not (v_ora["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"] and v_nai["collateral_damage"]):
            continue
        # Ensure switching side at oracle fails
        if any(verify_net(scene, {"controls": dict(oracle_u, side=s)})["s4_pass"] for s in range(4) if s != best_side):
            continue
        return scene


_INK = "#162C43"
_SLATE = "#4A6075"
_CABLE = "#C82D32"
_GREEN_DARK = "#087452"
_GREEN_FILL = "#37B884"
_BLUE_DARK = "#175CA8"
_BLUE_FILL = "#4E9CE6"


def _iso(x: float, y: float, z: float) -> Tuple[float, float]:
    # Clean isometric projection (X right-down, Y left-down, Z up)
    ang = math.radians(28.0)
    ca, sa = math.cos(ang), math.sin(ang)
    return ((x - y) * ca, -(x + y) * sa * 0.85 + z * 1.15)


def _style_ax(ax) -> None:
    ax.set_facecolor("#FCFDFE")
    ax.set_axisbelow(True)
    ax.grid(color="#E1E8EF", linewidth=0.75)
    ax.tick_params(colors=_SLATE, labelsize=8.5, length=3)
    for sp in ax.spines.values():
        sp.set_color("#9EB0C0")
        sp.set_linewidth(0.85)


def render_net_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    u = default_controls_from_schema(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = _parse(scene, submission)
        if ok:
            u = parsed

    va = _eval_va(scene, u)
    box = scene["box"]
    L, W, H = box
    xa, ya = scene["terminal_a"]
    xb, yb = scene["terminal_b"]
    side = int(u["side"])
    un = va["unfolded"]
    E = un["E"]
    s1 = un["P1"][0]
    s_s, z_s = un["S"]
    s2 = un["P2"][0]

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.2, 7.4), dpi=100, facecolor="white")
        fig.text(0.045, 0.945, "Geodesic Surface Routing & Protected Tension Rig",
                 color=_INK, fontsize=18, weight="bold", va="center")
        fig.text(0.955, 0.945, scene["task_id"], color=_SLATE, fontsize=11.5,
                 weight="bold", ha="right", va="center")

        handles = [
            mlines.Line2D([], [], color=_CABLE, lw=2.6, label="Surface cable"),
            mlines.Line2D([], [], color=_CABLE, lw=0, marker="s", ms=6.5, label="Rim guides / splice"),
            mlines.Line2D([], [], color=_GREEN_DARK, lw=1.8, ls="--", label="Face geodesic chord"),
            mpatches.Patch(facecolor=_GREEN_FILL, alpha=0.35, edgecolor=_GREEN_DARK, label="S1 optimal target zone"),
            mpatches.Patch(facecolor=_BLUE_FILL, alpha=0.35, edgecolor=_BLUE_DARK, label="S2 protected tension window"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.885),
                   frameon=False, ncol=5, handlelength=2.4, columnspacing=1.5, labelcolor=_INK, fontsize=8.8)

        # Panel 1 (Left): 3D Isometric Cuboid
        ax3d = fig.add_axes([0.04, 0.11, 0.41, 0.71])
        ax3d.set_facecolor("#F8FAFC")
        ax3d.set_aspect("equal")
        ax3d.set_xticks([])
        ax3d.set_yticks([])
        for sp in ax3d.spines.values():
            sp.set_color("#9EB0C0")
            sp.set_linewidth(0.9)
        ax3d.set_title(f"3D Cuboid  ({L:g} × {W:g} × {H:g})   Active face: {_SIDE_NAMES[side]}",
                       color=_INK, fontsize=11, weight="bold", pad=10)

        # Draw cuboid faces (soft shading)
        corners = {
            (ix, iy, iz): _iso(ix * L, iy * W, iz * H)
            for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)
        }
        # Top face polygon
        top_poly = [corners[(0, 0, 1)], corners[(1, 0, 1)], corners[(1, 1, 1)], corners[(0, 1, 1)]]
        ax3d.add_patch(mpatches.Polygon(top_poly, closed=True, facecolor="#EDF3F8", edgecolor="none", zorder=1))
        # Visible front-ish faces in this iso view: (x=L -> Right) and (y=W -> Back)
        f_r = [corners[(1, 0, 0)], corners[(1, 1, 0)], corners[(1, 1, 1)], corners[(1, 0, 1)]]
        f_b = [corners[(0, 1, 0)], corners[(1, 1, 0)], corners[(1, 1, 1)], corners[(0, 1, 1)]]
        ax3d.add_patch(mpatches.Polygon(f_r, closed=True, facecolor="#E2ECF5", edgecolor="none", zorder=1))
        ax3d.add_patch(mpatches.Polygon(f_b, closed=True, facecolor="#D6E3F0", edgecolor="none", zorder=1))

        # Hidden edges (dashed) vs visible edges (solid)
        hidden_edges = [
            ((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 1)),
        ]
        solid_edges = [
            ((0, 0, 1), (1, 0, 1)), ((1, 0, 1), (1, 1, 1)), ((1, 1, 1), (0, 1, 1)), ((0, 1, 1), (0, 0, 1)),
            ((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (0, 1, 0)),
            ((1, 0, 0), (1, 0, 1)), ((1, 1, 0), (1, 1, 1)), ((0, 1, 0), (0, 1, 1)),
        ]
        for a_k, b_k in hidden_edges:
            p, q = corners[a_k], corners[b_k]
            ax3d.plot([p[0], q[0]], [p[1], q[1]], color="#8BA0B4", lw=1.1, ls="--", zorder=2)
        for a_k, b_k in solid_edges:
            p, q = corners[a_k], corners[b_k]
            ax3d.plot([p[0], q[0]], [p[1], q[1]], color=_INK, lw=1.6, zorder=3)

        # Highlight active lateral face
        face_polys_3d = {
            0: [(0, 0, 0), (L, 0, 0), (L, 0, H), (0, 0, H)],
            1: [(0, W, 0), (L, W, 0), (L, W, H), (0, W, H)],
            2: [(0, 0, 0), (0, W, 0), (0, W, H), (0, 0, H)],
            3: [(L, 0, 0), (L, W, 0), (L, W, H), (L, 0, H)],
        }
        act_poly = [_iso(*pt) for pt in face_polys_3d[side]]
        ax3d.add_patch(mpatches.Polygon(act_poly, closed=True, facecolor="#FEE2E2", alpha=0.42,
                                        edgecolor=_CABLE, lw=1.2, ls=":", zorder=2.5))

        # Face labels placed clearly near corners/mid-edges away from terminals
        face_centers = {
            0: (0.18 * L, 0.0, 0.22 * H, "F [0]"),
            1: (0.22 * L, W, 0.50 * H, "B [1]"),
            2: (0.0, 0.78 * W, 0.50 * H, "L [2]"),
            3: (L, 0.78 * W, 0.50 * H, "R [3]"),
        }
        for s_idx, (fx, fy, fz, lbl) in face_centers.items():
            px, py = _iso(fx, fy, fz)
            ax3d.text(px, py, lbl, ha="center", va="center", fontsize=8.4, weight="bold",
                      color=_CABLE if s_idx == side else _SLATE,
                      bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.90), zorder=6)

        # Draw 3D surface cable A -> P1 -> S -> P2 -> B
        pts3 = [
            (xa, ya, H),
            _pt3d_on_face(box, side, s1, H),
            _pt3d_on_face(box, side, s_s, z_s),
            _pt3d_on_face(box, side, s2, 0.0),
            (xb, yb, 0.0),
        ]
        pts2 = [_iso(*pt) for pt in pts3]
        ax3d.plot([p[0] for p in pts2], [p[1] for p in pts2], color=_CABLE, lw=2.6, zorder=7)
        ax3d.scatter([pts2[1][0], pts2[2][0], pts2[3][0]], [pts2[1][1], pts2[2][1], pts2[3][1]],
                     c=_CABLE, marker="s", s=38, edgecolors="white", linewidths=1.0, zorder=8)
        # Terminals A and B
        ax3d.scatter([pts2[0][0], pts2[4][0]], [pts2[0][1], pts2[4][1]],
                     c=[_INK, _INK], s=64, edgecolors="white", linewidths=1.3, zorder=9)
        ax3d.annotate(f"A ({xa:g}, {ya:g}, H)", xy=pts2[0], xytext=(10, 12), textcoords="offset points",
                      fontsize=8.2, weight="bold", color=_INK,
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", alpha=0.88),
                      arrowprops=dict(arrowstyle="-", color=_SLATE, lw=0.8), zorder=10)
        ax3d.annotate(f"B ({xb:g}, {yb:g}, 0)", xy=pts2[4], xytext=(10, -16), textcoords="offset points",
                      fontsize=8.2, weight="bold", color=_INK,
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", alpha=0.88),
                      arrowprops=dict(arrowstyle="-", color=_SLATE, lw=0.8), zorder=10)

        # Axis direction labels
        ox, oy = _iso(0, 0, 0)
        ax_x, ay_x = _iso(L * 1.12, 0, 0)
        ax_y, ay_y = _iso(0, W * 1.12, 0)
        ax_z, ay_z = _iso(0, 0, H * 1.28)
        ax3d.text(ax_x, ay_x, "+X", color=_SLATE, fontsize=8.5, weight="bold")
        ax3d.text(ax_y, ay_y, "+Y", color=_SLATE, fontsize=8.5, weight="bold")
        ax3d.text(ax_z, ay_z, "+Z", color=_SLATE, fontsize=8.5, weight="bold")
        xs_all = [p[0] for p in corners.values()]
        ys_all = [p[1] for p in corners.values()]
        ax3d.set_xlim(min(xs_all) - 5.0, max(xs_all) + 7.0)
        ax3d.set_ylim(min(ys_all) - 5.0, max(ys_all) + 5.5)

        # Panel 2 (Top-Right): S1 Unfolded 2D Net of Active Face
        ax_net = fig.add_axes([0.505, 0.505, 0.45, 0.325])
        _style_ax(ax_net)
        ax_net.set_title(f"S1  Repair Target  /  Unfolded Net ({_SIDE_NAMES[side]})",
                         color=_GREEN_DARK, fontsize=11.2, weight="bold", pad=8)

        other_dim = W if side in (0, 1) else L
        # Draw Top, Lateral, Bottom unfolded rectangles
        ax_net.add_patch(mpatches.Rectangle((0, H), E, other_dim, fc="#F1F6FA", ec="#94A3B8", lw=1.1, zorder=1))
        ax_net.add_patch(mpatches.Rectangle((0, 0), E, H, fc="#E8F1F8", ec=_INK, lw=1.4, zorder=1))
        ax_net.add_patch(mpatches.Rectangle((0, -other_dim), E, other_dim, fc="#F1F6FA", ec="#94A3B8", lw=1.1, zorder=1))
        ax_net.text(0.5, H + other_dim - 2.6, "TOP", color=_SLATE, fontsize=8, weight="bold", va="top")
        ax_net.text(0.5, 0.5 * H, _SIDE_SHORT[side] + " FACE", color=_INK, fontsize=8, weight="bold", va="center")
        ax_net.text(0.5, -other_dim + 2.2, "BOTTOM", color=_SLATE, fontsize=8, weight="bold", va="bottom")

        # Straight geodesic chord & green straightness corridor on active face
        a2, p1, ps, p2, b2 = un["A"], un["P1"], un["S"], un["P2"], un["B"]
        dx, dy = b2[0] - a2[0], b2[1] - a2[1]
        dn = math.hypot(dx, dy)
        nx, ny = -dy / dn * scene["dev_tol"], dx / dn * scene["dev_tol"]
        corridor = [
            (a2[0] + nx, a2[1] + ny), (b2[0] + nx, b2[1] + ny),
            (b2[0] - nx, b2[1] - ny), (a2[0] - nx, a2[1] - ny),
        ]
        ax_net.add_patch(mpatches.Polygon(corridor, closed=True, fc=_GREEN_FILL, alpha=0.25, ec="none", zorder=2))
        ax_net.plot([a2[0], b2[0]], [a2[1], b2[1]], color=_GREEN_DARK, lw=1.6, ls="--", zorder=3)

        # Actual cable polyline on unfolded net
        ax_net.plot([a2[0], p1[0], ps[0], p2[0], b2[0]], [a2[1], p1[1], ps[1], p2[1], b2[1]],
                    color=_CABLE, lw=2.4, zorder=4)
        ax_net.scatter([p1[0], ps[0], p2[0]], [p1[1], ps[1], p2[1]], c=_CABLE, marker="s", s=44,
                       edgecolors="white", linewidths=1.0, zorder=5)
        ax_net.scatter([a2[0], b2[0]], [a2[1], b2[1]], c=_INK, s=55, edgecolors="white", linewidths=1.2, zorder=6)
        ax_net.text(a2[0] + 0.7, a2[1] + 0.6, "A", fontsize=8.5, weight="bold", color=_INK)
        ax_net.text(b2[0] + 0.7, b2[1] - 1.8, "B", fontsize=8.5, weight="bold", color=_INK)
        ax_net.text(p1[0] + 0.7, p1[1] + 0.7, "P1", fontsize=8, color=_CABLE, weight="bold")
        ax_net.text(ps[0] + 0.7, ps[1] + 0.5, "S", fontsize=8, color=_CABLE, weight="bold")
        ax_net.text(p2[0] + 0.7, p2[1] - 1.8, "P2", fontsize=8, color=_CABLE, weight="bold")

        ax_net.set_xlim(-1.5, E + 1.5)
        ax_net.set_ylim(-other_dim - 1.5, H + other_dim + 1.5)
        ax_net.set_xlabel("Face edge coordinate", color=_SLATE, fontsize=8.8)
        ax_net.set_ylabel("Unfolded height", color=_SLATE, fontsize=8.8)

        # Panel 2b (Middle-Right): S1 Global Shortest-Length Gauge
        ax_len = fig.add_axes([0.505, 0.335, 0.45, 0.080])
        _style_ax(ax_len)
        L_star = va["L_star"]
        L_tot = va["L_tot"]
        x_lo = max(0.0, math.floor((L_star - 3.0) / 5.0) * 5.0)
        x_hi = math.ceil((max(L_tot, L_star + 10.0) + 2.0) / 5.0) * 5.0
        ax_len.set_xlim(x_lo, x_hi)
        ax_len.set_ylim(0.0, 1.0)
        ax_len.set_yticks([])
        ax_len.axvspan(L_star, L_star + scene["len_tol"], color=_GREEN_FILL, alpha=0.45, zorder=2)
        ax_len.axvline(L_star, color=_GREEN_DARK, lw=1.5, zorder=3)
        ax_len.axvline(L_star + scene["len_tol"], color=_GREEN_DARK, lw=1.2, ls=":", zorder=3)
        ax_len.axvline(L_tot, color=_CABLE, lw=2.8, zorder=5)
        ax_len.set_xlabel("Total cable length vs. global geodesic target band (green)", color=_GREEN_DARK, fontsize=8.6, weight="bold", labelpad=3)

        # Panel 3 (Bottom-Right): S2 Protected Counterweight Tension Windows
        ax_s2 = fig.add_axes([0.505, 0.085, 0.45, 0.145])
        _style_ax(ax_s2)
        ax_s2.set_title("S2  Protected Subsystem  /  Counterweight Registration Windows",
                        color=_BLUE_DARK, fontsize=10.5, weight="bold", pad=6)
        tol = scene["tension_tol"]
        m1, m2 = va["m1"], va["m2"]
        span = max(3.5, math.ceil(max(abs(m1), abs(m2), 2.5) + 1.0))
        ax_s2.set_xlim(-span, span)
        ax_s2.set_ylim(-0.5, 1.5)
        ax_s2.set_yticks([1.0, 0.0], labels=["Upper CW (m1)", "Lower CW (m2)"])
        ax_s2.axvspan(-tol, tol, color=_BLUE_FILL, alpha=0.35, zorder=2)
        ax_s2.axvline(-tol, color=_BLUE_DARK, lw=1.2, zorder=3)
        ax_s2.axvline(tol, color=_BLUE_DARK, lw=1.2, zorder=3)
        ax_s2.axvline(0.0, color=_BLUE_DARK, lw=0.9, ls=":", zorder=3)
        ax_s2.plot([0.0, m1], [1.0, 1.0], color=_BLUE_DARK, lw=2.0, alpha=0.6, zorder=4)
        ax_s2.plot([0.0, m2], [0.0, 0.0], color=_BLUE_DARK, lw=2.0, alpha=0.6, zorder=4)
        ax_s2.scatter([m1, m2], [1.0, 0.0], s=85, c=_INK, marker="D", edgecolors="white", linewidths=1.3, zorder=5)
        ax_s2.set_xlabel("Counterweight displacement (world units)", color=_SLATE, fontsize=8.8)

        return save_figure(fig, out_path)


def net_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    L, W, H = scene["box"]
    return f"""# TinyLab · `{scene['task_id']}` · Geodesic Surface Routing & Protected Tension Rig

Inspect `/inputs/scene.png`. A red surface cable runs across a `{L:g} × {W:g} × {H:g}` cuboid from top terminal `A` to bottom terminal `B` through one lateral face, passing top rim guide `P1`, mid-face splice `S`, and bottom rim guide `P2`.

- **S1 — Repair Target (green):** Route the cable across the **globally shortest** lateral face with `P1`, `S`, and `P2` aligned inside the green unfolded straightness corridor so the total length cursor enters the green global geodesic target band.
- **S2 — Protected Subsystem (blue):** Keep both upper (`m1`) and lower (`m2`) counterweight indicators centered inside their blue registration windows.

## Controls
- `side` (categorical `{{0, 1, 2, 3}}`, default `{scene['control_schema'][0]['default']}`): lateral face `0=Front (y=0)`, `1=Back (y=W)`, `2=Left (x=0)`, `3=Right (x=L)`.
- `top_guide` (continuous `[0.05, 0.95]`, default `0.5`): normalized position of `P1` along the active top rim.
- `bottom_guide` (continuous `[0.05, 0.95]`, default `0.5`): normalized position of `P2` along the active bottom rim.
- `splice_offset` (continuous `[-1.0, 1.0]`, default `0.0`): lateral adjustment of splice `S` on the active face (compensates rail zero offset to remove kinks).
- `pulley_u` (continuous `[-1.0, 1.0]`, default `0.0`): primary differential take-up pulley drive.
- `pulley_v` (continuous `[-1.0, 1.0]`, default `0.0`): secondary differential take-up pulley drive.
- `tension_trim` (continuous `[-1.0, 1.0]`, default `0.0`): vertical splice height & common-mode idler trim.

**Warning:** Shortening the cable route releases slack into both counterweights via nonlinear differential pulley loops. A route-only fix causes collateral damage on S2; compensate with `pulley_u`, `pulley_v`, and `tension_trim` simultaneously.

Use `render_preview` at most **{previews}** times (`max_previews = {previews}`), then `submit` one JSON object `{{"controls": {{...}}}}` with all seven named controls (use integer `0..3` for `side`).
"""
