"""Family 7 (MAG): Magnetic Sector Spectrometer.

Heterogeneous Hidden Dynamics (ZERO dependency on legacy coupling.py):
  - 6 typed controls: 5 continuous (`b1, b2, b3` coil currents, `vacc` common accelerator
    momentum dial, `yaw` shared injector steer) + 1 BINARY central-sector polarity switch
    `pol2 in {-1, 1}`.
  - Physics: 3 charged particle beams (P1 protected, R1 & R2 repair) propagate across 3
    vertical magnetic-field zones (x in [15,40], [40,65], [65,88]) under exact circular
    Lorentz arcs d(theta)/ds = -q_i * B_j / p_i, with coil cross-inductance (M_coil),
    soft saturation B_max * tanh(raw / B_max), and discrete central polarity flip pol2!
  - Because `vacc` scales momentum p_i for ALL 3 beams and coils share hidden mutual
    inductance, fixing R1/R2 without compensating b1/b2/yaw deflects protected beam P1 out
    of its calibration detector or into absorbing baffles!
  - Dual Verification:
      V_A (Analytic): exact ray-arc integration, aperture pass, barrier clearance, detector
                      hit tolerance (<= 1.6 world units).
      V_B (Independent Raster): supersampled beam masks must intersect target detector masks
                                and remain strictly disjoint from opaque barrier masks.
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

MAG_SCHEMA: List[Dict[str, Any]] = [
    {"name": "b1", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "b2", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "b3", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "vacc", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "yaw", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "pol2", "type": "binary", "choices": [-1, 1], "default": 1},
]

ZONES = [(14.0, 38.0), (38.0, 62.0), (62.0, 86.0)]
DET_X = 90.0


def _compute_fields(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[List[float], float, float]:
    h = scene["hidden"]
    c_vec = np.array([u["b1"], u["b2"], u["b3"]], dtype=float)
    M = np.array(h["coil_inductance"], dtype=float)  # 3x3 hidden mutual inductance
    raw = np.array(h["B_base"], dtype=float) + M @ (np.array(h["coil_gain"], dtype=float) * c_vec)
    bmax = np.array(h["B_max"], dtype=float)
    B_vals = [float(bmax[j] * math.tanh(raw[j] / bmax[j])) for j in range(3)]
    # Binary central polarity switch flips zone-2 field direction!
    B_vals[1] = float(u["pol2"]) * abs(B_vals[1]) if h["pol2_abs_mode"] else float(u["pol2"]) * B_vals[1]
    p_scale_vec = [float(h["p_base"] * math.exp(h["vacc_gain"] * float(bm.get("vacc_sens", 1.0)) * u["vacc"])) for bm in scene["beams"]]
    yaw_rad = float(math.radians(h["yaw_gain_deg"] * u["yaw"]))
    return B_vals, p_scale_vec, yaw_rad


def _trace_beam(
    beam: Dict[str, Any],
    B_vals: List[float],
    p_scale: float,
    yaw_rad: float,
    barriers: List[Dict[str, float]],
    ds: float = 0.25,
) -> Dict[str, Any]:
    x = float(beam["x0"])
    y = float(beam["y0"])
    th = float(beam["theta0"] + beam["yaw_sens"] * yaw_rad)
    q_over_p = float(beam["q_over_p0"]) / max(0.25, p_scale)

    pts: List[Tuple[float, float]] = [(x, y)]
    hit_barrier: Optional[str] = None
    hit_det_y: Optional[float] = None
    escaped_bounds = False
    max_steps = int(160.0 / ds)

    for _ in range(max_steps):
        # Determine magnetic field at current x
        B = 0.0
        for z_idx, (zx0, zx1) in enumerate(ZONES):
            if zx0 <= x <= zx1:
                B = B_vals[z_idx]
                break
        kappa = -q_over_p * B
        # Exact circular step of arc length ds
        if abs(kappa) < 1e-8:
            nx = x + ds * math.cos(th)
            ny = y + ds * math.sin(th)
            nth = th
        else:
            dth = kappa * ds
            nth = th + dth
            nx = x + (math.sin(nth) - math.sin(th)) / kappa
            ny = y - (math.cos(nth) - math.cos(th)) / kappa

        # Check detector plane crossing (x -> DET_X)
        if x < DET_X <= nx:
            frac = (DET_X - x) / max(1e-9, nx - x)
            hy = y + frac * (ny - y)
            pts.append((DET_X, hy))
            hit_det_y = float(hy)
            break

        # Check opaque barriers
        for b in barriers:
            if b["x0"] <= nx <= b["x1"] and b["y0"] <= ny <= b["y1"]:
                pts.append((nx, ny))
                hit_barrier = b["id"]
                break
        if hit_barrier is not None:
            break

        if nx < 0.0 or nx > 98.0 or ny < 2.0 or ny > 68.0:
            pts.append((nx, ny))
            escaped_bounds = True
            break

        x, y, th = nx, ny, nth
        pts.append((x, y))

    return {
        "id": beam["id"],
        "role": beam["role"],
        "pts": pts,
        "hit_barrier": hit_barrier,
        "hit_det_y": hit_det_y,
        "escaped_bounds": escaped_bounds,
    }


def simulate_mag(scene: Dict[str, Any], u: Dict[str, Any], ds: float = 0.25) -> Dict[str, Any]:
    B_vals, p_scale_vec, yaw_rad = _compute_fields(scene, u)
    traces = {}
    for bm, ps in zip(scene["beams"], p_scale_vec):
        traces[bm["id"]] = _trace_beam(bm, B_vals, ps, yaw_rad, scene["barriers"], ds=ds)
    return {
        "B_vals": B_vals,
        "p_scale": p_scale_vec,
        "yaw_rad": yaw_rad,
        "traces": traces,
    }


def _raster_verify_mag(scene: Dict[str, Any], sim: Dict[str, Any], scale: int = 5) -> Tuple[bool, Dict[str, Any]]:
    W = int(100 * scale)
    H = int(70 * scale)
    # Build barrier mask
    bar_mask = np.zeros((H, W), dtype=bool)
    for b in scene["barriers"]:
        x0 = max(0, int(math.floor(b["x0"] * scale)))
        x1 = min(W, int(math.ceil(b["x1"] * scale)))
        y0 = max(0, int(math.floor(b["y0"] * scale)))
        y1 = min(H, int(math.ceil(b["y1"] * scale)))
        bar_mask[y0:y1, x0:x1] = True

    tol = float(scene["det_tol"])
    beam_hits: Dict[str, bool] = {}
    barrier_clean = True
    for bm in scene["beams"]:
        bid = bm["id"]
        tr = sim["traces"][bid]
        pts = tr["pts"]
        # Rasterize beam polyline with 1-px width
        det_y0 = max(0, int(math.floor((bm["target_y"] - tol) * scale)))
        det_y1 = min(H, int(math.ceil((bm["target_y"] + tol) * scale)))
        det_x0 = max(0, int(math.floor((DET_X - 0.6) * scale)))
        det_x1 = min(W, int(math.ceil((DET_X + 0.6) * scale)))
        hit_det = False
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * scale * 2))
            xs = np.clip((np.linspace(x0, x1, steps) * scale).astype(int), 0, W - 1)
            ys = np.clip((np.linspace(y0, y1, steps) * scale).astype(int), 0, H - 1)
            if np.any(bar_mask[ys, xs]):
                barrier_clean = False
            in_det = (xs >= det_x0) & (xs < det_x1) & (ys >= det_y0) & (ys < det_y1)
            if np.any(in_det):
                hit_det = True
        beam_hits[bid] = hit_det and (tr["hit_barrier"] is None)

    vb_pass = barrier_clean and all(beam_hits.values())
    return vb_pass, {"raster_hits": beam_hits, "raster_barrier_clean": barrier_clean}


def verify_mag(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_typed_controls(MAG_SCHEMA, submission)
    if not ok:
        return {
            "reward": 0.0, "s0_valid": False, "s1_local_fix": False, "s2_preservation": False,
            "s3_visual_fidelity": False, "s4_pass": False, "verifier_a_executed": True,
            "verifier_b_executed": False, "verifier_a_pass": False, "verifier_b_pass": False,
            "verifier_agree": None, "collateral_damage": False, "error_kind": "invalid_controls",
            "details": {"parse_error": msg},
        }
    sim = simulate_mag(scene, u, ds=0.25)
    tol = float(scene["det_tol"])
    errors: Dict[str, Optional[float]] = {}
    hits: Dict[str, bool] = {}
    for bm in scene["beams"]:
        bid = bm["id"]
        tr = sim["traces"][bid]
        hy = tr["hit_det_y"]
        if hy is None or tr["hit_barrier"] is not None:
            errors[bid] = None
            hits[bid] = False
        else:
            err = abs(hy - float(bm["target_y"]))
            errors[bid] = round(err, 4)
            hits[bid] = err <= tol

    s2_preserve = bool(hits["P1"] and hits.get("P2", True))
    s1_local = bool(hits["R1"] and hits["R2"] and hits.get("R3", True))
    va_pass = s1_local and s2_preserve
    vb_pass, vb_info = _raster_verify_mag(scene, sim, scale=5)
    s3_vis = vb_pass
    s4_pass = va_pass and vb_pass

    return {
        "reward": 1.0 if s4_pass else 0.0,
        "s0_valid": True,
        "s1_local_fix": s1_local,
        "s2_preservation": s2_preserve,
        "s3_visual_fidelity": s3_vis,
        "s4_pass": s4_pass,
        "verifier_a_executed": True,
        "verifier_b_executed": True,
        "verifier_a_pass": va_pass,
        "verifier_b_pass": vb_pass,
        "verifier_agree": (va_pass == vb_pass),
        "collateral_damage": bool(s1_local and not s2_preserve),
        "error_kind": None,
        "details": {"errors": errors, "hits": hits, **vb_info},
    }


def render_mag_scene(scene: Dict[str, Any], out_path: pathlib.Path | str, submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if submission is None:
        u = default_controls_from_schema(MAG_SCHEMA)
    else:
        ok, _, parsed = parse_typed_controls(MAG_SCHEMA, submission)
        u = parsed if ok else default_controls_from_schema(MAG_SCHEMA)

    sim = simulate_mag(scene, u, ds=0.25)
    B_vals = sim["B_vals"]
    fig, ax = setup_world_figure(
        title=f"TinyLab-MAG ({scene['task_id']}) · 3-Zone Magnetic Sector Spectrometer",
        bg_color="#F8FAFC",
    )

    # Draw 3 magnetic field zones with classic physics dot (out, B>0) / cross (in, B<0) glyphs
    zone_colors = ["#DBEAFE", "#FEF3C7", "#E0E7FF"]
    for j, (zx0, zx1) in enumerate(ZONES):
        rect = mpatches.Rectangle((zx0, 4.0), zx1 - zx0, 62.0, facecolor=zone_colors[j],
                                  edgecolor="#64748B", linewidth=1.0, linestyle="--", alpha=0.45, zorder=1)
        ax.add_patch(rect)
        sym = "⊙ (out)" if B_vals[j] >= 0 else "⊗ (in)"
        ax.text((zx0 + zx1) / 2.0, 63.6, f"Zone {j+1} [b{j+1}] {sym}", ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#334155", zorder=5)
        # Field symbol grid
        g_sym = "⊙" if B_vals[j] >= 0 else "⊗"
        for gx in np.linspace(zx0 + 4.5, zx1 - 4.5, 3):
            for gy in np.linspace(12.0, 56.0, 4):
                ax.text(gx, gy, g_sym, ha="center", va="center", fontsize=9.5, color="#94A3B8", alpha=0.55, zorder=2)

    # Draw opaque absorbing barriers
    for b in scene["barriers"]:
        rect = mpatches.Rectangle((b["x0"], b["y0"]), b["x1"] - b["x0"], b["y1"] - b["y0"],
                                  facecolor="#1E293B", edgecolor="#0F172A", linewidth=1.2, hatch="///", zorder=6)
        ax.add_patch(rect)
        ax.text((b["x0"] + b["x1"]) / 2.0, (b["y0"] + b["y1"]) / 2.0, b["id"],
                ha="center", va="center", fontsize=7.5, color="#FFFFFF", fontweight="bold", zorder=7)

    # Detector rail at x = DET_X
    ax.plot([DET_X, DET_X], [4.0, 66.0], color="#475569", linewidth=2.0, zorder=3)
    tol = float(scene["det_tol"])
    colors = {"P1": "#1D4ED8", "P2": "#4338CA", "R1": "#DC2626", "R2": "#0D9488", "R3": "#D97706"}
    for bm in scene["beams"]:
        bid = bm["id"]
        col = colors.get(bid, "#DC2626")
        is_p = bm["role"] == "protected"
        ty = float(bm["target_y"])
        # Target detector window
        w_col = "#93C5FD" if is_p else "#86EFAC"
        w_edge = "#1D4ED8" if is_p else "#15803D"
        drect = mpatches.Rectangle((DET_X - 1.1, ty - tol), 2.2, 2.0 * tol,
                                   facecolor=w_col, edgecolor=w_edge, linewidth=1.5, alpha=0.85, zorder=5)
        ax.add_patch(drect)
        tag = f"D-{bid}[P]" if is_p else f"D-{bid}[R]"
        ax.text(DET_X + 2.0, ty, tag, va="center", ha="left", fontsize=7.6, fontweight="bold", color=w_edge, zorder=8)

        # Particle injector source
        ax.scatter([bm["x0"]], [bm["y0"]], s=50, color=col, edgecolor="#0F172A", zorder=9)
        ax.text(bm["x0"] - 1.4, bm["y0"], bid, ha="right", va="center", fontsize=8.0, fontweight="bold", color=col, zorder=9)

        # Beam trajectory
        tr = sim["traces"][bid]
        xs = [p[0] for p in tr["pts"]]
        ys = [p[1] for p in tr["pts"]]
        ls = "-" if is_p else "--"
        ax.plot(xs, ys, color=col, linewidth=2.2, linestyle=ls, zorder=7)
        if tr["hit_barrier"] is not None:
            ax.scatter([xs[-1]], [ys[-1]], s=65, marker="X", color="#EF4444", zorder=10)
        elif tr["hit_det_y"] is not None:
            ax.scatter([DET_X], [tr["hit_det_y"]], s=45, color=col, edgecolor="#FFFFFF", linewidth=1.0, zorder=10)

    # Compact polarity indicator box (publicly observable state of switch)
    pol_lbl = "+1 (⊙)" if int(u["pol2"]) == 1 else "-1 (⊗)"
    ax.text(2.0, 66.8, f"Zone-2 Polarity pol2 = {pol_lbl} | Blue/Indigo=Protected P1,P2 | Red/Teal/Amber=Repair R1..R3",
            fontsize=7.6, color="#1E293B", bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#CBD5E1", alpha=0.9))
    return save_figure(fig, out_path, ax=ax)


def generate_mag_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    from scipy.optimize import least_squares
    rng = random.Random(stable_seed("MAG", idx, salt=f"visrepair_v4c_{difficulty}"))
    det_tol = {"moderate": 1.15, "hard": 0.90, "extreme": 0.72}[difficulty]
    # Cryptographically seeded polarity (eliminates task-ID parity leak!)
    need_flip = bool(rng.random() < 0.5)

    for attempt in range(4000):
        b_base = [rng.uniform(0.35, 0.75), rng.uniform(0.35, 0.75), rng.uniform(0.35, 0.75)]
        b_base[0] *= rng.choice([-1.0, 1.0])
        b_base[2] *= rng.choice([-1.0, 1.0])
        b_max = [rng.uniform(1.10, 1.55) for _ in range(3)]
        c_gain = [rng.uniform(0.85, 1.25) for _ in range(3)]
        m12 = rng.uniform(0.28, 0.48) * rng.choice([-1.0, 1.0])
        m23 = rng.uniform(0.28, 0.48) * rng.choice([-1.0, 1.0])
        m13 = rng.uniform(0.14, 0.30) * rng.choice([-1.0, 1.0]) if difficulty != "moderate" else 0.08 * rng.choice([-1.0, 1.0])
        M = [[1.0, m12, m13], [m12, 1.0, m23], [m13, m23, 1.0]]
        p_base = rng.uniform(0.88, 1.12)
        vacc_gain = rng.uniform(0.42, 0.62)
        yaw_gain_deg = rng.uniform(9.5, 14.5)

        # 5 beams (m=5 constraints == d=5 continuous controls + binary pol2!) with beam-specific hidden vacc_sens!
        beams = [
            {"id": "P1", "role": "protected", "x0": 6.0, "y0": rng.uniform(54.0, 59.0),
             "theta0": rng.uniform(-0.07, 0.07), "q_over_p0": rng.uniform(0.015, 0.023), "yaw_sens": 1.0, "vacc_sens": round(rng.uniform(0.75, 1.25), 3)},
            {"id": "P2", "role": "protected", "x0": 6.0, "y0": rng.uniform(43.0, 48.0),
             "theta0": rng.uniform(-0.07, 0.07), "q_over_p0": rng.uniform(-0.021, -0.013), "yaw_sens": -0.85, "vacc_sens": round(rng.uniform(0.75, 1.25), 3)},
            {"id": "R1", "role": "repair", "x0": 6.0, "y0": rng.uniform(32.0, 37.0),
             "theta0": rng.uniform(-0.08, 0.08), "q_over_p0": rng.uniform(0.018, 0.028), "yaw_sens": 0.90, "vacc_sens": round(rng.uniform(0.75, 1.30), 3)},
            {"id": "R2", "role": "repair", "x0": 6.0, "y0": rng.uniform(21.0, 26.0),
             "theta0": rng.uniform(-0.08, 0.08), "q_over_p0": rng.uniform(-0.028, -0.018), "yaw_sens": -0.80, "vacc_sens": round(rng.uniform(0.75, 1.30), 3)},
            {"id": "R3", "role": "repair", "x0": 6.0, "y0": rng.uniform(11.0, 16.0),
             "theta0": rng.uniform(-0.06, 0.08), "q_over_p0": rng.uniform(0.022, 0.032), "yaw_sens": 0.65, "vacc_sens": round(rng.uniform(0.75, 1.30), 3)},
        ]

        pol_star = -1 if need_flip else 1
        u_star = {
            "b1": 0.0,
            "b2": round(rng.uniform(-0.72, 0.72), 4),
            "b3": round(rng.uniform(-0.72, 0.72), 4),
            "vacc": round(rng.uniform(-0.68, 0.68), 4),
            "yaw": 0.0,
            "pol2": pol_star,
        }
        if abs(u_star["b2"]) < 0.25 and abs(u_star["vacc"]) < 0.25:
            continue

        scene: Dict[str, Any] = {
            "task_id": f"MAG_{idx:03d}",
            "family": "MAG",
            "version": "4.0.0",
            "difficulty": difficulty,
            "max_previews": max_previews,
            "provenance": "muse/B06_物理_磁场_洛伦兹力定圆心.jsonl",
            "control_schema": MAG_SCHEMA,
            "det_tol": det_tol,
            "beams": beams,
            "barriers": [],
            "hidden": {
                "B_base": b_base, "B_max": b_max, "coil_gain": c_gain,
                "coil_inductance": M, "p_base": p_base, "vacc_gain": vacc_gain,
                "yaw_gain_deg": yaw_gain_deg, "pol2_abs_mode": True,
            },
        }

        u_def = default_controls_from_schema(MAG_SCHEMA)
        sim_def = simulate_mag(scene, u_def, ds=0.25)
        yp1_d = sim_def["traces"]["P1"]["hit_det_y"]
        yp2_d = sim_def["traces"]["P2"]["hit_det_y"]
        if yp1_d is None or yp2_d is None or not (8.0 <= yp1_d <= 63.0 and 8.0 <= yp2_d <= 63.0):
            continue

        # Solve (b1, yaw) to keep BOTH protected beams P1 and P2 pinned to default targets!
        def res_p(z):
            ut = dict(u_star)
            ut["b1"], ut["yaw"] = float(z[0]), float(z[1])
            st = simulate_mag(scene, ut, ds=0.25)["traces"]
            y1 = st["P1"]["hit_det_y"] if st["P1"]["hit_det_y"] is not None else st["P1"]["pts"][-1][1]
            y2 = st["P2"]["hit_det_y"] if st["P2"]["hit_det_y"] is not None else st["P2"]["pts"][-1][1]
            return np.array([y1 - yp1_d, y2 - yp2_d])

        sol = least_squares(res_p, x0=np.zeros(2), bounds=(-0.78, 0.78), max_nfev=25)
        u_star["b1"], u_star["yaw"] = round(float(sol.x[0]), 4), round(float(sol.x[1]), 4)
        sim_star = simulate_mag(scene, u_star, ds=0.25)

        ys_star = [sim_star["traces"][bm["id"]]["hit_det_y"] for bm in beams]
        if any(v is None or not (6.0 <= v <= 64.0) for v in ys_star):
            continue
        if abs(yp1_d - ys_star[0]) > 0.35 * det_tol or abs(yp2_d - ys_star[1]) > 0.35 * det_tol:
            continue
        # All 3 repair beams R1, R2, R3 must be clearly broken at u=0 (> 2.4*tol away or escaped)
        rep_ok = True
        for k_idx, bm in enumerate(beams[2:], start=2):
            yd = sim_def["traces"][bm["id"]]["hit_det_y"]
            if yd is not None and abs(yd - ys_star[k_idx]) < 2.4 * det_tol:
                rep_ok = False
        if not rep_ok:
            continue
        # Distinct detector spacing (>= 3.6 units across 5 beams)
        sorted_ys = sorted(ys_star)
        if any(sorted_ys[i + 1] - sorted_ys[i] < 3.6 for i in range(len(sorted_ys) - 1)):
            continue

        beams[0]["target_y"] = round(float(yp1_d), 3)
        beams[1]["target_y"] = round(float(yp2_d), 3)
        beams[2]["target_y"] = round(float(ys_star[2]), 3)
        beams[3]["target_y"] = round(float(ys_star[3]), 3)
        beams[4]["target_y"] = round(float(ys_star[4]), 3)

        barriers = []
        for b_i, bx in enumerate([37.0, 61.0]):
            used_ys = []
            for bm in beams:
                for px, py in sim_star["traces"][bm["id"]]["pts"]:
                    if abs(px - bx) < 3.5:
                        used_ys.append(py)
            for bid in ("P1", "P2"):
                for px, py in sim_def["traces"][bid]["pts"]:
                    if abs(px - bx) < 3.5:
                        used_ys.append(py)
            candidates = np.linspace(8.0, 62.0, 28)
            best_y = max(candidates, key=lambda cy: min((abs(cy - uy) for uy in used_ys), default=99.0))
            if min((abs(best_y - uy) for uy in used_ys), default=99.0) >= 4.4:
                barriers.append({"id": f"B{b_i+1}", "x0": bx - 1.2, "x1": bx + 1.2,
                                 "y0": round(float(best_y - 2.1), 2), "y1": round(float(best_y + 2.1), 2)})
        scene["barriers"] = barriers

        v_star = verify_mag(scene, {"controls": u_star})
        v_def = verify_mag(scene, {"controls": u_def})
        if not (v_star["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        u_naive = dict(u_star)
        u_naive["b1"] = 0.0
        u_naive["yaw"] = 0.0
        if verify_mag(scene, {"controls": u_naive})["s2_preservation"]:
            continue

        u_wrong_pol = dict(u_star)
        u_wrong_pol["pol2"] = -pol_star
        if verify_mag(scene, {"controls": u_wrong_pol})["s4_pass"]:
            continue

        robust_ok = True
        for ck in ("b1", "b2", "b3", "vacc", "yaw"):
            for delta in (-0.004, 0.004):
                u_p = dict(u_star)
                u_p[ck] = max(-1.0, min(1.0, u_p[ck] + delta))
                if not verify_mag(scene, {"controls": u_p})["s4_pass"]:
                    robust_ok = False
                    break
            if not robust_ok:
                break
        if not robust_ok:
            continue

        sim_fine = simulate_mag(scene, u_star, ds=0.10)
        if any(
            sim_fine["traces"][bm["id"]]["hit_det_y"] is None
            or abs(sim_fine["traces"][bm["id"]]["hit_det_y"] - float(bm["target_y"])) > det_tol * 0.95
            for bm in beams
        ):
            continue

        scene["oracle_submission"] = {"controls": u_star}
        return scene

    raise RuntimeError(f"Failed to generate valid MAG instance for idx={idx}, difficulty={difficulty}")


def mag_instruction(scene: Dict[str, Any]) -> str:
    return f"""# TinyLab · Task `{scene['task_id']}` (5-Beam Magnetic Sector Spectrometer)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing 5 charged-particle beams (`P1, P2`, `R1, R2, R3`) traversing 3 vertical magnetic field zones (`Zone 1..3`, marked with `⊙` out-of-page / `⊗` into-page) toward detector windows on the right (`x = 90`):
- **Protected Reference Beams (`P1, P2`, blue/indigo solid)**: Initially hit `D-P1[P], D-P2[P]` cleanly. **BOTH MUST REMAIN INSIDE THEIR DETECTORS AND AVOID ALL BARRIERS.**
- **Broken Repair Beams (`R1` red, `R2` teal, `R3` amber dashed)**: Currently miss their target detector windows (`D-R1[R]..D-R3[R]`). **ALL THREE MUST HIT THEIR DETECTOR WINDOWS WITHOUT HITTING BARRIERS.**

## Heterogeneous Hybrid Controls (5 Continuous + 1 Binary Switch!)
Submit a JSON object with 6 controls:
- `b1`, `b2`, `b3` in `[-1.0, 1.0]`: Magnetic coil currents for Zones 1–3 (hidden saturation & hidden coil mutual inductance!).
- `vacc` in `[-1.0, 1.0]`: Common accelerator dial scaling momentum for **all five** beams simultaneously.
- `yaw` in `[-1.0, 1.0]`: Shared injector steer angle affecting beam entry angles.
- `pol2` in `{{-1, 1}}` (discrete integer switch, default `1`): Reverses magnetic polarity (`⊙` vs `⊗`) of Zone 2!

## Closed-Loop Visual Execution
You have at most **{scene.get('max_previews', 3)} visual previews** (`render_preview`). Each preview returns ONLY a PNG image (no numeric scores). Analyze the rendered arcs, discover hidden coil coupling and whether Zone 2 requires a polarity flip (`pol2 = -1` vs `1`), compensate for both protected beams `P1, P2`, and submit your final control vector via `submit`.
"""
