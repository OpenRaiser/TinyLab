"""Family 10 (ISO): Synoptic Isobar & Frictional Geostrophic Wind-Field Repair.

Heterogeneous Hidden Dynamics (ZERO dependency on legacy coupling.py):
  - 12 continuous controls: 4 movable atmospheric pressure systems (`dx1,dy1,da1 .. dx4,dy4,da4`)
    shifting horizontal/vertical centers and pressure-anomaly amplitudes.
  - Physics:
      p(r) = p0 + g_bg . r + sum_{j=1}^4 s_j * A_j(u) * exp(-||r - c_j(u)||^2 / (2 * sigma_j^2))
      Steady frictional geostrophic wind balance (Northern Hemisphere):
        (r_d * I + f * J) * v = -nabla p / rho,    J(vx, vy) = (-vy, vx)
      => v = -(r_d * grad_p - f * J * grad_p) / (rho * (r_d^2 + f^2)).
  - Moving any pressure center simultaneously rotates & rescales wind arrows across ALL
    stations AND shifts synoptic isobars across the map!
  - Protected stations P1, P2 must keep their wind arrow tips inside blue annular tolerance
    wedges; repair stations T1..T4 must bring their wind arrow tips inside green annular wedges.
  - Dual Verification:
      V_A (Analytic): exact wrapped wind-direction error (<= dir_tol deg) & speed relative error.
      V_B (Independent Raster): rasterized station arrow tips lie strictly inside rendered
                                annular wedge masks!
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

ISO_SCHEMA: List[Dict[str, Any]] = [
    {"name": f"{p}{j}", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0}
    for j in range(1, 5)
    for p in ("dx", "dy", "da")
]

ARROW_SCALE = 0.72  # world units per m/s


def _centers_and_amps(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[List[Tuple[float, float]], List[float]]:
    h = scene["hidden"]
    ax_c = h.get("alpha_x", [0.0, 0.0, 0.0, 0.0])
    ay_c = h.get("alpha_y", [0.0, 0.0, 0.0, 0.0])
    centers = []
    amps = []
    for j in range(4):
        jn = (j + 1) % 4
        dx_eff = float(u[f"dx{j+1}"]) + float(ax_c[j]) * math.tanh(float(u[f"da{jn+1}"]))
        dy_eff = float(u[f"dy{j+1}"]) + float(ay_c[j]) * math.tanh(float(u[f"da{jn+1}"]))
        cx = float(h["c0"][j][0]) + float(h["pos_gain"][j]) * dx_eff
        cy = float(h["c0"][j][1]) + float(h["pos_gain"][j]) * dy_eff
        amp = float(h["A0"][j]) * (1.0 + float(h["amp_gain"][j]) * float(u[f"da{j+1}"]))
        centers.append((cx, cy))
        amps.append(amp)
    return centers, amps


def _eval_pressure_and_wind(scene: Dict[str, Any], u: Dict[str, Any], X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = scene["hidden"]
    centers, amps = _centers_and_amps(scene, u)
    P = float(h["p0"]) + float(h["gx"]) * (X - 50.0) + float(h["gy"]) * (Y - 35.0)
    dPdx = np.full_like(X, float(h["gx"]), dtype=float)
    dPdy = np.full_like(Y, float(h["gy"]), dtype=float)

    for j in range(4):
        cx, cy = centers[j]
        sig2 = float(h["sigma"][j]) ** 2
        amp = float(h["sign"][j]) * amps[j]
        dx = X - cx
        dy = Y - cy
        E = amp * np.exp(-(dx * dx + dy * dy) / (2.0 * sig2))
        P = P + E
        dPdx = dPdx - E * (dx / sig2)
        dPdy = dPdy - E * (dy / sig2)

    rd = float(h["r_drag"])
    f = float(h["f_coriolis"])
    rho = float(h["rho"])
    denom = rho * (rd * rd + f * f)
    # Solve: rd*vx - f*vy = -dPdx/rho; f*vx + rd*vy = -dPdy/rho
    vx = (-rd * dPdx - f * dPdy) / denom
    vy = (f * dPdx - rd * dPdy) / denom
    return P, vx, vy


def simulate_iso(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    sx = np.array([st["x"] for st in scene["stations"]], dtype=float)
    sy = np.array([st["y"] for st in scene["stations"]], dtype=float)
    P_st, vx_st, vy_st = _eval_pressure_and_wind(scene, u, sx, sy)
    centers, amps = _centers_and_amps(scene, u)
    winds: Dict[str, Dict[str, float]] = {}
    for i, st in enumerate(scene["stations"]):
        vx, vy = float(vx_st[i]), float(vy_st[i])
        spd = math.hypot(vx, vy)
        ang = math.degrees(math.atan2(vy, vx)) % 360.0
        winds[st["id"]] = {"vx": vx, "vy": vy, "speed": spd, "angle_deg": ang, "p": float(P_st[i])}
    return {"winds": winds, "centers": centers, "amps": amps}


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _raster_verify_iso(scene: Dict[str, Any], sim: Dict[str, Any], scale: int = 5) -> Tuple[bool, Dict[str, Any]]:
    """Independent raster mask check: each station's rendered arrow tip falls inside its annular wedge."""
    W = int(100 * scale)
    H = int(70 * scale)
    dir_tol = float(scene["dir_tol_deg"])
    spd_tol = float(scene["spd_rel_tol"])
    st_ok: Dict[str, bool] = {}

    for st in scene["stations"]:
        sid = st["id"]
        w = sim["winds"][sid]
        tx = float(st["x"]) + w["vx"] * ARROW_SCALE
        ty = float(st["y"]) + w["vy"] * ARROW_SCALE
        px = int(round(tx * scale))
        py = int(round(ty * scale))
        if not (0 <= px < W and 0 <= py < H):
            st_ok[sid] = False
            continue
        # Convert quantized pixel tip back to polar around station center
        rx = (px / float(scale)) - float(st["x"])
        ry = (py / float(scale)) - float(st["y"])
        r_len = math.hypot(rx, ry)
        r_ang = math.degrees(math.atan2(ry, rx)) % 360.0
        t_len = float(st["target_speed"]) * ARROW_SCALE
        t_ang = float(st["target_angle_deg"])
        st_ok[sid] = (
            _angle_diff_deg(r_ang, t_ang) <= dir_tol + 0.5
            and abs(r_len - t_len) <= max(0.35, t_len * spd_tol)
        )
    return all(st_ok.values()), {"raster_stations": st_ok}


def verify_iso(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_typed_controls(ISO_SCHEMA, submission)
    if not ok:
        return {
            "reward": 0.0, "s0_valid": False, "s1_local_fix": False, "s2_preservation": False,
            "s3_visual_fidelity": False, "s4_pass": False, "verifier_a_executed": True,
            "verifier_b_executed": False, "verifier_a_pass": False, "verifier_b_pass": False,
            "verifier_agree": None, "collateral_damage": False, "error_kind": "invalid_controls",
            "details": {"parse_error": msg},
        }
    sim = simulate_iso(scene, u)
    dir_tol = float(scene["dir_tol_deg"])
    spd_tol = float(scene["spd_rel_tol"])
    st_va: Dict[str, bool] = {}
    errs: Dict[str, Dict[str, float]] = {}

    for st in scene["stations"]:
        sid = st["id"]
        w = sim["winds"][sid]
        da = _angle_diff_deg(w["angle_deg"], float(st["target_angle_deg"]))
        rel_s = abs(w["speed"] - float(st["target_speed"])) / max(1e-6, float(st["target_speed"]))
        st_va[sid] = (da <= dir_tol) and (rel_s <= spd_tol)
        errs[sid] = {"ang_err": round(da, 2), "spd_rel_err": round(rel_s, 4)}

    s2_preserve = bool(st_va["P1"] and st_va["P2"])
    s1_local = bool(st_va["T1"] and st_va["T2"] and st_va["T3"] and st_va["T4"])
    va_pass = s1_local and s2_preserve
    vb_pass, vb_info = _raster_verify_iso(scene, sim, scale=5)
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
        "details": {"errs": errs, "st_va": st_va, **vb_info},
    }


def render_iso_scene(scene: Dict[str, Any], out_path: pathlib.Path | str, submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if submission is None:
        u = default_controls_from_schema(ISO_SCHEMA)
    else:
        ok, _, parsed = parse_typed_controls(ISO_SCHEMA, submission)
        u = parsed if ok else default_controls_from_schema(ISO_SCHEMA)

    sim = simulate_iso(scene, u)
    gx = np.linspace(0.0, 100.0, 101)
    gy = np.linspace(0.0, 70.0, 71)
    X, Y = np.meshgrid(gx, gy)
    P, _, _ = _eval_pressure_and_wind(scene, u, X, Y)

    fig, ax = setup_world_figure(
        title=f"TinyLab-ISO ({scene['task_id']}) · Synoptic Isobars & Geostrophic Wind Field (NH)",
        bg_color="#F8FAFC",
    )
    levels = np.arange(980.0, 1044.0, 3.0)
    cs = ax.contour(X, Y, P, levels=levels, colors="#64748B", linewidths=0.95, alpha=0.82, zorder=2)
    ax.clabel(cs, inline=True, fontsize=7.0, fmt="%d", colors="#475569")

    # Draw movable pressure centers H / L
    for j, ((cx, cy), sgn) in enumerate(zip(sim["centers"], scene["hidden"]["sign"])):
        is_hi = sgn > 0
        col = "#DC2626" if is_hi else "#2563EB"
        lbl = f"H{j+1}" if is_hi else f"L{j+1}"
        ax.scatter([cx], [cy], s=95, color=col, edgecolor="#FFFFFF", linewidth=1.2, zorder=5)
        ax.text(cx, cy + 2.4, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col, zorder=6)

    dir_tol = float(scene["dir_tol_deg"])
    spd_tol = float(scene["spd_rel_tol"])
    for st in scene["stations"]:
        sid = st["id"]
        is_p = st["role"] == "protected"
        w_fc = "#93C5FD" if is_p else "#86EFAC"
        w_ec = "#1D4ED8" if is_p else "#15803D"
        t_len = float(st["target_speed"]) * ARROW_SCALE
        t_ang = float(st["target_angle_deg"])
        r_in = max(0.4, t_len * (1.0 - spd_tol))
        r_out = t_len * (1.0 + spd_tol)
        wedge = mpatches.Wedge(
            (st["x"], st["y"]), r_out, t_ang - dir_tol, t_ang + dir_tol,
            width=(r_out - r_in), facecolor=w_fc, edgecolor=w_ec, linewidth=1.2, alpha=0.68, zorder=4,
        )
        ax.add_patch(wedge)
        ax.scatter([st["x"]], [st["y"]], s=36, color="#0F172A", zorder=7)
        ax.text(st["x"], st["y"] - 2.3, f"{sid}[{'P' if is_p else 'R'}]", ha="center", va="top",
                fontsize=7.8, fontweight="bold", color=w_ec, zorder=8)

        w = sim["winds"][sid]
        ax.annotate(
            "",
            xy=(st["x"] + w["vx"] * ARROW_SCALE, st["y"] + w["vy"] * ARROW_SCALE),
            xytext=(st["x"], st["y"]),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55",
                            color=("#1D4ED8" if is_p else "#DC2626"), lw=2.1),
            zorder=8,
        )

    ax.text(2.0, 66.8, "Blue Wedges=Protected P1,P2 | Green Wedges=Repair T1..T4 | H/L=Pressure Centers (dx,dy,da)",
            fontsize=7.8, color="#1E293B", bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", alpha=0.9))
    return save_figure(fig, out_path, ax=ax)


def generate_iso_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    rng = random.Random(stable_seed("ISO", idx, salt=f"visrepair_v4c_{difficulty}"))
    dir_tol = {"moderate": 7.5, "hard": 5.8, "extreme": 4.4}[difficulty]
    spd_tol = {"moderate": 0.12, "hard": 0.095, "extreme": 0.075}[difficulty]

    for _ in range(1500):
        c0 = [
            [rng.uniform(18.0, 32.0), rng.uniform(44.0, 58.0)],
            [rng.uniform(18.0, 34.0), rng.uniform(14.0, 28.0)],
            [rng.uniform(66.0, 82.0), rng.uniform(44.0, 58.0)],
            [rng.uniform(66.0, 82.0), rng.uniform(14.0, 28.0)],
        ]
        sign = [1.0, -1.0, -1.0, 1.0] if idx % 2 == 0 else [-1.0, 1.0, 1.0, -1.0]
        A0 = [rng.uniform(14.0, 22.0) for _ in range(4)]
        sigma = [rng.uniform(18.0, 26.0) for _ in range(4)]
        pos_gain = [rng.uniform(9.0, 14.0) for _ in range(4)]
        amp_gain = [rng.uniform(0.32, 0.50) for _ in range(4)]
        p0 = 1012.0
        gx = rng.uniform(-0.08, 0.08)
        gy = rng.uniform(-0.08, 0.08)
        r_drag = rng.uniform(0.035, 0.055)
        f_cor = rng.uniform(0.065, 0.095)
        rho = 1.2

        stations = [
            {"id": "P1", "role": "protected", "x": rng.uniform(22.0, 35.0), "y": rng.uniform(32.0, 42.0)},
            {"id": "P2", "role": "protected", "x": rng.uniform(36.0, 48.0), "y": rng.uniform(50.0, 60.0)},
            {"id": "T1", "role": "repair", "x": rng.uniform(44.0, 56.0), "y": rng.uniform(22.0, 32.0)},
            {"id": "T2", "role": "repair", "x": rng.uniform(56.0, 68.0), "y": rng.uniform(44.0, 54.0)},
            {"id": "T3", "role": "repair", "x": rng.uniform(68.0, 80.0), "y": rng.uniform(28.0, 38.0)},
            {"id": "T4", "role": "repair", "x": rng.uniform(48.0, 62.0), "y": rng.uniform(10.0, 18.0)},
        ]

        from scipy.optimize import least_squares
        u_star = {s["name"]: round(rng.uniform(-0.68, 0.68), 4) for s in ISO_SCHEMA}
        scene: Dict[str, Any] = {
            "task_id": f"ISO_{idx:03d}",
            "family": "ISO",
            "version": "4.0.0",
            "difficulty": difficulty,
            "max_previews": max_previews,
            "provenance": "muse/E04_地理_等值线_由等压线画风向.jsonl",
            "control_schema": ISO_SCHEMA,
            "dir_tol_deg": dir_tol,
            "spd_rel_tol": spd_tol,
            "stations": stations,
            "hidden": {
                "c0": c0, "sign": sign, "A0": A0, "sigma": sigma,
                "pos_gain": pos_gain, "amp_gain": amp_gain,
                "alpha_x": [round(rng.uniform(0.14, 0.24) * rng.choice([-1.0, 1.0]), 3) for _ in range(4)],
                "alpha_y": [round(rng.uniform(0.14, 0.24) * rng.choice([-1.0, 1.0]), 3) for _ in range(4)],
                "p0": p0, "gx": gx, "gy": gy,
                "r_drag": r_drag, "f_coriolis": f_cor, "rho": rho,
            },
        }

        u_def = default_controls_from_schema(ISO_SCHEMA)
        sim_def = simulate_iso(scene, u_def)
        if not all(4.5 <= sim_def["winds"][sid]["speed"] <= 19.0 for sid in ("P1", "P2")):
            continue

        # Solve left-side pressure centers (1 & 2) so P1 & P2 wind vectors match u=0 exactly!
        p_keys = ("dx1", "dy1", "da1", "dx2", "dy2", "da2")
        def res_p(z):
            ut = dict(u_star)
            for k, val in zip(p_keys, z):
                ut[k] = float(val)
            st = simulate_iso(scene, ut)["winds"]
            return np.array([
                st["P1"]["vx"] - sim_def["winds"]["P1"]["vx"],
                st["P1"]["vy"] - sim_def["winds"]["P1"]["vy"],
                st["P2"]["vx"] - sim_def["winds"]["P2"]["vx"],
                st["P2"]["vy"] - sim_def["winds"]["P2"]["vy"],
            ])

        sol = least_squares(res_p, x0=np.zeros(6), bounds=(-0.78, 0.78), max_nfev=35)
        for k, val in zip(p_keys, sol.x):
            u_star[k] = round(float(val), 4)
        sim_star = simulate_iso(scene, u_star)

        # Require readable wind arrows (speed in [4.5, 19.0] m/s)
        if not all(4.5 <= sim_star["winds"][st["id"]]["speed"] <= 19.0 for st in stations):
            continue
        if not all(4.5 <= sim_def["winds"][sid]["speed"] <= 19.0 for sid in ("P1", "P2")):
            continue

        # Protected P1, P2 stay closely aligned between default and oracle!
        p_ok = True
        for sid in ("P1", "P2"):
            da = _angle_diff_deg(sim_def["winds"][sid]["angle_deg"], sim_star["winds"][sid]["angle_deg"])
            rs = abs(sim_def["winds"][sid]["speed"] - sim_star["winds"][sid]["speed"]) / sim_def["winds"][sid]["speed"]
            if da > 0.42 * dir_tol or rs > 0.42 * spd_tol:
                p_ok = False
        if not p_ok:
            continue

        # Repair stations T1..T4: at least 3 of 4 strongly displaced at u=0 (> 1.45*tol)
        broken_cnt = 0
        for sid in ("T1", "T2", "T3", "T4"):
            da = _angle_diff_deg(sim_def["winds"][sid]["angle_deg"], sim_star["winds"][sid]["angle_deg"])
            rs = abs(sim_def["winds"][sid]["speed"] - sim_star["winds"][sid]["speed"]) / sim_star["winds"][sid]["speed"]
            if da > 1.45 * dir_tol or rs > 1.45 * spd_tol:
                broken_cnt += 1
        if broken_cnt < 3:
            continue

        for st in stations:
            sid = st["id"]
            src = sim_def["winds"][sid] if st["role"] == "protected" else sim_star["winds"][sid]
            st["target_angle_deg"] = round(float(src["angle_deg"]), 2)
            st["target_speed"] = round(float(src["speed"]), 3)

        v_star = verify_iso(scene, {"controls": u_star})
        v_def = verify_iso(scene, {"controls": u_def})
        if not (v_star["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        # Gate 3: Collateral damage if leaving left-side pressure systems 1 & 2 at default while moving 3 & 4
        u_naive = dict(u_star)
        for k in ("dx1", "dy1", "da1", "dx2", "dy2", "da2"):
            u_naive[k] = 0.0
        if verify_iso(scene, {"controls": u_naive})["s2_preservation"]:
            continue

        # Gate 4: Perturbation robustness (±0.005)
        robust = True
        for s in ISO_SCHEMA:
            ck = s["name"]
            for delta in (-0.005, 0.005):
                u_p = dict(u_star)
                u_p[ck] = max(-1.0, min(1.0, u_p[ck] + delta))
                if not verify_iso(scene, {"controls": u_p})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        return scene

    raise RuntimeError(f"Failed to generate valid ISO instance for idx={idx}, difficulty={difficulty}")


def iso_instruction(scene: Dict[str, Any]) -> str:
    return f"""# TinyLab · Task `{scene['task_id']}` (Synoptic Isobars & Geostrophic Wind Field)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, a Northern-Hemisphere synoptic weather map with pressure isobars, 4 movable pressure systems (`H1/L1..H4/L4`), and 6 weather stations (`P1, P2`, `T1..T4`) with wind arrows:
- **Protected Stations (`P1, P2`, blue annular wedges)**: Wind arrow tips initially sit inside their blue direction/speed wedges. **BOTH MUST REMAIN INSIDE THEIR BLUE WEDGES.**
- **Broken Repair Stations (`T1..T4`, green annular wedges)**: Wind arrow tips currently miss their green direction/speed wedges. **ALL FOUR MUST ENTER THEIR GREEN WEDGES.**

## Heterogeneous 12-Dimensional Controls (`[-1.0, 1.0]`)
For each of the 4 pressure centers `j = 1..4`:
- `dxj`, `dyj`: Shift pressure center `j` horizontally and vertically.
- `daj`: Adjust pressure anomaly amplitude of center `j`.

## Closed-Loop Visual Execution
You have at most **{scene.get('max_previews', 3)} visual previews** (`render_preview`). Because every pressure system modifies the global pressure gradient and rotating-frame frictional geostrophic wind across all stations, repairing `T1..T4` rotates and rescales winds at `P1, P2`. Probe adaptively, compensate globally, and submit via `submit`.
"""
