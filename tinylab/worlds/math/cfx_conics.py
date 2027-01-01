"""Family 15 (CFX): Confocal Crosslock.

A confocal ellipse-hyperbola drafting rig driven by hidden oblique focus rails,
pulley string take-up, differential compensation, chord steering, directrix rail
mode, and asymptote branch selection. Correcting the ellipse focal chord and
directrix tangent pole (S1) must preserve the right hyperbola branch through its
blue radial slot and its upper asymptote through its blue angular slot (S2).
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

__all__ = ["generate_cfx_instance", "render_cfx_scene", "verify_cfx", "cfx_instruction"]

# (r_A, r_T, r_slot, ang_tol_deg, gain_scale)
_LEVELS = {
    "moderate": (0.72, 1.15, 0.65, 1.40, 1.00),
    "hard":     (0.46, 0.74, 0.42, 0.92, 1.15),
    "extreme":  (0.30, 0.50, 0.28, 0.62, 1.30),
}


def _schema() -> List[Dict[str, Any]]:
    return [
        {"name": "focus_u1", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "focus_u2", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "ellipse_payout", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "hyperbola_comp", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "chord_steer", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "directrix_trim", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "asymptote_branch", "type": "binary", "choices": [-1, 1], "default": 1},
        {"name": "directrix_mode", "type": "binary", "choices": [0, 1], "default": 0},
    ]


def _parse(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid control values", {}


def _conic_state(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    h = scene["hidden"]
    u1, u2 = u["focus_u1"], u["focus_u2"]
    u3, u4, u5, u6 = u["ellipse_payout"], u["hyperbola_comp"], u["chord_steer"], u["directrix_trim"]
    s_br = int(u["asymptote_branch"])
    d_mode = int(u["directrix_mode"])
    sig_m = 1.0 - 2.0 * d_mode  # +1 for mode 0 (F+), -1 for mode 1 (F-)

    z0x, z0y = h["z0"]
    Lx, Ly = h["L"]
    Mx, My = h["M"]
    Nx, Ny = h["N"]
    zx = z0x + Lx * u1 + Mx * u2 + Nx * u6
    zy = z0y + Ly * u1 + My * u2 + Ny * u6
    c = math.hypot(zx, zy)
    theta = math.atan2(zy, zx)

    Pax, Pay = h["Pa"]
    Phx, Phy = h["Ph"]
    da = math.hypot(zx - Pax, zy - Pay) - math.hypot(z0x - Pax, z0y - Pay)
    dh = math.hypot(zx - Phx, zy - Phy) - math.hypot(z0x - Phx, z0y - Phy)

    two_a = 2.0 * h["a0"] + h["g3"] * u3 + sig_m * h["g6"] * u6 - da
    two_h = 2.0 * h["h0"] - h["rho"] * h["g3"] * u3 + h["g4"] * u4 + sig_m * h["rho6"] * h["g6"] * u6 - dh
    a = 0.5 * two_a
    hh = 0.5 * two_h
    valid_geom = (hh > 0.35) and (c > hh + 0.35) and (a > c + 0.45)

    alpha = 0.5 * math.pi + s_br * math.acos(max(-0.9999, min(0.9999, hh / max(c, 1e-6)))) + math.atan(h["g5"] * u5)
    return {
        "valid_geom": valid_geom, "zx": zx, "zy": zy, "c": c, "theta": theta,
        "a": a, "h": hh, "alpha": alpha, "sig_m": sig_m, "s_br": s_br, "d_mode": d_mode,
    }


def _rot(x: float, y: float, ang: float) -> Tuple[float, float]:
    ca, sa = math.cos(ang), math.sin(ang)
    return (x * ca - y * sa, x * sa + y * ca)


def _wrap_angle_diff(a: float, b: float) -> float:
    d = a - b
    return math.atan2(math.sin(d), math.cos(d))


def _eval_va(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """Verifier A: analytic rotated canonical conic roots, directrix pole theorem, and ray-hyperbola root."""
    st = _conic_state(scene, u)
    if not st["valid_geom"]:
        return {"valid": False, "s1": False, "s2": False, "state": st}

    c, theta, a, hh, alpha, sig_m = st["c"], st["theta"], st["a"], st["h"], st["alpha"], st["sig_m"]
    b2 = a * a - c * c
    k2 = c * c - hh * hh

    # Chord through local focus (sig_m * c, 0) in direction (cos alpha, sin alpha)
    ca, sa = math.cos(alpha), math.sin(alpha)
    if abs(sa) < 1e-4:
        return {"valid": False, "s1": False, "s2": False, "state": st}

    # (sig_m*c + t*ca)^2 / a^2 + (t*sa)^2 / b2 = 1
    Aq = (ca * ca) / (a * a) + (sa * sa) / b2
    Bq = (2.0 * sig_m * c * ca) / (a * a)
    Cq = (c * c) / (a * a) - 1.0  # < 0 since c < a
    disc = Bq * Bq - 4.0 * Aq * Cq
    if disc <= 0.0:
        return {"valid": False, "s1": False, "s2": False, "state": st}
    sd = math.sqrt(disc)
    t_pos = (-Bq + sd) / (2.0 * Aq)
    t_neg = (-Bq - sd) / (2.0 * Aq)

    A_loc = (sig_m * c + t_pos * ca, t_pos * sa)
    B_loc = (sig_m * c + t_neg * ca, t_neg * sa)
    # Exact directrix tangent pole: (sig_m * a^2 / c, -sig_m * b^2 * cot(alpha) / c)
    T_loc = (sig_m * a * a / c, -sig_m * b2 * (ca / sa) / c)

    A_w = _rot(A_loc[0], A_loc[1], theta)
    B_w = _rot(B_loc[0], B_loc[1], theta)
    T_w = _rot(T_loc[0], T_loc[1], theta)

    # Protected S2: ray from origin through Q_ref intersects right hyperbola branch
    Qx, Qy = scene["protected"]["Q"]
    r_Q = math.hypot(Qx, Qy)
    ang_Q = math.atan2(Qy, Qx)
    loc_ang = ang_Q - theta
    cl, sl = math.cos(loc_ang), math.sin(loc_ang)
    denom = (cl * cl) / (hh * hh) - (sl * sl) / k2
    if cl > 0.0 and denom > 1e-8:
        r_hit = 1.0 / math.sqrt(denom)
        radial_err = abs(r_hit - r_Q)
    else:
        r_hit = float("inf")
        radial_err = float("inf")

    # Upper asymptote world angle
    omega_cur = theta + math.acos(hh / c)
    omega_err_deg = abs(math.degrees(_wrap_angle_diff(omega_cur, scene["protected"]["omega"])))

    A_tgt = scene["target"]["A"]
    T_tgt = scene["target"]["T"]
    dA = math.hypot(A_w[0] - A_tgt[0], A_w[1] - A_tgt[1])
    dT = math.hypot(T_w[0] - T_tgt[0], T_w[1] - T_tgt[1])

    s1_ok = (dA <= scene["r_A"]) and (dT <= scene["r_T"])
    s2_ok = (radial_err <= scene["r_slot"]) and (omega_err_deg <= scene["ang_tol_deg"])
    return {
        "valid": True, "s1": s1_ok, "s2": s2_ok,
        "A": A_w, "B": B_w, "T": T_w, "dA": dA, "dT": dT,
        "r_hit": r_hit, "radial_err": radial_err, "omega_cur": omega_cur, "omega_err_deg": omega_err_deg,
        "state": st,
    }


def _eval_vb(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """Verifier B: purely world-space focal-distance bisection, gradient tangents, and signed slot/asymptote checks."""
    st = _conic_state(scene, u)
    if not st["valid_geom"]:
        return {"valid": False, "s1": False, "s2": False}

    zx, zy, a, hh, theta, alpha, sig_m = st["zx"], st["zy"], st["a"], st["h"], st["theta"], st["alpha"], st["sig_m"]
    Fp = (zx, zy)
    Fm = (-zx, -zy)
    Fact = Fp if sig_m > 0 else Fm

    def f_E(px: float, py: float) -> float:
        return math.hypot(px - Fp[0], py - Fp[1]) + math.hypot(px - Fm[0], py - Fm[1]) - 2.0 * a

    def grad_E(px: float, py: float) -> Tuple[float, float]:
        dp = math.hypot(px - Fp[0], py - Fp[1])
        dm = math.hypot(px - Fm[0], py - Fm[1])
        return ((px - Fp[0]) / dp + (px - Fm[0]) / dm, (py - Fp[1]) / dp + (py - Fm[1]) / dm)

    def f_H_right(px: float, py: float) -> float:
        # Right branch around Fp: |P - Fm| - |P - Fp| - 2h = 0 (positive outside right branch? Wait: at Fp, 2c - 0 - 2h > 0; at O, 0 - 2h < 0)
        return math.hypot(px - Fm[0], py - Fm[1]) - math.hypot(px - Fp[0], py - Fp[1]) - 2.0 * hh

    # World chord direction
    ang_w = theta + alpha
    dx, dy = math.cos(ang_w), math.sin(ang_w)

    def bisect_ray(sgn: float) -> Tuple[float, float]:
        lo, hi = 0.0, 2.5 * a
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if f_E(Fact[0] + sgn * mid * dx, Fact[1] + sgn * mid * dy) < 0.0:
                lo = mid
            else:
                hi = mid
        t = 0.5 * (lo + hi)
        return (Fact[0] + sgn * t * dx, Fact[1] + sgn * t * dy)

    A_b = bisect_ray(+1.0)
    B_b = bisect_ray(-1.0)

    # Intersect gradient tangents: gA . (X - A_b) = 0 and gB . (X - B_b) = 0
    gAx, gAy = grad_E(*A_b)
    gBx, gBy = grad_E(*B_b)
    det = gAx * gBy - gAy * gBx
    if abs(det) < 1e-8:
        return {"valid": False, "s1": False, "s2": False}
    rhsA = gAx * A_b[0] + gAy * A_b[1]
    rhsB = gBx * B_b[0] + gBy * B_b[1]
    T_b = ((rhsA * gBy - rhsB * gAy) / det, (gAx * rhsB - gBx * rhsA) / det)

    # Check S1 disks
    A_tgt = scene["target"]["A"]
    T_tgt = scene["target"]["T"]
    dA_b = math.hypot(A_b[0] - A_tgt[0], A_b[1] - A_tgt[1])
    dT_b = math.hypot(T_b[0] - T_tgt[0], T_b[1] - T_tgt[1])
    s1_b = (dA_b <= scene["r_A"]) and (dT_b <= scene["r_T"])

    # Check S2 near blue radial slot via signed focal-distance difference at slot endpoints
    Qx, Qy = scene["protected"]["Q"]
    r_Q = math.hypot(Qx, Qy)
    ux, uy = Qx / r_Q, Qy / r_Q
    r_in = max(0.05, r_Q - scene["r_slot"])
    r_out = r_Q + scene["r_slot"]
    v_in = f_H_right(r_in * ux, r_in * uy)
    v_out = f_H_right(r_out * ux, r_out * uy)
    # Also ensure ray points toward right half-plane (dot(u, Fp) > 0)
    slot_ok = ((ux * Fp[0] + uy * Fp[1]) > 0.0) and (v_in * v_out <= 0.0)

    # Check S2 far blue angular slot via directional limit at R = 1e5
    omega_ref = scene["protected"]["omega"]
    tol_rad = math.radians(scene["ang_tol_deg"])
    R_far = 1e5
    p_lo = (R_far * math.cos(omega_ref - tol_rad), R_far * math.sin(omega_ref - tol_rad))
    p_hi = (R_far * math.cos(omega_ref + tol_rad), R_far * math.sin(omega_ref + tol_rad))
    # Upper asymptote has sin(ang - theta) > 0 and f_H_right transitions from + (below asymptote) to - (above asymptote)
    f_lo = f_H_right(*p_lo)
    f_hi = f_H_right(*p_hi)
    # Verify upper branch (cross product of Fp with direction > 0)
    cross_mid = Fp[0] * math.sin(omega_ref) - Fp[1] * math.cos(omega_ref)
    ang_ok = (cross_mid > 0.0) and (f_lo >= 0.0) and (f_hi <= 0.0)

    return {
        "valid": True, "s1": s1_b, "s2": bool(slot_ok and ang_ok),
        "A": A_b, "T": T_b, "dA": dA_b, "dT": dT_b,
    }


def verify_cfx(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return make_verdict(
            s0_valid=False, s1_local_fix=False, s2_preservation=False,
            s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
            details={"error": msg},
        )
    va = _eval_va(scene, u)
    vb = _eval_vb(scene, u)
    va_pass = bool(va["valid"] and va["s1"] and va["s2"])
    vb_pass = bool(vb["valid"] and vb["s1"] and vb["s2"])
    if va["valid"] and vb["valid"]:
        fidelity = (
            math.hypot(va["A"][0] - vb["A"][0], va["A"][1] - vb["A"][1]) < 1e-4
            and math.hypot(va["T"][0] - vb["T"][0], va["T"][1] - vb["T"][1]) < 1e-3
        )
    else:
        fidelity = (va["valid"] == vb["valid"])
    return make_verdict(
        s0_valid=True,
        s1_local_fix=bool(va["valid"] and va["s1"]),
        s2_preservation=bool(va["valid"] and va["s2"]),
        s3_visual_fidelity=fidelity,
        verifier_a_pass=va_pass,
        verifier_b_pass=vb_pass,
        details={
            "valid_geom": va["valid"],
            "dA": round(va.get("dA", -1.0), 4), "dT": round(va.get("dT", -1.0), 4),
            "radial_err": round(va.get("radial_err", -1.0), 4),
            "omega_err_deg": round(va.get("omega_err_deg", -1.0), 4),
            "va_s1": va["s1"], "va_s2": va["s2"], "vb_s1": vb["s1"], "vb_s2": vb["s2"],
        },
    )


def generate_cfx_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = stable_seed("CFX", idx, salt=f"visrepair_v5_{difficulty}")
    r_A, r_T, r_slot, ang_tol, g_scale = _LEVELS[difficulty]
    schema = _schema()
    default_u = default_controls_from_schema(schema)

    while True:
        rng = random.Random(seed)
        seed += 1

        # Default confocal pair
        c0 = rng.uniform(5.2, 7.2)
        th0 = rng.uniform(-0.28, 0.28)
        h0 = c0 * rng.uniform(0.52, 0.72)
        a0 = c0 * rng.uniform(1.38, 1.72)
        z0 = [c0 * math.cos(th0), c0 * math.sin(th0)]

        # Protected S2 features from default hyperbola
        omega = th0 + math.acos(h0 / c0)
        y_Q_loc = rng.uniform(2.0, 4.4)
        x_Q_loc = h0 * math.sqrt(1.0 + (y_Q_loc * y_Q_loc) / (c0 * c0 - h0 * h0))
        Q = list(_rot(x_Q_loc, y_Q_loc, th0))

        # Construct new confocal state (c', th', h', a') preserving Q and omega EXACTLY
        d_th = rng.choice([-1.0, 1.0]) * rng.uniform(0.11, 0.24)
        th1 = th0 + d_th
        psi1 = omega - th1
        if not (0.32 <= psi1 <= 1.22):
            continue
        xQ1, yQ1 = _rot(Q[0], Q[1], -th1)
        c1_sq = (xQ1 * xQ1) / (math.cos(psi1) ** 2) - (yQ1 * yQ1) / (math.sin(psi1) ** 2)
        if not (16.0 <= c1_sq <= 75.0):
            continue
        c1 = math.sqrt(c1_sq)
        h1 = c1 * math.cos(psi1)
        if not (h1 > 1.2 and c1 - h1 > 1.0):
            continue
        a1 = c1 * rng.uniform(1.34, 1.76)
        if abs(a1 - a0) < 0.75 or abs(h1 - h0) < 0.35:
            continue

        z1 = [c1 * math.cos(th1), c1 * math.sin(th1)]

        # Sample discrete targets & trim
        s_star = rng.choice([-1, 1])
        m_star = rng.randrange(2)
        sig_m = 1.0 - 2.0 * m_star
        u5_star = round(rng.uniform(-0.68, 0.68), 4)
        u6_star = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.65), 4)

        # Hidden oblique focus rails & pulley anchors
        angL = rng.uniform(-0.4, 0.4)
        angM = angL + rng.uniform(0.85, 2.25)
        lenL = rng.uniform(2.6, 4.2) * g_scale
        lenM = rng.uniform(2.6, 4.2) * g_scale
        L_vec = [lenL * math.cos(angL), lenL * math.sin(angL)]
        M_vec = [lenM * math.cos(angM), lenM * math.sin(angM)]
        angN = rng.uniform(0.0, 2.0 * math.pi)
        N_vec = [0.65 * math.cos(angN), 0.65 * math.sin(angN)]

        # Invert L*u1 + M*u2 = z1 - z0 - N*u6_star
        rhsx = z1[0] - z0[0] - N_vec[0] * u6_star
        rhsy = z1[1] - z0[1] - N_vec[1] * u6_star
        det = L_vec[0] * M_vec[1] - L_vec[1] * M_vec[0]
        if abs(det) < 1.5:
            continue
        u1_star = (rhsx * M_vec[1] - rhsy * M_vec[0]) / det
        u2_star = (L_vec[0] * rhsy - L_vec[1] * rhsx) / det
        if not (-0.84 <= u1_star <= 0.84 and -0.84 <= u2_star <= 0.84):
            continue

        Pa = [rng.uniform(-12.0, 12.0), rng.uniform(-10.0, 10.0)]
        Ph = [rng.uniform(-12.0, 12.0), rng.uniform(-10.0, 10.0)]
        if math.hypot(z0[0] - Pa[0], z0[1] - Pa[1]) < 3.0 or math.hypot(z0[0] - Ph[0], z0[1] - Ph[1]) < 3.0:
            continue
        da = math.hypot(z1[0] - Pa[0], z1[1] - Pa[1]) - math.hypot(z0[0] - Pa[0], z0[1] - Pa[1])
        dh = math.hypot(z1[0] - Ph[0], z1[1] - Ph[1]) - math.hypot(z0[0] - Ph[0], z0[1] - Ph[1])

        g3 = rng.uniform(3.8, 6.2) * g_scale
        g4 = rng.uniform(3.4, 5.8) * g_scale
        g5 = rng.uniform(0.65, 1.25)
        g6 = rng.uniform(0.9, 1.8) * g_scale
        rho = rng.uniform(0.45, 0.88)
        rho6 = rng.uniform(0.35, 0.75)

        u3_star = (2.0 * (a1 - a0) + da - sig_m * g6 * u6_star) / g3
        u4_star = (2.0 * (h1 - h0) + dh + rho * g3 * u3_star - sig_m * rho6 * g6 * u6_star) / g4
        if not (-0.84 <= u3_star <= 0.84 and -0.84 <= u4_star <= 0.84 and abs(u4_star) >= 0.25):
            continue

        hidden = {
            "z0": [round(z0[0], 5), round(z0[1], 5)],
            "a0": round(a0, 5), "h0": round(h0, 5),
            "L": [round(L_vec[0], 5), round(L_vec[1], 5)],
            "M": [round(M_vec[0], 5), round(M_vec[1], 5)],
            "N": [round(N_vec[0], 5), round(N_vec[1], 5)],
            "Pa": [round(Pa[0], 4), round(Pa[1], 4)],
            "Ph": [round(Ph[0], 4), round(Ph[1], 4)],
            "g3": round(g3, 5), "g4": round(g4, 5), "g5": round(g5, 5), "g6": round(g6, 5),
            "rho": round(rho, 5), "rho6": round(rho6, 5),
        }

        oracle_u = {
            "focus_u1": round(u1_star, 5), "focus_u2": round(u2_star, 5),
            "ellipse_payout": round(u3_star, 5), "hyperbola_comp": round(u4_star, 5),
            "chord_steer": u5_star, "directrix_trim": u6_star,
            "asymptote_branch": s_star, "directrix_mode": m_star,
        }

        # Build temporary scene to compute exact Oracle A*, T*
        scene = {
            "task_id": f"CFX_{idx:03d}",
            "family": "CFX",
            "discipline": "A",
            "split_role": "Sealed_OOD",
            "difficulty": difficulty,
            "version": "5.0.0",
            "provenance": "MUSE:A10",
            "max_previews": 3,
            "control_schema": schema,
            "r_A": r_A, "r_T": r_T, "r_slot": r_slot, "ang_tol_deg": ang_tol,
            "protected": {"Q": [round(Q[0], 5), round(Q[1], 5)], "omega": round(omega, 6)},
            "target": {"A": [0.0, 0.0], "T": [0.0, 0.0]},
            "hidden": hidden,
        }
        va_ora = _eval_va(scene, oracle_u)
        if not va_ora["valid"]:
            continue
        # Keep tangent pole T inside a clean, well-framed viewing box
        if abs(va_ora["T"][0]) > 20.5 or abs(va_ora["T"][1]) > 16.5:
            continue
        scene["target"] = {
            "A": [round(va_ora["A"][0], 5), round(va_ora["A"][1], 5)],
            "T": [round(va_ora["T"][0], 5), round(va_ora["T"][1], 5)],
        }

        # Construct Naive trap: disable hyperbola_comp (u4=0), re-steer chord_steer to preserve alpha*
        naive_u = dict(oracle_u, hyperbola_comp=0.0)
        st_nai0 = _conic_state(scene, naive_u)
        if not st_nai0["valid_geom"]:
            continue
        alpha_star = va_ora["state"]["alpha"]
        base_alpha_nai = 0.5 * math.pi + s_star * math.acos(st_nai0["h"] / st_nai0["c"])
        d_ang = _wrap_angle_diff(alpha_star, base_alpha_nai)
        if abs(d_ang) > 1.2:
            continue
        u5_naive = math.tan(d_ang) / hidden["g5"]
        if not (-0.96 <= u5_naive <= 0.96):
            continue
        naive_u["chord_steer"] = round(u5_naive, 5)

        scene["oracle_submission"] = {"controls": oracle_u}
        scene["naive_submission"] = {"controls": naive_u}

        v_ora = verify_cfx(scene, scene["oracle_submission"])
        v_def = verify_cfx(scene, {"controls": default_u})
        v_nai = verify_cfx(scene, scene["naive_submission"])
        if not (v_ora["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"] and v_nai["collateral_damage"]):
            continue
        # Verify default misses S1 cleanly and naive misses S2 cleanly
        va_def = _eval_va(scene, default_u)
        va_nai = _eval_va(scene, naive_u)
        if max(va_def["dA"] / r_A, va_def["dT"] / r_T) < 2.2:
            continue
        if max(va_nai["radial_err"] / r_slot, va_nai["omega_err_deg"] / ang_tol) < 2.0:
            continue
        # Flipping either discrete switch at oracle must break S4
        if verify_cfx(scene, {"controls": dict(oracle_u, asymptote_branch=-s_star)})["s4_pass"]:
            continue
        if verify_cfx(scene, {"controls": dict(oracle_u, directrix_mode=1 - m_star)})["s4_pass"]:
            continue
        return scene


_INK = "#162C43"
_SLATE = "#4A6075"
_HYP = "#2E6FB3"
_CHORD = "#C82D32"
_DIR = "#7C5DA6"
_GREEN_DARK = "#087452"
_GREEN_FILL = "#37B884"
_BLUE_DARK = "#175CA8"
_BLUE_FILL = "#4E9CE6"


def _style_ax(ax) -> None:
    ax.set_facecolor("#FCFDFE")
    ax.set_axisbelow(True)
    ax.grid(color="#E1E8EF", linewidth=0.75)
    ax.tick_params(colors=_SLATE, labelsize=8.5, length=3)
    for sp in ax.spines.values():
        sp.set_color("#9EB0C0")
        sp.set_linewidth(0.85)


def render_cfx_scene(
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
    st = va["state"]
    Q = scene["protected"]["Q"]
    omega_ref = scene["protected"]["omega"]
    A_tgt = scene["target"]["A"]
    T_tgt = scene["target"]["T"]

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.4, 7.6), dpi=100, facecolor="white")
        fig.text(0.045, 0.946, "Confocal Crosslock  —  Ellipse Focal Chord & Protected Hyperbola",
                 color=_INK, fontsize=17.5, weight="bold", va="center")
        fig.text(0.955, 0.946, scene["task_id"], color=_SLATE, fontsize=11.5,
                 weight="bold", ha="right", va="center")

        handles = [
            mlines.Line2D([], [], color=_INK, lw=2.2, label="Confocal ellipse E"),
            mlines.Line2D([], [], color=_HYP, lw=2.1, label="Confocal hyperbola H"),
            mlines.Line2D([], [], color=_CHORD, lw=2.1, label="Focal chord & tangents"),
            mpatches.Patch(facecolor=_GREEN_FILL, alpha=0.40, edgecolor=_GREEN_DARK, label="S1 target disks (A*, T*)"),
            mpatches.Patch(facecolor=_BLUE_FILL, alpha=0.40, edgecolor=_BLUE_DARK, label="S2 protected slots (Q, ω)"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.892),
                   frameon=False, ncol=5, handlelength=2.3, columnspacing=1.5, labelcolor=_INK, fontsize=8.7)

        # Panel 1 (Left, Main World View)
        ax = fig.add_axes([0.055, 0.09, 0.585, 0.745])
        _style_ax(ax)
        ax.set_aspect("equal", adjustable="box")

        # Determine view extent cleanly so A*, T*, Q are always well inside the plot frame
        max_x_need = max(18.0, abs(T_tgt[0]) + scene["r_T"] + 3.0, abs(A_tgt[0]) + scene["r_A"] + 3.0, abs(Q[0]) + 4.0)
        max_y_need = max(15.0, abs(T_tgt[1]) + scene["r_T"] + 3.0, abs(A_tgt[1]) + scene["r_A"] + 3.0, abs(Q[1]) + 4.0)
        lim_x = min(30.0, math.ceil(max(max_x_need, max_y_need / 0.80) / 2.0) * 2.0)
        lim_y = lim_x * 0.80
        lim = lim_x
        ax.set_xlim(-lim_x, lim_x)
        ax.set_ylim(-lim_y, lim_y)
        ax.axhline(0.0, color="#CBD5E1", lw=0.9, zorder=1)
        ax.axvline(0.0, color="#CBD5E1", lw=0.9, zorder=1)

        # S1 Green target disks for A* and T*
        ax.add_patch(mpatches.Circle(A_tgt, scene["r_A"], fc=_GREEN_FILL, alpha=0.38, ec=_GREEN_DARK, lw=1.6, zorder=3))
        ax.add_patch(mpatches.Circle(T_tgt, scene["r_T"], fc=_GREEN_FILL, alpha=0.38, ec=_GREEN_DARK, lw=1.6, zorder=3))
        ax.text(A_tgt[0] + scene["r_A"] + 0.45, A_tgt[1] + 0.45, "A*", color=_GREEN_DARK, fontsize=9, weight="bold", zorder=7, clip_on=True)
        ax.text(T_tgt[0] + scene["r_T"] + 0.45, T_tgt[1] + 0.45, "T*", color=_GREEN_DARK, fontsize=9, weight="bold", zorder=7, clip_on=True)

        # S2 Blue radial slot around Q
        rQ = math.hypot(Q[0], Q[1])
        ux, uy = Q[0] / rQ, Q[1] / rQ
        p_in = ((rQ - scene["r_slot"]) * ux, (rQ - scene["r_slot"]) * uy)
        p_out = ((rQ + scene["r_slot"]) * ux, (rQ + scene["r_slot"]) * uy)
        ax.plot([0.0, p_out[0] * 1.15], [0.0, p_out[1] * 1.15], color="#93C5FD", lw=0.9, ls=":", zorder=2)
        ax.plot([p_in[0], p_out[0]], [p_in[1], p_out[1]], color=_BLUE_FILL, lw=8.0, alpha=0.55, solid_capstyle="butt", zorder=3)
        ax.plot([p_in[0], p_out[0]], [p_in[1], p_out[1]], color=_BLUE_DARK, lw=1.8, zorder=3.5)
        ax.scatter([Q[0]], [Q[1]], c=_BLUE_DARK, s=26, zorder=4)

        # S2 Blue angular slot wedge for upper asymptote
        tol_r = math.radians(scene["ang_tol_deg"])
        R_ring = lim * 0.72
        ang_w = [omega_ref - tol_r, omega_ref + tol_r]
        wedge = [(0.0, 0.0), (R_ring * 1.3 * math.cos(ang_w[0]), R_ring * 1.3 * math.sin(ang_w[0])),
                 (R_ring * 1.3 * math.cos(ang_w[1]), R_ring * 1.3 * math.sin(ang_w[1]))]
        ax.add_patch(mpatches.Polygon(wedge, closed=True, fc=_BLUE_FILL, alpha=0.22, ec=_BLUE_DARK, lw=1.0, zorder=2))
        # Highlight outer blue angular bracket arc
        ts_arc = np.linspace(ang_w[0], ang_w[1], 24)
        ax.plot(R_ring * np.cos(ts_arc), R_ring * np.sin(ts_arc), color=_BLUE_DARK, lw=4.5, zorder=4)

        if va["valid"]:
            c, theta, a, hh, sig_m = st["c"], st["theta"], st["a"], st["h"], st["sig_m"]
            b = math.sqrt(a * a - c * c)
            k = math.sqrt(c * c - hh * hh)
            ca, sa = math.cos(theta), math.sin(theta)

            # Plot Ellipse E
            t_e = np.linspace(0.0, 2.0 * np.pi, 361)
            ex, ey = a * np.cos(t_e), b * np.sin(t_e)
            ax.plot(ex * ca - ey * sa, ex * sa + ey * ca, color=_INK, lw=2.2, zorder=4)

            # Plot Hyperbola H (right & left branches)
            t_h = np.linspace(-2.2, 2.2, 221)
            hx, hy = hh * np.cosh(t_h), k * np.sinh(t_h)
            ax.plot(hx * ca - hy * sa, hx * sa + hy * ca, color=_HYP, lw=2.3, zorder=4)
            ax.plot(-hx * ca - hy * sa, -hx * sa + hy * ca, color=_HYP, lw=1.4, alpha=0.55, zorder=3.5)

            # Plot both asymptotes
            psi = math.acos(hh / c)
            for sgn_a, lw_a, col_a in ((+1.0, 1.8, _BLUE_DARK), (-1.0, 1.1, "#94A3B8")):
                ang_a = theta + sgn_a * psi
                ax.plot([-lim * 1.3 * math.cos(ang_a), lim * 1.3 * math.cos(ang_a)],
                        [-lim * 1.3 * math.sin(ang_a), lim * 1.3 * math.sin(ang_a)],
                        color=col_a, lw=lw_a, ls="--", zorder=3)

            # Active directrix line (x_loc = sig_m * a^2 / c)
            xd = sig_m * a * a / c
            d1 = _rot(xd, -lim * 1.2, theta)
            d2 = _rot(xd, lim * 1.2, theta)
            ax.plot([d1[0], d2[0]], [d1[1], d2[1]], color=_DIR, lw=1.4, ls=":", zorder=3)

            # Foci F+, F-
            Fp = (st["zx"], st["zy"])
            Fm = (-st["zx"], -st["zy"])
            ax.scatter([Fp[0], Fm[0]], [Fp[1], Fm[1]], c=_INK, marker="D", s=44, edgecolors="white", linewidths=1.0, zorder=6)
            ax.text(Fp[0] + 0.4, Fp[1] - 1.0, "F+", fontsize=8.2, weight="bold", color=_INK)
            ax.text(Fm[0] - 1.4, Fm[1] - 1.0, "F-", fontsize=8.2, weight="bold", color=_INK)

            # Focal chord A-B and tangent lines A-T, B-T
            A_w, B_w, T_w = va["A"], va["B"], va["T"]
            ax.plot([B_w[0], A_w[0]], [B_w[1], A_w[1]], color=_CHORD, lw=2.3, zorder=6)
            ax.plot([A_w[0], T_w[0]], [A_w[1], T_w[1]], color=_CHORD, lw=1.5, ls="-.", zorder=5.5)
            ax.plot([B_w[0], T_w[0]], [B_w[1], T_w[1]], color=_CHORD, lw=1.5, ls="-.", zorder=5.5)
            ax.scatter([A_w[0], T_w[0]], [A_w[1], T_w[1]], c=_CHORD, s=64, marker="o",
                       edgecolors="white", linewidths=1.2, zorder=7)
            ax.scatter([B_w[0]], [B_w[1]], c=_CHORD, s=36, zorder=6.5)

        ax.set_xlabel("World X", color=_SLATE, fontsize=9)
        ax.set_ylabel("World Y", color=_SLATE, fontsize=9)
        ax.set_title("World Confocal Plane   (Active directrix: " + ("Right F+ [0]" if st["d_mode"] == 0 else "Left F- [1]") + ")",
                     color=_INK, fontsize=10.8, weight="bold", pad=8)

        # Panel 2a (Top-Right): S1 Zoom on A* and T* (offset reticles)
        ax_zA = fig.add_axes([0.685, 0.56, 0.27, 0.275])
        _style_ax(ax_zA)
        ax_zA.set_aspect("equal", adjustable="box")
        ax_zA.set_title("S1  Target Reticle  (A - A*, T - T*)", color=_GREEN_DARK, fontsize=10, weight="bold", pad=6)
        # Normalized to radius = 1.0 so both A and T fit crisply on one reticle!
        ax_zA.add_patch(mpatches.Circle((0.0, 0.0), 1.0, fc=_GREEN_FILL, alpha=0.35, ec=_GREEN_DARK, lw=1.6, zorder=2))
        ax_zA.axhline(0.0, color=_GREEN_DARK, lw=0.8, ls=":", zorder=2.5)
        ax_zA.axvline(0.0, color=_GREEN_DARK, lw=0.8, ls=":", zorder=2.5)
        if va["valid"]:
            nxA = (va["A"][0] - A_tgt[0]) / scene["r_A"]
            nyA = (va["A"][1] - A_tgt[1]) / scene["r_A"]
            nxT = (va["T"][0] - T_tgt[0]) / scene["r_T"]
            nyT = (va["T"][1] - T_tgt[1]) / scene["r_T"]
            lim_r = max(2.2, min(28.0, max(abs(nxA), abs(nyA), abs(nxT), abs(nyT)) * 1.18 + 0.8))
            cxA, cyA = max(-lim_r * 0.94, min(lim_r * 0.94, nxA)), max(-lim_r * 0.94, min(lim_r * 0.94, nyA))
            cxT, cyT = max(-lim_r * 0.94, min(lim_r * 0.94, nxT)), max(-lim_r * 0.94, min(lim_r * 0.94, nyT))
            ax_zA.scatter([cxA], [cyA], c=_CHORD, marker="o", s=72, edgecolors="white", lw=1.2, zorder=5)
            ax_zA.scatter([cxT], [cyT], c="#8B1E3F", marker="D", s=68, edgecolors="white", lw=1.2, zorder=5)
            ax_zA.annotate("A", (cxA, cyA), xytext=(5, 4), textcoords="offset points", color=_CHORD, fontsize=8.5, weight="bold")
            ax_zA.annotate("T", (cxT, cyT), xytext=(5, -10), textcoords="offset points", color="#8B1E3F", fontsize=8.5, weight="bold")
        else:
            lim_r = 3.0
        ax_zA.set_xlim(-lim_r, lim_r)
        ax_zA.set_ylim(-lim_r, lim_r)
        ax_zA.set_xlabel("ΔX / target radius", color=_SLATE, fontsize=8.2)
        ax_zA.set_ylabel("ΔY / target radius", color=_SLATE, fontsize=8.2)

        # Panel 2b (Bottom-Right): S2 Protected Radial & Angular Slot Gauges
        ax_s2 = fig.add_axes([0.685, 0.13, 0.27, 0.30])
        _style_ax(ax_s2)
        ax_s2.set_title("S2  Protected Hyperbola Slots", color=_BLUE_DARK, fontsize=10, weight="bold", pad=6)
        ax_s2.axvspan(-1.0, 1.0, color=_BLUE_FILL, alpha=0.38, zorder=2)
        ax_s2.axvline(-1.0, color=_BLUE_DARK, lw=1.3, zorder=3)
        ax_s2.axvline(1.0, color=_BLUE_DARK, lw=1.3, zorder=3)
        ax_s2.axvline(0.0, color=_BLUE_DARK, lw=0.8, ls=":", zorder=3)
        ax_s2.set_yticks([1.0, 0.0], labels=["Radial\n(slot Q)", "Asymptote\n(angle ω)"])
        ax_s2.set_ylim(-0.6, 1.6)
        if va["valid"]:
            r_norm = (va["r_hit"] - rQ) / scene["r_slot"] if math.isfinite(va["r_hit"]) else 8.0
            a_norm = math.degrees(_wrap_angle_diff(va["omega_cur"], omega_ref)) / scene["ang_tol_deg"]
            r_cl = max(-8.0, min(8.0, r_norm))
            a_cl = max(-8.0, min(8.0, a_norm))
            lim_s2 = max(3.0, math.ceil(max(abs(r_cl), abs(a_cl)) + 0.8))
            ax_s2.plot([0.0, r_cl], [1.0, 1.0], color=_BLUE_DARK, lw=2.0, alpha=0.65, zorder=4)
            ax_s2.plot([0.0, a_cl], [0.0, 0.0], color=_BLUE_DARK, lw=2.0, alpha=0.65, zorder=4)
            ax_s2.scatter([r_cl, a_cl], [1.0, 0.0], c=_INK, marker="D", s=78, edgecolors="white", lw=1.2, zorder=5)
        else:
            lim_s2 = 4.0
        ax_s2.set_xlim(-lim_s2, lim_s2)
        ax_s2.set_xlabel("Signed offset / slot half-width", color=_SLATE, fontsize=8.3)

        return save_figure(fig, out_path)


def cfx_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    return f"""# TinyLab · `{scene['task_id']}` · Confocal Crosslock

Inspect `/inputs/scene.png`. A confocal ellipse `E` (dark navy) and hyperbola `H` (blue) share foci `F+`, `F-` driven by hidden oblique rails and pulley string take-up. A focal chord (red) passes through the active focus, and the tangents at its two ellipse endpoints intersect at pole `T` on the active directrix.

- **S1 — Repair Target (green):** Place BOTH the forward focal-chord endpoint `A` and the directrix tangent pole `T` inside their respective green target disks (`A*`, `T*`), shown also on the normalized green reticle at top-right.
- **S2 — Protected Subsystem (blue):** Keep the right hyperbola branch passing through the blue radial slot around `Q` AND keep its upper asymptote aligned inside the blue angular slot `ω` (shown also on the bottom-right blue gauge).

## Controls
- `focus_u1` (continuous `[-1.0, 1.0]`, default `0.0`): oblique focus rail 1.
- `focus_u2` (continuous `[-1.0, 1.0]`, default `0.0`): oblique focus rail 2.
- `ellipse_payout` (continuous `[-1.0, 1.0]`, default `0.0`): ellipse string length payout (mechanically feeds back into the hyperbola string).
- `hyperbola_comp` (continuous `[-1.0, 1.0]`, default `0.0`): differential compensation for the hyperbola string.
- `chord_steer` (continuous `[-1.0, 1.0]`, default `0.0`): fine angular steering of the focal chord relative to the reference asymptote.
- `directrix_trim` (continuous `[-1.0, 1.0]`, default `0.0`): secondary directrix/string trim.
- `asymptote_branch` (binary `{{-1, 1}}`, default `1`): selects which hyperbola asymptote anchors the chord angle reference.
- `directrix_mode` (binary `{{0, 1}}`, default `0`): selects active focus/directrix side (`0` = right `F+`, `1` = left `F-`) and reverses trim winding.

**Warning:** Moving the foci and ellipse payout without differential hyperbola compensation shifts `H` and its asymptote out of the blue protected slots (even if you re-steer the chord to hit both green targets).

Use `render_preview` at most **{previews}** times (`max_previews = {previews}`), then `submit` one JSON object `{{"controls": {{...}}}}` with all eight named controls (use integers for `asymptote_branch` and `directrix_mode`).
"""
