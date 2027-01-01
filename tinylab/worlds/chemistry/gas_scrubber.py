"""Family 23 (GAS): Gas-Train Repair & Suck-Back Prevention.

Domain-native steady-flow gas train (Generator -> Washer||Bypass <-> Dryer ->
Collector -> Terminal Absorber) with switchable stage ordering, selectable
scrubbing cartridges, and direct vs. guarded terminal suck-back routes.

Controls (8 total: 5 continuous + 3 categorical/binary):
  - feed_aperture, washer_bypass, wash_immersion, terminal_immersion, terminal_aperture
  - stage_order in {0, 1}, washer_cartridge in {0, 1, 2}, terminal_guard in {0, 1}

Dual Verification:
  - V_A: Exact active-set Kirchhoff hydraulic solve, analytical contactor
         mass-transfer equations, and closed-form shutdown suck-back rise.
  - V_B: Independent monotone nodal-pressure bisection, 64-step RK4 plug-flow
         and transient Poiseuille-suction ODE integration, plus 2D rasterized
         gauge-band containment and crest-overflow connectivity checks.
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

__all__ = ["generate_gas_instance", "render_gas_scene", "verify_gas", "gas_instruction"]

GAS_SCHEMA: List[Dict[str, Any]] = [
    {"name": "feed_aperture", "type": "continuous", "min": 0.25, "max": 1.00, "default": 0.48},
    {"name": "washer_bypass", "type": "continuous", "min": 0.00, "max": 1.00, "default": 0.56},
    {"name": "wash_immersion", "type": "continuous", "min": 0.10, "max": 0.90, "default": 0.28},
    {"name": "terminal_immersion", "type": "continuous", "min": 0.10, "max": 0.90, "default": 0.58},
    {"name": "terminal_aperture", "type": "continuous", "min": 0.25, "max": 1.00, "default": 0.46},
    {"name": "stage_order", "type": "categorical", "choices": [0, 1], "default": 0},
    {"name": "washer_cartridge", "type": "categorical", "choices": [0, 1, 2], "default": 0},
    {"name": "terminal_guard", "type": "binary", "choices": [0, 1], "default": 0},
]

_DIFF_PARAMS = {
    "moderate": {"q_half": 0.070, "acid_lim": 0.155, "moist_lim": 0.155, "crest_pad": 0.015},
    "hard":     {"q_half": 0.052, "acid_lim": 0.130, "moist_lim": 0.130, "crest_pad": 0.012},
    "extreme":  {"q_half": 0.038, "acid_lim": 0.108, "moist_lim": 0.108, "crest_pad": 0.010},
}


def _parse_gas(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid control structure or numeric values", {}


def _effective_wash_first(scene: Dict[str, Any], stage_order: int) -> bool:
    """Visual piping rule: bench_wash_left=True -> straight (0) is Wash->Dry; else crossed (1) is Wash->Dry."""
    wash_left = bool(scene["bench_wash_left"])
    return wash_left if int(stage_order) == 0 else (not wash_left)


def _solve_gas_va(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """V_A: Exact active-set Kirchhoff hydraulic solve + analytical chemistry & shutdown rise."""
    h = scene["hidden"]
    v = float(u["feed_aperture"])
    b = float(u["washer_bypass"])
    d_w = float(u["wash_immersion"])
    d_t = float(u["terminal_immersion"])
    a = float(u["terminal_aperture"])
    order = int(u["stage_order"])
    cart = int(u["washer_cartridge"])
    guard = int(u["terminal_guard"])

    p_star = float(h["P_star"])
    r_s = float(h["R_s"])
    r_v = float(h["r_v"]) / (v ** 4)
    r_w = float(h["r_w_cart"][cart]) + float(h["r_w_tube"])
    r_d = float(h["R_d"]) + (float(h["r_cross"]) if order == 1 else 0.0)
    r_c = float(h["R_c"])
    r_t = float(h["r_route"][guard]) + float(h["r_a"]) / (a ** 4)

    rho_g_w = float(h["rho_g_w"])
    rho_g_t = float(h["rho_g_t"])
    head_w = rho_g_w * d_w
    head_t = rho_g_t * d_t

    r_ser = r_s + r_v + r_d + r_c + r_t
    has_bypass = b > 1e-6
    g_w = 1.0 / r_w
    g_b = (b ** 4) / float(h["r_b"]) if has_bypass else 0.0
    r_b = (1.0 / g_b) if has_bypass else float("inf")

    if p_star <= head_t + 1e-12:
        q_tot = 0.0
        q_w = 0.0
        q_b = 0.0
        dp_wb = 0.0
    else:
        # Active-set regime 1: washer branch open (dp_wb > head_w)
        r_par = 1.0 / (g_w + g_b)
        q_cand = (p_star - head_t - r_par * g_w * head_w) / (r_ser + r_par)
        dp_cand = r_par * (q_cand + g_w * head_w)
        if q_cand > 0.0 and dp_cand > head_w:
            q_tot = q_cand
            dp_wb = dp_cand
            q_w = (dp_wb - head_w) * g_w
            q_b = dp_wb * g_b
        else:
            # Active-set regime 2: washer blocked by hydrostatic head (q_w = 0)
            q_w = 0.0
            if has_bypass:
                q_tot = max(0.0, (p_star - head_t) / (r_ser + r_b))
                q_b = q_tot
                dp_wb = r_b * q_b
            else:
                q_tot = 0.0
                q_b = 0.0
                dp_wb = max(0.0, p_star - head_t)

    p_gen = p_star - r_s * q_tot
    p_train = p_gen - r_v * q_tot  # Manometer pressure downstream of feed valve
    p_term = head_t + r_t * q_tot

    # Analytical contactor mass transfer
    x_a = float(h["x_a_in"])
    x_m = float(h["x_m_in"])
    wash_first = _effective_wash_first(scene, order)

    def apply_washer(xa_in: float, xm_in: float) -> Tuple[float, float]:
        if q_tot <= 1e-12:
            return xa_in, xm_in
        if q_w > 1e-12:
            k_wa = float(h["k_wa_cart"][cart])
            k_wm = float(h["k_wm_cart"][cart])
            xa_w = float(h["x_a_eq_w"]) + (xa_in - float(h["x_a_eq_w"])) * math.exp(-k_wa * d_w / q_w)
            xm_w = float(h["x_m_eq_w"]) + (xm_in - float(h["x_m_eq_w"])) * math.exp(-k_wm * d_w / q_w)
        else:
            xa_w, xm_w = xa_in, xm_in
        return (q_w * xa_w + q_b * xa_in) / q_tot, (q_w * xm_w + q_b * xm_in) / q_tot

    def apply_dryer(xa_in: float, xm_in: float) -> Tuple[float, float]:
        if q_tot <= 1e-12:
            return xa_in, xm_in
        xa_d = xa_in * math.exp(-float(h["k_da"]) / q_tot)
        xm_d = float(h["x_m_eq_d"]) + (xm_in - float(h["x_m_eq_d"])) * math.exp(-float(h["k_dm"]) / q_tot)
        return xa_d, xm_d

    if wash_first:
        x_a, x_m = apply_washer(x_a, x_m)
        x_a, x_m = apply_dryer(x_a, x_m)
    else:
        x_a, x_m = apply_dryer(x_a, x_m)
        x_a, x_m = apply_washer(x_a, x_m)

    # Terminal tail-gas escape
    escape = (q_tot * math.exp(-float(h["k_t"]) * d_t / q_tot)) if q_tot > 1e-12 else 0.0

    # Shutdown suck-back reverse liquid rise
    dp_suck = float(h["dp_suck"])
    tau = float(h["tau_suck"])
    area_r = float(h["area_rl"][guard])  # A * r_l for route g
    h_max_suck = dp_suck / rho_g_t
    rate_suck = (rho_g_t * tau * (a ** 4)) / area_r
    h_rev = h_max_suck * (1.0 - math.exp(-rate_suck))
    crest = float(scene["crest_heights"][guard])

    return {
        "Q": q_tot,
        "q_w": q_w,
        "q_b": q_b,
        "p_gen": p_gen,
        "p_train": p_train,
        "p_term": p_term,
        "dp_wb": dp_wb,
        "x_a": x_a,
        "x_m": x_m,
        "escape": escape,
        "h_rev": h_rev,
        "crest": crest,
        "wash_first": wash_first,
        "guard": guard,
        "cart": cart,
    }


def _solve_and_raster_vb(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """V_B: Independent nodal-pressure bisection + 64-step RK4 ODE integration + 2D raster mask verification."""
    h = scene["hidden"]
    v = float(u["feed_aperture"])
    b = float(u["washer_bypass"])
    d_w = float(u["wash_immersion"])
    d_t = float(u["terminal_immersion"])
    a = float(u["terminal_aperture"])
    order = int(u["stage_order"])
    cart = int(u["washer_cartridge"])
    guard = int(u["terminal_guard"])

    p_star = float(h["P_star"])
    r_s = float(h["R_s"])
    r_v = float(h["r_v"]) / (v ** 4)
    r_w = float(h["r_w_cart"][cart]) + float(h["r_w_tube"])
    r_d = float(h["R_d"]) + (float(h["r_cross"]) if order == 1 else 0.0)
    r_c = float(h["R_c"])
    r_t = float(h["r_route"][guard]) + float(h["r_a"]) / (a ** 4)
    head_w = float(h["rho_g_w"]) * d_w
    head_t = float(h["rho_g_t"]) * d_t
    r_b = (float(h["r_b"]) / (b ** 4)) if b > 1e-6 else float("inf")

    # 1. Independent Kirchhoff pressure-node bisection on p_train in [0, p_star]
    def flow_supply(pt: float) -> float:
        return max(0.0, (p_star - pt) / (r_s + r_v))

    def flow_demand(pt: float) -> Tuple[float, float, float]:
        # Given p_train, find p_post_wb in [0, pt] where q_wb(pt - p_post) == q_down(p_post)
        if pt <= head_t:
            return 0.0, 0.0, 0.0
        lo_p, hi_p = head_t, pt
        for _ in range(52):
            mid = 0.5 * (lo_p + hi_p)
            dp_m = pt - mid
            qw_m = max(0.0, dp_m - head_w) / r_w
            qb_m = (dp_m / r_b) if b > 1e-6 else 0.0
            q_down = max(0.0, mid - head_t) / (r_d + r_c + r_t)
            if (qw_m + qb_m) > q_down:
                lo_p = mid
            else:
                hi_p = mid
        p_post = 0.5 * (lo_p + hi_p)
        dp_m = pt - p_post
        qw_m = max(0.0, dp_m - head_w) / r_w
        qb_m = (dp_m / r_b) if b > 1e-6 else 0.0
        return qw_m + qb_m, qw_m, qb_m

    lo_t, hi_t = 0.0, p_star
    for _ in range(56):
        mid_t = 0.5 * (lo_t + hi_t)
        q_dem, _, _ = flow_demand(mid_t)
        if q_dem < flow_supply(mid_t):
            lo_t = mid_t
        else:
            hi_t = mid_t
    p_train_b = 0.5 * (lo_t + hi_t)
    q_b_tot, q_w_b, q_b_b = flow_demand(p_train_b)
    q_sup_b = flow_supply(p_train_b)
    kcl_err = abs(q_b_tot - q_sup_b)

    # 2. Independent 64-step RK4 plug-flow chemistry & shutdown liquid rise ODE
    def rk4_relax(x0: float, x_eq: float, rate: float, steps: int = 64) -> float:
        # Integrates dx/dz = -rate * (x - x_eq) over z in [0, 1]
        if rate > 40.0:
            return x_eq
        dz = 1.0 / steps
        x = x0
        for _ in range(steps):
            k1 = -rate * (x - x_eq)
            k2 = -rate * (x + 0.5 * dz * k1 - x_eq)
            k3 = -rate * (x + 0.5 * dz * k2 - x_eq)
            k4 = -rate * (x + dz * k3 - x_eq)
            x += (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x

    xa = float(h["x_a_in"])
    xm = float(h["x_m_in"])
    wash_first = _effective_wash_first(scene, order)

    def step_wash(xa0: float, xm0: float) -> Tuple[float, float]:
        if q_b_tot <= 1e-12:
            return xa0, xm0
        if q_w_b > 1e-12:
            xa_w = rk4_relax(xa0, float(h["x_a_eq_w"]), float(h["k_wa_cart"][cart]) * d_w / q_w_b)
            xm_w = rk4_relax(xm0, float(h["x_m_eq_w"]), float(h["k_wm_cart"][cart]) * d_w / q_w_b)
        else:
            xa_w, xm_w = xa0, xm0
        return (q_w_b * xa_w + q_b_b * xa0) / q_b_tot, (q_w_b * xm_w + q_b_b * xm0) / q_b_tot

    def step_dry(xa0: float, xm0: float) -> Tuple[float, float]:
        if q_b_tot <= 1e-12:
            return xa0, xm0
        xa_d = rk4_relax(xa0, 0.0, float(h["k_da"]) / q_b_tot)
        xm_d = rk4_relax(xm0, float(h["x_m_eq_d"]), float(h["k_dm"]) / q_b_tot)
        return xa_d, xm_d

    if wash_first:
        xa, xm = step_wash(xa, xm)
        xa, xm = step_dry(xa, xm)
    else:
        xa, xm = step_dry(xa, xm)
        xa, xm = step_wash(xa, xm)

    esc_b = q_b_tot * rk4_relax(1.0, 0.0, float(h["k_t"]) * d_t / q_b_tot) if q_b_tot > 1e-12 else 0.0

    # RK4 integration of shutdown Poiseuille reverse rise: dh/dt = (dp_suck - rho*g*h) * a^4 / area_r
    dp_suck = float(h["dp_suck"])
    rho_g_t = float(h["rho_g_t"])
    tau = float(h["tau_suck"])
    area_r = float(h["area_rl"][guard])
    dt = tau / 64.0
    h_col = 0.0
    for _ in range(64):
        def dhdt(hv: float) -> float:
            return (dp_suck - rho_g_t * hv) * (a ** 4) / area_r
        k1 = dhdt(h_col)
        k2 = dhdt(h_col + 0.5 * dt * k1)
        k3 = dhdt(h_col + 0.5 * dt * k2)
        k4 = dhdt(h_col + dt * k3)
        h_col += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # 3. Independent 2D raster gauge-mask containment & shutdown crest flood-fill check
    t = scene["targets"]
    crest_h = float(scene["crest_heights"][guard])

    # Rasterize 1D/2D gauge masks on fine 400-pixel resolution
    def in_band_mask(val: float, lo: float, hi: float, vmin: float, vmax: float, n_px: int = 400) -> bool:
        if val < vmin or val > vmax:
            return False
        xs = np.linspace(vmin, vmax, n_px)
        band_mask = (xs >= lo) & (xs <= hi)
        px = int(round((val - vmin) / (vmax - vmin) * (n_px - 1)))
        px = max(0, min(n_px - 1, px))
        return bool(band_mask[px])

    flow_ok = in_band_mask(q_b_tot, t["Q_min"], t["Q_max"], 0.0, 2.6)
    acid_ok = in_band_mask(xa, 0.0, t["x_a_max"], 0.0, 1.0)
    moist_ok = in_band_mask(xm, 0.0, t["x_m_max"], 0.0, 1.0)
    press_ok = in_band_mask(p_train_b, 0.0, t["p_max"], 0.0, 26.0)
    esc_ok = in_band_mask(esc_b, 0.0, t["E_max"], 0.0, 0.80)

    # Rasterize 2D inverted-U shutdown tube + crest barrier (120 x 160 grid, y in [0, 1.05] m)
    H_grid, W_grid = 160, 120
    yy = np.linspace(0.0, 1.05, H_grid)[:, None]
    xx = np.linspace(0.0, 1.0, W_grid)[None, :]
    # Rising leg (x in [0.22, 0.34]), crest arch at y = crest_h, collector trap (x in [0.66, 0.78])
    rising_leg = (xx >= 0.22) & (xx <= 0.34) & (yy <= crest_h)
    crest_bridge = (xx >= 0.22) & (xx <= 0.78) & (yy >= crest_h - 0.012) & (yy <= crest_h + 0.015)
    liquid_mask = rising_leg & (yy <= h_col)
    if h_col >= crest_h:
        liquid_mask = liquid_mask | crest_bridge
    # Verify liquid mask does NOT intersect the crest bridge (no suck-back contamination!)
    crest_overflow = bool(np.any(liquid_mask & crest_bridge))
    suck_ok = (not crest_overflow) and (h_col < crest_h)

    vb_pass = (kcl_err < 1e-5) and flow_ok and acid_ok and moist_ok and press_ok and esc_ok and suck_ok
    return vb_pass, {
        "vb_Q": round(q_b_tot, 5),
        "vb_p_train": round(p_train_b, 5),
        "vb_x_a": round(xa, 5),
        "vb_x_m": round(xm, 5),
        "vb_escape": round(esc_b, 5),
        "vb_h_rev": round(h_col, 5),
        "vb_kcl_err": round(kcl_err, 8),
        "vb_crest_overflow": crest_overflow,
        "vb_checks": {
            "flow": flow_ok, "acid": acid_ok, "moist": moist_ok,
            "press": press_ok, "escape": esc_ok, "suck": suck_ok,
        },
    }


def verify_gas(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse_gas(scene, submission)
    if not ok:
        return make_verdict(
            s0_valid=False, s1_local_fix=False, s2_preservation=False,
            s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
            details={"parse_error": msg},
        )
    sim = _solve_gas_va(scene, u)
    t = scene["targets"]
    s1_flow = (float(t["Q_min"]) <= sim["Q"] <= float(t["Q_max"]))
    s1_acid = (sim["x_a"] <= float(t["x_a_max"]))
    s1_moist = (sim["x_m"] <= float(t["x_m_max"]))
    s1 = bool(s1_flow and s1_acid and s1_moist)

    s2_press = (sim["p_train"] <= float(t["p_max"]))
    s2_esc = (sim["escape"] <= float(t["E_max"]))
    s2_suck = (sim["h_rev"] < sim["crest"])
    s2 = bool(s2_press and s2_esc and s2_suck)

    va_pass = s1 and s2
    vb_pass, vb_info = _solve_and_raster_vb(scene, u)
    fidelity = (
        abs(sim["Q"] - vb_info["vb_Q"]) < 2e-4
        and abs(sim["h_rev"] - vb_info["vb_h_rev"]) < 2e-4
        and (va_pass == vb_pass)
    )
    details = {
        "Q": round(sim["Q"], 5),
        "x_a": round(sim["x_a"], 5),
        "x_m": round(sim["x_m"], 5),
        "p_train": round(sim["p_train"], 5),
        "escape": round(sim["escape"], 5),
        "h_rev": round(sim["h_rev"], 5),
        "crest": round(sim["crest"], 5),
        "s1_parts": {"flow": s1_flow, "acid": s1_acid, "moist": s1_moist},
        "s2_parts": {"press": s2_press, "escape": s2_esc, "suck": s2_suck},
        **vb_info,
    }
    return make_verdict(
        s0_valid=True,
        s1_local_fix=s1,
        s2_preservation=s2,
        s3_visual_fidelity=fidelity,
        verifier_a_pass=va_pass,
        verifier_b_pass=vb_pass,
        details=details,
    )


def generate_gas_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    seed = stable_seed("GAS", idx, salt=f"visrepair_v5_{difficulty}")
    dp = _DIFF_PARAMS[difficulty]
    u_def = default_controls_from_schema(GAS_SCHEMA)

    # Balanced discrete targets across seeds (zero parity leak via seeded RNG)
    top_rng = random.Random(seed ^ 0x5A3C9E1B)
    bench_wash_left = bool(top_rng.randrange(2) == 0)
    want_guard = int(top_rng.randrange(2))
    want_cart = int(top_rng.randrange(3))
    want_order = 0 if bench_wash_left else 1

    for attempt in range(800):
        rng = random.Random(seed + attempt * 7919)

        # Assign distinct physical profiles to the 3 cartridges:
        # want_cart: good acid scrubbing & low packing resistance
        # weak_cart: poor acid scrubbing, low resistance
        # choke_cart: high packing resistance (forces bypass or spikes manometer pressure)
        other_carts = [c for c in (0, 1, 2) if c != want_cart]
        rng.shuffle(other_carts)
        weak_cart, choke_cart = other_carts[0], other_carts[1]

        r_w_cart = [0.0, 0.0, 0.0]
        k_wa_cart = [0.0, 0.0, 0.0]
        k_wm_cart = [0.0, 0.0, 0.0]

        r_w_cart[want_cart] = rng.uniform(0.55, 0.85)
        k_wa_cart[want_cart] = rng.uniform(6.4, 8.2)
        k_wm_cart[want_cart] = rng.uniform(4.8, 6.2)

        r_w_cart[weak_cart] = rng.uniform(0.45, 0.78)
        k_wa_cart[weak_cart] = rng.uniform(0.95, 1.55)
        k_wm_cart[weak_cart] = rng.uniform(4.6, 6.0)

        r_w_cart[choke_cart] = rng.uniform(5.2, 7.2)
        k_wa_cart[choke_cart] = rng.uniform(5.4, 7.0)
        k_wm_cart[choke_cart] = rng.uniform(4.6, 6.0)

        # Hidden hydraulic & chemical parameters
        p_star = rng.uniform(19.5, 23.0)
        r_s = rng.uniform(1.8, 2.7)
        r_v = rng.uniform(0.18, 0.27)
        r_w_tube = rng.uniform(0.28, 0.45)
        r_b = rng.uniform(0.42, 0.65)
        r_d = rng.uniform(0.95, 1.40)
        r_cross = rng.uniform(0.18, 0.34)
        r_c = rng.uniform(0.28, 0.45)
        r_a = rng.uniform(0.15, 0.23)
        r_route_0 = rng.uniform(0.35, 0.58)
        r_route_1 = rng.uniform(1.95, 2.75)

        rho_g_w = rng.uniform(9.5, 10.8)
        rho_g_t = rng.uniform(9.6, 11.2)
        k_dm = rng.uniform(3.9, 5.0)
        k_da = rng.uniform(0.02, 0.05)
        k_t = rng.uniform(5.8, 7.2)

        dp_suck = rho_g_t * rng.uniform(0.84, 0.98)
        tau_suck = rng.uniform(4.0, 5.5)

        if want_guard == 0:
            # Direct route survives with modest terminal_aperture; guarded route adds too much backpressure
            u_star = {
                "feed_aperture": round(rng.uniform(0.80, 0.95), 4),
                "washer_bypass": round(rng.uniform(0.16, 0.32), 4),
                "wash_immersion": round(rng.uniform(0.48, 0.66), 4),
                "terminal_immersion": round(rng.uniform(0.50, 0.68), 4),
                "terminal_aperture": round(rng.uniform(0.47, 0.55), 4),
                "stage_order": want_order,
                "washer_cartridge": want_cart,
                "terminal_guard": 0,
            }
            area_rl_0 = rho_g_t * tau_suck / rng.uniform(6.4, 8.2)
            area_rl_1 = rho_g_t * tau_suck / rng.uniform(4.8, 6.2)
        else:
            # Guarded route needed: direct crest is too low for required terminal aperture
            u_star = {
                "feed_aperture": round(rng.uniform(0.82, 0.96), 4),
                "washer_bypass": round(rng.uniform(0.16, 0.32), 4),
                "wash_immersion": round(rng.uniform(0.46, 0.64), 4),
                "terminal_immersion": round(rng.uniform(0.48, 0.66), 4),
                "terminal_aperture": round(rng.uniform(0.66, 0.78), 4),
                "stage_order": want_order,
                "washer_cartridge": want_cart,
                "terminal_guard": 1,
            }
            area_rl_0 = rho_g_t * tau_suck / rng.uniform(6.8, 8.8)
            area_rl_1 = rho_g_t * tau_suck / rng.uniform(4.2, 5.6)

        hidden = {
            "P_star": p_star, "R_s": r_s, "r_v": r_v, "r_w_tube": r_w_tube,
            "r_w_cart": r_w_cart, "r_b": r_b, "R_d": r_d, "r_cross": r_cross,
            "R_c": r_c, "r_a": r_a, "r_route": [r_route_0, r_route_1],
            "rho_g_w": rho_g_w, "rho_g_t": rho_g_t,
            "k_wa_cart": k_wa_cart, "k_wm_cart": k_wm_cart,
            "x_a_in": rng.uniform(0.82, 0.94), "x_m_in": rng.uniform(0.68, 0.84),
            "x_a_eq_w": 0.015, "x_m_eq_w": 0.94, "x_m_eq_d": 0.015,
            "k_dm": k_dm, "k_da": k_da, "k_t": k_t,
            "dp_suck": dp_suck, "tau_suck": tau_suck,
            "area_rl": [area_rl_0, area_rl_1],
        }

        scene: Dict[str, Any] = {
            "task_id": f"GAS_{idx:03d}",
            "family": "GAS",
            "discipline": "C",
            "split_role": "Primary",
            "difficulty": difficulty,
            "version": "5.0.0",
            "provenance": "MUSE:C05",
            "max_previews": max_previews,
            "bench_wash_left": bench_wash_left,
            "control_schema": GAS_SCHEMA,
            "crest_heights": [0.44, 0.76],
            "targets": {},
            "hidden": hidden,
        }

        sim_star = _solve_gas_va(scene, u_star)
        sim_def = _solve_gas_va(scene, u_def)

        # Require physically crisp flow separation & good purification at oracle
        if not (1.15 <= sim_star["Q"] <= 1.85):
            continue
        if sim_def["Q"] > sim_star["Q"] - 0.28:
            continue
        if sim_star["x_a"] > dp["acid_lim"] * 0.72 or sim_star["x_m"] > dp["moist_lim"] * 0.72:
            continue
        if sim_star["q_w"] < 0.75 * sim_star["Q"]:
            continue

        # Calibrate protective crests so default is safe on direct route, oracle is safe on want_guard,
        # and opening terminal_aperture on direct route floods over crest_0!
        h_def_0 = sim_def["h_rev"]
        h_star = sim_star["h_rev"]
        if want_guard == 0:
            crest_0 = round(max(h_def_0, h_star) + 0.085, 3)
            crest_1 = round(crest_0 + 0.28, 3)
            if not (0.36 <= crest_0 <= 0.56 and crest_1 <= 0.92):
                continue
        else:
            # Check h_rev if oracle used direct route (guard=0): must exceed crest_0!
            u_star_g0 = dict(u_star, terminal_guard=0)
            h_star_g0 = _solve_gas_va(scene, u_star_g0)["h_rev"]
            if h_star_g0 < h_def_0 + 0.16:
                continue
            crest_0 = round(0.5 * (h_def_0 + min(h_star_g0, h_def_0 + 0.22)), 3)
            crest_1 = round(max(crest_0 + 0.24, h_star + 0.085), 3)
            if not (0.34 <= crest_0 <= 0.55 and crest_1 <= 0.94 and h_star_g0 > crest_0 + 0.04):
                continue

        scene["crest_heights"] = [crest_0, crest_1]

        # Calibrate p_max and E_max with clean margins above both default and oracle
        # When want_guard == 0, ensure flipping to guard=1 exceeds p_max OR drops Q out of band
        p_base = max(sim_star["p_train"], sim_def["p_train"])
        p_max = round(p_base + rng.uniform(0.95, 1.45), 3)
        if p_max > 23.5:
            continue

        e_base = max(sim_star["escape"], sim_def["escape"])
        e_max = round(max(e_base + 0.032, e_base * 1.32), 4)
        if e_max > 0.42:
            continue

        q_half = dp["q_half"]
        q_center = round(sim_star["Q"], 4)
        scene["targets"] = {
            "Q_min": round(q_center - q_half, 4),
            "Q_max": round(q_center + q_half, 4),
            "x_a_max": dp["acid_lim"],
            "x_m_max": dp["moist_lim"],
            "p_max": p_max,
            "E_max": e_max,
        }

        # Build authentic collateral-damage naive submission:
        # Use correct purification (order, cart, bypass, wash_immersion) on direct route (guard=0),
        # keep feed_aperture near default (or slightly raised), and crank terminal_aperture to hit target Q!
        u_naive = None
        for v_try in (u_def["feed_aperture"], 0.56, 0.62, 0.68):
            lo_a, hi_a = 0.58, 1.00
            cand_hi = dict(u_star, feed_aperture=v_try, terminal_guard=0, terminal_aperture=hi_a)
            cand_lo = dict(u_star, feed_aperture=v_try, terminal_guard=0, terminal_aperture=lo_a)
            q_lo = _solve_gas_va(scene, cand_lo)["Q"]
            q_hi = _solve_gas_va(scene, cand_hi)["Q"]
            if q_lo <= q_center <= q_hi:
                for _ in range(30):
                    mid_a = 0.5 * (lo_a + hi_a)
                    qm = _solve_gas_va(scene, dict(cand_lo, terminal_aperture=mid_a))["Q"]
                    if qm < q_center:
                        lo_a = mid_a
                    else:
                        hi_a = mid_a
                cand = dict(cand_lo, terminal_aperture=round(0.5 * (lo_a + hi_a), 4))
                vn = verify_gas(scene, {"controls": cand})
                if vn["s1_local_fix"] and not vn["s2_preservation"] and vn["collateral_damage"]:
                    u_naive = cand
                    break
        if u_naive is None:
            continue

        # Gate 1: Oracle passes V_A and V_B
        v_star = verify_gas(scene, {"controls": u_star})
        if not (v_star["s4_pass"] and v_star["verifier_agree"]):
            continue

        # Gate 2: Default preserves S2 and fails S1
        v_def = verify_gas(scene, {"controls": u_def})
        if not (v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        # Gate 3: Every discrete switch MUST matter at oracle
        alts = [
            dict(u_star, stage_order=1 - want_order),
            dict(u_star, terminal_guard=1 - want_guard),
            dict(u_star, washer_cartridge=weak_cart),
            dict(u_star, washer_cartridge=choke_cart),
        ]
        if any(verify_gas(scene, {"controls": alt})["s4_pass"] for alt in alts):
            continue

        # Gate 4: Interior robustness (+/- 0.008 on all continuous controls)
        robust = True
        for spec in GAS_SCHEMA:
            if spec["type"] != "continuous":
                continue
            cname = spec["name"]
            lo_b, hi_b = float(spec["min"]), float(spec["max"])
            for delta in (-0.008, 0.008):
                up = dict(u_star)
                up[cname] = max(lo_b, min(hi_b, up[cname] + delta))
                if not verify_gas(scene, {"controls": up})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        scene["naive_submission"] = {"controls": u_naive}
        return scene

    raise RuntimeError(f"Failed to generate valid GAS instance for idx={idx}, difficulty={difficulty}")


# ---------------------------------------------------------------------------
# Publication-grade multi-panel Matplotlib Agg renderer (ZERO numeric scores!)
# ---------------------------------------------------------------------------
_INK = "#14273D"
_SLATE = "#475F75"
_GREEN_DARK = "#087452"
_GREEN_FILL = "#34B882"
_GREEN_PALE = "#D1F5E5"
_BLUE_DARK = "#175CA8"
_BLUE_FILL = "#4E9AE6"
_BLUE_PALE = "#D7EBFF"
_AMBER = "#D97706"
_CRIMSON = "#DC2626"
_GLASS_BG = "#F5FAFF"
_GLASS_EDGE = "#355C7D"
_CART_COLORS = ("#3B82F6", "#10B981", "#8B5CF6")
_CART_NAMES = ("A", "B", "C")


def _draw_valve(ax, cx: float, cy: float, opening: float, label: str, vertical: bool = False) -> None:
    s = 1.65
    if not vertical:
        pts = [(cx - s, cy - s * 0.72), (cx - s, cy + s * 0.72), (cx + s, cy - s * 0.72), (cx + s, cy + s * 0.72)]
    else:
        pts = [(cx - s * 0.72, cy - s), (cx + s * 0.72, cy - s), (cx - s * 0.72, cy + s), (cx + s * 0.72, cy + s)]
    poly = mpatches.Polygon(pts, closed=True, facecolor="#FFF7ED", edgecolor=_INK, lw=1.35, zorder=7)
    ax.add_patch(poly)
    # Visual aperture indicator bar inside stem
    frac = max(0.0, min(1.0, opening))
    ax.plot([cx, cx], [cy, cy + 2.5], color=_INK, lw=1.3, zorder=6)
    ax.add_patch(mpatches.Rectangle((cx - 1.5, cy + 2.5), 3.0, 0.85, facecolor="#E2E8F0", edgecolor=_SLATE, lw=0.8, zorder=7))
    ax.add_patch(mpatches.Rectangle((cx - 1.5, cy + 2.5), 3.0 * frac, 0.85, facecolor=_AMBER, edgecolor="none", zorder=8))
    ax.text(cx, cy + 4.3, label, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=_INK, zorder=9)


def _draw_apparatus_panel(ax, scene: Dict[str, Any], u: Dict[str, Any], sim: Dict[str, Any]) -> None:
    ax.set_facecolor("#FBFDFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#B0C4D8")
        sp.set_linewidth(1.0)
    ax.set_title("Operating Gas-Train Schematic  (Flow, Scrubbing, Drying & Exhaust)",
                 color=_INK, fontsize=11.5, fontweight="bold", pad=8)

    wash_left = bool(scene["bench_wash_left"])
    order = int(u["stage_order"])
    cart = int(u["washer_cartridge"])
    guard = int(u["terminal_guard"])
    d_w = float(u["wash_immersion"])
    d_t = float(u["terminal_immersion"])
    t = scene["targets"]

    # Bench table line
    ax.plot([2, 98], [6.5, 6.5], color="#94A3B8", lw=2.2, zorder=1)

    # 1. Generator flask (x=5..16, y=7..28)
    gen_body = mpatches.FancyBboxPatch((5.0, 7.0), 11.0, 17.5, boxstyle="round,pad=0.3,rounding_size=2.6",
                                       facecolor=_GLASS_BG, edgecolor=_GLASS_EDGE, lw=1.8, zorder=3)
    ax.add_patch(gen_body)
    ax.add_patch(mpatches.Rectangle((5.4, 7.4), 10.2, 8.2, facecolor="#BAE6FD", alpha=0.65, edgecolor="none", zorder=2))
    # Generator bubbles
    for bx, by in ((7.6, 10.2), (9.8, 12.6), (12.2, 9.8), (13.4, 13.8), (10.5, 16.5)):
        ax.add_patch(mpatches.Circle((bx, by), 0.52, facecolor="white", edgecolor="#0284C7", lw=0.7, zorder=4))
    ax.add_patch(mpatches.Rectangle((9.1, 24.5), 2.8, 6.2, facecolor=_GLASS_BG, edgecolor=_GLASS_EDGE, lw=1.5, zorder=3))
    ax.text(10.5, 3.3, "Generator", ha="center", va="center", fontsize=8.5, fontweight="bold", color=_INK)

    # Pipe from Generator -> Feed valve -> Manometer T-junction
    ax.plot([10.5, 10.5, 25.5], [30.7, 37.0, 37.0], color=_GLASS_EDGE, lw=2.4, zorder=4)
    _draw_valve(ax, 17.5, 37.0, float(u["feed_aperture"]), "v (feed)")

    # 2. Manometer U-tube tapped at x=23.5 (Blue seal limit!)
    ax.plot([23.5, 23.5, 23.5], [37.0, 29.0, 11.5], color=_GLASS_EDGE, lw=1.7, zorder=4)
    ax.add_patch(mpatches.Arc((25.0, 11.5), 3.0, 3.0, theta1=180, theta2=360, color=_GLASS_EDGE, lw=1.7, zorder=4))
    ax.plot([26.5, 26.5], [11.5, 31.0], color=_GLASS_EDGE, lw=1.7, zorder=4)
    p_frac = max(0.0, min(1.0, sim["p_train"] / 25.0))
    pmax_frac = max(0.0, min(1.0, float(t["p_max"]) / 25.0))
    y_m_lo, y_m_hi = 11.8, 30.2
    y_p = y_m_lo + p_frac * (y_m_hi - y_m_lo)
    y_plim = y_m_lo + pmax_frac * (y_m_hi - y_m_lo)
    ax.add_patch(mpatches.Rectangle((25.8, y_m_lo), 1.4, y_plim - y_m_lo, facecolor=_BLUE_PALE, edgecolor="none", zorder=2))
    ax.plot([26.5, 26.5], [y_m_lo, y_p], color=_BLUE_FILL, lw=4.2, solid_capstyle="butt", zorder=5)
    ax.plot([24.6, 28.4], [y_plim, y_plim], color=_BLUE_DARK, lw=1.5, ls="--", zorder=6)
    ax.text(25.0, 3.3, "Manometer", ha="center", va="center", fontsize=8.0, fontweight="bold", color=_BLUE_DARK)

    # Stage slots: Slot 1 at x=32..46, Slot 2 at x=51..63
    wash_x = 32.5 if wash_left else 51.0
    dry_x = 52.0 if wash_left else 33.5

    # 3. Washer Bottle + Parallel Bypass
    w_box = mpatches.FancyBboxPatch((wash_x, 7.0), 12.5, 20.0, boxstyle="round,pad=0.3,rounding_size=1.8",
                                    facecolor=_GLASS_BG, edgecolor=_GLASS_EDGE, lw=1.8, zorder=3)
    ax.add_patch(w_box)
    liq_top = 20.5
    cart_col = _CART_COLORS[cart]
    ax.add_patch(mpatches.Rectangle((wash_x + 0.4, 7.4), 11.7, liq_top - 7.4, facecolor=cart_col, alpha=0.22, zorder=2))
    ax.plot([wash_x + 0.4, wash_x + 12.1], [liq_top, liq_top], color=cart_col, lw=1.4, zorder=4)
    # Dip tube to depth d_w
    dip_y = liq_top - d_w * 11.2
    ax.plot([wash_x + 3.4, wash_x + 3.4], [29.8, dip_y], color=_INK, lw=2.0, zorder=5)
    ax.plot([wash_x + 9.2, wash_x + 9.2], [29.8, 23.2], color=_INK, lw=2.0, zorder=5)
    # Bubbles proportional to q_w
    n_bub = int(min(9, max(0, round(sim["q_w"] * 5.5))))
    for bi in range(n_bub):
        by = dip_y + (bi + 0.7) / (n_bub + 0.6) * (liq_top - dip_y - 0.5)
        bx = wash_x + 3.4 + (0.9 if bi % 2 == 0 else -0.7)
        ax.add_patch(mpatches.Circle((bx, by), 0.48, facecolor="white", edgecolor=cart_col, lw=0.85, zorder=6))
    # Cartridge badge
    ax.add_patch(mpatches.FancyBboxPatch((wash_x + 6.5, 9.0), 4.8, 4.4, boxstyle="round,pad=0.15,rounding_size=0.8",
                                         facecolor=cart_col, edgecolor="white", lw=1.0, zorder=6))
    ax.text(wash_x + 8.9, 11.2, _CART_NAMES[cart], ha="center", va="center", color="white",
            fontsize=9.0, fontweight="bold", zorder=7)
    ax.text(wash_x + 6.25, 3.3, f"Washer ({_CART_NAMES[cart]})", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=_INK)

    # Parallel Bypass line above washer
    ax.plot([wash_x + 1.4, wash_x + 1.4, wash_x + 11.2, wash_x + 11.2],
            [29.8, 45.2, 45.2, 29.8], color=_SLATE, lw=1.7, ls="--", zorder=4)
    _draw_valve(ax, wash_x + 6.3, 45.2, float(u["washer_bypass"]), "b (bypass)")

    # 4. Dryer Column (desiccant beads)
    d_box = mpatches.FancyBboxPatch((dry_x, 7.0), 10.5, 20.0, boxstyle="round,pad=0.3,rounding_size=1.8",
                                    facecolor="#FEFCE8", edgecolor=_GLASS_EDGE, lw=1.8, zorder=3)
    ax.add_patch(d_box)
    for row in range(5):
        for col_i in range(4):
            bx = dry_x + 1.8 + col_i * 2.25 + (0.45 if row % 2 else 0.0)
            by = 9.5 + row * 3.1
            ax.add_patch(mpatches.Circle((bx, by), 0.72, facecolor="#FDE68A", edgecolor="#B45309", lw=0.65, zorder=4))
    ax.plot([dry_x + 2.8, dry_x + 2.8], [29.8, 25.0], color=_INK, lw=2.0, zorder=5)
    ax.plot([dry_x + 7.7, dry_x + 7.7], [29.8, 25.0], color=_INK, lw=2.0, zorder=5)
    ax.text(dry_x + 5.25, 3.3, "Dryer Bed", ha="center", va="center", fontsize=8.3, fontweight="bold", color=_INK)

    # Routing pipes between inlet (x=25.5, y=37), Slot 1, Slot 2, and Collector (x=68.5, y=37)
    s1_in = (wash_x + 3.4) if wash_left else (dry_x + 2.8)
    s1_out = (wash_x + 9.2) if wash_left else (dry_x + 7.7)
    s2_in = (dry_x + 2.8) if wash_left else (wash_x + 3.4)
    s2_out = (dry_x + 7.7) if wash_left else (wash_x + 9.2)

    pipe_col = "#0369A1" if sim["wash_first"] else "#B45309"
    if order == 0:
        # Straight piping: Inlet -> Slot 1 -> Slot 2 -> Collector
        ax.plot([25.5, s1_in, s1_in], [37.0, 37.0, 29.8], color=pipe_col, lw=2.3, zorder=4)
        ax.plot([s1_out, s1_out, s2_in, s2_in], [29.8, 37.0, 37.0, 29.8], color=pipe_col, lw=2.3, zorder=4)
        ax.plot([s2_out, s2_out, 68.5], [29.8, 37.0, 37.0], color=pipe_col, lw=2.3, zorder=4)
        ax.annotate("", xy=(s1_in - 0.8, 37.0), xytext=(26.5, 37.0),
                    arrowprops=dict(arrowstyle="->", color=pipe_col, lw=1.8), zorder=8)
        ax.annotate("", xy=(s2_in - 0.8, 37.0), xytext=(s1_out + 0.5, 37.0),
                    arrowprops=dict(arrowstyle="->", color=pipe_col, lw=1.8), zorder=8)
    else:
        # Crossed piping: Inlet -> Slot 2 -> Slot 1 -> Collector
        ax.plot([25.5, 29.0, 29.0, s2_in, s2_in], [37.0, 37.0, 53.5, 53.5, 29.8], color=pipe_col, lw=2.3, zorder=4)
        ax.plot([s2_out, s2_out, 48.2, 48.2, s1_in, s1_in], [29.8, 34.5, 34.5, 39.5, 39.5, 29.8], color=pipe_col, lw=2.3, zorder=4)
        ax.plot([s1_out, s1_out, 68.5], [29.8, 56.5, 56.5], color=pipe_col, lw=2.3, zorder=4)
        ax.plot([68.5, 68.5], [56.5, 37.0], color=pipe_col, lw=2.3, zorder=4)
        ax.annotate("", xy=(s2_in - 1.0, 53.5), xytext=(31.0, 53.5),
                    arrowprops=dict(arrowstyle="->", color=pipe_col, lw=1.8), zorder=8)
        ax.annotate("", xy=(s1_in + 0.8, 39.5), xytext=(47.5, 39.5),
                    arrowprops=dict(arrowstyle="->", color=pipe_col, lw=1.8), zorder=8)

    seq_label = "Active sequence: Wash → Dry" if sim["wash_first"] else "Active sequence: Dry → Wash"
    ax.text(47.5, 58.6, seq_label, ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=_INK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=_SLATE, lw=0.9), zorder=9)

    # 5. Collector + Flowmeter Float + Indicator Strips (x=66.5..79.5)
    c_box = mpatches.FancyBboxPatch((66.5, 7.0), 13.0, 23.0, boxstyle="round,pad=0.3,rounding_size=1.8",
                                    facecolor=_GLASS_BG, edgecolor=_GLASS_EDGE, lw=1.8, zorder=3)
    ax.add_patch(c_box)
    ax.plot([68.5, 68.5], [37.0, 30.0], color=_GLASS_EDGE, lw=2.2, zorder=4)
    # Mini rotameter tube inside collector
    ax.add_patch(mpatches.Rectangle((68.2, 9.5), 2.8, 17.5, facecolor="white", edgecolor=_SLATE, lw=0.9, zorder=4))
    q_lo_y = 9.5 + (float(t["Q_min"]) / 2.4) * 17.5
    q_hi_y = 9.5 + (float(t["Q_max"]) / 2.4) * 17.5
    ax.add_patch(mpatches.Rectangle((68.2, q_lo_y), 2.8, q_hi_y - q_lo_y, facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=0.9, zorder=5))
    q_float_y = 9.5 + max(0.0, min(1.0, sim["Q"] / 2.4)) * 17.5
    ax.add_patch(mpatches.Circle((69.6, q_float_y), 0.95, facecolor=_INK, edgecolor="white", lw=0.8, zorder=7))
    # Acid & moisture indicator strips inside collector
    for sx, val, lim, lbl in ((73.0, sim["x_a"], float(t["x_a_max"]), "A"), (76.2, sim["x_m"], float(t["x_m_max"]), "M")):
        ax.add_patch(mpatches.Rectangle((sx, 9.5), 2.1, 17.5, facecolor="#F1F5F9", edgecolor=_SLATE, lw=0.8, zorder=4))
        lim_h = max(0.0, min(1.0, lim)) * 17.5
        ax.add_patch(mpatches.Rectangle((sx, 9.5), 2.1, lim_h, facecolor=_GREEN_PALE, edgecolor="none", zorder=5))
        ax.plot([sx - 0.3, sx + 2.4], [9.5 + lim_h, 9.5 + lim_h], color=_GREEN_DARK, lw=1.1, zorder=6)
        vh = max(0.0, min(1.0, val)) * 17.5
        ax.add_patch(mpatches.Rectangle((sx + 0.3, 9.5), 1.5, vh, facecolor="#64748B", edgecolor="none", zorder=6))
        ax.text(sx + 1.05, 28.0, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_INK, zorder=7)
    ax.text(73.0, 3.3, "Collector", ha="center", va="center", fontsize=8.3, fontweight="bold", color=_INK)

    # 6. Terminal Absorber + Guard Route + Terminal Valve + Exhaust Plume (x=84.5..97.0)
    t_box = mpatches.FancyBboxPatch((84.5, 7.0), 12.2, 19.5, boxstyle="round,pad=0.3,rounding_size=1.8",
                                    facecolor=_GLASS_BG, edgecolor=_GLASS_EDGE, lw=1.8, zorder=3)
    ax.add_patch(t_box)
    t_liq = 19.8
    ax.add_patch(mpatches.Rectangle((84.9, 7.4), 11.4, t_liq - 7.4, facecolor="#CCFBF1", alpha=0.75, zorder=2))
    ax.plot([84.9, 96.3], [t_liq, t_liq], color="#0D9488", lw=1.4, zorder=4)
    dip_t_y = t_liq - d_t * 10.6
    # Route pipe from Collector (77.5, 30) to Terminal absorber dip tube (88.5)
    if guard == 0:
        ax.plot([77.5, 77.5, 88.5, 88.5], [30.0, 37.5, 37.5, dip_t_y], color=_INK, lw=2.2, zorder=5)
        ax.text(83.5, 43.8, "Direct route", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=_SLATE)
    else:
        ax.plot([77.5, 77.5, 81.5, 81.5, 88.5, 88.5], [30.0, 37.5, 37.5, 49.5, 49.5, dip_t_y], color=_BLUE_DARK, lw=2.3, zorder=5)
        # Inverted-funnel anti-suck-back bell at dip tip
        bell = mpatches.Polygon([(88.5, dip_t_y + 1.6), (86.8, dip_t_y), (90.2, dip_t_y)],
                                closed=True, facecolor="#E0F2FE", edgecolor=_BLUE_DARK, lw=1.2, zorder=6)
        ax.add_patch(bell)
        ax.text(85.8, 43.2, "Guarded\ncrest", ha="center", va="center", fontsize=7.5, fontweight="bold", color=_BLUE_DARK)

    _draw_valve(ax, 83.2, 37.5 if guard == 0 else 49.5, float(u["terminal_aperture"]), "a (term)")

    # Exhaust vent & terminal plume (Blue emission limit!)
    ax.plot([93.5, 93.5], [26.5, 32.5], color=_GLASS_EDGE, lw=2.2, zorder=4)
    e_lim_y = 32.5 + min(1.0, float(t["E_max"]) / 0.55) * 18.0
    e_cur_y = 32.5 + min(1.0, sim["escape"] / 0.55) * 18.0
    ax.plot([90.8, 96.5], [e_lim_y, e_lim_y], color=_BLUE_DARK, lw=1.5, ls="--", zorder=6)
    if sim["escape"] > 1e-4:
        plume_h = max(1.2, e_cur_y - 32.5)
        ax.add_patch(mpatches.Ellipse((93.5, 32.5 + 0.5 * plume_h), 3.4, plume_h,
                                      facecolor=_BLUE_FILL, alpha=0.45, edgecolor=_BLUE_DARK, lw=1.1, zorder=5))
    ax.text(90.6, 3.3, "Terminal Trap", ha="center", va="center", fontsize=8.2, fontweight="bold", color=_INK)


def _draw_gauges_panel(ax, scene: Dict[str, Any], sim: Dict[str, Any]) -> None:
    ax.set_facecolor("#FCFDFE")
    t = scene["targets"]
    rows = [
        ("Flow Q (L/min)", sim["Q"], 0.0, 2.4, float(t["Q_min"]), float(t["Q_max"]), True),
        ("Acid x_A", sim["x_a"], 0.0, 1.0, 0.0, float(t["x_a_max"]), True),
        ("Moisture x_M", sim["x_m"], 0.0, 1.0, 0.0, float(t["x_m_max"]), True),
        ("Manometer p (kPa)", sim["p_train"], 0.0, 25.0, 0.0, float(t["p_max"]), False),
        ("Escape E (L/min)", sim["escape"], 0.0, 0.55, 0.0, float(t["E_max"]), False),
    ]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.8, fontweight="bold", color=_INK)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.8, color=_SLATE)
    ax.set_xlabel("Normalized Gauge Span  (Green = S1 Target Band, Blue = S2 Safe Band)", fontsize=8.2, color=_SLATE)
    ax.set_title("Operating Process Gauges", color=_INK, fontsize=11.0, fontweight="bold", pad=8)
    ax.grid(axis="x", color="#E2E8F0", lw=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color("#B0C4D8")
        sp.set_linewidth(0.95)

    for idx_r, (lbl, val, vmin, vmax, lo, hi, is_s1) in enumerate(rows[::-1]):
        dark = _GREEN_DARK if is_s1 else _BLUE_DARK
        pale = _GREEN_PALE if is_s1 else _BLUE_PALE
        fill = _GREEN_FILL if is_s1 else _BLUE_FILL
        lo_n = max(0.0, min(1.0, (lo - vmin) / (vmax - vmin)))
        hi_n = max(0.0, min(1.0, (hi - vmin) / (vmax - vmin)))
        val_n = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
        # Track background
        ax.barh(idx_r, 1.0, height=0.48, color="#F1F5F9", edgecolor="#CBD5E1", lw=0.8, zorder=1)
        # Target/Protected band
        ax.barh(idx_r, hi_n - lo_n, left=lo_n, height=0.58, color=pale, edgecolor=dark, lw=1.2, zorder=2)
        # Measured bar & dark indicator needle (neutral consistent fill; no pass/fail color lamp)
        ax.barh(idx_r, val_n, height=0.28, color=fill, edgecolor="none", alpha=0.88, zorder=3)
        ax.vlines(val_n, idx_r - 0.34, idx_r + 0.34, color=_INK, lw=2.3, zorder=5)


def _draw_shutdown_panel(ax, scene: Dict[str, Any], sim: Dict[str, Any]) -> None:
    ax.set_facecolor("#FCFDFE")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks([])
    ax.set_ylabel("Liquid Rise Height (m)", fontsize=9.0, color=_SLATE)
    ax.set_yticks(np.arange(0.0, 1.05, 0.2))
    ax.tick_params(axis="y", labelsize=8.5, colors=_SLATE)
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color("#B0C4D8")
        sp.set_linewidth(0.95)
    ax.set_title("Shutdown Suck-Back Transient  (S2 Protective Crest)", color=_BLUE_DARK,
                 fontsize=11.0, fontweight="bold", pad=8)

    c0, c1 = float(scene["crest_heights"][0]), float(scene["crest_heights"][1])
    guard = int(sim["guard"])
    active_crest = c1 if guard == 1 else c0
    other_crest = c0 if guard == 1 else c1
    h_rev = float(sim["h_rev"])
    overflow = h_rev >= active_crest

    # Blue protected band below active crest
    ax.axhspan(0.0, active_crest, color=_BLUE_PALE, alpha=0.55, zorder=1)
    ax.axhline(active_crest, color=_BLUE_DARK, lw=2.0, ls="-", zorder=4)
    ax.axhline(other_crest, color="#94A3B8", lw=1.2, ls=":", zorder=3)
    ax.text(9.7, active_crest + 0.02, "Active crest", ha="right", va="bottom",
            fontsize=8.2, fontweight="bold", color=_BLUE_DARK, zorder=6)
    ax.text(9.7, other_crest + 0.015, "Alt. route crest", ha="right", va="bottom",
            fontsize=7.5, color="#64748B", zorder=6)

    # Inverted-U tube geometry: absorber reservoir on left (x=1.5..3.5), crest bridge, collector trap on right (x=6.0..8.0)
    tube_x = [2.5, 2.5, 7.0, 7.0]
    tube_y = [0.05, active_crest, active_crest, 0.16]
    ax.plot(tube_x, tube_y, color=_GLASS_EDGE, lw=10.5, solid_joinstyle="round", zorder=2)
    ax.plot(tube_x, tube_y, color="white", lw=7.0, solid_joinstyle="round", zorder=3)

    # Reverse-liquid column inside rising leg
    fill_h = min(h_rev, active_crest)
    col_liq = _BLUE_FILL if not overflow else _CRIMSON
    ax.plot([2.5, 2.5], [0.05, max(0.06, fill_h)], color=col_liq, lw=6.4, solid_capstyle="butt", zorder=5)
    if overflow:
        # Show liquid cresting over into collector leg!
        ax.plot([2.5, 7.0, 7.0], [active_crest, active_crest, 0.16], color=_CRIMSON, lw=6.2,
                solid_joinstyle="round", zorder=5)
        ax.add_patch(mpatches.Rectangle((6.2, 0.06), 1.6, 0.18, facecolor=_CRIMSON, alpha=0.65, zorder=5))

    # Absorber pool & Collector catch vessel outlines
    ax.add_patch(mpatches.Rectangle((1.3, 0.02), 2.4, 0.12, facecolor="#99F6E4", edgecolor=_GLASS_EDGE, lw=1.2, zorder=4))
    ax.add_patch(mpatches.Rectangle((6.0, 0.02), 2.0, 0.24, facecolor=_GLASS_BG, edgecolor=_GLASS_EDGE, lw=1.2, zorder=4))
    ax.text(2.5, 0.08, "Absorber", ha="center", va="center", fontsize=7.6, fontweight="bold", color=_INK, zorder=6)
    ax.text(7.0, 0.08, "Collector", ha="center", va="center", fontsize=7.6, fontweight="bold", color=_INK, zorder=6)
    # Dark meniscus mark on height axis
    ax.plot([1.4, 3.6], [min(1.02, h_rev), min(1.02, h_rev)], color=_INK, lw=2.2, zorder=7)


def render_gas_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    u = default_controls_from_schema(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = _parse_gas(scene, submission)
        if ok:
            u = parsed
    sim = _solve_gas_va(scene, u)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.6, 7.4), dpi=100, facecolor="white")
        fig.text(0.04, 0.952, "Gas-Train Repair & Suck-Back Prevention", color=_INK,
                 fontsize=17.5, fontweight="bold", va="center")
        fig.text(0.96, 0.952, scene["task_id"], color=_SLATE,
                 fontsize=11.5, fontweight="bold", ha="right", va="center")

        handles = [
            mpatches.Patch(facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.2, label="S1 Repair Target Band"),
            mpatches.Patch(facecolor=_BLUE_PALE, edgecolor=_BLUE_DARK, lw=1.2, label="S2 Protected Safety Band"),
            mlines.Line2D([], [], color=_INK, lw=2.4, label="Measured State Marker"),
            mpatches.Patch(facecolor=_CRIMSON, edgecolor="none", label="Crest Overflow Liquid"),
            mpatches.Patch(facecolor=_AMBER, edgecolor="none", label="Valve Aperture Fill"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.895), frameon=False,
                   ncol=5, columnspacing=1.8, handlelength=2.2, fontsize=9.0, labelcolor=_INK)

        ax_app = fig.add_axes([0.035, 0.065, 0.560, 0.765])
        ax_gau = fig.add_axes([0.675, 0.530, 0.295, 0.300])
        ax_shd = fig.add_axes([0.675, 0.065, 0.295, 0.335])

        _draw_apparatus_panel(ax_app, scene, u, sim)
        _draw_gauges_panel(ax_gau, scene, sim)
        _draw_shutdown_panel(ax_shd, scene, sim)

        return save_figure(fig, out_path)


def gas_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    return f"""# TinyLab · `{scene['task_id']}` · Gas-Train Repair & Suck-Back Prevention

Inspect `/inputs/scene.png`, showing a steady-flow chemical gas train (Generator → Washer/Bypass & Dryer → Collector → Terminal Absorber) alongside operating gauges and a shutdown suck-back transient panel.

## Visual Objectives
- **S1 — Repair Targets (Green bands):**
  1. Bring the collector rotameter **Flow Q** float inside the **green target band**.
  2. Keep the collector **Acid (`x_A`)** and **Moisture (`x_M`)** indicator bars inside their **green purity bands**.
- **S2 — Protected Safety Limits (Blue bands):**
  1. Keep the glass-train **Manometer pressure (`p`)** below the **blue seal limit**.
  2. Keep the **Terminal Escape (`E`)** plume below the **blue emission limit**.
  3. Keep the **Shutdown Suck-Back** reverse-liquid column strictly below the **blue active protective crest** (preventing liquid from cresting into the collector).

## Controls (5 Continuous + 3 Categorical/Binary)
- `feed_aperture` (continuous `[0.25, 1.00]`, default `0.48`): generator outlet valve opening. Opening boosts forward flow without increasing shutdown suck-back, but raises downstream glass-train manometer pressure.
- `washer_bypass` (continuous `[0.00, 1.00]`, default `0.56`): dry bypass valve parallel to the wet washer. Opening relieves washer pressure drop but lets unwashed acid bypass scrubbing.
- `wash_immersion` (continuous `[0.10, 0.90]`, default `0.28`): dip-tube depth in the wet washer (deeper increases acid scrubbing and hydrostatic backpressure).
- `terminal_immersion` (continuous `[0.10, 0.90]`, default `0.58`): dip-tube depth in the terminal absorber (deeper lowers exhaust escape `E`, but adds backpressure).
- `terminal_aperture` (continuous `[0.25, 1.00]`, default `0.46`): terminal throttle valve. Opening boosts forward flow and lowers train pressure, **but sharply accelerates reverse liquid suck-back during shutdown**.
- `stage_order` (categorical `{{0, 1}}`, default `0`): switches straight (`0`) vs. crossed (`1`) piping between the two purification stages (check the diagram to ensure washing precedes drying).
- `washer_cartridge` (categorical `{{0, 1, 2}}`, default `0`): selects scrubbing cartridge `A` (`0`), `B` (`1`), or `C` (`2`), which differ in hidden acid selectivity and packing resistance.
- `terminal_guard` (binary `{{0, 1}}`, default `0`): selects Direct low-crest route (`0`) vs. Guarded high-crest safety loop (`1`, higher crest protection at the cost of higher forward resistance).

## Closed-Loop Visual Execution
Use `render_preview` at most **{previews}** times (`max_previews = {previews}`), then call `submit` with `{{"controls": {{...}}}}` containing all eight named controls (use integers, not booleans, for discrete switches).
"""
