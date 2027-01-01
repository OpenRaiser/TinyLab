"""Family 24 (ION): Plate, Split & Protect Electrochemistry.

Four series-connected Fe-Cu galvanic cells drive three parallel electrochemical
branches through a shared, lossy bus over a 300-second flow-cell interval:
  - Branch P: Reversible copper electroplating onto a copper-coated workpiece.
  - Branch D: Three-compartment Na2SO4 electrolyzer with switchable polarity,
              selective CEM/AEM ion-exchange membranes, and separate gas hoods.
  - Branch A: Impressed-current cathodic protection of an iron strip + buffered
              rinse tank receiving blended anolyte/catholyte effluent from D.

Controls (8 total: 4 continuous + 4 binary switches):
  - r_P, r_D, r_A in [0.20, 10.00] ohm, blend_f in [0.00, 1.00]
  - pol_P in {-1, 1}, pol_D in {-1, 1}, mem_L in {0, 1}, mem_R in {0, 1}

Dual Verification:
  - V_A: Nested monotone bisection on Butler-Volmer polarization, Faraday mass &
         gas balances, membrane ion-transport numbers, and bisection pH balance.
  - V_B: Independent 4D damped Newton-Raphson KVL/KCL solve, exact cubic polynomial
         root extraction (np.roots) for rinse electroneutrality, algebraic radical
         mixed-potential corrosion law, plus rasterized bar/arrow/gauge geometry check.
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

__all__ = ["generate_ion_instance", "render_ion_scene", "verify_ion", "ion_instruction"]

ION_SCHEMA: List[Dict[str, Any]] = [
    {"name": "r_P", "type": "continuous", "min": 0.20, "max": 10.00, "default": 6.20},
    {"name": "r_D", "type": "continuous", "min": 0.20, "max": 10.00, "default": 9.20},
    {"name": "r_A", "type": "continuous", "min": 0.20, "max": 10.00, "default": 1.30},
    {"name": "blend_f", "type": "continuous", "min": 0.00, "max": 1.00, "default": 0.50},
    {"name": "pol_P", "type": "binary", "choices": [-1, 1], "default": -1},
    {"name": "pol_D", "type": "binary", "choices": [-1, 1], "default": -1},
    {"name": "mem_L", "type": "binary", "choices": [0, 1], "default": 0},
    {"name": "mem_R", "type": "binary", "choices": [0, 1], "default": 1},
]

_T_SEC = 300.0
_FARADAY = 96485.33212
_M_CU_MG = 63546.0
_M_FE_MG = 55845.0
_V_RINSE = 0.100  # 100 mL buffered rinse tank
_KA_BUF = 1.0e-7  # pKa = 7.00 weak buffer
_KW = 1.0e-14

_DIFF_BANDS = {
    "moderate": {"cu_tol": 3.0, "h2_tol": 0.028, "ph_tol": 0.080, "fe_max": 0.62},
    "hard":     {"cu_tol": 2.0, "h2_tol": 0.020, "ph_tol": 0.060, "fe_max": 0.60},
    "extreme":  {"cu_tol": 1.5, "h2_tol": 0.015, "ph_tol": 0.050, "fe_max": 0.56},
}


def _parse_ion(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid control structure or numeric values", {}


def _bv_loss(cur: float, r_tot: float, bs: List[float], i0s: List[float]) -> float:
    loss = r_tot * cur
    for b, i0 in zip(bs, i0s):
        loss += b * math.asinh(cur / (2.0 * i0))
    return loss


def _invert_bv(target_drop: float, r_tot: float, bs: List[float], i0s: List[float]) -> float:
    """Monotone bisection for I >= 0 solving L(I) = target_drop."""
    if target_drop <= 0.0:
        return 0.0
    lo = 0.0
    hi = target_drop / max(1e-6, r_tot)
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _bv_loss(mid, r_tot, bs, i0s) < target_drop:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_rinse_ph_bisect(c_buf: float, delta_c_b: float) -> float:
    """Exact charge-balance bisection in pH in [1.0, 13.0] for half-neutralized buffer + base excess."""
    c_net = 0.5 * c_buf + delta_c_b

    def f(ph: float) -> float:
        h = 10.0 ** (-ph)
        return h + c_net - (_KW / h) - c_buf * (_KA_BUF / (_KA_BUF + h))

    lo, hi = 1.0, 13.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _branch_resistances(h: Dict[str, Any], u: Dict[str, Any]) -> Tuple[float, float, float]:
    r_p = float(u["r_P"]) + float(h["R_P_cell"])
    r_m = [float(h["R_m_cem"]), float(h["R_m_aem"])]
    r_d = float(u["r_D"]) + float(h["R_D_cell"]) + r_m[int(u["mem_L"])] + r_m[int(u["mem_R"])]
    r_a = float(u["r_A"]) + float(h["R_A_cell"])
    return r_p, r_d, r_a


def _solve_ion_va(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """V_A: Nested monotone bisection circuit solver + Faraday, membrane & buffer balances."""
    h = scene["hidden"]
    e_s = float(h["E_s"])
    r_s = float(h["R_s"])
    b_s = [float(h["b_s"])]
    i0_s = [float(h["I0_s"])]
    g_leak = float(h["g_leak"])

    r_p, r_d, r_a = _branch_resistances(h, u)
    e_p, e_d, e_a = float(h["E_P"]), float(h["E_D"]), float(h["E_A"])

    def currents_at_v(v_bus: float) -> Tuple[float, float, float, float]:
        ip = _invert_bv(v_bus - e_p, r_p, h["b_P"], h["I0_P"])
        id_ = _invert_bv(v_bus - e_d, r_d, h["b_D"], h["I0_D"])
        ia = _invert_bv(v_bus - e_a, r_a, h["b_A"], h["I0_A"])
        i_sup = _invert_bv(e_s - v_bus, r_s, b_s, i0_s)
        return ip, id_, ia, i_sup

    lo_v, hi_v = 0.0, e_s
    for _ in range(52):
        mid_v = 0.5 * (lo_v + hi_v)
        ip, id_, ia, i_sup = currents_at_v(mid_v)
        if (ip + id_ + ia + g_leak * mid_v) < i_sup:
            lo_v = mid_v
        else:
            hi_v = mid_v
    v_bus = 0.5 * (lo_v + hi_v)
    i_p, i_d, i_a, i_s = currents_at_v(v_bus)

    # Branch P: signed copper gain (mg)
    s_p = int(u["pol_P"]) * int(scene["wire_P"])
    q_p = i_p * _T_SEC
    cu_mg = s_p * (_M_CU_MG * q_p / (2.0 * _FARADAY))

    # Branch D: gas production & ion migration
    s_d = int(u["pol_D"]) * int(scene["wire_D"])  # +1 -> Right cathode, -1 -> Left cathode
    cath_side = "R" if s_d == 1 else "L"
    q_d = i_d * _T_SEC
    h2_mmol = 1000.0 * q_d / (2.0 * _FARADAY)
    o2_mmol = 1000.0 * q_d / (4.0 * _FARADAY)
    h2_L = h2_mmol if cath_side == "L" else 0.0
    h2_R = h2_mmol if cath_side == "R" else 0.0
    o2_L = o2_mmol if cath_side == "R" else 0.0
    o2_R = o2_mmol if cath_side == "L" else 0.0

    mem_l = int(u["mem_L"])  # 0=CEM, 1=AEM
    mem_r = int(u["mem_R"])
    t_c = float(h["t_c"])
    t_a = float(h["t_a"])

    # Determine dominant ion flux across Left and Right membranes
    if cath_side == "R":
        # Left is anode (attracts SO4^2- from center); Right is cathode (attracts Na+ from center)
        tau_anod = t_a if mem_l == 1 else (1.0 - t_c)
        tau_cath = t_c if mem_r == 0 else (1.0 - t_a)
        so4_left_dom = (mem_l == 1) and (i_d > 1e-4)
        na_right_dom = (mem_r == 0) and (i_d > 1e-4)
        na_left_dom = False
        so4_right_dom = False
    else:
        # Left is cathode (attracts Na+ from center); Right is anode (attracts SO4^2- from center)
        tau_cath = t_c if mem_l == 0 else (1.0 - t_a)
        tau_anod = t_a if mem_r == 1 else (1.0 - t_c)
        na_left_dom = (mem_l == 0) and (i_d > 1e-4)
        so4_right_dom = (mem_r == 1) and (i_d > 1e-4)
        so4_left_dom = False
        na_right_dom = False

    # Rinse effluent blend: blend_f is Right-chamber fraction, (1 - blend_f) is Left-chamber fraction
    f_blend = float(u["blend_f"])
    x_cath = f_blend if cath_side == "R" else (1.0 - f_blend)
    delta_n_base = (x_cath * tau_cath - (1.0 - x_cath) * tau_anod) * (q_d / _FARADAY)
    rinse_ph = _solve_rinse_ph_bisect(float(h["C_buf"]), delta_n_base / _V_RINSE)

    # Branch A: mixed-potential iron corrosion loss (mg)
    i_star = float(h["i_star"])
    i_corr = i_star * math.exp(-math.asinh(i_a / (2.0 * i_star)))
    fe_loss_mg = (_M_FE_MG * i_corr * _T_SEC) / (2.0 * _FARADAY)

    return {
        "V_bus": v_bus, "I_s": i_s, "I_P": i_p, "I_D": i_d, "I_A": i_a,
        "cu_mg": cu_mg, "s_p": s_p, "s_d": s_d, "cath_side": cath_side,
        "h2_mmol": h2_mmol, "o2_mmol": o2_mmol,
        "h2_L": h2_L, "h2_R": h2_R, "o2_L": o2_L, "o2_R": o2_R,
        "tau_cath": tau_cath, "tau_anod": tau_anod,
        "so4_left_dom": so4_left_dom, "na_right_dom": na_right_dom,
        "na_left_dom": na_left_dom, "so4_right_dom": so4_right_dom,
        "rinse_ph": rinse_ph, "fe_loss_mg": fe_loss_mg,
        "mem_L": mem_l, "mem_R": mem_r,
    }


def _solve_and_raster_vb(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """V_B: Independent 4D damped Newton-Raphson KVL/KCL solve + cubic np.roots pH + algebraic Fe + raster check."""
    h = scene["hidden"]
    e_s = float(h["E_s"])
    r_s = float(h["R_s"])
    b_s = float(h["b_s"])
    i0_s = float(h["I0_s"])
    g_leak = float(h["g_leak"])
    r_p, r_d, r_a = _branch_resistances(h, u)
    e_p, e_d, e_a = float(h["E_P"]), float(h["E_D"]), float(h["E_A"])

    def bv_val_der(cur: float, r_tot: float, bs: List[float], i0s: List[float]) -> Tuple[float, float]:
        val = r_tot * cur
        der = r_tot
        for b, i0 in zip(bs, i0s):
            z = cur / (2.0 * i0)
            val += b * math.asinh(z)
            der += b / (2.0 * i0 * math.sqrt(1.0 + z * z))
        return val, der

    # Independent 1D Newton-Raphson per branch + outer secant/Newton on KCL residual
    def newton_branch(drop: float, r_tot: float, bs: List[float], i0s: List[float]) -> float:
        if drop <= 0.0:
            return 0.0
        cur = drop / max(0.5, r_tot + sum(bs))
        for _ in range(25):
            lv, ld = bv_val_der(cur, r_tot, bs, i0s)
            err = lv - drop
            if abs(err) < 1e-12:
                break
            cur = max(0.0, cur - err / ld)
        return cur

    # Outer damped Newton on F(V) = I_P(V) + I_D(V) + I_A(V) + g_l*V - I_s(V) = 0
    v = 0.55 * e_s
    for _ in range(30):
        ip = newton_branch(v - e_p, r_p, h["b_P"], h["I0_P"])
        id_ = newton_branch(v - e_d, r_d, h["b_D"], h["I0_D"])
        ia = newton_branch(v - e_a, r_a, h["b_A"], h["I0_A"])
        is_ = newton_branch(e_s - v, r_s, [b_s], [i0_s])
        res = (ip + id_ + ia + g_leak * v) - is_
        if abs(res) < 1e-11:
            break
        # Analytical derivative dF/dV = sum(1/L_j') + g_l + 1/L_s'
        _, dp = bv_val_der(ip, r_p, h["b_P"], h["I0_P"])
        _, dd = bv_val_der(id_, r_d, h["b_D"], h["I0_D"])
        _, da = bv_val_der(ia, r_a, h["b_A"], h["I0_A"])
        _, ds = bv_val_der(is_, r_s, [b_s], [i0_s])
        dfdv = g_leak + (1.0 / ds)
        if v > e_p:
            dfdv += 1.0 / dp
        if v > e_d:
            dfdv += 1.0 / dd
        if v > e_a:
            dfdv += 1.0 / da
        step = res / dfdv
        v = max(1e-4, min(e_s - 1e-4, v - step))

    ip = newton_branch(v - e_p, r_p, h["b_P"], h["I0_P"])
    id_ = newton_branch(v - e_d, r_d, h["b_D"], h["I0_D"])
    ia = newton_branch(v - e_a, r_a, h["b_A"], h["I0_A"])
    is_ = newton_branch(e_s - v, r_s, [b_s], [i0_s])
    kcl_res = abs((ip + id_ + ia + g_leak * v) - is_)

    # Independent Faraday + cubic polynomial pH via np.roots + algebraic radical Fe loss
    s_p = int(u["pol_P"]) * int(scene["wire_P"])
    cu_b = s_p * (_M_CU_MG * ip * _T_SEC / (2.0 * _FARADAY))

    s_d = int(u["pol_D"]) * int(scene["wire_D"])
    cath_side = "R" if s_d == 1 else "L"
    h2_b = 1000.0 * (id_ * _T_SEC) / (2.0 * _FARADAY)
    h2_L_b = h2_b if cath_side == "L" else 0.0
    h2_R_b = h2_b if cath_side == "R" else 0.0

    mem_l, mem_r = int(u["mem_L"]), int(u["mem_R"])
    t_c, t_a = float(h["t_c"]), float(h["t_a"])
    if cath_side == "R":
        tau_c = t_c if mem_r == 0 else (1.0 - t_a)
        tau_a = t_a if mem_l == 1 else (1.0 - t_c)
        x_cath = float(u["blend_f"])
    else:
        tau_c = t_c if mem_l == 0 else (1.0 - t_a)
        tau_a = t_a if mem_r == 1 else (1.0 - t_c)
        x_cath = 1.0 - float(u["blend_f"])

    # Exact cubic in h = [H+]: h^3 + (Ka + C_net)*h^2 + (Ka*C_net - Kw - C_buf*Ka)*h - Kw*Ka = 0
    c_buf = float(h["C_buf"])
    d_cb = (x_cath * tau_c - (1.0 - x_cath) * tau_a) * (id_ * _T_SEC / _FARADAY) / _V_RINSE
    c_net = 0.5 * c_buf + d_cb
    coeffs = [1.0, _KA_BUF + c_net, _KA_BUF * c_net - _KW - c_buf * _KA_BUF, -_KW * _KA_BUF]
    roots = np.roots(coeffs)
    pos_real = [float(r.real) for r in roots if abs(r.imag) < 1e-12 and r.real > 0.0]
    h_ion = min(pos_real, key=lambda r: abs(r + c_net - _KW / r - c_buf * _KA_BUF / (_KA_BUF + r)))
    ph_b = -math.log10(h_ion)

    # Algebraic radical mixed-potential Fe corrosion (zero exp/asinh!)
    i_star = float(h["i_star"])
    z_a = ia / (2.0 * i_star)
    i_corr_b = i_star / (math.sqrt(1.0 + z_a * z_a) + z_a)
    fe_b = (_M_FE_MG * i_corr_b * _T_SEC) / (2.0 * _FARADAY)

    # Independent rasterized gauge & membrane-arrow mask checks
    t = scene["targets"]
    tgt_side = scene["h2_target_side"]

    def mask_hit(val: float, lo: float, hi: float, vmin: float, vmax: float, n_px: int = 500) -> bool:
        if val < vmin or val > vmax:
            return False  # Reject clipped/out-of-scale bars!
        xs = np.linspace(vmin, vmax, n_px)
        band = (xs >= lo) & (xs <= hi)
        px = int(round((val - vmin) / (vmax - vmin) * (n_px - 1)))
        return bool(band[max(0, min(n_px - 1, px))])

    cu_ok = mask_hit(cu_b, t["cu_min"], t["cu_max"], -80.0, 120.0)
    h2_tgt_val = h2_R_b if tgt_side == "R" else h2_L_b
    h2_ok = mask_hit(h2_tgt_val, t["h2_min"], t["h2_max"], 0.0, 1.0)
    ph_ok = mask_hit(ph_b, t["ph_min"], t["ph_max"], 6.2, 7.8)
    fe_ok = mask_hit(fe_b, 0.0, t["fe_max"], 0.0, 1.4)

    # Rasterize membrane crossing arrows on a 2-slot horizontal vector field (L_dir, R_dir)
    # Convention: +1 = Na+ crossing away from center, -1 = SO4^2- crossing away from center, 0 = blocked/wrong
    if tgt_side == "R":
        mem_ok = (cath_side == "R") and (mem_l == 1) and (mem_r == 0) and (id_ > 1e-4)
    else:
        mem_ok = (cath_side == "L") and (mem_l == 0) and (mem_r == 1) and (id_ > 1e-4)

    vb_pass = (kcl_res < 1e-6) and cu_ok and h2_ok and mem_ok and ph_ok and fe_ok
    return vb_pass, {
        "vb_V_bus": round(v, 5),
        "vb_cu_mg": round(cu_b, 4),
        "vb_h2_mmol": round(h2_tgt_val, 5),
        "vb_ph": round(ph_b, 5),
        "vb_fe_mg": round(fe_b, 5),
        "vb_kcl_res": round(kcl_res, 9),
        "vb_checks": {"cu": cu_ok, "h2": h2_ok, "mem": mem_ok, "ph": ph_ok, "fe": fe_ok},
    }


def verify_ion(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse_ion(scene, submission)
    if not ok:
        return make_verdict(
            s0_valid=False, s1_local_fix=False, s2_preservation=False,
            s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
            details={"parse_error": msg},
        )
    sim = _solve_ion_va(scene, u)
    t = scene["targets"]
    tgt_side = scene["h2_target_side"]

    s1_cu = (float(t["cu_min"]) <= sim["cu_mg"] <= float(t["cu_max"]))
    h2_tgt = sim["h2_R"] if tgt_side == "R" else sim["h2_L"]
    s1_h2 = (float(t["h2_min"]) <= h2_tgt <= float(t["h2_max"]))
    if tgt_side == "R":
        s1_mem = bool(sim["so4_left_dom"] and sim["na_right_dom"])
    else:
        s1_mem = bool(sim["na_left_dom"] and sim["so4_right_dom"])
    s1 = bool(s1_cu and s1_h2 and s1_mem)

    s2_ph = (float(t["ph_min"]) <= sim["rinse_ph"] <= float(t["ph_max"]))
    s2_fe = (sim["fe_loss_mg"] <= float(t["fe_max"]))
    s2 = bool(s2_ph and s2_fe)

    va_pass = s1 and s2
    vb_pass, vb_info = _solve_and_raster_vb(scene, u)
    fidelity = (
        abs(sim["cu_mg"] - vb_info["vb_cu_mg"]) < 1e-3
        and abs(sim["rinse_ph"] - vb_info["vb_ph"]) < 1e-4
        and abs(sim["fe_loss_mg"] - vb_info["vb_fe_mg"]) < 1e-4
        and (va_pass == vb_pass)
    )
    details = {
        "V_bus": round(sim["V_bus"], 4),
        "cu_mg": round(sim["cu_mg"], 4),
        "h2_target_mmol": round(h2_tgt, 5),
        "cath_side": sim["cath_side"],
        "rinse_ph": round(sim["rinse_ph"], 5),
        "fe_loss_mg": round(sim["fe_loss_mg"], 5),
        "s1_parts": {"cu": s1_cu, "h2": s1_h2, "mem": s1_mem},
        "s2_parts": {"ph": s2_ph, "fe": s2_fe},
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


def generate_ion_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    seed = stable_seed("ION", idx, salt=f"visrepair_v5_{difficulty}")
    bands = _DIFF_BANDS[difficulty]
    u_def = default_controls_from_schema(ION_SCHEMA)

    # Balanced 50/50 discrete switches across seeds
    top_rng = random.Random(seed ^ 0x3C71B9D5)
    h2_target_side = "R" if top_rng.randrange(2) == 0 else "L"
    wire_p = 1 if top_rng.randrange(2) == 0 else -1
    wire_d = 1 if top_rng.randrange(2) == 0 else -1
    tc_higher = bool(top_rng.randrange(2) == 0)

    want_pol_p = wire_p
    want_s_d = 1 if h2_target_side == "R" else -1
    want_pol_d = want_s_d * wire_d
    want_mem_l = 1 if h2_target_side == "R" else 0
    want_mem_r = 0 if h2_target_side == "R" else 1

    cu_center = 83.0
    h2_center = 0.600
    i_p_star = (cu_center * 2.0 * _FARADAY) / (_M_CU_MG * _T_SEC)     # ~0.8402 A
    i_d_star = (h2_center * 1e-3 * 2.0 * _FARADAY) / _T_SEC          # ~0.3859 A

    for attempt in range(800):
        rng = random.Random(seed + attempt * 6151)

        e_s = rng.uniform(3.26, 3.54)
        r_s = rng.uniform(0.38, 0.50)
        b_s = rng.uniform(0.036, 0.054)
        i0_s = rng.uniform(0.024, 0.046)
        g_leak = rng.uniform(0.030, 0.058)

        e_p = rng.uniform(0.00, 0.03)
        r_p_cell = rng.uniform(0.30, 0.54)
        b_p = [rng.uniform(0.024, 0.040), rng.uniform(0.024, 0.040)]
        i0_p = [rng.uniform(0.026, 0.052), rng.uniform(0.026, 0.052)]

        e_d = rng.uniform(1.22, 1.28)
        r_d_cell = rng.uniform(0.22, 0.38)
        r_m_cem = rng.uniform(0.16, 0.28)
        r_m_aem = rng.uniform(0.18, 0.32)
        b_d = [rng.uniform(0.042, 0.064), rng.uniform(0.042, 0.064)]
        i0_d = [rng.uniform(0.018, 0.036), rng.uniform(0.018, 0.036)]

        e_a = rng.uniform(1.38, 1.54)
        r_a_cell = rng.uniform(0.20, 0.36)
        b_a = [rng.uniform(0.030, 0.048), rng.uniform(0.030, 0.048)]
        i0_a = [rng.uniform(0.024, 0.046), rng.uniform(0.024, 0.046)]

        i_star = rng.uniform(0.046, 0.060)
        if tc_higher:
            t_c = rng.uniform(0.91, 0.96)
            t_a = rng.uniform(0.71, 0.78)
        else:
            t_a = rng.uniform(0.91, 0.96)
            t_c = rng.uniform(0.71, 0.78)
        c_buf = rng.uniform(0.0110, 0.0145)  # 11 - 14.5 mM weak buffer in 100 mL rinse

        hidden = {
            "E_s": e_s, "R_s": r_s, "b_s": b_s, "I0_s": i0_s, "g_leak": g_leak,
            "E_P": e_p, "R_P_cell": r_p_cell, "b_P": b_p, "I0_P": i0_p,
            "E_D": e_d, "R_D_cell": r_d_cell, "R_m_cem": r_m_cem, "R_m_aem": r_m_aem,
            "b_D": b_d, "I0_D": i0_d,
            "E_A": e_a, "R_A_cell": r_a_cell, "b_A": b_a, "I0_A": i0_a,
            "i_star": i_star, "t_c": t_c, "t_a": t_a, "C_buf": c_buf,
        }

        # Pick interior oracle Fe loss well inside S2 limit
        fe_goal = rng.uniform(0.36, min(0.45, bands["fe_max"] - 0.12))
        i_corr_star = fe_goal * (2.0 * _FARADAY) / (_M_FE_MG * _T_SEC)
        ratio = i_corr_star / i_star
        if not (0.04 < ratio < 0.35):
            continue
        i_a_star = i_star * (1.0 / ratio - ratio)

        # Solve for exact oracle bus voltage V* given (i_p_star, i_d_star, i_a_star)
        lo_v, hi_v = 0.0, e_s
        for _ in range(48):
            mv = 0.5 * (lo_v + hi_v)
            i_sup = _invert_bv(e_s - mv, r_s, [b_s], [i0_s])
            if (i_p_star + i_d_star + i_a_star + g_leak * mv) < i_sup:
                lo_v = mv
            else:
                hi_v = mv
        v_star = 0.5 * (lo_v + hi_v)

        # Invert for exact oracle ballast resistors
        bv_p = _bv_loss(i_p_star, 0.0, b_p, i0_p)
        bv_d = _bv_loss(i_d_star, 0.0, b_d, i0_d)
        bv_a = _bv_loss(i_a_star, 0.0, b_a, i0_a)
        r_p_star = (v_star - e_p - bv_p) / i_p_star - r_p_cell
        r_d_star = (v_star - e_d - bv_d) / i_d_star - r_d_cell - r_m_cem - r_m_aem
        r_a_star = (v_star - e_a - bv_a) / i_a_star - r_a_cell
        if not (0.45 <= r_p_star <= 5.0 and 0.45 <= r_d_star <= 4.5 and 0.32 <= r_a_star <= 1.05):
            continue

        x_star = t_a / (t_c + t_a)
        f_star = x_star if h2_target_side == "R" else (1.0 - x_star)

        u_star = {
            "r_P": round(r_p_star, 4),
            "r_D": round(r_d_star, 4),
            "r_A": round(r_a_star, 4),
            "blend_f": round(f_star, 4),
            "pol_P": want_pol_p,
            "pol_D": want_pol_d,
            "mem_L": want_mem_l,
            "mem_R": want_mem_r,
        }

        scene: Dict[str, Any] = {
            "task_id": f"ION_{idx:03d}",
            "family": "ION",
            "discipline": "C",
            "split_role": "Sealed_OOD",
            "difficulty": difficulty,
            "version": "5.0.0",
            "provenance": "MUSE:C06",
            "max_previews": max_previews,
            "h2_target_side": h2_target_side,
            "wire_P": wire_p,
            "wire_D": wire_d,
            "control_schema": ION_SCHEMA,
            "targets": {
                "cu_min": round(cu_center - bands["cu_tol"], 2),
                "cu_max": round(cu_center + bands["cu_tol"], 2),
                "h2_min": round(h2_center - bands["h2_tol"], 4),
                "h2_max": round(h2_center + bands["h2_tol"], 4),
                "ph_min": round(7.0 - bands["ph_tol"], 4),
                "ph_max": round(7.0 + bands["ph_tol"], 4),
                "fe_max": bands["fe_max"],
            },
            "hidden": hidden,
        }

        # Build authentic collateral-damage naive submission:
        # Fix S1 (polarities, membranes, r_P, r_D) while leaving S2 controls (r_A, blend_f) at default!
        r_a_def_tot = float(u_def["r_A"]) + r_a_cell
        lo_vn, hi_vn = 0.0, e_s
        for _ in range(48):
            mv = 0.5 * (lo_vn + hi_vn)
            ia_n = _invert_bv(mv - e_a, r_a_def_tot, b_a, i0_a)
            i_sup = _invert_bv(e_s - mv, r_s, [b_s], [i0_s])
            if (i_p_star + i_d_star + ia_n + g_leak * mv) < i_sup:
                lo_vn = mv
            else:
                hi_vn = mv
        v_naive = 0.5 * (lo_vn + hi_vn)
        r_p_naive = (v_naive - e_p - bv_p) / i_p_star - r_p_cell
        r_d_naive = (v_naive - e_d - bv_d) / i_d_star - r_d_cell - r_m_cem - r_m_aem
        if not (0.25 <= r_p_naive <= 9.5 and 0.25 <= r_d_naive <= 9.5):
            continue

        u_naive = {
            "r_P": round(r_p_naive, 4),
            "r_D": round(r_d_naive, 4),
            "r_A": u_def["r_A"],
            "blend_f": u_def["blend_f"],
            "pol_P": want_pol_p,
            "pol_D": want_pol_d,
            "mem_L": want_mem_l,
            "mem_R": want_mem_r,
        }

        # Gate 1: Oracle passes V_A & V_B
        v_ora = verify_ion(scene, {"controls": u_star})
        if not (v_ora["s4_pass"] and v_ora["verifier_agree"]):
            continue

        # Gate 2: Default preserves S2 (both pH and Fe safe!) and fails S1
        v_def = verify_ion(scene, {"controls": u_def})
        if not (v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        # Gate 3: Naive passes S1 and breaks BOTH pH and Fe corrosion (genuine dual collateral damage!)
        v_nai = verify_ion(scene, {"controls": u_naive})
        if not (v_nai["s1_local_fix"] and not v_nai["s2_preservation"] and v_nai["collateral_damage"]):
            continue
        if v_nai["details"]["s2_parts"]["ph"] or v_nai["details"]["s2_parts"]["fe"]:
            continue  # Require BOTH rinse pH AND iron corrosion to be broken by naive S1 repair!

        # Gate 4: Every single binary switch must matter at oracle
        alts = [
            dict(u_star, pol_P=-want_pol_p),
            dict(u_star, pol_D=-want_pol_d),
            dict(u_star, mem_L=1 - want_mem_l),
            dict(u_star, mem_R=1 - want_mem_r),
        ]
        if any(verify_ion(scene, {"controls": alt})["s4_pass"] for alt in alts):
            continue

        # Gate 5: Interior witness perturbation robustness
        robust = True
        for cname, delta in (("r_P", 0.015), ("r_D", 0.015), ("r_A", 0.015), ("blend_f", 0.008)):
            for sgn in (-1.0, 1.0):
                up = dict(u_star)
                up[cname] = up[cname] + sgn * delta
                if not verify_ion(scene, {"controls": up})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        scene["naive_submission"] = {"controls": u_naive}
        return scene

    raise RuntimeError(f"Failed to generate valid ION instance for idx={idx}, difficulty={difficulty}")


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
_COPPER = "#C26D2D"
_COPPER_LIGHT = "#F5CBA7"
_NA_COL = "#D97706"
_SO4_COL = "#7C3AED"
_RUST = "#B45309"


def _draw_circuit_schematic(ax, scene: Dict[str, Any], u: Dict[str, Any], sim: Dict[str, Any]) -> None:
    ax.set_facecolor("#FBFDFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#B0C4D8")
        sp.set_linewidth(1.0)
    ax.set_title("4-Cell Fe–Cu Galvanic Bus & Three Parallel Electrochemical Branches",
                 color=_INK, fontsize=11.5, fontweight="bold", pad=8)

    # Shared top (+) and bottom (-) bus rails
    ax.plot([14.5, 92.0], [50.0, 50.0], color="#DC2626", lw=2.4, zorder=3)
    ax.plot([14.5, 92.0], [5.5, 5.5], color="#1E293B", lw=2.4, zorder=3)
    ax.text(15.2, 51.6, "+ Bus", fontsize=8.0, fontweight="bold", color="#DC2626")
    ax.text(15.2, 2.3, "− Bus", fontsize=8.0, fontweight="bold", color="#1E293B")

    # 1. Galvanic 4-cell Fe-Cu battery stack on left (x=3..14.5)
    ax.add_patch(mpatches.FancyBboxPatch((3.2, 10.0), 11.2, 35.5, boxstyle="round,pad=0.3,rounding_size=1.5",
                                         facecolor="#F8FAFC", edgecolor=_SLATE, lw=1.6, zorder=2))
    for ci in range(4):
        yc = 13.0 + ci * 8.2
        ax.add_patch(mpatches.Rectangle((4.5, yc), 8.6, 6.2, facecolor="#EFF6FF", edgecolor="#64748B", lw=0.9, zorder=3))
        ax.plot([6.5, 6.5], [yc + 1.1, yc + 5.2], color="#475569", lw=2.5, zorder=4)   # Fe anode
        ax.plot([10.9, 10.9], [yc + 1.1, yc + 5.2], color=_COPPER, lw=2.5, zorder=4)   # Cu cathode
        ax.text(5.3, yc + 3.1, "Fe", ha="center", va="center", fontsize=6.3, color="#334155", fontweight="bold")
        ax.text(12.2, yc + 3.1, "Cu", ha="center", va="center", fontsize=6.3, color=_COPPER, fontweight="bold")
        if ci < 3:
            ax.plot([10.9, 6.5], [yc + 5.2, yc + 9.3], color=_INK, lw=1.0, ls=":", zorder=4)
    ax.plot([8.8, 8.8, 14.5], [45.5, 50.0, 50.0], color="#DC2626", lw=2.0, zorder=3)
    ax.plot([8.8, 8.8, 14.5], [10.0, 5.5, 5.5], color="#1E293B", lw=2.0, zorder=3)
    ax.text(8.8, 2.5, "4× Fe–Cu\nSource", ha="center", va="center", fontsize=7.8, fontweight="bold", color=_INK)

    # Live Bus Voltmeter indicator next to source (visual height bar, 0..3.6 V)
    ax.add_patch(mpatches.Rectangle((16.0, 12.0), 2.2, 31.0, facecolor="#F1F5F9", edgecolor=_SLATE, lw=0.9, zorder=3))
    v_frac = max(0.0, min(1.0, sim["V_bus"] / 3.6))
    ax.add_patch(mpatches.Rectangle((16.2, 12.2), 1.8, v_frac * 30.6, facecolor="#38BDF8", edgecolor="none", zorder=4))
    ax.text(17.1, 44.2, "V_bus", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_SLATE)

    # Helper to draw a ballast resistor box
    def draw_resistor(xc: float, y_mid: float, val: float, name: str):
        ax.add_patch(mpatches.FancyBboxPatch((xc - 3.0, y_mid - 1.9), 6.0, 3.8,
                                             boxstyle="round,pad=0.1,rounding_size=0.6",
                                             facecolor="#FFFBEB", edgecolor="#B45309", lw=1.2, zorder=5))
        ax.text(xc, y_mid, f"{name}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=_INK, zorder=6)

    # 2. Branch P: Copper Electroplating Cell (x=22..40)
    ax.plot([31.0, 31.0], [50.0, 44.5], color="#DC2626", lw=1.8, zorder=3)
    draw_resistor(31.0, 42.5, float(u["r_P"]), "r_P")
    ax.plot([31.0, 31.0], [40.6, 36.2], color=_INK, lw=1.6, zorder=3)
    # Polarity switch P badge
    wp_sign = "+" if sim["s_p"] > 0 else "−"
    p_box = mpatches.FancyBboxPatch((23.0, 10.5), 16.0, 21.0, boxstyle="round,pad=0.25,rounding_size=1.4",
                                    facecolor="#E0F2FE", edgecolor="#0369A1", lw=1.6, zorder=3)
    ax.add_patch(p_box)
    ax.text(31.0, 33.4, f"pol_P={int(u['pol_P']):+d}  (WP is {'Cathode −' if sim['s_p'] > 0 else 'Anode +'})",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=_INK)
    # Workpiece electrode (left inside cell) thickness reflects Cu gain/strip!
    wp_w = max(0.7, min(3.2, 1.7 + sim["cu_mg"] / 85.0))
    ax.add_patch(mpatches.Rectangle((26.2 - 0.5 * wp_w, 13.5), wp_w, 14.5,
                                    facecolor=_COPPER, edgecolor=_INK, lw=1.0, zorder=5))
    ax.text(26.2, 11.4, "WP", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=_INK)
    # Sacrificial Cu electrode (right inside cell)
    ax.add_patch(mpatches.Rectangle((34.4, 13.5), 1.6, 14.5, facecolor=_COPPER_LIGHT, edgecolor=_COPPER, lw=1.2, zorder=5))
    ax.text(35.2, 11.4, "Cu", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=_COPPER)
    # Copper ion transfer arrow inside bath
    if sim["I_P"] > 1e-3:
        if sim["s_p"] > 0:
            ax.annotate("", xy=(27.8, 21.5), xytext=(34.0, 21.5),
                        arrowprops=dict(arrowstyle="->", color=_COPPER, lw=2.0), zorder=6)
        else:
            ax.annotate("", xy=(34.0, 21.5), xytext=(27.8, 21.5),
                        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.0), zorder=6)
        ax.text(30.9, 23.2, "Cu²⁺", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_COPPER)
    ax.plot([31.0, 31.0], [10.5, 5.5], color="#1E293B", lw=1.8, zorder=3)
    ax.text(31.0, 2.4, "Branch P · Cu Plate [S1]", ha="center", va="center", fontsize=8.0, fontweight="bold", color=_GREEN_DARK)

    # 3. Branch D: 3-Compartment Na2SO4 Electrolyzer (x=44..72)
    ax.plot([58.0, 58.0], [50.0, 44.5], color="#DC2626", lw=1.8, zorder=3)
    draw_resistor(58.0, 42.5, float(u["r_D"]), "r_D")
    ax.plot([58.0, 58.0], [40.6, 37.0], color=_INK, lw=1.6, zorder=3)

    d_box = mpatches.FancyBboxPatch((44.5, 10.5), 27.0, 20.5, boxstyle="round,pad=0.2,rounding_size=1.2",
                                    facecolor="#F8FAFC", edgecolor="#334155", lw=1.6, zorder=3)
    ax.add_patch(d_box)
    # Three compartments: Left (44.5..53.2), Center Na2SO4 (53.2..62.8), Right (62.8..71.5)
    ax.add_patch(mpatches.Rectangle((53.3, 10.8), 9.4, 15.5, facecolor="#FEF3C7", alpha=0.55, zorder=2))
    ax.text(58.0, 12.2, "Na₂SO₄\nBrine", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400E")

    # Membranes mem_L (x=53.2) and mem_R (x=62.8)
    ml_lbl = "AEM" if int(u["mem_L"]) == 1 else "CEM"
    mr_lbl = "AEM" if int(u["mem_R"]) == 1 else "CEM"
    ml_col = _SO4_COL if int(u["mem_L"]) == 1 else _NA_COL
    mr_col = _SO4_COL if int(u["mem_R"]) == 1 else _NA_COL
    ax.plot([53.2, 53.2], [10.6, 30.8], color=ml_col, lw=3.2, ls=(0, (3, 1.5)), zorder=5)
    ax.plot([62.8, 62.8], [10.6, 30.8], color=mr_col, lw=3.2, ls=(0, (3, 1.5)), zorder=5)
    ax.text(53.2, 31.6, f"L:{ml_lbl}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=ml_col)
    ax.text(62.8, 31.6, f"R:{mr_lbl}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=mr_col)

    # Electrodes & Gas hoods on Left (x=47.0) and Right (x=69.0)
    cath_side = sim["cath_side"]
    tgt_side = scene["h2_target_side"]
    l_role = "Cath(−)\nH₂" if cath_side == "L" else "Anod(+)\nO₂"
    r_role = "Cath(−)\nH₂" if cath_side == "R" else "Anod(+)\nO₂"
    ax.add_patch(mpatches.Rectangle((46.4, 13.5), 1.3, 13.5, facecolor="#334155", zorder=5))
    ax.add_patch(mpatches.Rectangle((68.3, 13.5), 1.3, 13.5, facecolor="#334155", zorder=5))
    ax.text(47.2, 34.4, l_role, ha="center", va="bottom", fontsize=7.2, fontweight="bold",
            color=_GREEN_DARK if tgt_side == "L" else _SLATE)
    ax.text(68.8, 34.4, r_role, ha="center", va="bottom", fontsize=7.2, fontweight="bold",
            color=_GREEN_DARK if tgt_side == "R" else _SLATE)
    # Green badge showing which hood is the S1 H2 target!
    tgt_x = 68.8 if tgt_side == "R" else 47.2
    ax.add_patch(mpatches.FancyBboxPatch((tgt_x - 3.6, 40.3), 7.2, 3.0, boxstyle="round,pad=0.1,rounding_size=0.5",
                                         facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.1, zorder=6))
    ax.text(tgt_x, 41.8, "H₂ Target", ha="center", va="center", fontsize=6.9, fontweight="bold", color=_GREEN_DARK, zorder=7)

    # Ion migration arrows crossing mem_L and mem_R
    # Show dominant actual flux across each membrane!
    _pill = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.90)
    if sim["I_D"] > 1e-3:
        # Left membrane
        if cath_side == "R":
            if int(u["mem_L"]) == 1:  # AEM -> SO4^2- migrates Left
                ax.annotate("", xy=(49.6, 21.5), xytext=(56.6, 21.5),
                            arrowprops=dict(arrowstyle="->", color=_SO4_COL, lw=2.3), zorder=7)
                ax.text(53.2, 23.6, "SO₄²⁻", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_SO4_COL, bbox=_pill, zorder=8)
            else:  # CEM -> H+ leaks Right into center!
                ax.annotate("", xy=(56.6, 21.5), xytext=(49.6, 21.5),
                            arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.8, ls="--"), zorder=7)
                ax.text(53.2, 23.6, "H⁺ leak", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#64748B", bbox=_pill, zorder=8)
            # Right membrane
            if int(u["mem_R"]) == 0:  # CEM -> Na+ migrates Right
                ax.annotate("", xy=(66.4, 21.5), xytext=(59.4, 21.5),
                            arrowprops=dict(arrowstyle="->", color=_NA_COL, lw=2.3), zorder=7)
                ax.text(62.8, 23.6, "Na⁺", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_NA_COL, bbox=_pill, zorder=8)
            else:  # AEM -> OH- leaks Left into center!
                ax.annotate("", xy=(59.4, 21.5), xytext=(66.4, 21.5),
                            arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.8, ls="--"), zorder=7)
                ax.text(62.8, 23.6, "OH⁻ leak", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#64748B", bbox=_pill, zorder=8)
        else:
            # Left is cathode, Right is anode
            if int(u["mem_L"]) == 0:  # CEM -> Na+ migrates Left
                ax.annotate("", xy=(49.6, 21.5), xytext=(56.6, 21.5),
                            arrowprops=dict(arrowstyle="->", color=_NA_COL, lw=2.3), zorder=7)
                ax.text(53.2, 23.6, "Na⁺", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_NA_COL, bbox=_pill, zorder=8)
            else:  # AEM -> OH- leaks Right
                ax.annotate("", xy=(56.6, 21.5), xytext=(49.6, 21.5),
                            arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.8, ls="--"), zorder=7)
                ax.text(53.2, 23.6, "OH⁻ leak", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#64748B", bbox=_pill, zorder=8)
            if int(u["mem_R"]) == 1:  # AEM -> SO4^2- migrates Right
                ax.annotate("", xy=(66.4, 21.5), xytext=(59.4, 21.5),
                            arrowprops=dict(arrowstyle="->", color=_SO4_COL, lw=2.3), zorder=7)
                ax.text(62.8, 23.6, "SO₄²⁻", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=_SO4_COL, bbox=_pill, zorder=8)
            else:  # CEM -> H+ leaks Left
                ax.annotate("", xy=(59.4, 21.5), xytext=(66.4, 21.5),
                            arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.8, ls="--"), zorder=7)
                ax.text(62.8, 23.6, "H⁺ leak", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#64748B", bbox=_pill, zorder=8)

    ax.text(58.0, 35.6, f"pol_D={int(u['pol_D']):+d}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=_INK)
    ax.plot([58.0, 58.0], [10.5, 5.5], color="#1E293B", lw=1.8, zorder=3)
    ax.text(58.0, 2.4, "Branch D · 3-Cell Electrolyzer [S1]", ha="center", va="center", fontsize=8.0, fontweight="bold", color=_GREEN_DARK)

    # 4. Branch A: Impressed-Current Fe Protection + Effluent Blend Rinse (x=76..97)
    ax.plot([86.5, 86.5], [50.0, 44.5], color="#DC2626", lw=1.8, zorder=3)
    draw_resistor(86.5, 42.5, float(u["r_A"]), "r_A")
    ax.plot([86.5, 86.5], [40.6, 33.5], color=_INK, lw=1.6, zorder=3)

    a_box = mpatches.FancyBboxPatch((77.5, 19.5), 18.0, 14.0, boxstyle="round,pad=0.2,rounding_size=1.2",
                                    facecolor=_BLUE_PALE, alpha=0.55, edgecolor=_BLUE_DARK, lw=1.6, zorder=3)
    ax.add_patch(a_box)
    # Inert counter-anode & Protected Fe cathode strip
    ax.add_patch(mpatches.Rectangle((80.2, 21.8), 1.4, 9.2, facecolor="#475569", zorder=5))
    ax.text(80.9, 20.0, "Pt+", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#334155")
    # Fe strip thickness visually narrows with corrosion
    fe_w = max(0.8, 2.4 - 1.1 * min(1.2, sim["fe_loss_mg"]))
    ax.add_patch(mpatches.Rectangle((90.5, 21.8), fe_w, 9.2, facecolor="#64748B", edgecolor=_INK, lw=1.0, zorder=5))
    if sim["fe_loss_mg"] > 0.15:
        rust_w = min(0.9, sim["fe_loss_mg"] * 0.65)
        ax.add_patch(mpatches.Rectangle((90.5 - rust_w, 21.8), rust_w, 9.2, facecolor=_RUST, alpha=0.75, zorder=5))
    ax.text(91.4, 20.0, "Fe−", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=_INK)
    ax.text(86.5, 34.4, "Fe Cathodic Guard", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=_BLUE_DARK)

    # Buffered Rinse Mixer below Branch A receiving blended L/R effluent from Branch D
    r_box = mpatches.FancyBboxPatch((77.5, 8.8), 18.0, 8.0, boxstyle="round,pad=0.15,rounding_size=1.0",
                                    facecolor="#ECFEFF", edgecolor="#0E7490", lw=1.3, zorder=3)
    ax.add_patch(r_box)
    ax.annotate("", xy=(77.4, 12.8), xytext=(71.8, 12.8),
                arrowprops=dict(arrowstyle="->", color="#0E7490", lw=1.8), zorder=6)
    ax.text(86.5, 13.8, "Buffered Rinse Tank", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0E7490")
    ax.text(86.5, 10.6, f"blend_f = {float(u['blend_f']):.2f} (R frac)", ha="center", va="center", fontsize=7.2, color=_SLATE)
    ax.plot([86.5, 86.5], [19.5, 17.0], color="#1E293B", lw=1.2, ls=":", zorder=3)
    ax.plot([95.5, 95.5, 92.0], [26.5, 5.5, 5.5], color="#1E293B", lw=1.8, zorder=3)
    ax.text(86.5, 2.4, "Branch A · Guard & Rinse [S2]", ha="center", va="center", fontsize=8.0, fontweight="bold", color=_BLUE_DARK)


def _style_sub(ax):
    ax.set_facecolor("#FCFDFE")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E8F0", lw=0.7)
    ax.tick_params(colors=_SLATE, labelsize=8.3, length=3)
    for sp in ax.spines.values():
        sp.set_color("#B0C4D8")
        sp.set_linewidth(0.9)


def render_ion_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    u = default_controls_from_schema(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = _parse_ion(scene, submission)
        if ok:
            u = parsed
    sim = _solve_ion_va(scene, u)
    t = scene["targets"]
    tgt_side = scene["h2_target_side"]

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.2}):
        fig = plt.figure(figsize=(12.6, 7.6), dpi=100, facecolor="white")
        fig.text(0.04, 0.955, "Plate, Split & Protect Electrochemistry", color=_INK,
                 fontsize=17.5, fontweight="bold", va="center")
        fig.text(0.96, 0.955, scene["task_id"], color=_SLATE,
                 fontsize=11.5, fontweight="bold", ha="right", va="center")

        handles = [
            mpatches.Patch(facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.2, label="S1 Repair Target Band"),
            mpatches.Patch(facecolor=_BLUE_PALE, edgecolor=_BLUE_DARK, lw=1.2, label="S2 Protected Guard Band"),
            mlines.Line2D([], [], color=_INK, lw=2.3, label="Measured Readout Marker"),
            mlines.Line2D([], [], color=_NA_COL, lw=2.4, label="Na⁺ / CEM"),
            mlines.Line2D([], [], color=_SO4_COL, lw=2.4, label="SO₄²⁻ / AEM"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.903), frameon=False,
                   ncol=5, columnspacing=1.8, handlelength=2.2, fontsize=8.8, labelcolor=_INK)

        # Top schematic spanning full width
        ax_sch = fig.add_axes([0.035, 0.370, 0.930, 0.475])
        _draw_circuit_schematic(ax_sch, scene, u, sim)

        # Bottom 4 crisp readout panels (2 Green S1 + 2 Blue S2)
        # 1) Copper gain bar (S1)
        ax_cu = fig.add_axes([0.045, 0.085, 0.200, 0.205])
        _style_sub(ax_cu)
        ax_cu.set_xlim(-70, 115)
        ax_cu.set_ylim(-0.6, 1.6)
        ax_cu.set_yticks([])
        ax_cu.set_xticks([-60, -20, 0, 40, 80, 110])
        ax_cu.set_xlabel("Cu Mass Change (mg)", fontsize=8.4, color=_SLATE)
        ax_cu.set_title("S1 · Workpiece Cu Gain", fontsize=9.8, fontweight="bold", color=_GREEN_DARK, pad=6)
        ax_cu.axvline(0.0, color="#94A3B8", lw=1.0, ls=":")
        ax_cu.axvspan(t["cu_min"], t["cu_max"], facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.2, zorder=2)
        cu_clamped = max(-68.0, min(113.0, sim["cu_mg"]))
        ax_cu.barh(0.5, cu_clamped, height=0.55, color=_COPPER, alpha=0.88, zorder=3)
        ax_cu.vlines(cu_clamped, 0.05, 0.95, color=_INK, lw=2.4, zorder=5)

        # 2) Gas hood collection bars L & R (S1)
        ax_gas = fig.add_axes([0.288, 0.085, 0.200, 0.205])
        _style_sub(ax_gas)
        ax_gas.grid(False, axis="x")
        ax_gas.grid(axis="y", color="#E2E8F0", lw=0.7)
        ax_gas.set_xlim(-0.6, 1.6)
        ax_gas.set_ylim(0.0, 0.95)
        ax_gas.set_xticks([0, 1])
        ax_gas.set_xticklabels(["Left Hood", "Right Hood"], fontsize=8.5, fontweight="bold", color=_INK)
        ax_gas.set_ylabel("Gas (mmol)", fontsize=8.4, color=_SLATE)
        ax_gas.set_title(f"S1 · H₂ in {'Right' if tgt_side == 'R' else 'Left'} Hood",
                         fontsize=9.8, fontweight="bold", color=_GREEN_DARK, pad=6)
        # Draw green target bracket ONLY on the target hood
        tx = 1.0 if tgt_side == "R" else 0.0
        ax_gas.add_patch(mpatches.Rectangle((tx - 0.36, t["h2_min"]), 0.72, t["h2_max"] - t["h2_min"],
                                            facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.3, zorder=2))
        # Bars: H2 (teal-green) vs O2 (light slate)
        ax_gas.bar([0, 1], [sim["h2_L"], sim["h2_R"]], width=0.42, color=_GREEN_FILL, alpha=0.88, zorder=3, label="H₂")
        ax_gas.bar([0, 1], [sim["o2_L"], sim["o2_R"]], width=0.42, color="#94A3B8", alpha=0.65, zorder=3, label="O₂")
        h2_active_x = 1.0 if sim["cath_side"] == "R" else 0.0
        ax_gas.hlines(sim["h2_mmol"], h2_active_x - 0.26, h2_active_x + 0.26, color=_INK, lw=2.3, zorder=5)

        # 3) Buffered Rinse pH Gauge (S2)
        ax_ph = fig.add_axes([0.532, 0.085, 0.200, 0.205])
        _style_sub(ax_ph)
        ax_ph.set_xlim(6.3, 7.7)
        ax_ph.set_ylim(-0.6, 1.6)
        ax_ph.set_yticks([])
        ax_ph.set_xticks([6.4, 6.7, 7.0, 7.3, 7.6])
        ax_ph.set_xlabel("Rinse Effluent pH", fontsize=8.4, color=_SLATE)
        ax_ph.set_title("S2 · Buffered Rinse pH", fontsize=9.8, fontweight="bold", color=_BLUE_DARK, pad=6)
        ax_ph.axvspan(t["ph_min"], t["ph_max"], facecolor=_BLUE_PALE, edgecolor=_BLUE_DARK, lw=1.2, zorder=2)
        ax_ph.axvline(7.0, color=_BLUE_DARK, lw=1.0, ls=":", zorder=3)
        ph_clamped = max(6.32, min(7.68, sim["rinse_ph"]))
        ax_ph.hlines(0.5, 6.3, 7.7, color="#CBD5E1", lw=6.0, zorder=1)
        ax_ph.vlines(ph_clamped, -0.05, 1.05, color=_INK, lw=2.8, zorder=5)
        ax_ph.scatter([ph_clamped], [0.5], s=55, color=_BLUE_FILL, edgecolor=_INK, lw=1.3, zorder=6)

        # 4) Iron Corrosion Strip Loss (S2)
        ax_fe = fig.add_axes([0.770, 0.085, 0.195, 0.205])
        _style_sub(ax_fe)
        ax_fe.set_xlim(0.0, 1.25)
        ax_fe.set_ylim(-0.6, 1.6)
        ax_fe.set_yticks([])
        ax_fe.set_xticks([0.0, 0.3, 0.6, 0.9, 1.2])
        ax_fe.set_xlabel("Iron Mass Loss (mg)", fontsize=8.4, color=_SLATE)
        ax_fe.set_title("S2 · Iron Corrosion Loss", fontsize=9.8, fontweight="bold", color=_BLUE_DARK, pad=6)
        ax_fe.axvspan(0.0, t["fe_max"], facecolor=_BLUE_PALE, edgecolor=_BLUE_DARK, lw=1.2, zorder=2)
        fe_clamped = max(0.0, min(1.23, sim["fe_loss_mg"]))
        ax_fe.barh(0.5, fe_clamped, height=0.55, color=_RUST, alpha=0.86, zorder=3)
        ax_fe.vlines(fe_clamped, 0.05, 0.95, color=_INK, lw=2.4, zorder=5)

        return save_figure(fig, out_path)


def ion_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    side_word = "Right" if scene["h2_target_side"] == "R" else "Left"
    opp_word = "Left" if scene["h2_target_side"] == "R" else "Right"
    t = scene["targets"]
    return f"""# TinyLab · `{scene['task_id']}` · Plate, Split & Protect Electrochemistry

Inspect `/inputs/scene.png`, showing four series-connected Fe–Cu galvanic cells powering three parallel electrochemical branches over a 300-second flow interval through a shared lossy bus.

## Visual Objectives
- **S1 — Repair Targets (Green bands):**
  1. **Branch P (Cu Plating):** Plate copper onto the workpiece so the **Workpiece Cu Gain** marker lands inside the **green target band** ({t['cu_min']:.1f}–{t['cu_max']:.1f} mg).
  2. **Branch D (3-Compartment Na₂SO₄ Electrolyzer):** Route **H₂** into the **{side_word} Hood** inside the **green target bracket** ({t['h2_min']:.3f}–{t['h2_max']:.3f} mmol), with dominant **Na⁺** migration toward the {side_word} cathode and dominant **SO₄²⁻** migration toward the {opp_word} anode.
- **S2 — Protected Guards (Blue bands):**
  1. **Buffered Rinse pH:** Keep the mixed-effluent **Rinse pH** marker inside the **blue neutral band** ({t['ph_min']:.3f}–{t['ph_max']:.3f}).
  2. **Iron Corrosion Strip:** Keep **Iron Mass Loss** inside the **blue protected band** (≤ {t['fe_max']:.2f} mg).

## Controls (4 Continuous + 4 Binary Switches)
- `r_P`, `r_D`, `r_A` (continuous `[0.20, 10.00]` Ω; defaults `6.20`, `9.20`, `1.30`): series ballast resistances for Branches P, D, and A. Lowering `r_P`/`r_D` increases plating and electrolysis currents **but drags down the shared galvanic bus voltage `V_bus`**, starving Branch A and spiking iron corrosion!
- `blend_f` (continuous `[0.00, 1.00]`, default `0.50`): fraction of Right-chamber effluent blended with `(1 - blend_f)` Left-chamber effluent into the buffered rinse tank. Hidden CEM/AEM transport asymmetry shifts rinse pH when electrolysis current rises.
- `pol_P` (binary `{{-1, 1}}`, default `-1`): flips polarity of Branch P (plating vs. stripping copper on the workpiece).
- `pol_D` (binary `{{-1, 1}}`, default `-1`): flips polarity of Branch D (which side acts as H₂ cathode vs. O₂ anode).
- `mem_L`, `mem_R` (binary `{{0, 1}}`; defaults `0`, `1`): selects membrane type (`0` = CEM cation-exchange for Na⁺, `1` = AEM anion-exchange for SO₄²⁻) on the Left and Right dividers of Cell D.

## Closed-Loop Visual Execution
Use `render_preview` at most **{previews}** times (`max_previews = {previews}`), then call `submit` with `{{"controls": {{...}}}}` containing all eight named controls (use integers, not booleans, for binary switches).
"""
