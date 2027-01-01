"""Family 32 (MKT) · Interdependent Staple-Market Equilibrium.

With x = 100 log(P/100), each staple market has nonlinear CES-like own-price
curvature in both supply and demand, nonlinear cross-price substitution across
markets, diminishing fiscal pass-through on producer policies, and three
discrete policy switches: an oil ceiling regime (3 levels), a wheat import-quota
and price-floor switch (2 levels), and a cross-border trade regime (3 levels,
18 discrete regimes total) that alters the cross-elasticity network, buffer
transmission, and trade demand shocks. At a binding ceiling or floor, the short
side trades.

V_A solves the nonlinear complementarity problem in log-price space via
active-set enumeration with damped Newton iterations to <1e-12.
V_B independently solves the equilibrium in level (P, Q) index space via
Gauss-Seidel sweeps over a calibrated 1601-point price raster and verifies all
target boxes, protected price corridors, and shortage bounds geometrically.
"""
from __future__ import annotations

import itertools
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

from ..common import make_verdict as _make_verdict, save_figure as _save_figure, stable_seed as _stable_seed
from ..controls import default_controls_from_schema as _defaults, parse_typed_controls as _parse_typed_controls

__all__ = ["generate_mkt_instance", "render_mkt_scene", "verify_mkt", "mkt_instruction"]

_MARKETS = ("Maize", "Rice", "Cooking oil", "Wheat")
# Cross-elasticity scale, maize box half-width, protected price radii, oil gap limit.
_LEVELS = {
    "moderate": (1.00, 1.05, [2.10, 2.45, 2.80], 0.72),
    "hard":     (1.16, 0.82, [1.75, 2.10, 2.35], 0.58),
    "extreme":  (1.30, 0.65, [1.50, 1.80, 2.00], 0.45),
}
_EPS = 1e-8  # Inclusive edges, in log points, well below one display pixel.
_CROSS_SCALE = 14.0
_PASS_SCALE_M = 50.0
_PASS_SCALE_O = 40.0
_GRID_LO, _GRID_HI, _GRID_N = 18.0, 280.0, 1601
_P_GRID = np.linspace(_GRID_LO, _GRID_HI, _GRID_N)
_X_GRID = 100.0 * np.log(_P_GRID / 100.0)
_POS_MASK = _X_GRID >= 0.0
_XG2 = (_X_GRID * _X_GRID) / 100.0


def _schema() -> List[Dict[str, Any]]:
    return [
        {"name": "u1", "type": "continuous", "min": -50.0, "max": 50.0, "default": 0.0},
        {"name": "u2", "type": "continuous", "min": -16.0, "max": 16.0, "default": 0.0},
        {"name": "u3", "type": "continuous", "min": -16.0, "max": 16.0, "default": 0.0},
        {"name": "u4", "type": "continuous", "min": -16.0, "max": 16.0, "default": 0.0},
        {"name": "u5", "type": "continuous", "min": -10.0, "max": 10.0, "default": 0.0},
        {"name": "oil_cap_regime", "type": "categorical", "choices": [0, 1, 2], "default": 1},
        {"name": "wheat_floor_regime", "type": "categorical", "choices": [0, 1], "default": 0},
        {"name": "trade_regime", "type": "categorical", "choices": [0, 1, 2], "default": 0},
    ]


def _parse(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return _parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid control object or unrepresentable number", {}


def _pass_through(val: float, lam: float, scale: float) -> float:
    return val / (1.0 + lam * abs(val) / scale)


def _inv_pass_through(eff: float, lam: float, scale: float) -> Optional[float]:
    denom = 1.0 - lam * abs(eff) / scale
    if denom <= 1e-6:
        return None
    return eff / denom


def _psi_scalar(x: float, kappa: float) -> float:
    ax = abs(x)
    return x + kappa * (x * ax) / (ax + _CROSS_SCALE)


def _psi_deriv_scalar(x: float, kappa: float) -> float:
    ax = abs(x)
    denom = ax + _CROSS_SCALE
    return 1.0 + kappa * (ax * (ax + 2.0 * _CROSS_SCALE)) / (denom * denom)


def _quad_term_scalar(x: float, c_pos: float, c_neg: float) -> float:
    return (c_pos * x * x if x >= 0.0 else -c_neg * x * x) / 100.0


def _quad_term_vec(x: np.ndarray, c_pos: np.ndarray, c_neg: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, c_pos * x * x, -c_neg * x * x) / 100.0


def _effective_shifts(h: Dict[str, Any], u: Dict[str, Any]) -> np.ndarray:
    r = int(u["trade_regime"])
    b = h["buffer_weights_regimes"][r]
    lams = h["pass_friction"]
    border_eff = _pass_through(float(u["u5"]), float(lams[4]), _PASS_SCALE_O)
    v = np.empty(4, dtype=float)
    for i in range(4):
        scale = _PASS_SCALE_M if i == 0 else _PASS_SCALE_O
        v[i] = _pass_through(float(u[f"u{i+1}"]), float(lams[i]), scale) + float(b[i]) * border_eff
    if int(u["wheat_floor_regime"]) == 1:
        v[3] -= float(h["quota_cut"])
    return v


def _supply_log(h: Dict[str, Any], x: np.ndarray, v: np.ndarray) -> np.ndarray:
    alpha = np.asarray(h["alpha"], dtype=float)
    cs_p = np.asarray(h["cs_pos"], dtype=float)
    cs_n = np.asarray(h["cs_neg"], dtype=float)
    return alpha * x + _quad_term_vec(x, cs_p, cs_n) + v


def _demand_log(h: Dict[str, Any], x: np.ndarray, trade_regime: int) -> np.ndarray:
    beta = np.asarray(h["beta"], dtype=float)
    cd_p = np.asarray(h["cd_pos"], dtype=float)
    cd_n = np.asarray(h["cd_neg"], dtype=float)
    kappa = np.asarray(h["cross_curv"], dtype=float)
    e = np.asarray(h["E_regimes"][trade_regime], dtype=float)
    delta = np.asarray(h["trade_shocks"][trade_regime], dtype=float)
    ax = np.abs(x)
    psi = x + kappa * (x * ax) / (ax + _CROSS_SCALE)
    return -beta * x - _quad_term_vec(x, cd_p, cd_n) + e @ psi + delta


def _inv_clear_scalar(h: Dict[str, Any], i: int, rhs: float) -> float:
    """Invert f_i(x) = (alpha_i + beta_i) x + (c_s + c_d) x|x|/100 = rhs."""
    a = float(h["alpha"][i]) + float(h["beta"][i])
    c = (float(h["cs_pos"][i]) + float(h["cd_pos"][i])) if rhs >= 0.0 else (
        float(h["cs_neg"][i]) + float(h["cd_neg"][i])
    )
    disc = a * a + 0.04 * c * abs(rhs)
    return (2.0 * rhs) / (a + math.sqrt(disc))


def _solve_va(h: Dict[str, Any], u: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V_A: exact nonlinear active-set complementarity solver via damped Newton."""
    r = int(u["trade_regime"])
    v = _effective_shifts(h, u)
    e = np.asarray(h["E_regimes"][r], dtype=float)
    delta = np.asarray(h["trade_shocks"][r], dtype=float)
    alpha = np.asarray(h["alpha"], dtype=float)
    beta = np.asarray(h["beta"], dtype=float)
    cs_p = np.asarray(h["cs_pos"], dtype=float)
    cs_n = np.asarray(h["cs_neg"], dtype=float)
    cd_p = np.asarray(h["cd_pos"], dtype=float)
    cd_n = np.asarray(h["cd_neg"], dtype=float)
    kappa = np.asarray(h["cross_curv"], dtype=float)
    a_lin = alpha + beta
    c_pos = cs_p + cd_p
    c_neg = cs_n + cd_n

    def _eval_sd(xv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xv2 = (xv * xv) / 100.0
        pos = xv >= 0.0
        sv = alpha * xv + np.where(pos, cs_p * xv2, -cs_n * xv2) + v
        axv = np.abs(xv)
        psi = xv + kappa * (xv * axv) / (axv + _CROSS_SCALE)
        dv = -beta * xv - np.where(pos, cd_p * xv2, -cd_n * xv2) + e @ psi + delta
        return sv, dv

    oil_reg = int(u["oil_cap_regime"])
    wheat_reg = int(u["wheat_floor_regime"])
    cap = float(h["oil_caps"][oil_reg]) if oil_reg else None
    floor = float(h["wheat_floor"]) if wheat_reg else None

    oil_cases = (False, True) if cap is not None else (False,)
    wheat_cases = (False, True) if floor is not None else (False,)

    best_state = None
    best_viol = float("inf")

    for oil_binds, wheat_binds in itertools.product(oil_cases, wheat_cases):
        x = np.zeros(4, dtype=float)
        if oil_binds and cap is not None:
            x[2] = cap
        if wheat_binds and floor is not None:
            x[3] = floor
        free_idx = [
            i for i in range(4)
            if not ((i == 2 and oil_binds) or (i == 3 and wheat_binds))
        ]
        if free_idx:
            for _ in range(40):
                s, d = _eval_sd(x)
                g = (s - d)[free_idx]
                if float(np.max(np.abs(g))) < 1e-13:
                    break
                ax = np.abs(x)
                diag = a_lin + 0.02 * np.where(x >= 0.0, c_pos, c_neg) * ax
                denom = ax + _CROSS_SCALE
                psi_d = 1.0 + kappa * (ax * (ax + 2.0 * _CROSS_SCALE)) / (denom * denom)
                J = -e * psi_d[None, :]
                np.fill_diagonal(J, diag)
                step = np.linalg.solve(J[np.ix_(free_idx, free_idx)], -g)
                g_norm2 = float(np.dot(g, g))
                t = 1.0
                for _ in range(16):
                    x_try = x.copy()
                    x_try[free_idx] = x[free_idx] + t * step
                    s_try, d_try = _eval_sd(x_try)
                    g_try = (s_try - d_try)[free_idx]
                    if float(np.dot(g_try, g_try)) <= (1.0 - 1e-4 * t) * g_norm2 or float(np.max(np.abs(g_try))) < 1e-13:
                        x = x_try
                        break
                    t *= 0.5
                else:
                    x[free_idx] += t * step

        s, d = _eval_sd(x)
        viol = 0.0
        if cap is not None:
            viol = max(viol, float(s[2] - d[2]) if oil_binds else float(x[2] - cap))
        if floor is not None:
            viol = max(viol, float(d[3] - s[3]) if wheat_binds else float(floor - x[3]))
        if viol <= 1e-10:
            return x, s, d
        if viol < best_viol:
            best_viol = viol
            best_state = (x, s, d)

    if best_state is not None and best_viol < 1e-7:
        return best_state
    raise ArithmeticError(f"inconsistent market constraints (viol={best_viol:.3e})")


def _log_checks(scene: Dict[str, Any], state: Tuple[np.ndarray, np.ndarray, np.ndarray], slack: float = _EPS) -> Tuple[bool, bool]:
    x, s, d = state
    mp, mq = float(scene["maize_target"][0]), float(scene["maize_target"][1])
    mr = float(scene["maize_radius"]) + slack
    q_maize = min(float(s[0]), float(d[0]))
    local = (abs(float(x[0]) - mp) <= mr) and (abs(q_maize - mq) <= mr)
    radii = scene["price_radii"]
    protected = (
        all(abs(float(x[i + 1])) <= float(radii[i]) + slack for i in range(3))
        and (float(d[2] - s[2]) <= float(scene["oil_gap_limit"]) + slack)
    )
    return bool(local), bool(protected)


def _level(value: float) -> float:
    return 100.0 * math.exp(float(value) / 100.0)


def _supply_level_scalar(h: Dict[str, Any], i: int, p: float, v_i: float) -> float:
    xi = 100.0 * math.log(p / 100.0)
    si = float(h["alpha"][i]) * xi + _quad_term_scalar(xi, float(h["cs_pos"][i]), float(h["cs_neg"][i])) + v_i
    return 100.0 * math.exp(si / 100.0)


def _unit_demand_level_scalar(h: Dict[str, Any], i: int, p: float) -> float:
    xi = 100.0 * math.log(p / 100.0)
    di = -float(h["beta"][i]) * xi - _quad_term_scalar(xi, float(h["cd_pos"][i]), float(h["cd_neg"][i]))
    return 100.0 * math.exp(di / 100.0)


def _scan_curves_vb(h: Dict[str, Any], u: Dict[str, Any]) -> np.ndarray:
    """V_B: independent Gauss-Seidel solver on a 1601-point price raster in level (P, Q) space."""
    r = int(u["trade_regime"])
    v = _effective_shifts(h, u)
    e = h["E_regimes"][r]
    delta = h["trade_shocks"][r]
    kappa = h["cross_curv"]
    alpha = h["alpha"]
    beta = h["beta"]
    cs_p = h["cs_pos"]
    cs_n = h["cs_neg"]
    cd_p = h["cd_pos"]
    cd_n = h["cd_neg"]

    supply_grid = np.empty((4, _GRID_N), dtype=float)
    unit_demand_grid = np.empty((4, _GRID_N), dtype=float)
    for i in range(4):
        qs_log = alpha[i] * _X_GRID + np.where(_POS_MASK, cs_p[i] * _XG2, -cs_n[i] * _XG2) + v[i]
        qd_log = -beta[i] * _X_GRID - np.where(_POS_MASK, cd_p[i] * _XG2, -cd_n[i] * _XG2)
        supply_grid[i] = 100.0 * np.exp(qs_log / 100.0)
        unit_demand_grid[i] = 100.0 * np.exp(qd_log / 100.0)

    oil_reg = int(u["oil_cap_regime"])
    wheat_reg = int(u["wheat_floor_regime"])
    p_cap = _level(h["oil_caps"][oil_reg]) if oil_reg else None
    p_floor = _level(h["wheat_floor"]) if wheat_reg else None

    prices = [100.0, 100.0, 100.0, 100.0]
    x_cur = [0.0, 0.0, 0.0, 0.0]
    psi_cur = [0.0, 0.0, 0.0, 0.0]

    for _ in range(160):
        max_change = 0.0
        for i in range(4):
            row_e = e[i]
            cross = delta[i]
            for j in range(4):
                if j != i and row_e[j]:
                    cross += row_e[j] * psi_cur[j]
            mult = math.exp(cross / 100.0)

            span = supply_grid[i] - mult * unit_demand_grid[i]
            idx = int(np.searchsorted(span, 0.0))
            if idx <= 0:
                p_new = _GRID_LO
            elif idx >= _GRID_N:
                p_new = _GRID_HI
            else:
                lo_p, hi_p = float(_P_GRID[idx - 1]), float(_P_GRID[idx])
                f_lo, f_hi = float(span[idx - 1]), float(span[idx])
                p_new = lo_p + (-f_lo) * (hi_p - lo_p) / max(f_hi - f_lo, 1e-30)
                ai, bi = alpha[i], beta[i]
                csp, csn = cs_p[i], cs_n[i]
                cdp, cdn = cd_p[i], cd_n[i]
                vi = float(v[i])
                for _ in range(2):
                    xi = 100.0 * math.log(p_new / 100.0)
                    qs_v = 100.0 * math.exp((ai * xi + (csp * xi * xi if xi >= 0.0 else -csn * xi * xi) / 100.0 + vi) / 100.0)
                    qd_v = mult * 100.0 * math.exp((-bi * xi - (cdp * xi * xi if xi >= 0.0 else -cdn * xi * xi) / 100.0) / 100.0)
                    f_mid = qs_v - qd_v
                    if abs(f_mid) < 1e-11:
                        break
                    if f_mid < 0.0:
                        lo_p, f_lo = p_new, f_mid
                    else:
                        hi_p, f_hi = p_new, f_mid
                    denom = f_hi - f_lo
                    if denom <= 1e-30:
                        p_new = 0.5 * (lo_p + hi_p)
                    else:
                        p_try = lo_p + (-f_lo) * (hi_p - lo_p) / denom
                        p_new = p_try if (lo_p < p_try < hi_p) else 0.5 * (lo_p + hi_p)

            if i == 2 and p_cap is not None and p_new > p_cap:
                p_new = p_cap
            elif i == 3 and p_floor is not None and p_new < p_floor:
                p_new = p_floor
            diff = abs(p_new - prices[i])
            if diff > max_change:
                max_change = diff
            prices[i] = p_new
            xi_new = 100.0 * math.log(p_new / 100.0)
            x_cur[i] = xi_new
            psi_cur[i] = _psi_scalar(xi_new, kappa[i])
        if max_change < 1e-10:
            break

    supplied = np.empty(4, dtype=float)
    wanted = np.empty(4, dtype=float)
    for i in range(4):
        row_e = e[i]
        cross = delta[i]
        for j in range(4):
            if j != i and row_e[j]:
                cross += row_e[j] * psi_cur[j]
        mult = math.exp(cross / 100.0)
        supplied[i] = _supply_level_scalar(h, i, prices[i], float(v[i]))
        wanted[i] = mult * _unit_demand_level_scalar(h, i, prices[i])
    return np.array([prices, supplied, wanted], dtype=float)


def _geometry_checks(scene: Dict[str, Any], curves: np.ndarray) -> Tuple[bool, bool]:
    prices, supplied, wanted = curves
    mp, mq = float(scene["maize_target"][0]), float(scene["maize_target"][1])
    q_trade = min(float(supplied[0]), float(wanted[0]))
    radius = float(scene["maize_radius"]) + _EPS
    local = (
        _level(mp - radius) <= float(prices[0]) <= _level(mp + radius)
        and _level(mq - radius) <= q_trade <= _level(mq + radius)
    )
    bands = np.exp((np.asarray(scene["price_radii"], dtype=float) + _EPS) / 100.0)
    inside = (prices[1:] >= 100.0 / bands) & (prices[1:] <= 100.0 * bands)
    max_span = float(supplied[2]) * math.expm1((float(scene["oil_gap_limit"]) + _EPS) / 100.0)
    return bool(local), bool(inside.all() and (float(wanted[2] - supplied[2]) <= max_span))


def _indices(state: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    return 100.0 * np.exp(np.asarray(state, dtype=float) / 100.0)


def verify_mkt(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return _make_verdict(
            s0_valid=False, s1_local_fix=False, s2_preservation=False,
            s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
            details={"error": msg},
        )
    state = _solve_va(scene["hidden"], u)
    local, protected = _log_checks(scene, state)
    curves = _scan_curves_vb(scene["hidden"], u)
    box, corridors = _geometry_checks(scene, curves)
    faithful = bool(np.allclose(_indices(state), curves, rtol=0.0, atol=1e-6))
    return _make_verdict(
        s0_valid=True,
        s1_local_fix=local,
        s2_preservation=protected,
        s3_visual_fidelity=faithful,
        verifier_a_pass=local and protected,
        verifier_b_pass=box and corridors,
        details={
            "geometry_target": box,
            "geometry_protected": corridors,
            "oil_cap_binding": bool(state[2][2] > state[1][2] + 1e-8),
            "wheat_floor_binding": bool(state[1][3] > state[2][3] + 1e-8),
            "trade_regime": int(u["trade_regime"]),
        },
    )


def _cap_row_contraction(
    rows: List[List[float]],
    alpha: List[float],
    beta: List[float],
    kappa: List[float],
    rho_max: float = 0.84,
) -> List[List[float]]:
    """Scale any row whose worst-case cross-derivative sum exceeds rho_max * (alpha + beta)."""
    out = []
    for i, row in enumerate(rows):
        weighted = sum(abs(row[j]) * (1.0 + max(0.0, kappa[j])) for j in range(4) if j != i)
        limit = rho_max * (alpha[i] + beta[i])
        factor = (limit / weighted) if weighted > limit else 1.0
        out.append([round(v * factor, 3) if j != i else 0.0 for j, v in enumerate(row)])
    return out


def _build_elasticity_regimes(
    rng: random.Random,
    scale: float,
    alpha: List[float],
    beta: List[float],
    kappa: List[float],
) -> List[List[List[float]]]:
    """Generate 3 distinct cross-elasticity networks for domestic, regional bloc, and export-tariff regimes."""
    def link(lo: float = 0.08, hi: float = 0.18) -> float:
        return rng.choice((-1, 1)) * rng.uniform(lo, hi)

    # Regime 0: domestic baseline (strong maize-oil complementarity, maize-rice & rice-wheat substitution)
    a0, b0 = rng.uniform(0.32, 0.56), link(0.07, 0.15)
    c0, d0 = -rng.uniform(0.14, 0.30), link(0.07, 0.15)
    e0 = [
        [0.0, a0, -(0.96 - a0 - abs(b0) * 0.5), b0],
        [rng.uniform(0.34, 0.58), 0.0, link(0.08, 0.16), rng.uniform(0.14, 0.28)],
        [-rng.uniform(0.76, 0.96), c0, 0.0, d0],
        [rng.uniform(0.16, 0.36), rng.uniform(0.28, 0.48), link(0.07, 0.15), 0.0],
    ]

    # Regime 1: regional customs bloc (stronger grain integration, shifted oil cross-links)
    a1 = rng.uniform(0.22, 0.44)
    b1 = rng.uniform(0.16, 0.30)
    e1 = [
        [0.0, a1, -rng.uniform(0.24, 0.42), b1],
        [rng.uniform(0.18, 0.38), 0.0, rng.uniform(0.18, 0.34), rng.uniform(0.30, 0.48)],
        [-rng.uniform(0.38, 0.58), rng.uniform(0.18, 0.34), 0.0, -rng.uniform(0.14, 0.28)],
        [rng.uniform(0.30, 0.50), rng.uniform(0.16, 0.34), -rng.uniform(0.16, 0.30), 0.0],
    ]

    # Regime 2: export-tariff / border-surcharge regime (distinct cross-border substitution & signs)
    e2 = [
        [0.0, -rng.uniform(0.14, 0.28), -rng.uniform(0.38, 0.54), rng.uniform(0.20, 0.36)],
        [rng.uniform(0.36, 0.56), 0.0, -rng.uniform(0.20, 0.34), -rng.uniform(0.14, 0.26)],
        [-rng.uniform(0.40, 0.58), -rng.uniform(0.18, 0.32), 0.0, rng.uniform(0.18, 0.32)],
        [rng.uniform(0.18, 0.38), -rng.uniform(0.18, 0.34), rng.uniform(0.16, 0.30), 0.0],
    ]

    regimes = []
    for raw in (e0, e1, e2):
        gain = scale + rng.uniform(-0.03, 0.03)
        scaled = [[gain * v for v in row] for row in raw]
        regimes.append(_cap_row_contraction(scaled, alpha, beta, kappa))
    return regimes


def _find_naive_u1(h: Dict[str, Any], default: Dict[str, Any], target_xm: float) -> Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """Fast bracketed secant solver in u1 (maize producer policy alone) to hit target_xm."""
    lo, hi = 0.0, 49.5
    f_lo = float(_solve_va(h, dict(default, u1=lo))[0][0]) - target_xm
    f_hi = float(_solve_va(h, dict(default, u1=hi))[0][0]) - target_xm
    if not (f_hi <= 0.0 <= f_lo):
        return None
    u_cur = lo + f_lo * (hi - lo) / max(f_lo - f_hi, 1e-12)
    for _ in range(14):
        st = _solve_va(h, dict(default, u1=u_cur))
        f_mid = float(st[0][0]) - target_xm
        if abs(f_mid) < 1e-4:
            u1_val = round(u_cur, 5)
            st_f = _solve_va(h, dict(default, u1=u1_val))
            return u1_val, st_f[0], st_f[1], st_f[2]
        if f_mid > 0.0:
            lo, f_lo = u_cur, f_mid
        else:
            hi, f_hi = u_cur, f_mid
        denom = f_lo - f_hi
        u_try = lo + f_lo * (hi - lo) / denom if denom > 1e-12 else 0.5 * (lo + hi)
        u_cur = u_try if (lo < u_try < hi) else 0.5 * (lo + hi)
    u1_val = round(u_cur, 5)
    st_f = _solve_va(h, dict(default, u1=u1_val))
    return u1_val, st_f[0], st_f[1], st_f[2]


def generate_mkt_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = _stable_seed("MKT", idx, salt=f"visrepair_v5_{difficulty}")
    scale, radius, radii, gap = _LEVELS[difficulty]
    schema = _schema()
    default = _defaults(schema)
    bounds = {s["name"]: (float(s["min"]), float(s["max"])) for s in schema if s["type"] == "continuous"}

    scene: Dict[str, Any] = {
        "task_id": f"MKT_{idx:03d}",
        "family": "MKT",
        "discipline": "F",
        "split_role": "Primary",
        "difficulty": difficulty,
        "version": "5.1.0",
        "provenance": "MUSE:F01",
        "max_previews": 3,
        "control_schema": schema,
        "maize_radius": radius,
        "price_radii": list(radii),
        "oil_gap_limit": gap,
    }

    for offset in itertools.count():
        rng = random.Random(seed + offset)
        alpha = [round(rng.uniform(1.00, 1.24), 3) for _ in range(4)]
        beta = [round(rng.uniform(0.92, 1.14), 3) for _ in range(4)]

        cs_pos, cs_neg, cd_pos, cd_neg = [], [], [], []
        for _ in range(4):
            a_p = round(rng.uniform(1.10, 2.75), 3)
            a_n = round(rng.uniform(1.10, 2.75), 3)
            if abs(a_p - a_n) < 0.45:
                a_n = round(min(2.85, a_p + 0.55) if a_p < 2.1 else max(1.05, a_p - 0.55), 3)
            b_p = round(rng.uniform(1.10, 2.75), 3)
            b_n = round(rng.uniform(1.10, 2.75), 3)
            if abs(b_p - b_n) < 0.45:
                b_n = round(min(2.85, b_p + 0.55) if b_p < 2.1 else max(1.05, b_p - 0.55), 3)
            cs_pos.append(a_p)
            cs_neg.append(a_n)
            cd_pos.append(b_p)
            cd_neg.append(b_n)

        cross_curv = [round(rng.choice((-1, 1)) * rng.uniform(0.14, 0.29), 3) for _ in range(4)]
        pass_friction = [
            round(rng.uniform(0.16, 0.29), 3),
            round(rng.uniform(0.22, 0.44), 3),
            round(rng.uniform(0.22, 0.44), 3),
            round(rng.uniform(0.22, 0.44), 3),
            round(rng.uniform(0.20, 0.42), 3),
        ]

        e_regimes = _build_elasticity_regimes(rng, scale, alpha, beta, cross_curv)

        b0 = [round(rng.uniform(lo, hi), 2) for lo, hi in ((0.28, 0.52), (0.30, 0.68), (0.65, 0.95), (0.20, 0.52))]
        b1 = [
            round(rng.uniform(0.18, 0.44), 2),
            round(rng.uniform(0.50, 0.85), 2),
            round(rng.uniform(0.25, 0.55), 2),
            round(-rng.uniform(0.32, 0.68), 2),
        ]
        b2 = [
            round(-rng.uniform(0.22, 0.48), 2),
            round(-rng.uniform(0.26, 0.58), 2),
            round(rng.uniform(0.55, 0.88), 2),
            round(rng.uniform(0.40, 0.76), 2),
        ]

        oil_reg = rng.choice((0, 2))
        wheat_reg = rng.randrange(2)
        trade_reg = rng.choice((1, 2))

        wheat_floor = round(rng.uniform(0.45, 0.95), 2)
        quota_cut = round(rng.uniform(10.5, 13.5), 2)

        xr = round(-radii[0] * rng.uniform(0.42, 0.78), 2)
        if oil_reg == 2:
            # Close enough to the corridor edge that lifting the cap (oil_cap_regime=0) breaks S2.
            xo = round(radii[1] - rng.uniform(0.06, 0.11), 2)
            tight = round(radii[1] * rng.uniform(0.25, 0.42), 2)
            relaxed = xo
        else:
            xo = round(radii[1] * rng.uniform(0.58, 0.76), 2)
            tight = round(radii[1] * rng.uniform(0.22, 0.38), 2)
            relaxed = round(max(tight + 0.18, xo - rng.uniform(0.68, 0.88) * gap), 2)
            if relaxed >= xo - 0.12:
                continue
        xw = wheat_floor if wheat_reg else round(rng.uniform(-0.85, 0.85), 2)
        if abs(xw) >= radii[2] - 0.18:
            continue

        oil_caps = [None, tight, relaxed]

        # Build trade shocks: regime 0 is strictly [0, 0, 0, 0] (baseline); regimes 1 and 2 have distinct shocks.
        shocks: List[List[float]] = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        for r_idx in (1, 2):
            sign = 1.0 if r_idx == 1 else -1.0
            wheat_shock = (
                -rng.uniform(2.8, 5.2) if (r_idx == trade_reg and wheat_reg == 1)
                else (rng.uniform(2.8, 5.2) if r_idx != trade_reg and wheat_reg == 1 else -sign * rng.uniform(2.8, 5.2))
            )
            shocks[r_idx] = [
                round(rng.choice((-1.0, 1.0)) * rng.uniform(2.5, 4.8), 2),
                round(sign * rng.uniform(3.0, 5.4), 2),
                round(-rng.uniform(3.4, 6.0) if r_idx == trade_reg else rng.uniform(2.8, 5.4), 2),
                round(wheat_shock, 2),
            ]

        h: Dict[str, Any] = {
            "alpha": alpha,
            "beta": beta,
            "cs_pos": cs_pos,
            "cs_neg": cs_neg,
            "cd_pos": cd_pos,
            "cd_neg": cd_neg,
            "cross_curv": cross_curv,
            "pass_friction": pass_friction,
            "E_regimes": e_regimes,
            "buffer_weights_regimes": [b0, b1, b2],
            "trade_shocks": shocks,
            "oil_caps": oil_caps,
            "wheat_floor": wheat_floor,
            "quota_cut": quota_cut,
        }

        # Step 1: Choose maize target right on the naive (maize-only) trajectory so naive passes S1 cleanly.
        target_xm = round(rng.uniform(-16.2, -14.6), 2)
        naive_res = _find_naive_u1(h, default, target_xm)
        if naive_res is None:
            continue
        u1_naive, x_n, s_n, d_n = naive_res
        if float(d_n[2] - s_n[2]) < gap + 0.55:
            continue
        mp = round(float(x_n[0]), 2)
        mq = round(float(min(s_n[0], d_n[0])), 2)
        if not (10.5 <= mq <= 19.5):
            continue

        # Step 2: Set oracle trade_shock[trade_reg][0] so oracle maize lands cleanly at (mp, mq).
        xm_ora = mp
        x_ora = np.array([xm_ora, xr, xo, xw], dtype=float)
        ax_ora = np.abs(x_ora)
        psi_ora = x_ora + np.asarray(cross_curv) * (x_ora * ax_ora) / (ax_ora + _CROSS_SCALE)
        e_ora = np.asarray(e_regimes[trade_reg], dtype=float)
        d_own_0 = -beta[0] * xm_ora - _quad_term_scalar(xm_ora, cd_pos[0], cd_neg[0])
        delta0_needed = round(mq - d_own_0 - float(e_ora[0] @ psi_ora), 2)
        if not (-7.5 <= delta0_needed <= 7.5):
            continue
        shocks[trade_reg][0] = delta0_needed
        # Ensure the alternative non-zero trade regime differs clearly on maize as well.
        other_r = 3 - trade_reg
        if abs(shocks[other_r][0] - delta0_needed) < 2.6:
            shocks[other_r][0] = round(delta0_needed + (3.6 if delta0_needed <= 0 else -3.6), 2)

        # Step 3: Backsolve oracle effective supply shifts v_ora -> continuous controls u1..u5.
        d_ora = _demand_log(h, x_ora, trade_reg)
        s_own = np.asarray(alpha) * x_ora + _quad_term_vec(x_ora, np.asarray(cs_pos), np.asarray(cs_neg))
        v_ora = d_ora - s_own
        if oil_reg == 2:
            # Small permissible shortage at the relaxed cap, large enough that lifting the cap breaks S2.
            v_ora[2] -= rng.uniform(0.56, 0.74) * gap
        if wheat_reg == 1:
            v_ora[3] += quota_cut + rng.uniform(0.8, 1.8)

        border = rng.choice((-1.0, 1.0)) * round(rng.uniform(4.2, 7.8), 2)
        border_eff = _pass_through(border, pass_friction[4], _PASS_SCALE_O)
        b_ora = h["buffer_weights_regimes"][trade_reg]
        oracle: Dict[str, Any] = {
            "u5": border,
            "oil_cap_regime": oil_reg,
            "wheat_floor_regime": wheat_reg,
            "trade_regime": trade_reg,
        }
        feasible = True
        for i in range(4):
            u_eff_i = float(v_ora[i]) - float(b_ora[i]) * border_eff
            scale_i = _PASS_SCALE_M if i == 0 else _PASS_SCALE_O
            u_val = _inv_pass_through(u_eff_i, pass_friction[i], scale_i)
            lo_b, hi_b = bounds[f"u{i+1}"]
            if u_val is None or not (lo_b + 0.5 <= u_val <= hi_b - 0.5):
                feasible = False
                break
            oracle[f"u{i+1}"] = round(u_val, 5)
        if not feasible:
            continue

        naive = dict(default, u1=u1_naive)
        scene["hidden"] = h
        scene["maize_target"] = [mp, mq]

        if not _parse(scene, oracle)[0]:
            continue

        # Keep oracle well inside maize target box and naive cleanly inside maize box.
        ora_state = _solve_va(h, oracle)
        if not _log_checks(scene, ora_state, slack=-0.18 * radius)[0]:
            continue
        if not _log_checks(scene, ora_state, slack=-0.04)[1]:
            continue
        if not _log_checks(scene, (x_n, s_n, d_n), slack=-0.25 * radius)[0]:
            continue

        # Strictly verify ALL 3 discrete switches are load-bearing for EVERY alternative value!
        switch_fail = False
        for c in (0, 1, 2):
            if c != oil_reg and all(_log_checks(scene, _solve_va(h, dict(oracle, oil_cap_regime=c)))):
                switch_fail = True
                break
        if switch_fail:
            continue
        if all(_log_checks(scene, _solve_va(h, dict(oracle, wheat_floor_regime=1 - wheat_reg)))):
            continue
        for c in (0, 1, 2):
            if c != trade_reg and all(_log_checks(scene, _solve_va(h, dict(oracle, trade_regime=c)))):
                switch_fail = True
                break
        if switch_fail:
            continue
        # Removing the cross-border buffer intervention must also fail.
        if all(_log_checks(scene, _solve_va(h, dict(oracle, u5=0.0)))):
            continue

        good = verify_mkt(scene, oracle)
        base = verify_mkt(scene, default)
        bad = verify_mkt(scene, naive)
        if not all(v["verifier_agree"] and v["s3_visual_fidelity"] for v in (good, base, bad)):
            continue
        if good["s4_pass"] and base["s2_preservation"] and not base["s1_local_fix"] and bad["collateral_damage"]:
            scene["oracle_submission"] = {"controls": oracle}
            scene["naive_submission"] = {"controls": naive}
            return scene


_INK, _MUTED, _GRID = "#152A41", "#52687C", "#DCE5ED"
_GREEN, _MINT, _BLUE, _SKY = "#087449", "#96EDBC", "#155FA7", "#CBE6FF"
_DEMAND, _SUPPLY, _BASE, _RULE = "#7245AC", "#C45D09", "#8799AA", "#B32D4B"


def _limits(values: List[np.ndarray], lo: float, hi: float) -> Tuple[float, float]:
    flat = np.concatenate([np.ravel(v) for v in values])
    lo = min(lo, 5.0 * math.floor((float(np.min(flat)) - 2.0) / 5.0))
    hi = max(hi, 5.0 * math.ceil((float(np.max(flat)) + 2.0) / 5.0))
    return max(1.0, lo), hi


def _ticks(limits: Tuple[float, float]) -> np.ndarray:
    lo, hi = limits
    step = 5.0 if hi - lo <= 50.0 else 10.0
    return np.arange(math.ceil(lo / step) * step, hi + 1e-6, step)


def _gap_ruler(fig: plt.Figure, left: float, y: float, amount: float, limit: float) -> None:
    """Magnify relative oil shortage: it can be narrower than a trade marker."""
    fig.text(left, y, "Oil shortage", fontsize=9.2, color=_INK, va="center")
    gauge = fig.add_axes([left + 0.077, y - 0.011, 0.118, 0.022])
    upper = max(0.024, amount * 1.15, limit * 1.35)
    gauge.set(xlim=(-0.055 * upper, upper), ylim=(0, 1))
    gauge.axis("off")
    gauge.barh(0.5, upper, height=0.50, color="#E5EBF1")
    gauge.barh(0.5, limit, height=0.72, color=_SKY, edgecolor=_BLUE, linewidth=1.25)
    gauge.plot(amount, 0.5, marker="D", ms=6.2, markeredgecolor="white", color=_INK, clip_on=False)


def _draw_panel(
    ax: plt.Axes,
    i: int,
    scene: Dict[str, Any],
    h: Dict[str, Any],
    v_i: float,
    cross_i: float,
    point: Tuple[float, float, float],
    p_clear: float,
    policy: Optional[float],
    qlim: Tuple[float, float],
    plim: Tuple[float, float],
) -> None:
    p, qs, qd = point
    qt = min(qs, qd)
    ax.set(
        xlim=qlim, ylim=plim, xticks=_ticks(qlim), yticks=_ticks(plim),
        xlabel="Quantity index", ylabel="Price index",
    )
    ax.set_facecolor("#FBFCFE")
    ax.set_axisbelow(True)
    ax.grid(color=_GRID, linewidth=0.65)
    ax.tick_params(labelsize=8.8, colors=_MUTED, length=3)
    for spine in ax.spines.values():
        spine.set_color("#A9BAC9")

    if i == 0:
        mp, mq = float(scene["maize_target"][0]), float(scene["maize_target"][1])
        r = float(scene["maize_radius"])
        x0, x1 = _level(mq - r), _level(mq + r)
        y0, y1 = _level(mp - r), _level(mp + r)
        ax.add_patch(mpatches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            facecolor=_MINT, edgecolor=_GREEN, linewidth=1.8, zorder=2,
        ))
    else:
        r = float(scene["price_radii"][i - 1])
        ax.axhspan(_level(-r), _level(r), facecolor=_SKY, edgecolor=_BLUE, linewidth=1.25, zorder=1)

    prices = np.linspace(plim[0], plim[1], 360)
    xg = 100.0 * np.log(prices / 100.0)
    pos = xg >= 0.0
    xg2 = (xg * xg) / 100.0
    qs_base = 100.0 * np.exp((float(h["alpha"][i]) * xg + np.where(pos, float(h["cs_pos"][i]) * xg2, -float(h["cs_neg"][i]) * xg2)) / 100.0)
    qd_base = 100.0 * np.exp((-float(h["beta"][i]) * xg - np.where(pos, float(h["cd_pos"][i]) * xg2, -float(h["cd_neg"][i]) * xg2)) / 100.0)
    qs_cur = qs_base * math.exp(v_i / 100.0)
    qd_cur = qd_base * math.exp(cross_i / 100.0)

    for q_b, coincident in ((qd_base, abs(cross_i) < 1e-8), (qs_base, abs(v_i) < 1e-8)):
        ax.plot(q_b, prices, color=_BASE, lw=3.5 if coincident else 1.6, ls="--", zorder=2.2)
    ax.plot(qd_cur, prices, color=_DEMAND, lw=2.0, zorder=3)
    ax.plot(qs_cur, prices, color=_SUPPLY, lw=2.0, zorder=3)

    if policy is not None:
        ax.axhline(_level(policy), color=_RULE, lw=1.45, ls="-.", zorder=4)
    if abs(qs - qd) > 1e-7:
        wedge_p = np.linspace(p, p_clear, 100)
        xw = 100.0 * np.log(wedge_p / 100.0)
        pos_w = xw >= 0.0
        xw2 = (xw * xw) / 100.0
        w_qs = 100.0 * np.exp((float(h["alpha"][i]) * xw + np.where(pos_w, float(h["cs_pos"][i]) * xw2, -float(h["cs_neg"][i]) * xw2) + v_i) / 100.0)
        w_qd = 100.0 * np.exp((-float(h["beta"][i]) * xw - np.where(pos_w, float(h["cd_pos"][i]) * xw2, -float(h["cd_neg"][i]) * xw2) + cross_i) / 100.0)
        ax.fill_betweenx(
            wedge_p, w_qs, w_qd, hatch="////", lw=0.7,
            facecolor="#FCE4E7", edgecolor=_RULE, zorder=2.6,
        )
        ax.plot([qs, qd], [p, p], lw=2.4, color=_RULE, zorder=5)
        ax.plot(max(qs, qd), p, "o", ms=5.2, mfc="white", mec=_RULE, mew=1.35, zorder=6)

    ax.plot([qlim[0], qt, qt], [p, p, plim[0]], color=_INK, ls=(0, (1.5, 2.2)), lw=1.25, zorder=5)
    ax.plot(qt, p, "o", ms=5.8, mec="white", mew=1.1, mfc=_INK, zorder=7)


def render_mkt_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ok, _, u = _parse(scene, submission)
    if not ok:
        u = _defaults(scene["control_schema"])
    h = scene["hidden"]
    r = int(u["trade_regime"])
    x, s, d = _solve_va(h, u)
    p, qs, qd = _indices((x, s, d))
    v = _effective_shifts(h, u)
    e = np.asarray(h["E_regimes"][r], dtype=float)
    delta = np.asarray(h["trade_shocks"][r], dtype=float)
    kappa = np.asarray(h["cross_curv"], dtype=float)
    ax_x = np.abs(x)
    psi = x + kappa * (x * ax_x) / (ax_x + _CROSS_SCALE)
    cross = e @ psi + delta
    p_clear = np.array([_level(_inv_clear_scalar(h, i, float(cross[i] - v[i]))) for i in range(4)], dtype=float)

    policies = [
        None,
        None,
        h["oil_caps"][int(u["oil_cap_regime"])],
        h["wheat_floor"] if int(u["wheat_floor_regime"]) else None,
    ]
    mp, mq = float(scene["maize_target"][0]), float(scene["maize_target"][1])
    mr = float(scene["maize_radius"])
    qlim = _limits([qs, qd, np.array([_level(mq - mr), _level(mq + mr)])], 80.0, 125.0)
    plim = _limits([p, p_clear, np.array([_level(mp - mr), _level(mp + mr)])], 80.0, 110.0)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.3, "axes.labelcolor": _MUTED}):
        fig = plt.figure(figsize=(12.2, 7.6), dpi=100, facecolor="white")
        fig.text(0.064, 0.946, "Interdependent staple markets", color=_INK, fontsize=17.5, fontweight="bold")
        fig.text(
            0.972, 0.951,
            f"{scene['task_id']}   /   PRICE & QUANTITY INDICES   ·   BASE 100",
            ha="right", fontsize=9.3, fontweight="bold", color=_MUTED,
        )
        handles = [
            mlines.Line2D([], [], color=_DEMAND, lw=2.0, label="Demand"),
            mlines.Line2D([], [], color=_SUPPLY, lw=2.0, label="Supply"),
            mlines.Line2D([], [], color=_BASE, lw=2.2, ls="--", label="Original curves"),
            mlines.Line2D([], [], color=_INK, marker="o", lw=0, label="Trade"),
            mlines.Line2D([], [], color=_RULE, lw=1.5, ls="-.", label="Cap / floor"),
            mpatches.Patch(fc="#FCE4E7", ec=_RULE, hatch="////", label="Untraded"),
            mpatches.Patch(fc=_MINT, ec=_GREEN, label="Repair target"),
            mpatches.Patch(fc=_SKY, ec=_BLUE, label="Protected range"),
        ]
        fig.legend(
            handles=handles, loc="center", ncol=len(handles), frameon=False, mode="expand",
            bbox_to_anchor=(0.058, 0.888, 0.92, 0.036), fontsize=9.2, labelcolor=_INK,
        )
        for i, name in enumerate(_MARKETS):
            left = 0.064 + (i % 2) * 0.486
            bottom = 0.516 - (i // 2) * 0.434
            width, height = 0.422, 0.304
            header = bottom + height + 0.030
            color = _GREEN if not i else _BLUE
            fig.text(left, header, name, va="center", fontweight="bold", fontsize=12.8, color=_INK)
            label = "S1   PRICE + QUANTITY" if not i else "S2   PRICE"
            if i == 2:
                _gap_ruler(
                    fig, left + width - 0.195, header,
                    max(0.0, float(qd[2] / qs[2]) - 1.0),
                    math.expm1(float(scene["oil_gap_limit"]) / 100.0),
                )
                fig.text(left + 0.104, header, "S2   PRICE + GAP", va="center", fontsize=8.8, fontweight="bold", color=color)
            else:
                fig.text(left + width, header, label, va="center", ha="right", fontsize=8.8, fontweight="bold", color=color)
            ax = fig.add_axes([left, bottom, width, height])
            _draw_panel(
                ax, i, scene, h, float(v[i]), float(cross[i]),
                (float(p[i]), float(qs[i]), float(qd[i])), float(p_clear[i]),
                policies[i], qlim, plim,
            )
        return _save_figure(fig, out_path)


def mkt_instruction(scene: Dict[str, Any]) -> str:
    roles = [f"{name} producer policy (diminishing marginal pass-through)" for name in _MARKETS] + [
        "Cross-border buffer / tariff: positive releases buffer stocks; negative imposes a border levy",
        "Oil ceiling regime: 0 cap off, 1 tight ceiling, 2 relaxed ceiling",
        "Wheat floor regime: 0 open market, 1 import quota with a domestic price floor",
        "Trade regime: 0 domestic baseline, 1 regional customs bloc, 2 export-tariff regime",
    ]
    lines = []
    for spec, role in zip(scene["control_schema"], roles):
        domain = (
            f"[{spec['min']}, {spec['max']}]" if spec["type"] == "continuous"
            else "{" + ", ".join(map(str, spec["choices"])) + "}"
        )
        lines.append(f"| `{spec['name']}` | {spec['type']} | `{domain}` | `{spec['default']}` | {role} |")
    table = "\n".join(lines)
    return f"""# TinyLab v5.1 · {scene['task_id']} · Interdependent staple markets

Inspect `/inputs/scene.png`. Each panel plots price vertically against quantity horizontally. Dashed gray curves are the original market; solid curves show current nonlinear demand and supply. The dark dot and dotted guides show the **actual trade**, not necessarily the intersection. At a binding cap or floor, the smaller quantity trades; hatching shows the imbalance.

- **S1 — Repair Target (green):** Put the center of the maize trade dot inside the green rectangle, satisfying both price and quantity.
- **S2 — Protected Subsystem (blue):** Keep the rice, cooking oil and wheat dots in their blue price bands. Keep the diamond's center within the blue segment of the magnified oil shortage ruler, including its edges. The ruler starts at zero on the left and measures unmet demand relative to supply. An oil cap can hide a shortage behind a stable price.

## Policy controls
Positive producer settings subsidize supply and negative settings tax it, with diminishing fiscal pass-through at large interventions. **All four markets interact nonlinearly**: prices in one market shift demand in others, supply and demand exhibit asymmetric curvature, and `trade_regime` switches the cross-border substitution structure, buffer transmission, and trade demand shocks. A maize-only repair causes collateral damage; coordinate continuous policies with the discrete regimes.

| Control | Type | Range / choices | Default | Effect |
|---|---|---|---|---|
{table}

Use `render_preview` for PNG-only feedback (`max_previews` = **{scene.get('max_previews', 3)}**). Send all eight numeric settings under `controls` for each preview and for the final `submit`. Use the listed integer codes for the switches.
"""
