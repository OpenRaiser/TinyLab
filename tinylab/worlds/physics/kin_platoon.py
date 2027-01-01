"""Family 19 (KIN) · Delayed-Response Convoy Rendezvous.

Three vehicles travel along a 1-D corridor over t in [0, 10] s:
  - Lead vehicle A executes a fixed, visible emergency braking & recovery profile.
  - Middle vehicle M receives 3 piecewise-constant signed acceleration commands
    split at two switching times (t1, t2) plus a brake-bias trim, subject to
    hidden drive/brake gains and actuator saturation limits.
  - Rear vehicle R automatically follows M's executed acceleration with a
    mode-dependent reaction delay tau_m, follower gain g_{R,m}, brake-bias link,
    and saturation limits selected by the categorical rear_mode switch.

S1 (Green): Restore M's intermediate position gate x_M(t_mid), terminal position
            gate x_M(T), and terminal velocity/tangent gate v_M(T).
S2 (Blue):  Preserve R's scheduled velocity gate v_R(t_R) and BOTH continuous
            bumper clearances x_A(t)-x_M(t) >= d_safe and x_M(t)-x_R(t) >= d_safe
            for all t in [0, T], including interior equal-velocity extrema.

Independent dual verification:
  V_A: Analytic event-driven piecewise-constant kinematics with exact stop-time
       splitting and closed-form quadratic equal-velocity root evaluation.
  V_B: Independent velocity-vertex trapezoid integration + exact degree-2
       Bernstein / quadratic Bezier de Casteljau recursive envelope verification.
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..common import make_verdict as _make_verdict, save_figure as _save_figure, stable_seed as _stable_seed
from ..controls import default_controls_from_schema as _defaults, parse_typed_controls as _parse_typed_controls

__all__ = ["generate_kin_instance", "render_kin_scene", "verify_kin", "kin_instruction"]

_HORIZON = 10.0
_EPS = 1e-7

# (x_mid_tol, x_end_tol, v_end_tol, v_r_tol, gap_margin_scale)
_LEVELS: Dict[str, Tuple[float, float, float, float, float]] = {
    "moderate": (2.20, 2.50, 0.72, 0.78, 1.00),
    "hard":     (1.55, 1.80, 0.52, 0.58, 0.72),
    "extreme":  (1.05, 1.25, 0.36, 0.42, 0.50),
}


class _Seg(NamedTuple):
    t0: float
    t1: float
    x0: float
    v0: float
    a: float


def _parse(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return _parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid control value or key", {}


# ---------------------------------------------------------------------------
# Verifier A: Analytic event-driven segment integrator & calculus root extrema
# ---------------------------------------------------------------------------
def _clip_val(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _integrate_va(x0: float, v0: float, pieces: List[Tuple[float, float, float]]) -> List[_Seg]:
    """Integrate piecewise-constant acceleration with exact non-negative velocity stop-splits."""
    segs: List[_Seg] = []
    x, v = float(x0), float(v0)
    for t0, t1, a_cmd in pieces:
        if t1 - t0 <= 1e-12:
            continue
        a = float(a_cmd)
        if v <= 1e-12 and a <= 0.0:
            segs.append(_Seg(t0, t1, x, 0.0, 0.0))
            v = 0.0
            continue
        dt = t1 - t0
        v_end = v + a * dt
        if a < 0.0 and v_end < 0.0:
            dt_stop = -v / a
            t_stop = t0 + dt_stop
            if dt_stop > 1e-12:
                segs.append(_Seg(t0, t_stop, x, v, a))
                x = x + v * dt_stop + 0.5 * a * dt_stop * dt_stop
            v = 0.0
            if t1 - t_stop > 1e-12:
                segs.append(_Seg(t_stop, t1, x, 0.0, 0.0))
        else:
            segs.append(_Seg(t0, t1, x, v, a))
            x = x + v * dt + 0.5 * a * dt * dt
            v = max(0.0, v_end)
    return segs


def _eval_seg_va(segs: List[_Seg], t: float) -> Tuple[float, float, float]:
    for s in segs:
        if t <= s.t1 + 1e-12:
            dt = max(0.0, min(t - s.t0, s.t1 - s.t0))
            return (
                s.x0 + s.v0 * dt + 0.5 * s.a * dt * dt,
                s.v0 + s.a * dt,
                s.a,
            )
    last = segs[-1]
    dt = last.t1 - last.t0
    return last.x0 + last.v0 * dt + 0.5 * last.a * dt * dt, last.v0 + last.a * dt, last.a


def _accel_m_cmd(h: Dict[str, Any], u_val: float, bias: float) -> float:
    if u_val >= 0.0:
        raw = float(h["g_m_acc"]) * (1.0 - float(h["beta_m"]) * bias) * u_val
    else:
        raw = float(h["g_m_brk"]) * (1.0 + float(h["beta_m"]) * bias) * u_val
    return _clip_val(raw, float(h["a_m_min"]), float(h["a_m_max"]))


def _simulate_va(h: Dict[str, Any], u: Dict[str, Any]) -> Tuple[List[_Seg], List[_Seg], List[_Seg]]:
    # Vehicle A (fixed visible lead emergency profile)
    lead_pieces = [(float(a), float(b), float(acc)) for a, b, acc in h["lead_profile"]]
    segs_a = _integrate_va(float(h["x_a0"]), float(h["v_a0"]), lead_pieces)

    # Vehicle M (controlled 3-phase profile)
    t1 = float(u["switch_t1"])
    t2 = float(u["switch_t2"])
    bias = float(u["brake_bias"])
    am1 = _accel_m_cmd(h, float(u["accel_1"]), bias)
    am2 = _accel_m_cmd(h, float(u["accel_2"]), bias)
    am3 = _accel_m_cmd(h, float(u["accel_3"]), bias)
    segs_m = _integrate_va(float(h["x_m0"]), float(h["v_m0"]), [(0.0, t1, am1), (t1, t2, am2), (t2, _HORIZON, am3)])

    # Vehicle R (delayed automatic follower of M's executed acceleration)
    mode = h["rear_modes"][u["rear_mode"]]
    tau = float(mode["tau"])
    g_r = float(mode["gain"])
    ar_min = float(mode["a_min"])
    ar_max = float(mode["a_max"])
    gamma_r = float(h["gamma_r"])

    r_pieces: List[Tuple[float, float, float]] = [(0.0, min(tau, _HORIZON), 0.0)]
    for s in segs_m:
        ts = s.t0 + tau
        te = s.t1 + tau
        if ts >= _HORIZON - 1e-12:
            break
        te = min(te, _HORIZON)
        if te - ts <= 1e-12:
            continue
        if s.a < 0.0:
            raw_r = g_r * (1.0 + gamma_r * bias) * s.a
        else:
            raw_r = g_r * (1.0 - 0.5 * gamma_r * bias) * s.a
        r_pieces.append((ts, te, _clip_val(raw_r, ar_min, ar_max)))
    segs_r = _integrate_va(float(h["x_r0"]), float(h["v_r0"]), r_pieces)
    return segs_a, segs_m, segs_r


def _min_gap_va(lead: List[_Seg], foll: List[_Seg]) -> Tuple[float, float]:
    """Exact global minimum of (x_lead(t) - x_foll(t)) over [0, T], checking all
    breakpoints AND every interior equal-velocity quadratic root."""
    knots = sorted({0.0, _HORIZON} | {s.t0 for s in lead} | {s.t1 for s in lead}
                   | {s.t0 for s in foll} | {s.t1 for s in foll})
    best_gap = float("inf")
    best_t = 0.0
    for ta, tb in zip(knots, knots[1:]):
        dt = tb - ta
        if dt <= 1e-12:
            continue
        t_mid = 0.5 * (ta + tb)
        # Identify active segments on open interval (ta, tb)
        la = next(s for s in lead if s.t0 <= t_mid <= s.t1 + 1e-12)
        fa = next(s for s in foll if s.t0 <= t_mid <= s.t1 + 1e-12)
        dl = ta - la.t0
        df = ta - fa.t0
        xl0 = la.x0 + la.v0 * dl + 0.5 * la.a * dl * dl
        vl0 = la.v0 + la.a * dl
        xf0 = fa.x0 + fa.v0 * df + 0.5 * fa.a * df * df
        vf0 = fa.v0 + fa.a * df

        c0 = xl0 - xf0
        c1 = vl0 - vf0
        c2 = la.a - fa.a
        cands = [0.0, dt]
        if c2 > 1e-12:
            d_star = -c1 / c2
            if 0.0 < d_star < dt:
                cands.append(d_star)
        for d in cands:
            gap = c0 + c1 * d + 0.5 * c2 * d * d
            if gap < best_gap:
                best_gap = gap
                best_t = ta + d
    return best_gap, best_t


# ---------------------------------------------------------------------------
# Verifier B: Independent velocity-trapezoid + quadratic Bezier de Casteljau
# ---------------------------------------------------------------------------
def _trapezoid_vertices(
    x0: float,
    v0: float,
    t_breaks: List[float],
    accels: List[float],
) -> Tuple[List[float], List[float], List[float]]:
    """Build exact (t, v, x) vertex polyline strictly by velocity-graph trapezoids."""
    ts = [0.0]
    vs = [float(v0)]
    xs = [float(x0)]
    for k in range(len(accels)):
        ta, tb = t_breaks[k], t_breaks[k + 1]
        if tb - ta <= 1e-12:
            continue
        a = accels[k]
        vc = vs[-1]
        xc = xs[-1]
        if vc <= 1e-12 and a <= 0.0:
            ts.append(tb)
            vs.append(0.0)
            xs.append(xc)
            continue
        vn = vc + a * (tb - ta)
        if a < 0.0 and vn < 0.0:
            tz = ta - vc / a
            if tz - ta > 1e-12:
                ts.append(tz)
                vs.append(0.0)
                xs.append(xc + 0.5 * (vc + 0.0) * (tz - ta))
            if tb - tz > 1e-12:
                ts.append(tb)
                vs.append(0.0)
                xs.append(xs[-1])
        else:
            vn = max(0.0, vn)
            ts.append(tb)
            vs.append(vn)
            xs.append(xc + 0.5 * (vc + vn) * (tb - ta))
    return ts, vs, xs


def _query_trapezoid(ts: List[float], vs: List[float], xs: List[float], tq: float) -> Tuple[float, float]:
    """Query exact (x, v) at tq by splitting the enclosing velocity trapezoid."""
    for i in range(len(ts) - 1):
        ta, tb = ts[i], ts[i + 1]
        if tq <= tb + 1e-12:
            dt = max(0.0, min(tq - ta, tb - ta))
            span = tb - ta
            if span <= 1e-12:
                return xs[i], vs[i]
            vq = vs[i] + (vs[i + 1] - vs[i]) * (dt / span)
            xq = xs[i] + 0.5 * (vs[i] + vq) * dt
            return xq, vq
    return xs[-1], vs[-1]


def _bezier_above_threshold(b0: float, b1: float, b2: float, thresh: float, depth: int = 0) -> bool:
    """Exact de Casteljau recursive convex-hull test for quadratic Bezier B(u) >= thresh."""
    lo = min(b0, b1, b2)
    if lo >= thresh - _EPS:
        return True
    if min(b0, b2) < thresh - _EPS:
        return False
    if max(b0, b1, b2) - lo < 1e-9 or depth >= 40:
        return min(b0, b2) >= thresh - _EPS
    m0 = 0.5 * (b0 + b1)
    m1 = 0.5 * (b1 + b2)
    q = 0.5 * (m0 + m1)
    return (
        _bezier_above_threshold(b0, m0, q, thresh, depth + 1)
        and _bezier_above_threshold(q, m1, b2, thresh, depth + 1)
    )


def _bezier_clearance_vb(
    lead_poly: Tuple[List[float], List[float], List[float]],
    foll_poly: Tuple[List[float], List[float], List[float]],
    d_safe: float,
) -> bool:
    """Verify continuous clearance using quadratic Bezier hulls on every merged subinterval."""
    ts_l, vs_l, xs_l = lead_poly
    ts_f, vs_f, xs_f = foll_poly
    merged = sorted(set(ts_l) | set(ts_f))
    for ta, tb in zip(merged, merged[1:]):
        dt = tb - ta
        if dt <= 1e-12:
            continue
        xl0, vl0 = _query_trapezoid(ts_l, vs_l, xs_l, ta)
        xl1, _ = _query_trapezoid(ts_l, vs_l, xs_l, tb)
        xf0, vf0 = _query_trapezoid(ts_f, vs_f, xs_f, ta)
        xf1, _ = _query_trapezoid(ts_f, vs_f, xs_f, tb)
        b0 = xl0 - xf0
        b1 = b0 + 0.5 * dt * (vl0 - vf0)
        b2 = xl1 - xf1
        if not _bezier_above_threshold(b0, b1, b2, d_safe):
            return False
    return True


def _verify_vb(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[bool, bool, Dict[str, Any]]:
    h = scene["hidden"]
    # Build A via trapezoid vertices
    ta_br = [0.0] + [float(b) for _, b, _ in h["lead_profile"]]
    aa_br = [float(acc) for _, _, acc in h["lead_profile"]]
    poly_a = _trapezoid_vertices(float(h["x_a0"]), float(h["v_a0"]), ta_br, aa_br)

    # Build M via trapezoid vertices
    t1, t2 = float(u["switch_t1"]), float(u["switch_t2"])
    bias = float(u["brake_bias"])
    am = [_accel_m_cmd(h, float(u[f"accel_{k}"]), bias) for k in (1, 2, 3)]
    poly_m = _trapezoid_vertices(float(h["x_m0"]), float(h["v_m0"]), [0.0, t1, t2, _HORIZON], am)

    # Derive R's delayed acceleration schedule directly from M's velocity slopes
    ts_m, vs_m, _ = poly_m
    mode = h["rear_modes"][u["rear_mode"]]
    tau = float(mode["tau"])
    g_r = float(mode["gain"])
    ar_min, ar_max = float(mode["a_min"]), float(mode["a_max"])
    gamma_r = float(h["gamma_r"])

    tr_br = [0.0]
    ar_br: List[float] = []
    if tau > 1e-12:
        tr_br.append(min(tau, _HORIZON))
        ar_br.append(0.0)
    for k in range(len(ts_m) - 1):
        dt = ts_m[k + 1] - ts_m[k]
        if dt <= 1e-12:
            continue
        slope = (vs_m[k + 1] - vs_m[k]) / dt
        ts_s = ts_m[k] + tau
        te_s = min(ts_m[k + 1] + tau, _HORIZON)
        if ts_s >= _HORIZON - 1e-12 or te_s - ts_s <= 1e-12:
            continue
        raw_r = g_r * (1.0 + gamma_r * bias) * slope if slope < 0.0 else g_r * (1.0 - 0.5 * gamma_r * bias) * slope
        tr_br.append(te_s)
        ar_br.append(_clip_val(raw_r, ar_min, ar_max))
    poly_r = _trapezoid_vertices(float(h["x_r0"]), float(h["v_r0"]), tr_br, ar_br)

    # Query gates from trapezoid polylines
    xm_mid, _ = _query_trapezoid(*poly_m, float(scene["t_mid"]))
    xm_end, vm_end = _query_trapezoid(*poly_m, _HORIZON)
    _, vr_gate = _query_trapezoid(*poly_r, float(scene["t_r_gate"]))

    xmid_lo, xmid_hi = scene["x_mid_gate"]
    xend_lo, xend_hi = scene["x_end_gate"]
    vend_lo, vend_hi = scene["v_end_gate"]
    vr_lo, vr_hi = scene["v_r_gate"]
    d_safe = float(scene["d_safe"])

    s1_b = bool(
        (xmid_lo - _EPS <= xm_mid <= xmid_hi + _EPS)
        and (xend_lo - _EPS <= xm_end <= xend_hi + _EPS)
        and (vend_lo - _EPS <= vm_end <= vend_hi + _EPS)
    )
    vr_ok = bool(vr_lo - _EPS <= vr_gate <= vr_hi + _EPS)
    gap_am_ok = _bezier_clearance_vb(poly_a, poly_m, d_safe)
    gap_mr_ok = _bezier_clearance_vb(poly_m, poly_r, d_safe)
    s2_b = bool(vr_ok and gap_am_ok and gap_mr_ok)

    return s1_b, s2_b, {
        "vb_xm_mid": xm_mid, "vb_xm_end": xm_end, "vb_vm_end": vm_end, "vb_vr_gate": vr_gate,
        "vb_gap_am_ok": gap_am_ok, "vb_gap_mr_ok": gap_mr_ok,
    }


def verify_kin(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return _make_verdict(
            s0_valid=False, s1_local_fix=False, s2_preservation=False,
            s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
            details={"error": msg},
        )
    h = scene["hidden"]
    segs_a, segs_m, segs_r = _simulate_va(h, u)
    xm_mid, _, _ = _eval_seg_va(segs_m, float(scene["t_mid"]))
    xm_end, vm_end, _ = _eval_seg_va(segs_m, _HORIZON)
    _, vr_gate, _ = _eval_seg_va(segs_r, float(scene["t_r_gate"]))
    gap_am, t_am = _min_gap_va(segs_a, segs_m)
    gap_mr, t_mr = _min_gap_va(segs_m, segs_r)

    xmid_lo, xmid_hi = scene["x_mid_gate"]
    xend_lo, xend_hi = scene["x_end_gate"]
    vend_lo, vend_hi = scene["v_end_gate"]
    vr_lo, vr_hi = scene["v_r_gate"]
    d_safe = float(scene["d_safe"])

    m_xmid = min(xm_mid - xmid_lo, xmid_hi - xm_mid)
    m_xend = min(xm_end - xend_lo, xend_hi - xm_end)
    m_vend = min(vm_end - vend_lo, vend_hi - vm_end)
    s1_a = bool(m_xmid >= -_EPS and m_xend >= -_EPS and m_vend >= -_EPS)

    m_vr = min(vr_gate - vr_lo, vr_hi - vr_gate)
    m_am = gap_am - d_safe
    m_mr = gap_mr - d_safe
    s2_a = bool(m_vr >= -_EPS and m_am >= -_EPS and m_mr >= -_EPS)

    s1_b, s2_b, vb_info = _verify_vb(scene, u)
    va_pass = bool(s1_a and s2_a)
    vb_pass = bool(s1_b and s2_b)
    fidelity = bool(
        (s1_a == s1_b) and (s2_a == s2_b)
        and abs(xm_end - vb_info["vb_xm_end"]) < 1e-5
        and abs(vr_gate - vb_info["vb_vr_gate"]) < 1e-5
    )

    return _make_verdict(
        s0_valid=True,
        s1_local_fix=s1_a,
        s2_preservation=s2_a,
        s3_visual_fidelity=fidelity,
        verifier_a_pass=va_pass,
        verifier_b_pass=vb_pass,
        details={
            "xm_mid": xm_mid, "xm_end": xm_end, "vm_end": vm_end, "vr_gate": vr_gate,
            "gap_am": gap_am, "t_am": t_am, "gap_mr": gap_mr, "t_mr": t_mr,
            "m_xmid": m_xmid, "m_xend": m_xend, "m_vend": m_vend,
            "m_vr": m_vr, "m_am": m_am, "m_mr": m_mr,
            **vb_info,
        },
    )


def _solve_3phase_naive(
    x0: float,
    v0: float,
    t1: float,
    t2: float,
    t_mid: float,
    target_xmid: float,
    target_xend: float,
    target_vend: float,
) -> Optional[Tuple[float, float, float]]:
    """Solve the exact 3x3 linear system for (a1, a2, a3) on [0, t1], [t1, t2], [t2, T]
    that hits (x(t_mid), x(T), v(T)) assuming no velocity stop."""
    T = _HORIZON

    def coeff_x(tq: float) -> Tuple[float, float, float]:
        # Contribution of constant accelerations (a1, a2, a3) to x(tq)
        def seg_c(ta: float, tb: float) -> float:
            if tq <= ta:
                return 0.0
            dt = min(tq, tb) - ta
            rem = max(0.0, tq - tb)
            return 0.5 * dt * dt + dt * rem
        return (seg_c(0.0, t1), seg_c(t1, t2), seg_c(t2, T))

    A = np.array([
        coeff_x(t_mid),
        coeff_x(T),
        [t1, t2 - t1, T - t2],
    ], dtype=np.float64)
    rhs = np.array([
        target_xmid - (x0 + v0 * t_mid),
        target_xend - (x0 + v0 * T),
        target_vend - v0,
    ], dtype=np.float64)
    if abs(float(np.linalg.det(A))) < 1e-6:
        return None
    sol = np.linalg.solve(A, rhs)
    return float(sol[0]), float(sol[1]), float(sol[2])


def _invert_m_accel(h: Dict[str, Any], a_eff: float, bias: float) -> Optional[float]:
    if a_eff < float(h["a_m_min"]) + 0.05 or a_eff > float(h["a_m_max"]) - 0.05:
        return None
    if a_eff >= 0.0:
        u_val = a_eff / (float(h["g_m_acc"]) * (1.0 - float(h["beta_m"]) * bias))
    else:
        u_val = a_eff / (float(h["g_m_brk"]) * (1.0 + float(h["beta_m"]) * bias))
    if abs(u_val) > 3.92:
        return None
    return round(u_val, 4)


def _build_candidate(idx: int, difficulty: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    xmid_tol, xend_tol, vend_tol, vr_tol, gap_scale = _LEVELS[difficulty]

    # Lead vehicle A: visible emergency braking then partial recovery
    v_a0 = round(rng.uniform(14.5, 16.5), 3)
    v_m0 = round(v_a0 - rng.uniform(0.3, 1.0), 3)
    v_r0 = round(v_m0 - rng.uniform(0.0, 0.5), 3)
    x_r0 = 0.0
    x_m0 = round(rng.uniform(19.0, 23.0), 3)
    x_a0 = round(x_m0 + rng.uniform(17.5, 21.5), 3)

    ta1 = round(rng.uniform(1.0, 1.6), 2)
    ta2 = round(ta1 + rng.uniform(2.3, 3.0), 2)
    ta3 = round(ta2 + rng.uniform(1.4, 2.0), 2)
    lead_profile = [
        [0.0, ta1, round(rng.uniform(-0.2, 0.2), 3)],
        [ta1, ta2, round(rng.uniform(-3.6, -2.6), 3)],
        [ta2, ta3, round(rng.uniform(-0.3, 0.4), 3)],
        [ta3, _HORIZON, round(rng.uniform(1.5, 2.5), 3)],
    ]

    # Hidden vehicle M gains & actuator limits, and 3 rear_mode profiles
    h: Dict[str, Any] = {
        "x_a0": x_a0, "v_a0": v_a0,
        "x_m0": x_m0, "v_m0": v_m0,
        "x_r0": x_r0, "v_r0": v_r0,
        "lead_profile": lead_profile,
        "g_m_acc": round(rng.uniform(0.86, 1.14), 4),
        "g_m_brk": round(rng.uniform(0.88, 1.16), 4),
        "beta_m": round(rng.uniform(0.18, 0.28), 4),
        "a_m_min": round(rng.uniform(-4.4, -3.7), 3),
        "a_m_max": round(rng.uniform(3.2, 3.9), 3),
        "gamma_r": round(rng.uniform(0.24, 0.36), 4),
        "rear_modes": [
            {"tau": round(rng.uniform(1.65, 2.05), 3), "gain": round(rng.uniform(0.72, 0.82), 4),
             "a_min": -3.1, "a_max": 2.8},
            {"tau": round(rng.uniform(0.95, 1.25), 3), "gain": round(rng.uniform(0.96, 1.08), 4),
             "a_min": -3.8, "a_max": 3.4},
            {"tau": round(rng.uniform(0.42, 0.62), 3), "gain": round(rng.uniform(1.18, 1.32), 4),
             "a_min": -4.4, "a_max": 3.9},
        ],
    }

    # Conservative default controls (safe gaps, R hits velocity gate, M misses rendezvous)
    def_u = {
        "accel_1": round(rng.uniform(-1.95, -1.55), 3),
        "accel_2": round(rng.uniform(-0.35, 0.05), 3),
        "accel_3": round(rng.uniform(0.45, 0.95), 3),
        "switch_t1": round(rng.uniform(3.1, 3.7), 2),
        "switch_t2": round(rng.uniform(6.4, 7.1), 2),
        "brake_bias": 0.0,
        "rear_mode": 0,
    }
    schema = [
        {"name": "accel_1", "type": "continuous", "min": -4.0, "max": 4.0, "default": def_u["accel_1"]},
        {"name": "accel_2", "type": "continuous", "min": -4.0, "max": 4.0, "default": def_u["accel_2"]},
        {"name": "accel_3", "type": "continuous", "min": -4.0, "max": 4.0, "default": def_u["accel_3"]},
        {"name": "switch_t1", "type": "continuous", "min": 1.6, "max": 4.4, "default": def_u["switch_t1"]},
        {"name": "switch_t2", "type": "continuous", "min": 5.6, "max": 8.4, "default": def_u["switch_t2"]},
        {"name": "brake_bias", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "rear_mode", "type": "categorical", "choices": [0, 1, 2], "default": 0},
    ]

    # Sample oracle with non-default rear_mode (1 or 2) and shifted switching times
    star_mode = rng.choice([1, 2])
    star_t1 = round(rng.uniform(1.85, 2.65), 3)
    star_t2 = round(rng.uniform(5.85, 7.65), 3)
    if abs(star_t1 - def_u["switch_t1"]) < 0.55:
        return None
    star_u = {
        "accel_1": round(rng.uniform(-2.75, -1.45), 4),
        "accel_2": round(rng.uniform(0.35, 1.55), 4),
        "accel_3": round(rng.uniform(1.05, 2.35), 4),
        "switch_t1": star_t1,
        "switch_t2": star_t2,
        "brake_bias": round(rng.uniform(-0.75, 0.75), 4),
        "rear_mode": star_mode,
    }

    t_mid = round(rng.uniform(4.75, 5.25), 2)
    t_r_gate = round(rng.uniform(7.50, 8.60), 2)

    # Adjust default accel_2 in one linear step so default R velocity aligns near oracle R velocity
    sa_s, sm_s, sr_s = _simulate_va(h, star_u)
    xm_mid_s, _, _ = _eval_seg_va(sm_s, t_mid)
    xm_end_s, vm_end_s, _ = _eval_seg_va(sm_s, _HORIZON)
    _, vr_s, _ = _eval_seg_va(sr_s, t_r_gate)
    if min(vm_end_s, vr_s) < 3.5:
        return None

    sa_d0, sm_d0, sr_d0 = _simulate_va(h, def_u)
    _, vr_d0, _ = _eval_seg_va(sr_d0, t_r_gate)
    tau0 = h["rear_modes"][0]["tau"]
    gr0 = h["rear_modes"][0]["gain"]
    dt_p2 = max(0.0, min(def_u["switch_t2"] + tau0, t_r_gate) - (def_u["switch_t1"] + tau0))
    if dt_p2 > 0.8 and abs(vr_s - vr_d0) > 0.25 * vr_tol:
        delta_a2 = (vr_s - vr_d0) / (gr0 * dt_p2)
        g_eff = h["g_m_acc"] if delta_a2 >= 0 else h["g_m_brk"]
        cand_a2 = round(def_u["accel_2"] + delta_a2 / g_eff, 3)
        if -2.4 <= cand_a2 <= 1.2:
            def_u["accel_2"] = cand_a2
            schema[1]["default"] = cand_a2

    sa_d, sm_d, sr_d = _simulate_va(h, def_u)

    xm_mid_d, _, _ = _eval_seg_va(sm_d, t_mid)
    xm_end_d, vm_end_d, _ = _eval_seg_va(sm_d, _HORIZON)
    _, vr_d, _ = _eval_seg_va(sr_d, t_r_gate)

    if min(vm_end_d, vr_d) < 3.5:
        return None
    # R's scheduled velocity must be mutually compatible for BOTH default and oracle!
    if abs(vr_s - vr_d) > 0.70 * vr_tol:
        return None
    # Default must clearly miss M's green S1 rendezvous gates
    if (abs(xm_mid_d - xm_mid_s) < 2.2 * xmid_tol and abs(xm_end_d - xm_end_s) < 2.2 * xend_tol):
        return None

    # Minimum bumper clearances for default and oracle
    gam_d, _ = _min_gap_va(sa_d, sm_d)
    gmr_d, _ = _min_gap_va(sm_d, sr_d)
    gam_s, _ = _min_gap_va(sa_s, sm_s)
    gmr_s, _ = _min_gap_va(sm_s, sr_s)
    min_safe_both = min(gam_d, gmr_d, gam_s, gmr_s)
    if min_safe_both < 7.2:
        return None

    # Construct exact naive repair: keep rear_mode=0, brake_bias=0.0, switch_t1/t2 at default,
    # solve the 3x3 linear system for (accel_1, accel_2, accel_3) to hit M's 3 S1 targets!
    sol = _solve_3phase_naive(
        h["x_m0"], h["v_m0"], def_u["switch_t1"], def_u["switch_t2"], t_mid,
        xm_mid_s, xm_end_s, vm_end_s,
    )
    if sol is None:
        return None
    u1_n = _invert_m_accel(h, sol[0], 0.0)
    u2_n = _invert_m_accel(h, sol[1], 0.0)
    u3_n = _invert_m_accel(h, sol[2], 0.0)
    if u1_n is None or u2_n is None or u3_n is None:
        return None
    naive_u = {
        "accel_1": u1_n,
        "accel_2": u2_n,
        "accel_3": u3_n,
        "switch_t1": def_u["switch_t1"],
        "switch_t2": def_u["switch_t2"],
        "brake_bias": 0.0,
        "rear_mode": 0,
    }
    sa_n, sm_n, sr_n = _simulate_va(h, naive_u)
    xm_mid_n, _, _ = _eval_seg_va(sm_n, t_mid)
    xm_end_n, vm_end_n, _ = _eval_seg_va(sm_n, _HORIZON)
    _, vr_n, _ = _eval_seg_va(sr_n, t_r_gate)
    gam_n, _ = _min_gap_va(sa_n, sm_n)
    gmr_n, _ = _min_gap_va(sm_n, sr_n)

    # Confirm naive hits M's S1 targets cleanly (didn't hit stop-floor)
    if (abs(xm_mid_n - xm_mid_s) > 0.25 * xmid_tol
            or abs(xm_end_n - xm_end_s) > 0.25 * xend_tol
            or abs(vm_end_n - vm_end_s) > 0.25 * vend_tol):
        return None

    # Set d_safe cleanly below both default & oracle clearances
    d_safe = round(min_safe_both - 1.25 * gap_scale, 3)
    if d_safe < 4.5:
        return None

    # Set blue R velocity gate centered between default and oracle
    vr_center = 0.5 * (vr_d + vr_s)
    vr_gate_band = [round(vr_center - vr_tol, 3), round(vr_center + vr_tol, 3)]

    # Naive MUST visibly violate S2 (either bumper clearance or R velocity gate)
    naive_gap_viol = d_safe - min(gam_n, gmr_n)
    naive_vr_viol = max(vr_gate_band[0] - vr_n, vr_n - vr_gate_band[1])
    if max(naive_gap_viol, naive_vr_viol) < 0.55:
        return None

    scene: Dict[str, Any] = {
        "task_id": f"KIN_{idx:03d}",
        "family": "KIN",
        "discipline": "B",
        "split_role": "Primary",
        "difficulty": difficulty,
        "version": "5.0.0",
        "provenance": "MUSE:B10",
        "max_previews": 3,
        "control_schema": schema,
        "oracle_submission": {"controls": star_u},
        "naive_submission": {"controls": naive_u},
        "hidden": h,
        "t_mid": t_mid,
        "t_r_gate": t_r_gate,
        "x_mid_gate": [round(xm_mid_s - xmid_tol, 3), round(xm_mid_s + xmid_tol, 3)],
        "x_end_gate": [round(xm_end_s - xend_tol, 3), round(xm_end_s + xend_tol, 3)],
        "v_end_gate": [round(vm_end_s - vend_tol, 3), round(vm_end_s + vend_tol, 3)],
        "v_r_gate": vr_gate_band,
        "d_safe": d_safe,
    }

    # Require categorical rear_mode switch to be strictly necessary at oracle
    for alt_m in (0, 1, 2):
        if alt_m != star_mode:
            alt_v = verify_kin(scene, {"controls": {**star_u, "rear_mode": alt_m}})
            if alt_v["s4_pass"]:
                return None

    return scene


def generate_kin_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = _stable_seed("KIN", idx, salt=f"visrepair_v5_{difficulty}")
    while True:
        scene = _build_candidate(idx, difficulty, random.Random(seed))
        seed += 1
        if scene is None:
            continue
        vo = verify_kin(scene, scene["oracle_submission"])
        vd = verify_kin(scene, {"controls": _defaults(scene["control_schema"])})
        vn = verify_kin(scene, scene["naive_submission"])
        if (
            vo["s4_pass"] and vo["verifier_agree"]
            and vd["s2_preservation"] and (not vd["s1_local_fix"]) and vd["verifier_agree"]
            and vn["collateral_damage"] and vn["verifier_agree"]
        ):
            return scene


# ---------------------------------------------------------------------------
# Publication-grade 4-panel synchronized kinematics renderer
# ---------------------------------------------------------------------------
_INK = "#172F48"
_SLATE = "#475F75"
_LEAD_COLOR = "#B45309"
_REAR_COLOR = "#1D4ED8"
_S1_DARK = "#087452"
_S1_FILL = "#39BC88"
_S2_DARK = "#185DA9"
_S2_PALE = "#D8ECFF"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FCFDFE")
    ax.set_axisbelow(True)
    ax.grid(color="#E2E8F0", linewidth=0.7)
    ax.tick_params(colors=_SLATE, labelsize=8.5, length=3)
    for spine in ax.spines.values():
        spine.set_color("#94A3B8")
        spine.set_linewidth(0.85)


def _sample_segs(segs: List[_Seg], ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.empty_like(ts)
    vs = np.empty_like(ts)
    acs = np.empty_like(ts)
    for i, t in enumerate(ts):
        x, v, a = _eval_seg_va(segs, float(t))
        xs[i], vs[i], acs[i] = x, v, a
    return xs, vs, acs


def _draw_gate_bar(ax: plt.Axes, t: float, lo: float, hi: float, edge: str, fill: str, width: float = 0.24) -> None:
    rect = mpatches.Rectangle(
        (t - 0.5 * width, lo), width, hi - lo,
        facecolor=fill, edgecolor=edge, alpha=0.45, lw=1.6, zorder=4,
    )
    ax.add_patch(rect)
    ax.plot([t - 0.65 * width, t + 0.65 * width], [lo, lo], color=edge, lw=2.0, zorder=5)
    ax.plot([t - 0.65 * width, t + 0.65 * width], [hi, hi], color=edge, lw=2.0, zorder=5)


def render_kin_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    u = _defaults(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = _parse(scene, submission)
        if ok:
            u = parsed
    h = scene["hidden"]
    segs_a, segs_m, segs_r = _simulate_va(h, u)

    ts = np.linspace(0.0, _HORIZON, 501)
    xa, va, _ = _sample_segs(segs_a, ts)
    xm, vm, _ = _sample_segs(segs_m, ts)
    xr, vr, _ = _sample_segs(segs_r, ts)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.6, 7.8), dpi=100, facecolor="white")
        fig.text(0.055, 0.952, "Delayed-Response Convoy Rendezvous", color=_INK,
                 fontsize=17.5, weight="bold", va="center")
        fig.text(0.965, 0.952, scene["task_id"], color=_SLATE, fontsize=11.5,
                 weight="bold", ha="right", va="center")

        handles = [
            plt.Line2D([], [], color=_LEAD_COLOR, lw=2.0, ls="--", label="Lead Vehicle A"),
            plt.Line2D([], [], color=_INK, lw=2.5, label="Middle Vehicle M (Controlled)"),
            plt.Line2D([], [], color=_REAR_COLOR, lw=2.1, ls="-.", label="Rear Follower R"),
            mpatches.Patch(facecolor=_S1_FILL, edgecolor=_S1_DARK, alpha=0.45, lw=1.2, label="S1 Target Gates (M)"),
            mpatches.Patch(facecolor=_S2_PALE, edgecolor=_S2_DARK, lw=1.2, label="S2 Protected Envelopes / Gate"),
        ]
        fig.legend(
            handles=handles, loc="center", bbox_to_anchor=(0.51, 0.902),
            frameon=False, ncol=5, fontsize=8.8, handlelength=2.2, columnspacing=1.4, labelcolor=_INK,
        )

        # Panel 1 (Top-Left): Acceleration a(t)
        ax1 = fig.add_axes([0.06, 0.515, 0.415, 0.335])
        _style_ax(ax1)
        ax1.set_title(f"Acceleration Profiles a(t) · Rear Mode {u['rear_mode']}", color=_INK,
                      fontweight="bold", fontsize=10.5, pad=6)
        ax1.axhline(0.0, color="#94A3B8", lw=0.9, ls=":", zorder=1)
        for segs, col, ls, lw, zo in (
            (segs_a, _LEAD_COLOR, "--", 1.9, 3),
            (segs_r, _REAR_COLOR, "-.", 2.0, 4),
            (segs_m, _INK, "-", 2.5, 5),
        ):
            px: List[float] = []
            py: List[float] = []
            for s in segs:
                px.extend([s.t0, s.t1])
                py.extend([s.a, s.a])
            ax1.plot(px, py, color=col, ls=ls, lw=lw, zorder=zo)
        for sw_t, lbl in ((u["switch_t1"], "t₁"), (u["switch_t2"], "t₂")):
            ax1.axvline(sw_t, color="#64748B", lw=1.0, ls=":", zorder=2)
            ax1.text(
                sw_t, 4.48, lbl, color=_SLATE, fontsize=8.2, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=6,
            )
        ax1.set_xlim(0.0, _HORIZON)
        ax1.set_ylim(-4.8, 4.8)
        ax1.set_xlabel("Time t (s)", color=_SLATE, fontsize=8.8)
        ax1.set_ylabel("Acceleration a (m/s²)", color=_SLATE, fontsize=8.8)

        # Panel 2 (Top-Right): Velocity v(t) with S1 terminal gate & S2 rear gate
        ax2 = fig.add_axes([0.55, 0.515, 0.415, 0.335])
        _style_ax(ax2)
        ax2.set_title("Velocity Profiles v(t) · S1 Terminal & S2 Rear Gates", color=_INK,
                      fontweight="bold", fontsize=10.5, pad=6)
        ax2.plot(ts, va, color=_LEAD_COLOR, ls="--", lw=1.9, zorder=3)
        ax2.plot(ts, vr, color=_REAR_COLOR, ls="-.", lw=2.1, zorder=4)
        ax2.plot(ts, vm, color=_INK, ls="-", lw=2.5, zorder=5)

        vend_lo, vend_hi = scene["v_end_gate"]
        vr_lo, vr_hi = scene["v_r_gate"]
        _draw_gate_bar(ax2, _HORIZON - 0.08, vend_lo, vend_hi, _S1_DARK, _S1_FILL, width=0.22)
        _draw_gate_bar(ax2, float(scene["t_r_gate"]), vr_lo, vr_hi, _S2_DARK, _S2_PALE, width=0.26)
        _, vm_end, _ = _eval_seg_va(segs_m, _HORIZON)
        _, vr_g, _ = _eval_seg_va(segs_r, float(scene["t_r_gate"]))
        ax2.scatter([_HORIZON], [vm_end], s=36, color=_INK, zorder=6)
        ax2.scatter([float(scene["t_r_gate"])], [vr_g], s=36, color=_REAR_COLOR, zorder=6)

        v_max = max(float(np.max(va)), float(np.max(vm)), float(np.max(vr)), vend_hi, vr_hi)
        ax2.set_xlim(0.0, _HORIZON + 0.35)
        ax2.set_ylim(-0.5, v_max + 2.4)
        ax2.set_xlabel("Time t (s)", color=_SLATE, fontsize=8.8)
        ax2.set_ylabel("Velocity v (m/s)", color=_SLATE, fontsize=8.8)

        # Panel 3 (Bottom-Left): Displacement x(t) with S1 gates + tangent wedge + S2 buffers
        ax3 = fig.add_axes([0.06, 0.082, 0.415, 0.335])
        _style_ax(ax3)
        ax3.set_title("S1 · Displacement x(t) & Convoy Clearance Channel", color=_S1_DARK,
                      fontweight="bold", fontsize=10.5, pad=6)
        d_safe = float(scene["d_safe"])
        # Blue safety buffer ribbons below A and above R
        ax3.fill_between(ts, xa - d_safe, xa, color=_S2_PALE, alpha=0.65, zorder=2)
        ax3.plot(ts, xa - d_safe, color=_S2_DARK, lw=1.1, ls=":", zorder=2.5)
        ax3.fill_between(ts, xr, xr + d_safe, color=_S2_PALE, alpha=0.65, zorder=2)
        ax3.plot(ts, xr + d_safe, color=_S2_DARK, lw=1.1, ls=":", zorder=2.5)

        ax3.plot(ts, xa, color=_LEAD_COLOR, ls="--", lw=1.9, zorder=3)
        ax3.plot(ts, xr, color=_REAR_COLOR, ls="-.", lw=2.1, zorder=3.5)
        ax3.plot(ts, xm, color=_INK, ls="-", lw=2.5, zorder=5)

        t_mid = float(scene["t_mid"])
        xmid_lo, xmid_hi = scene["x_mid_gate"]
        xend_lo, xend_hi = scene["x_end_gate"]
        _draw_gate_bar(ax3, t_mid, xmid_lo, xmid_hi, _S1_DARK, _S1_FILL, width=0.26)
        _draw_gate_bar(ax3, _HORIZON - 0.08, xend_lo, xend_hi, _S1_DARK, _S1_FILL, width=0.24)
        # Green terminal tangent wedge showing target terminal slope v_M(T)
        x_end_c = 0.5 * (xend_lo + xend_hi)
        dt_w = 1.1
        wedge = mpatches.Polygon(
            [(_HORIZON, x_end_c),
             (_HORIZON - dt_w, x_end_c - vend_lo * dt_w),
             (_HORIZON - dt_w, x_end_c - vend_hi * dt_w)],
            closed=True, facecolor=_S1_FILL, edgecolor=_S1_DARK, alpha=0.26, lw=1.0, zorder=3,
        )
        ax3.add_patch(wedge)
        xm_mid_v, _, _ = _eval_seg_va(segs_m, t_mid)
        xm_end_v, _, _ = _eval_seg_va(segs_m, _HORIZON)
        ax3.scatter([t_mid, _HORIZON], [xm_mid_v, xm_end_v], s=36, color=_INK, zorder=6)

        ax3.set_xlim(0.0, _HORIZON + 0.35)
        ax3.set_ylim(-3.0, max(float(np.max(xa)), xend_hi) + 12.0)
        ax3.set_xlabel("Time t (s)", color=_SLATE, fontsize=8.8)
        ax3.set_ylabel("Position x (m)", color=_SLATE, fontsize=8.8)

        # Panel 4 (Bottom-Right): S2 Continuous Bumper Clearances
        ax4 = fig.add_axes([0.55, 0.082, 0.415, 0.335])
        _style_ax(ax4)
        ax4.set_title("S2 · Continuous Bumper Clearances Δx(t)", color=_S2_DARK,
                      fontweight="bold", fontsize=10.5, pad=6)
        gap_am = xa - xm
        gap_mr = xm - xr
        g_top = max(float(np.max(gap_am)), float(np.max(gap_mr)), d_safe + 12.0) + 3.0
        g_bot = min(0.0, float(np.min(gap_am)), float(np.min(gap_mr))) - 2.0
        ax4.axhspan(d_safe, g_top, color=_S2_PALE, alpha=0.72, zorder=2)
        ax4.axhline(d_safe, color=_S2_DARK, lw=1.7, zorder=3)
        ax4.axhline(0.0, color="#94A3B8", lw=0.9, ls="--", zorder=2.5)
        ax4.plot(ts, gap_am, color=_INK, lw=2.3, label="Front gap (x_A − x_M)", zorder=5)
        ax4.plot(ts, gap_mr, color=_REAR_COLOR, lw=2.1, ls="-.", label="Rear gap (x_M − x_R)", zorder=4.5)
        ax4.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
        ax4.set_xlim(0.0, _HORIZON)
        ax4.set_ylim(g_bot, g_top)
        ax4.set_xlabel("Time t (s)", color=_SLATE, fontsize=8.8)
        ax4.set_ylabel("Bumper clearance Δx (m)", color=_SLATE, fontsize=8.8)

        return _save_figure(fig, out_path)


def kin_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    smap = {s["name"]: s for s in scene["control_schema"]}
    return f"""# TinyLab · `{scene['task_id']}` · Delayed-Response Convoy Rendezvous

Inspect `/inputs/scene.png`. Three vehicles travel along a 1-D lane over `t ∈ [0, 10]` s:
- **Lead A** (dashed orange) follows a fixed emergency braking and recovery maneuver.
- **Middle M** (solid dark) follows your 3-phase signed acceleration schedule (`accel_1`, `accel_2`, `accel_3`) with switching times (`switch_t1`, `switch_t2`) and `brake_bias`.
- **Rear R** (dash-dot blue) automatically follows M's executed acceleration with a mode-dependent reaction delay, gain, and saturation limit controlled by `rear_mode`.

- **S1 — Repair Target (green):**
  1. Guide M through the green intermediate position gate at `t = {scene['t_mid']}` s (bottom-left panel).
  2. Guide M into the green terminal position gate at `t = 10` s (bottom-left panel).
  3. Match M's terminal velocity/tangent inside the green terminal velocity gate at `t = 10` s (top-right panel & tangent wedge).
- **S2 — Protected Subsystem (blue):**
  1. Keep Rear R's velocity inside its blue scheduled velocity gate at `t = {scene['t_r_gate']}` s (top-right panel).
  2. Maintain **both** continuous bumper clearances (`x_A(t) − x_M(t)` and `x_M(t) − x_R(t)`) inside the blue safe clearance region for **all** `t ∈ [0, 10]` s (bottom-right panel and blue buffer bands on `x(t)`), including interior equal-velocity minima between switching points.

## Controls
- `accel_1` (continuous `[-4.0, 4.0]`, default `{smap['accel_1']['default']}`): Phase-1 signed acceleration request on `[0, switch_t1)`.
- `accel_2` (continuous `[-4.0, 4.0]`, default `{smap['accel_2']['default']}`): Phase-2 signed acceleration request on `[switch_t1, switch_t2)`.
- `accel_3` (continuous `[-4.0, 4.0]`, default `{smap['accel_3']['default']}`): Phase-3 signed acceleration request on `[switch_t2, 10]`.
- `switch_t1` (continuous `[1.6, 4.4]`, default `{smap['switch_t1']['default']}`): First switching time `t₁` (seconds).
- `switch_t2` (continuous `[5.6, 8.4]`, default `{smap['switch_t2']['default']}`): Second switching time `t₂` (seconds).
- `brake_bias` (continuous `[-1.0, 1.0]`, default `0.0`): Asymmetric braking-vs-drive authority trim on M that also scales R's braking response.
- `rear_mode` (categorical `{{0, 1, 2}}`, default `0`): Selects Rear R's automatic follower reaction delay, gain, and actuator limits (`0`: slow/lagging, `1`: medium, `2`: agile).

**Delayed convoy dynamics:** Tuning `accel_1..3` alone to hit M's green rendezvous gates without coordinating `rear_mode`, `switch_t1`, `switch_t2`, and `brake_bias` triggers transient bumper-clearance encroachment (often at interior equal-velocity roots between breakpoints) or pulls R out of its blue scheduled velocity gate. Actuator gains, saturation limits, and reaction delays are hidden.

Use `render_preview` at most **{previews}** times (`max_previews = {previews}`), then `submit` one JSON object `{{"controls": {{...}}}}` with all seven named numeric controls. Use an integer, not a boolean, for `rear_mode`.
"""
