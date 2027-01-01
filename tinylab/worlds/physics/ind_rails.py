"""Family 18 (IND) · Coupled induction rail network.

A and B are independent continuous-time checks, not time-grid simulations:
  A clips the moving rods, solves two meshes and bounds affine pieces.
  B differentiates swept magnet polygons, solves the common node and checks
    the resulting line segments against the green and blue masks.
The two ends of different pieces at the same time are distinct one-sided
limits. A vertical connector drawn at a field jump is not a third sample.
"""
from __future__ import annotations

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

__all__ = ["generate_ind_instance", "render_ind_scene", "verify_ind", "ind_instruction"]

# R_Q/r_1 at the initial trim, relative gate and force tolerances, timing guard (s).
_LEVELS = {
    "moderate": (0.45, 0.130, 0.125, 0.036),
    "hard":     (0.76, 0.095, 0.090, 0.026),
    "extreme":  (1.16, 0.070, 0.065, 0.018),
}
_EPS = 1e-9
_Point = Tuple[float, float]


class _State(NamedTuple):
    t: float
    i1: float
    fq: float
    i2: float
    f1: float
    f2: float


def _parse(scene, submission):
    try:
        return _parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        # In particular, a JSON integer need not fit in a Python float.
        return False, "invalid control value or key", {}


# V_A: piecewise-affine mesh solution, also used by the oscilloscope.
def _span(track, x, bottom, top):
    half = 0.5 * (track["gap0"] + track["taper"] * x)
    return max(0.0, min(half, top) - max(-half, bottom))


def _mesh_trace(h, u) -> List[Tuple[_State, _State]]:
    r1 = h["r1"]
    r2 = h["r2_taps"][u["ballast_tap"]]
    # The shunt bypasses a series pad outside the sensing field, not Q itself.
    rq = h["sensor_r"] + h["pad_r"] / (1.0 + h["shunt_gain"] * u["shunt_trim"])
    det = r1 * r2 + rq * (r1 + r2)
    events = {0.0, 1.0}
    motors = []
    for i, track in enumerate(h["tracks"], 1):
        x0, v = u[f"start_{i}"], u[f"speed_{i}"]
        motors.append((track, x0, v, 1 if i == 1 else u["field_polarity"]))
        for left, right, bottom, top, _ in track["fields"]:
            # All x edges and all crossings of a rail with a horizontal field edge.
            xs = [left, right]
            for y in (bottom, top):
                for s in (-2.0, 2.0):
                    x = (s * y - track["gap0"]) / track["taper"]
                    if left < x < right:
                        xs.append(x)
            events.update(round((x - x0) / v, 13) for x in xs if x0 < x < x0 + v)

    def state(t, inside):
        cuts = []
        for track, x0, v, sign in motors:
            # Select the magnet on the open interval; evaluate its closed limit.
            k = sum(b * _span(track, x0 + v * t, lo, hi)
                    for a, z, lo, hi, b in track["fields"] if a <= x0 + v * inside < z)
            cuts.append(sign * k)
        k1, k2 = cuts
        e1, e2 = u["speed_1"] * k1, u["speed_2"] * k2
        i1 = ((r2 + rq) * e1 - rq * e2) / det
        i2 = ((r1 + rq) * e2 - rq * e1) / det
        return _State(t, i1, h["kq"] * (i1 + i2), i2, -k1 * i1, -k2 * i2)

    times = sorted(events)
    return [(state(a, (a + b) / 2), state(b, (a + b) / 2)) for a, b in zip(times, times[1:])]


def _extrema(trace, lo, hi, channel):
    values = []
    for a, b in trace:
        if a.t <= hi and b.t >= lo:
            for t in (max(lo, a.t), min(hi, b.t)):
                values.append(a[channel] + (b[channel] - a[channel]) * (t - a.t) / (b.t - a.t))
    return min(values), max(values)


def _clearances(scene, trace):
    current = []
    for start, end, low, high in scene["current_gates"]:
        ymin, ymax = _extrema(trace, start, end, 1)
        current.append(min(ymin - low, high - ymax))

    # Force minus either corridor edge is affine between consecutive knots.
    knots = scene["force_corridor"]
    times, lows, highs = zip(*knots)
    force = float("inf")
    for a, b in trace:
        checks = [a.t, b.t] + [t for t in times if a.t < t < b.t]
        for t in checks:
            y = a.fq + (b.fq - a.fq) * (t - a.t) / (b.t - a.t)
            force = min(force, y - np.interp(t, times, lows), np.interp(t, times, highs) - y)
    return current, float(force)


# V_B: flux of intersected polygons. No rod spans, mesh events or mesh results.
def _clip(poly, distance):
    """Clip a convex polygon to the positive side of a directed line."""
    out = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        dp, dq = distance(*p), distance(*q)
        if dp >= 0.0:
            out.append(p)
        if dp * dq < 0.0:
            s = dp / (dp - dq)
            out.append((p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])))
    return out


def _area(poly: List[_Point]) -> float:
    return abs(sum(x * v - u * y for (x, y), (u, v) in zip(poly, poly[1:] + poly[:1]))) / 2.0


def _flux_pieces(track, start, velocity, direction):
    """Quadratic swept area on each vertex-to-vertex strip gives exact dPhi/dt."""
    pieces = []
    for left, right, low, high, field in track["fields"]:
        poly = [(left, low), (right, low), (right, high), (left, high)]
        for side in (-2.0, 2.0):
            poly = _clip(poly, lambda x, y: track["gap0"] + track["taper"] * x + side * y)
        xs = sorted({p[0] for p in poly})
        for a, b in zip(xs, xs[1:]):
            if b - a < 1e-12 or b <= start or a >= start + velocity:
                continue
            strip = _clip(_clip(poly, lambda x, y: x - a), lambda x, y: b - x)
            strip = [(x - a, y) for x, y in strip]
            half = _area(_clip(strip, lambda x, y: (b - a) / 2.0 - x))
            full = _area(strip)
            # Phi(0)=0. Differentiate the interpolant through 0, half and full.
            gain = direction * field * velocity / (b - a)
            ta, tb = round((a - start) / velocity, 13), round((b - start) / velocity, 13)
            if tb <= ta:
                continue
            pieces.append((ta, tb, gain * (4 * half - full), gain * (3 * full - 4 * half)))
    return pieces


def _contained(a, b, ya, yb, left, right):
    """Intersect a trace segment with a time slab and test both mask half-planes."""
    x0, lo0, hi0 = left
    x1, lo1, hi1 = right
    p, q = max(a, x0), min(b, x1)
    if p > q:
        return True
    # A trapezoid is convex: the clipped chord is inside iff both ends are.
    for x in (p, q):
        y = ((b - x) * ya + (x - a) * yb) / (b - a)
        below = (x1 - x0) * (y - lo0) - (lo1 - lo0) * (x - x0)
        above = (x1 - x0) * (hi0 - y) + (hi1 - hi0) * (x - x0)
        if min(below, above) < -_EPS * (x1 - x0):
            return False
    return True


def _flux_verify(scene, u):
    h = scene["hidden"]
    sources = [_flux_pieces(h["tracks"][0], u["start_1"], u["speed_1"], 1),
               _flux_pieces(h["tracks"][1], u["start_2"], u["speed_2"], u["field_polarity"])]
    times = {0.0, 1.0}
    for pieces in sources:
        times.update(t for piece in pieces for t in piece[:2] if 0 < t < 1)
    g1 = 1 / h["r1"]
    g2 = 1 / h["r2_taps"][u["ballast_tap"]]
    pad_g = 1 / h["pad_r"] + u["shunt_trim"] * h["shunt_gain"] / h["pad_r"]
    gq = pad_g / (1 + pad_g * h["sensor_r"])

    def node(t, sample):
        e1, e2 = (sum((ea * (b - t) + eb * (t - a)) / (b - a)
                      for a, b, ea, eb in pieces if a < sample < b) for pieces in sources)
        voltage = (g1 * e1 + g2 * e2) / (g1 + g2 + gq)
        return (e1 - voltage) * g1, voltage * gq * h["kq"]

    gates = scene["current_gates"]
    corridor = scene["force_corridor"]
    inside = [True] * len(gates)
    safe = True
    events = sorted(times)
    for a, b in zip(events, events[1:]):
        ia, fa = node(a, (a + b) / 2)
        ib, fb = node(b, (a + b) / 2)
        for i, (x0, x1, lo, hi) in enumerate(gates):
            if not _contained(a, b, ia, ib, (x0, lo, hi), (x1, lo, hi)):
                inside[i] = False
        if not all(_contained(a, b, fa, fb, p, q) for p, q in zip(corridor, corridor[1:])):
            safe = False
    return inside, safe


def verify_ind(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return _make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False,
                             s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
                             details={"error": msg})
    margins, force = _clearances(scene, _mesh_trace(scene["hidden"], u))
    gates_a = [gap >= -_EPS for gap in margins]
    local, protected = all(gates_a), force >= -_EPS
    gates_b, force_b = _flux_verify(scene, u)
    mask_pass = all(gates_b) and force_b
    return _make_verdict(s0_valid=True, s1_local_fix=local, s2_preservation=protected,
                         s3_visual_fidelity=mask_pass, verifier_a_pass=local and protected,
                         verifier_b_pass=mask_pass, details={"mesh_gates": gates_a,
                         "mesh_corridor": protected, "flux_gates": gates_b, "flux_corridor": force_b})


# Witness design. The two flat-field load points have the same total current J
# but different fractions in branch 1. Taper, clipping and finite switching
# windows are then checked on the actual traces, not on these nominal values.
def _track(rng, join, t_cross, v_ref, field_scale, post):
    gap = rng.uniform(0.40, 0.55)
    slope = rng.choice([-1, 1]) * gap * rng.uniform(0.17, 0.32)
    track = {"gap0": gap - slope * join, "taper": slope, "fields": []}
    for left, right, t_ref, ratio in ((rng.uniform(0.025, 0.080), join, 0.20, 1.0),
                                      (join, rng.uniform(2.62, 2.82), 0.80, -post)):
        # Finite pole faces cut only part of the rod. One edge crosses a rail
        # within the working stroke; the other can clip at large excursions.
        x_ref = join + (t_ref - t_cross) * v_ref
        top = (gap + slope * (x_ref - join + rng.uniform(-0.24, 0.24))) / 2
        bottom = top - gap * rng.uniform(0.61, 0.74)
        if rng.random() < 0.5:
            bottom, top = -top, -bottom
        field = field_scale * ratio / _span(track, x_ref, bottom, top)
        track["fields"].append([left, right, bottom, top, field])
    return track


def _corridor(traces, crossings, guard, tol):
    """Calibrate the outer plateaus, commutation pockets and split-field plateau."""
    first, last = sorted(crossings)
    knots = []
    pad = 1.4 * guard
    for a, b in ((0.0, first - pad), (first + pad, last - pad), (last + pad, 1.0)):
        for t in (a, b):
            forces = [_extrema(trace, t, t, 2)[0] for trace in traces]
            if a == 0.0 or b == 1.0:
                center = sum(forces) / 2
                knots.append([t, center - tol, center + tol])
            else:
                knots.append([t, min(forces) - tol, max(forces) + tol])
    # Finite timing latitude: no solution needs an exact coincidence of jumps.
    for t in crossings:
        bounds = [_extrema(trace, t - pad, t + pad, 2) for trace in traces]
        for x in (t - guard, t + guard):
            knots.append([x, min(p[0] for p in bounds) - tol, max(p[1] for p in bounds) + tol])
    return sorted(knots)


def _candidate(idx, difficulty, rng):
    rq_ratio, gate_tol, force_tol, guard = _LEVELS[difficulty]
    opposed = rng.random() < 0.5
    polarity = rng.choice([-1, 1])
    total = rng.uniform(0.75, 1.15)
    post = rng.uniform(0.86, 1.14)
    r1 = rng.uniform(0.72, 1.08)
    r2 = r1 * rng.uniform(0.90, 1.12)
    rq = r1 * rq_ratio * rng.uniform(0.96, 1.04)
    gain = rng.uniform(2.7, 3.6)
    sensor = rq * rng.uniform(0.10, 0.18)
    pad = (rq - sensor) * (1 + 0.5 * gain)
    trim = round(rng.uniform(0.78, 0.94) if opposed else rng.uniform(0.19, 0.29), 4)
    new_rq = sensor + pad / (1 + gain * trim)
    # In the opposed case, branch 2 sinks rather than supplies current. Set
    # its calibrated tap by inverting r2*I2 + R_Q*J for a reachable back-emf.
    if opposed:
        d, c = rng.uniform(0.59, 0.72), rng.uniform(1.40, 1.54)
        new_r2 = (new_rq + rng.uniform(0.65, 0.89) * (r2 * (1 - d) + rq)) / (c - 1)
    else:
        d, c = rng.uniform(0.30, 0.39), rng.uniform(0.78, 0.90)
        new_r2 = r2 * rng.uniform(0.40, 0.64)
    extra = rng.choice([min(r2, new_r2) * 0.55, (r2 * new_r2) ** 0.5, max(r2, new_r2) * 1.85])
    taps = sorted([r2, new_r2, extra])
    v1, v2 = round(rng.uniform(0.82, 0.94), 4), round(rng.uniform(1.29, 1.54), 4)
    e1, e2 = r1 * d + rq, r2 * (1 - d) + rq  # emf per unit J
    v1_star = round(v1 * (r1 * c + new_rq) / e1, 4)
    v2_star = round(v2 * abs(new_r2 * (1 - c) + new_rq) / e2, 4)
    # Current-only fix: solve for the first drive with all other dials untouched.
    j_naive = 1 + (c - d) * r2 / (r2 + rq)
    v1_naive = round(v1 * (r1 * c + rq * j_naive) / e1, 4)
    crossings = [rng.uniform(0.382, 0.431), rng.uniform(0.569, 0.618)]
    rng.shuffle(crossings)
    joins = [rng.uniform(1.27, 1.35), rng.uniform(1.27, 1.35)]

    def start(i, v):
        return round(joins[i] - crossings[i] * v, 4)

    def dial(name, lo, hi, default):
        return {"name": name, "type": "continuous", "min": lo, "max": hi, "default": default}

    schema = [dial("start_1", 0.0, 1.15, start(0, v1)), dial("start_2", 0.0, 1.15, start(1, v2)),
              dial("speed_1", 0.55, 2.15, v1), dial("speed_2", 0.55, 2.15, v2),
              dial("shunt_trim", 0.0, 1.0, 0.5),
              {"name": "ballast_tap", "type": "categorical", "choices": [0, 1, 2], "default": taps.index(r2)},
              {"name": "field_polarity", "type": "binary", "choices": [-1, 1], "default": polarity}]
    initial = _defaults(schema)
    star = {"start_1": start(0, v1_star), "start_2": start(1, v2_star),
            "speed_1": v1_star, "speed_2": v2_star, "shunt_trim": trim,
            "ballast_tap": taps.index(new_r2), "field_polarity": -polarity if opposed else polarity}
    naive = dict(initial, start_1=start(0, v1_naive), speed_1=v1_naive)
    for controls in (star, naive):
        if any(not s["min"] + 0.01 < controls[s["name"]] < s["max"] - 0.01 for s in schema[:5]):
            return None

    h = {"r1": r1, "r2_taps": taps, "sensor_r": sensor, "pad_r": pad, "shunt_gain": gain,
         "kq": rng.uniform(0.82, 1.25), "tracks": [
             _track(rng, joins[0], crossings[0], (v1 + v1_star) / 2, polarity * total * e1 / v1, post),
             _track(rng, joins[1], crossings[1], (v2 + v2_star) / 2, total * e2 / v2, post)]}
    base, target, local = (_mesh_trace(h, u) for u in (initial, star, naive))
    gates = []
    for center, factor in ((0.2, 1.0), (0.8, post)):
        t = center + rng.uniform(-0.028, 0.028)
        width = rng.uniform(0.069, 0.096)
        left, right = round(t - width, 3), round(t + width, 3)
        mid = sum(_extrema(target, left, right, 1)) / 2
        radius = gate_tol * c * total * factor
        gates.append([left, right, mid - radius, mid + radius])
    if gates[0][2] * gates[1][2] >= 0 or any(lo * hi <= 0 for _, _, lo, hi in gates):
        return None
    tol = force_tol * total * h["kq"]
    scene = {"task_id": f"IND_{idx:03d}", "family": "IND", "discipline": "B",
             "split_role": "Sealed_OOD", "difficulty": difficulty, "version": "5.0.0",
             "provenance": "MUSE:B08", "max_previews": 3, "control_schema": schema,
             "oracle_submission": {"controls": star}, "naive_submission": {"controls": naive},
             "hidden": h, "current_gates": gates,
             "force_corridor": _corridor((base, target), crossings, guard, tol)}
    for trace, want_current, want_force in ((target, True, True), (base, False, True), (local, True, False)):
        currents, force = _clearances(scene, trace)
        if any((gap if want_current else -gap) < 0.2 * gate_tol * c * total for gap in currents):
            return None
        if (force if want_force else -force) < 0.25 * tol:
            return None
    return scene


def generate_ind_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = _stable_seed("IND", idx, salt=f"visrepair_v5_{difficulty}")
    while True:
        scene = _candidate(idx, difficulty, random.Random(seed))
        seed += 1
        if scene is None:
            continue
        oracle = verify_ind(scene, scene["oracle_submission"])
        base = verify_ind(scene, {"controls": _defaults(scene["control_schema"])})
        naive = verify_ind(scene, scene["naive_submission"])
        if (oracle["s4_pass"] and base["s2_preservation"] and not base["s1_local_fix"]
                and naive["collateral_damage"] and base["verifier_agree"] and naive["verifier_agree"]):
            return scene


_INK = "#172F48"
_SLATE = "#475F75"
_S1_DARK = "#087452"
_S1_FILL = "#39BC88"
_S2_DARK = "#185DA9"
_S2_FILL = "#539FE7"
_S2_PALE = "#D8ECFF"
_B_POS_EDGE = "#B45309"
_B_POS_FILL = "#FEF3C7"
_B_NEG_EDGE = "#6D28D9"
_B_NEG_FILL = "#EDE9FE"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FCFDFE")
    ax.set_axisbelow(True)
    ax.grid(color="#E2E8F0", linewidth=0.7)
    ax.tick_params(colors=_SLATE, labelsize=8.5, length=3)
    for spine in ax.spines.values():
        spine.set_color("#94A3B8")
        spine.set_linewidth(0.85)


def _draw_track_panel(
    ax: plt.Axes,
    track: Dict[str, Any],
    x0: float,
    v: float,
    polarity: int,
    title: str,
    accent: str,
) -> None:
    _style_ax(ax)
    ax.set_title(title, color=accent, fontweight="bold", fontsize=11.0, pad=7)
    x_max = max(2.85, max(f[1] for f in track["fields"]) + 0.08, x0 + v + 0.08)
    xs = np.linspace(0.0, x_max, 240)
    half_y = 0.5 * (track["gap0"] + track["taper"] * xs)
    y_lim = max(0.55, float(np.max(np.abs(half_y))) * 1.48)
    for _, _, lo, hi, _ in track["fields"]:
        y_lim = max(y_lim, abs(lo) * 1.18, abs(hi) * 1.18)

    # Magnetic pole regions (color + symbol denote sign of effective B_z, never numeric values)
    for left, right, bottom, top, b_val in track["fields"]:
        eff_b = polarity * b_val
        is_pos = eff_b >= 0.0
        fc = _B_POS_FILL if is_pos else _B_NEG_FILL
        ec = _B_POS_EDGE if is_pos else _B_NEG_EDGE
        rect = mpatches.Rectangle(
            (left, bottom), right - left, top - bottom,
            facecolor=fc, edgecolor=ec, linewidth=1.2, alpha=0.82, zorder=1,
        )
        ax.add_patch(rect)
        sym = "⊙" if is_pos else "⊗"
        n_cols = 4
        cx_vals = np.linspace(left + 0.14 * (right - left), right - 0.14 * (right - left), n_cols)
        cy = 0.5 * (bottom + top)
        for cx in cx_vals:
            ax.text(cx, cy, sym, color=ec, fontsize=9.5, ha="center", va="center", alpha=0.85, zorder=2)

    # Tapered rails
    ax.fill_between(xs, -half_y, half_y, color="#F1F5F9", alpha=0.35, zorder=1.5)
    ax.plot(xs, half_y, color="#334155", linewidth=2.6, zorder=3)
    ax.plot(xs, -half_y, color="#334155", linewidth=2.6, zorder=3)

    # Slider start rod (dashed), end rod (solid), and stroke arrow
    x1 = x0 + v
    h0 = 0.5 * (track["gap0"] + track["taper"] * x0)
    h1 = 0.5 * (track["gap0"] + track["taper"] * x1)
    ax.plot([x0, x0], [-h0 * 1.08, h0 * 1.08], color=accent, lw=2.2, ls="--", zorder=4)
    ax.plot([x1, x1], [-h1 * 1.08, h1 * 1.08], color=_INK, lw=3.2, zorder=5)
    ax.scatter([x0, x0], [-h0, h0], s=26, facecolors="white", edgecolors=accent, linewidths=1.3, zorder=5)
    ax.scatter([x1, x1], [-h1, h1], s=30, color=_INK, zorder=6)
    ax.annotate(
        "", xy=(x1, 0.0), xytext=(x0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=accent, lw=2.0, mutation_scale=13),
        zorder=5,
    )
    ax.text(x0, h0 * 1.15, "t=0", color=accent, fontsize=8.0, ha="center", va="bottom", fontweight="bold")
    ax.text(x1, h1 * 1.15, "t=1", color=_INK, fontsize=8.0, ha="center", va="bottom", fontweight="bold")

    ax.set_xlim(-0.04, x_max)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel("Rail position x (m)", color=_SLATE, fontsize=9.0)
    ax.set_ylabel("Lateral y (m)", color=_SLATE, fontsize=9.0)


def _plot_piecewise(ax: plt.Axes, trace: List[Tuple[_State, _State]], channel: int) -> Tuple[float, float]:
    vals: List[float] = []
    prev_end: Optional[Tuple[float, float]] = None
    for a, b in trace:
        ya, yb = float(a[channel]), float(b[channel])
        vals.extend((ya, yb))
        if prev_end is not None and abs(prev_end[1] - ya) > 1e-6:
            ax.plot([a.t, a.t], [prev_end[1], ya], color="#94A3B8", lw=1.0, ls=":", zorder=3)
            ax.scatter([a.t], [prev_end[1]], s=24, facecolors="white", edgecolors=_INK, lw=1.1, zorder=5)
            ax.scatter([a.t], [ya], s=24, color=_INK, zorder=5)
        ax.plot([a.t, b.t], [ya, yb], color=_INK, lw=2.3, solid_capstyle="butt", zorder=4)
        prev_end = (b.t, yb)
    return min(vals), max(vals)


def render_ind_scene(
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
    trace = _mesh_trace(h, u)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.4, 7.6), dpi=100, facecolor="white")
        fig.text(0.06, 0.948, "Coupled Induction Rail Network", color=_INK, fontsize=17.5,
                 weight="bold", va="center")
        fig.text(0.96, 0.948, scene["task_id"], color=_SLATE, fontsize=11.5,
                 weight="bold", ha="right", va="center")

        handles = [
            mpatches.Patch(facecolor=_B_POS_FILL, edgecolor=_B_POS_EDGE, lw=1.1, label="Field Bz > 0 (⊙)"),
            mpatches.Patch(facecolor=_B_NEG_FILL, edgecolor=_B_NEG_EDGE, lw=1.1, label="Field Bz < 0 (⊗)"),
            mpatches.Patch(facecolor=_S1_FILL, edgecolor=_S1_DARK, alpha=0.45, lw=1.2, label="S1 Target Current Gates"),
            mpatches.Patch(facecolor=_S2_PALE, edgecolor=_S2_DARK, lw=1.2, label="S2 Protected Force Corridor"),
            plt.Line2D([], [], color=_INK, lw=2.3, label="Simulated Trace"),
        ]
        fig.legend(
            handles=handles, loc="center", bbox_to_anchor=(0.51, 0.893),
            frameon=False, ncol=5, fontsize=9.0, handlelength=2.2, columnspacing=1.6, labelcolor=_INK,
        )

        # Top row: Apparatus (Track 1 & Track 2)
        ax1 = fig.add_axes([0.065, 0.525, 0.41, 0.31])
        ax2 = fig.add_axes([0.555, 0.525, 0.41, 0.31])
        _draw_track_panel(ax1, h["tracks"][0], u["start_1"], u["speed_1"], 1,
                          "Track 1 · Primary Slider Loop (I₁)", _S1_DARK)
        pol_tag = "+1" if u["field_polarity"] > 0 else "−1"
        _draw_track_panel(ax2, h["tracks"][1], u["start_2"], u["speed_2"], u["field_polarity"],
                          f"Track 2 · Coupled Slider (Tap {u['ballast_tap']}, Pol {pol_tag})", _S2_DARK)

        # Bottom-left: S1 Branch-1 current I_1(t)
        ax3 = fig.add_axes([0.065, 0.088, 0.41, 0.34])
        _style_ax(ax3)
        ax3.set_title("S1 · Repair Target: Branch-1 Current I₁(t)", color=_S1_DARK,
                      fontweight="bold", fontsize=11.0, pad=7)
        ax3.axhline(0.0, color="#64748B", lw=1.0, ls="--", zorder=1)
        g_lo, g_hi = float("inf"), float("-inf")
        for left, right, lo, hi in scene["current_gates"]:
            g_lo, g_hi = min(g_lo, lo), max(g_hi, hi)
            rect = mpatches.Rectangle(
                (left, lo), right - left, hi - lo,
                facecolor=_S1_FILL, edgecolor=_S1_DARK, alpha=0.35, lw=1.5, zorder=2,
            )
            ax3.add_patch(rect)
            ax3.plot([left, right, right, left, left], [lo, lo, hi, hi, lo],
                     color=_S1_DARK, lw=1.5, zorder=3)
        tmin, tmax = _plot_piecewise(ax3, trace, 1)
        y0 = min(g_lo, tmin)
        y1 = max(g_hi, tmax)
        pad_y = max(0.15, 0.14 * (y1 - y0))
        ax3.set_xlim(0.0, 1.0)
        ax3.set_ylim(y0 - pad_y, y1 + pad_y)
        ax3.set_xlabel("Normalized time t (s)", color=_SLATE, fontsize=9.0)
        ax3.set_ylabel("Current I₁ (A)", color=_SLATE, fontsize=9.0)

        # Bottom-right: S2 Return-rod force F_Q(t)
        ax4 = fig.add_axes([0.555, 0.088, 0.41, 0.34])
        _style_ax(ax4)
        ax4.set_title("S2 · Protected Subsystem: Return-Rod Force F_Q(t)", color=_S2_DARK,
                      fontweight="bold", fontsize=11.0, pad=7)
        ax4.axhline(0.0, color="#64748B", lw=1.0, ls="--", zorder=1)
        kts, klos, khis = zip(*scene["force_corridor"])
        ax4.fill_between(kts, klos, khis, color=_S2_PALE, alpha=0.85, zorder=2)
        ax4.plot(kts, klos, color=_S2_DARK, lw=1.5, zorder=3)
        ax4.plot(kts, khis, color=_S2_DARK, lw=1.5, zorder=3)
        fmin, fmax = _plot_piecewise(ax4, trace, 2)
        fy0 = min(min(klos), fmin)
        fy1 = max(max(khis), fmax)
        fpad = max(0.12, 0.16 * (fy1 - fy0))
        ax4.set_xlim(0.0, 1.0)
        ax4.set_ylim(fy0 - fpad, fy1 + fpad)
        ax4.set_xlabel("Normalized time t (s)", color=_SLATE, fontsize=9.0)
        ax4.set_ylabel("Force F_Q (N)", color=_SLATE, fontsize=9.0)

        return _save_figure(fig, out_path)


def ind_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    schema_map = {s["name"]: s for s in scene["control_schema"]}
    return f"""# TinyLab · `{scene['task_id']}` · Coupled Induction Rail Network

Inspect `/inputs/scene.png`. Two motor-driven conducting sliders move along tapered rails through bounded vertical magnetic pole regions (`⊙` out of page, `⊗` into page). Both loops share a stationary resistive force-sensor return rod **Q** (`R_Q` with adjustable shunt).

- **S1 — Repair Target (green, bottom-left):** Restore Branch-1 current `I₁(t)` so the trace remains completely inside **both** opposite-signed green target gates over their entire time spans (including one-sided limits at any field jump).
- **S2 — Protected Subsystem (blue, bottom-right):** Preserve the return-rod electromagnetic force `F_Q(t)` continuously inside the blue calibration corridor for all `t ∈ [0, 1]`.

## Controls
- `start_1` (continuous `[{schema_map['start_1']['min']}, {schema_map['start_1']['max']}]`, default `{schema_map['start_1']['default']}`): Track 1 slider initial x-position.
- `start_2` (continuous `[{schema_map['start_2']['min']}, {schema_map['start_2']['max']}]`, default `{schema_map['start_2']['default']}`): Track 2 slider initial x-position.
- `speed_1` (continuous `[{schema_map['speed_1']['min']}, {schema_map['speed_1']['max']}]`, default `{schema_map['speed_1']['default']}`): Track 1 constant slider speed.
- `speed_2` (continuous `[{schema_map['speed_2']['min']}, {schema_map['speed_2']['max']}]`, default `{schema_map['speed_2']['default']}`): Track 2 constant slider speed.
- `shunt_trim` (continuous `[{schema_map['shunt_trim']['min']}, {schema_map['shunt_trim']['max']}]`, default `{schema_map['shunt_trim']['default']}`): Shunt bypass dial adjusting the effective shared return resistance outside the sensing rod.
- `ballast_tap` (categorical `{{0, 1, 2}}`, default `{schema_map['ballast_tap']['default']}`): Discrete ballast resistance tap on Track 2.
- `field_polarity` (binary `{{-1, 1}}`, default `{schema_map['field_polarity']['default']}`): Reverses Track 2's magnetic field polarity (`+1` direct, `-1` inverted).

**Coupled induction physics:** Changing `start_1` and `speed_1` alone to hit the green `I₁(t)` gates shifts the total shared current `I₁ + I₂`, pushing `F_Q(t)` out of the blue protected corridor (collateral damage). Magnetic pole strengths, rail contact resistances, and ballast taps are hidden and must be inferred from the visual response. Coordinate both tracks, the shunt trim, the ballast tap, and Track 2's field polarity to satisfy S1 and S2 simultaneously.

Use `render_preview` at most **{previews}** times (`max_previews = {previews}`), then `submit` one JSON object `{{"controls": {{...}}}}` with all seven named numeric controls. Use integers, not booleans, for discrete controls.
"""
