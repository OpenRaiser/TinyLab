"""Family 28 (ARC) Neuroendocrine Homeostasis Repair.

Two cold challenges share receptor memory. Correcting the thyroid axis increases
metabolic demand; delayed insulin and glucagon feed back through low glucose.
The adrenal trim changes clearance, and the cold switch selects direct cold drive
or a slower, rectified pituitary relay. All signals are synthetic deviations.

V_A checks the simultaneous Euler solution on the full six-decimal state grid.
V_B reads an independent, lossless 400 px/unit strip raster, not the display PNG.
"""
from __future__ import annotations

import pathlib
import random
from fractions import Fraction as _Fraction
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..common import make_verdict as _make_verdict, save_figure as _save_figure, stable_seed as _stable_seed
from ..controls import default_controls_from_schema as _defaults, parse_typed_controls as _parse_typed_controls

__all__ = ["generate_arc_instance", "render_arc_scene", "verify_arc", "arc_instruction"]

_HZ = 32
_COUNT = 48 * _HZ + 1
_LATE = 32 * _HZ
_UNIT = 1_000_000  # Integer micro-deviations, exactly representable in float64.
_TIME = np.arange(_COUNT, dtype=np.float64) / _HZ
_COLD = ((2, 6), (16, 20))
_CUE = ((2, 3), (16, 17))
_MEAL = ((17, 20),)
# Left-endpoint inputs: quiet, cold, cold + feeding cue, cold + nutrients.
_PHASE = np.zeros(_COUNT - 1, dtype=np.intp)
for _phase, _spans in enumerate((_COLD, _CUE, _MEAL), 1):
    for _start, _stop in _spans:
        _PHASE[_start * _HZ:_stop * _HZ] = _phase

# Level, H and T half-widths, glucose floor, ceiling and recovery half-width.
_RULES = {
    "moderate": (0, 0.070, 0.045, -0.340, 0.450, 0.060),
    "hard":     (1, 0.056, 0.036, -0.330, 0.435, 0.052),
    "extreme":  (2, 0.045, 0.030, -0.320, 0.420, 0.045),
}


def _schema() -> List[Dict[str, Any]]:
    return [
        {"name": "k", "type": "continuous", "min": 0.2, "max": 2.0, "default": 0.35},
        {"name": "f", "type": "continuous", "min": 0.2, "max": 1.6, "default": 0.6},
        {"name": "i", "type": "continuous", "min": 0.4, "max": 5.0, "default": 1.5},
        {"name": "j", "type": "continuous", "min": 0.4, "max": 5.0, "default": 1.0},
        {"name": "trim", "type": "continuous", "min": -0.4, "max": 0.4, "default": 0.0},
        {"name": "b", "type": "binary", "choices": [0, 1], "default": 0},
        {"name": "cold_mode", "type": "categorical", "choices": [0, 1], "default": 0},
    ]


def _parse(scene, submission):
    try:
        return _parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, ValueError, TypeError):
        # Overlarge JSON integers can overflow the shared parser's float conversion.
        return False, "invalid control value", {}


def _euler(cases: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> np.ndarray:
    """Vectorize over states and candidate systems; only time is sequential.

    Each row encodes the numerator and denominator of one Euler update. Delays
    use two *old* compartments, never an in-place filter. Milliscale coefficients
    keep the linear numerators integral. For a nonintegral multiplier, resolve
    possible rounding ties with the original rational before advancing time.
    """
    H, T, G, P, R, A, F1, F2, I1, I, J1, J = range(12)
    RP, RP_POS, P_POS, G_POS, LOW = range(12, 17)
    n = len(cases)
    matrix = np.zeros((n, 12, 17), dtype=np.float64)
    divisor = np.empty((n, 12), dtype=np.float64)
    drive = np.zeros((4, n, 12), dtype=np.float64)
    guard = np.full((n, 12), 0.5, dtype=np.float64)
    exact = {}
    for z, (h, u) in enumerate(cases):
        m, den = matrix[z], divisor[z]
        tau, d, alpha, beta, relay = (round(1000 * h[key]) for key in ("tau", "d", "alpha", "beta", "relay"))
        k, f, i, j, trim = (_Fraction(str(u[key])) for key in ("k", "f", "i", "j", "trim"))
        rho = _Fraction(str(h["rho"]))

        # H <- cold - delayed thyroid feedback - hypoglycaemia; P <- H - T/4.
        den[H] = den[P] = 32_000
        m[H, H], m[H, LOW] = 31_000, -350
        drive[1:, z, H] = 1000 * _UNIT
        m[P, P], m[P, H], m[P, T] = 31_000, 1000, -250
        # T <- k R P. R recovers over 12 units and depletes only for P > 0.
        den[T], den[R] = 64 * _UNIT, 384 * _UNIT
        m[T, T], m[R, R] = 63 * _UNIT, 383 * _UNIT
        drive[:, z, R] = _UNIT ** 2
        # 0.5 A' = (1-mode) C + mode relay P+ + g - (1+trim) A.
        den[A] = 16_000
        m[A, LOW], m[A, P_POS] = 1000, u["cold_mode"] * relay
        drive[1:, z, A] = (1 - u["cold_mode"]) * 1000 * _UNIT
        # T feedback, insulin and glucagon transit chains.
        for first, second, lag in ((F1, F2, tau), (I1, I, d), (J1, J, d)):
            den[first] = den[second] = _HZ * lag
            m[first, first] = m[second, second] = _HZ * lag - 1000
            m[second, first] = 1000
        m[F1, T] = 1000
        drive[2, z, I1] = 600 * (1 - u["b"]) * _UNIT
        den[G] = 64_000
        m[G, G], m[G, A], m[G, T], m[G, I], m[G, J] = 63_000, alpha, -beta, -1000, 1000
        drive[3, z, G] = 750 * _UNIT
        for row, col, gain in ((H, F2, -1000 * f), (T, RP, k), (R, RP_POS, -12 * rho * k),
                               (A, A, 15_000 - 1000 * trim), (I1, G_POS, 1000 * i), (J1, LOW, 1000 * j)):
            m[row, col] = float(gain)
            if gain.denominator != 1 or row in (T, R):
                guard[z, row] = 0.5 - 1e-6
                exact[z, row] = col, gain

    state = np.zeros((n, 17), dtype=np.float64)
    state[:, R] = _UNIT
    raw, rounded = np.empty_like(divisor), np.empty_like(divisor)
    column, product = state[:, :, None], raw[:, :, None]
    p, r, glucose = state[:, P], state[:, R], state[:, G]
    pp, gp = state[:, P_POS], state[:, G_POS]
    rp, rp_pos, low = state[:, RP], state[:, RP_POS], state[:, LOW]
    history = np.empty((_COUNT, n, 3), dtype=np.float64)
    history[0] = 0.0
    for tick, phase in enumerate(_PHASE, 1):
        np.maximum(p, 0, out=pp)
        np.maximum(glucose, 0, out=gp)
        np.subtract(gp, glucose, out=low)
        np.multiply(r, p, out=rp)
        np.multiply(r, pp, out=rp_pos)
        np.matmul(matrix, column, out=product)
        raw += drive[phase]
        raw /= divisor
        np.rint(raw, out=rounded)
        near = np.abs(raw - rounded) > guard
        if near.any():
            for z, row in zip(*np.nonzero(near)):
                col, gain = exact[z, row]
                weights = matrix[z, row].astype(np.int64).tolist()
                weights[col] = gain
                num = int(drive[phase, z, row]) + sum(w * int(x) for w, x in zip(weights, state[z]) if w)
                rounded[z, row] = round(num / int(divisor[z, row]))
        state[:, :12] = rounded
        history[tick] = rounded[:, :3]
    return history.transpose(1, 2, 0).astype(np.int64)


def _margins(trace, target, limits):
    """V_A: signed clearances at the worst sample, in integer micro-units."""
    h_tol, t_tol, low, high, late = limits
    h_err, t_err = np.abs(trace[:2] - target).max(axis=1)
    glucose = trace[2]
    return (h_tol - h_err, t_tol - t_err, glucose.min() - low, high - glucose.max(),
            late - np.abs(glucose[_LATE:]).max())


def _raster_check(trace, target, limits):
    """V_B: paint, recover and test three palette-coded strips, one column/tick.

    The palette retains the subrow within a 1/400-unit pixel. Only pixels on
    a mask edge need that fine coordinate, so even exact boundary hits agree
    without relaxing the tolerance or consulting V_A's numerical clearances.
    """
    top = 1_500_000
    pitch = _UNIT // 400
    height = 1 + 2 * top // pitch
    # Render one strip at a time. Time-major storage keeps each vertical scan
    # contiguous, and the same buffer can be reused for the three palettes.
    image = np.empty((_COUNT, height), dtype=np.uint16)
    tick = np.arange(_COUNT)
    rows = np.arange(height, dtype=np.int16)
    complete = True
    inside = []
    for panel, signal in enumerate(trace):
        row, subrow = np.divmod(top - signal, pitch)
        visible = (signal >= -top) & (signal <= top)
        color = ((panel + 1) << 12) | subrow
        image.fill(0)
        image[tick[visible], row[visible]] = color[visible]
        center = image.argmax(axis=1)
        ink = image[tick, center]
        present = (ink >> 12) == panel + 1
        complete &= bool(present.all())
        offset = ink & 4095

        # Paint inclusive vertical runs from the reference or the stepped
        # glucose envelope. Image rows increase *downward*.
        if panel < 2:
            upper = target[panel] + limits[panel]
            lower = target[panel] - limits[panel]
        else:
            upper = np.where(_TIME < 32, limits[3], limits[4])
            lower = np.where(_TIME < 32, limits[2], -limits[4])
        first, start = np.divmod(top - upper, pitch)
        last, stop = np.divmod(top - lower, pitch)
        mask = (rows >= first.astype(np.int16)[:, None]) & (rows <= last.astype(np.int16)[:, None])
        covered = present & mask[tick, center]
        covered &= (center != first) | (offset >= start)
        covered &= (center != last) | (offset <= stop)
        inside.append(bool(covered.all()))
    return inside[0] and inside[1], inside[2], complete


def _judge(trace, target, limits):
    margins = _margins(trace, target, limits)
    repair = min(margins[:2]) >= 0
    preserve = min(margins[2:]) >= 0
    green, blue, complete = _raster_check(trace, target, limits)
    return _make_verdict(
        s0_valid=True, s1_local_fix=repair, s2_preservation=preserve, s3_visual_fidelity=complete,
        verifier_a_pass=repair and preserve, verifier_b_pass=green and blue and complete,
        details={"margins": {key: int(value) / _UNIT for key, value in zip(
            ("H", "T", "G_lower", "G_upper", "G_recovery"), margins)},
            "raster_repair": green, "raster_preservation": blue, "raster_complete": complete},
    )


def verify_arc(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return _make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False,
                             s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
                             details={"error": msg})
    trace = _euler([(scene["hidden"], u)])[0]
    return _judge(trace, np.asarray(scene["target_ht_micro"], dtype=np.int64), scene["limits_micro"])


def _proposal(rng, level, block, mode):
    def draw(lo, hi):
        return round(rng.uniform(lo, hi), 3)

    # Independent physiological draws. Higher tiers strictly increase both
    # thyroid/glucose demand and the pituitary/adrenal stress linkage.
    hidden = {
        "tau": draw(0.78, 1.13), "d": draw(0.70, 0.98), "rho": draw(0.100, 0.154),
        "alpha": draw(0.234, 0.326), "beta": draw(1.300 + 0.1 * level, 1.399 + 0.1 * level),
        "relay": draw(1.15 + 0.08 * level, 1.21 + 0.08 * level),
    }
    # A delayed adrenal response needs less simultaneous glucagon support.
    if mode:
        j = draw(1.35 - 0.12 * level, 3.3 - 0.68 * level + 0.48 * block)
        trim = draw(-0.16 + 0.11 * level - 0.13 * block, 0.37)
    else:
        j = draw(1.75 - 0.13 * level + 0.28 * block, 4.55 - 0.62 * level + 0.15 * block)
        trim = draw(-0.34 + 0.15 * block, 0.34)
    witness = {
        "k": draw(0.95 - 0.11 * level, 1.64 - 0.2 * level), "f": draw(0.57 + 0.06 * level, 1.34),
        "i": draw(0.50, 1.27), "j": j, "trim": trim, "b": block, "cold_mode": mode,
    }
    return hidden, witness


def generate_arc_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = _stable_seed("ARC", idx, salt=f"visrepair_v5_{difficulty}")
    rng = random.Random(seed)
    block, mode = rng.randrange(2), rng.randrange(2)
    level, *bounds = _RULES[difficulty]
    limits = [round(v * _UNIT) for v in bounds]
    schema = _schema()
    default = _defaults(schema)
    attempt = 0
    while True:
        # Select the switch regime *before* screening, not by its acceptance rate.
        proposals = [_proposal(rng, level, block, mode) for _ in range((12, 16, 24)[level])]
        if attempt:
            # Interior direct-path construction, screened just like every other
            # proposal. Small independent draws keep even fallback traces seeded.
            proposals.append((
                {"tau": rng.randint(937, 943) / 1000, "d": rng.randint(808, 812) / 1000,
                 "rho": 0.132, "alpha": rng.randint(268, 272) / 1000,
                 "beta": round(1.35 + 0.1 * level, 3), "relay": proposals[0][0]["relay"]},
                {"k": round(1.35 - 0.2 * level, 3), "f": 1.05, "i": 0.8,
                 "j": round(3.35 - 0.6 * level, 3), "trim": -0.1, "b": 0, "cold_mode": 0},
            ))
        cases = []
        for hidden, witness in proposals:
            naive = dict(default, k=witness["k"], f=witness["f"])
            cases.extend(((hidden, witness), (hidden, default), (hidden, naive)))
        systems = _euler(cases).reshape(len(proposals), 3, 3, _COUNT)
        for z, (oracle, initial, thyroid_only) in enumerate(systems):
            target = oracle[:2]
            om = _margins(oracle, target, limits)
            dm = _margins(initial, target, limits)
            nm = _margins(thyroid_only, target, limits)
            if min(om[2], om[3], dm[2], dm[3]) < 6000 or min(om[4], dm[4]) < 3000:
                continue
            if max(dm[:2]) > -100_000 or nm[0] < 4000 or nm[1] < 3000 or nm[2] > -14_000:
                continue
            # Use the same dual adjudication as public verification, without
            # repeating integrations. Check each raster channel even on failures.
            passed = True
            for trace, s1, s2 in ((oracle, True, True), (initial, False, True), (thyroid_only, True, False)):
                v = _judge(trace, target, limits)
                if not (v["verifier_agree"] and v["s3_visual_fidelity"] and v["s4_pass"] == (s1 and s2)
                        and v["s1_local_fix"] == v["details"]["raster_repair"] == s1
                        and v["s2_preservation"] == v["details"]["raster_preservation"] == s2):
                    passed = False
                    break
            if passed:
                hidden, witness = proposals[z]
                return {
                    "task_id": f"ARC_{idx:03d}", "family": "ARC", "discipline": "D",
                    "split_role": "Sealed_OOD", "difficulty": difficulty, "version": "5.0.0",
                    "provenance": "MUSE:D07", "max_previews": 3, "control_schema": schema,
                    "hidden": hidden, "limits_micro": limits, "target_ht_micro": target.tolist(),
                    "oracle_submission": {"controls": witness}, "naive_submission": {"controls": cases[3*z + 2][1]},
                }
        attempt += 1
        rng = random.Random(seed + attempt)


_INK = "#172F47"
_MUTED = "#4B6277"
_GREEN = "#148050"
_BLUE = "#2466B3"
_TARGET = "#ACE8C5"
_SAFE = "#BBDDFC"


def _pathways(ax, controls):
    """Signed diagram, with the active input to A and I shown for this preview."""
    bg = "#F1F5F9"
    ax.set(xlim=(0, 280), ylim=(600, 0))
    ax.set_axis_off()
    ax.add_patch(mpatches.FancyBboxPatch((1, 1), 278, 598, boxstyle="round,pad=0,rounding_size=14",
                                         facecolor=bg, edgecolor="#DBE4ED", lw=0.9))

    def text(x, y, label, size=9, color=_INK, weight="normal", **kwargs):
        ax.text(x, y, label, ha="center", va="center", color=color, fontsize=size,
                fontweight=weight, zorder=5, **kwargs)

    def node(x, y, name, label="", source=False):
        w = 76 if source else 46
        face, edge = ("#FFFFFF", "#C2D0DD") if source else (_INK, _INK)
        ax.add_patch(mpatches.FancyBboxPatch((x-w/2, y-17), w, 34, boxstyle="round,pad=0,rounding_size=7",
                                             facecolor=face, edgecolor=edge, zorder=3))
        text(x, y, name, 8.5 if source else 11, _INK if source else "white", "bold")
        if label:
            text(x, y+30, label, 8.3, _MUTED)

    def link(points, sign, pos):
        col = "#126C72" if sign == "+" else "#B44431"
        if len(points) > 2:
            ax.plot(*zip(*points[:-1]), color=col, lw=1.25)
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, shrinkA=0, shrinkB=0, mutation_scale=11))
        text(*pos, sign, 11, col, "bold", bbox=dict(fc=bg, ec="none", pad=0.4))

    text(140, 28, "Feedback pathways", 12, _INK, "bold")
    text(74, 55, "+  stimulates", 9, "#126C72", "bold")
    text(205, 55, "−  inhibits", 9, "#B44431", "bold")
    link([(231, 121), (231, 88), (51, 88), (51, 120)], "−", (78, 88))
    text(147, 88, "delayed feedback", 8.3, _MUTED, bbox=dict(fc=bg, ec="none", pad=1.4))
    node(51, 139, "H")
    node(141, 139, "P")
    node(231, 139, "T")
    link([(74, 139), (116, 139)], "+", (95, 139))
    link([(164, 139), (206, 139)], "+", (185, 139))
    link([(218, 156), (218, 184), (153, 184), (153, 158)], "−", (185, 184))
    node(51, 246, "Cold", source=True)
    node(141, 246, "A", "Adrenal")
    link([(51, 229), (51, 158)], "+", (51, 195))
    if controls["cold_mode"]:
        link([(130, 156), (130, 227)], "+", (130, 196))
    else:
        link([(89, 246), (116, 246)], "+", (100, 246))
    node(51, 342, "High G" if controls["b"] else "Cue or\nhigh G", source=True)
    node(141, 342, "I", "Insulin")
    node(51, 438, "Low G", source=True)
    node(141, 438, "J", "Glucagon")
    node(231, 342, "G")
    node(231, 438, "Meal", source=True)
    link([(231, 156), (231, 323)], "−", (231, 245))
    link([(164, 255), (215, 323)], "+", (192, 292))
    link([(89, 342), (116, 342)], "+", (100, 342))
    link([(164, 342), (206, 342)], "−", (185, 342))
    link([(89, 438), (116, 438)], "+", (100, 438))
    link([(164, 429), (215, 361)], "+", (192, 392))
    link([(231, 421), (231, 361)], "+", (231, 394))
    ax.plot([18, 262], [500, 500], lw=0.9, color="#CFDBE6")
    text(140, 526, "Low glucose feedback", 9.5, _INK, "bold")
    text(140, 559, "Low G also stimulates A\nand suppresses H.", 9.2, _MUTED, linespacing=1.4)


def render_arc_scene(scene: Dict[str, Any], out_path: pathlib.Path | str,
                     submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ok, _, u = _parse(scene, submission)
    if not ok:
        u = _defaults(scene["control_schema"])
    curves = _euler([(scene["hidden"], u)])[0] / _UNIT
    target = np.asarray(scene["target_ht_micro"]) / _UNIT
    ht, tt, low, high, late = np.asarray(scene["limits_micro"]) / _UNIT
    fig = plt.figure(figsize=(12.2, 7.6), dpi=100, facecolor="white")
    fig.text(0.023, 0.947, "Neuroendocrine homeostasis", fontsize=16, fontweight="bold", va="center", color=_INK)
    fig.text(0.023, 0.91, f"{scene['task_id']}   /   Two cold challenges", color=_MUTED, fontsize=10, va="center")
    for x, label, edge, face in ((0.46, "Current response", _INK, None),
                                  (0.63, "S1  Repair target", _GREEN, _TARGET),
                                  (0.796, "S2  Protected range", _BLUE, _SAFE)):
        if face is None:
            fig.add_artist(plt.Line2D([x, x+0.024], [0.94, 0.94], color=edge, lw=2.1, transform=fig.transFigure))
        else:
            fig.add_artist(mpatches.Rectangle((x, 0.929), 0.024, 0.022, transform=fig.transFigure,
                                               edgecolor=edge, facecolor=face, lw=1.1))
        fig.text(x+0.031, 0.94, label, color=_INK, fontsize=9.8, va="center")
    _pathways(fig.add_axes([0.018, 0.075, 0.232, 0.8]), u)

    left, width = 0.35, 0.625
    stim = fig.add_axes([left, 0.772, width, 0.105])
    stim.set(xlim=(0, 48), ylim=(-0.5, 3.5))
    stim.set_axis_off()
    for x, name in ((4.5, "Cold + sham cue"), (18.5, "Cold + feeding"), (40, "Recovery")):
        stim.text(x, 3.1, name, ha="center", va="center", color=_INK, fontsize=9.2, fontweight="bold")
    for y, label, spans, color in ((2, "Cold", _COLD, "#7656B4"), (1, "Cue", _CUE, "#CD6D29"),
                                   (0, "Nutrients", _MEAL, "#A84E77")):
        stim.text(-3.0, y, label, fontsize=9, color=_MUTED, ha="center", va="center")
        stim.add_patch(mpatches.Rectangle((0, y-0.26), 48, 0.52, facecolor="#EEF2F7", ec="none"))
        for start, stop in spans:
            stim.add_patch(mpatches.Rectangle((start, y-0.26), stop-start, 0.52, facecolor=color, ec="none"))

    # Draw the glucose step with a vertical edge exactly at 32, not a ramp.
    g_time = (0, 32, 32, 48)
    envelopes = ((_TIME, target[0]-ht, target[0]+ht), (_TIME, target[1]-tt, target[1]+tt),
                 (g_time, (low, low, -late, -late), (high, high, late, late)))
    rows = ((0.554, "H", "TRH", -0.65, 1.10, 0.5), (0.327, "T", "Thyroid", -0.4, 0.8, 0.25),
            (0.100, "G", "Glucose", -0.5, 0.55, 0.2))
    for r, (bottom, symbol, label, lo, hi, spacing) in enumerate(rows):
        ax = fig.add_axes([left, bottom, width, 0.196])
        x, floor, ceiling = envelopes[r]
        y = curves[r]
        edge, fill = (_GREEN, _TARGET) if r < 2 else (_BLUE, _SAFE)
        ymin = min(lo, min(floor)-0.035, y.min()-0.035)
        ymax = max(hi, max(ceiling)+0.035, y.max()+0.035)
        while (ymax-ymin) / spacing > 6:
            spacing *= 2
        ax.set(xlim=(0, 48), ylim=(ymin, ymax), facecolor="#FBFDFE")
        ax.set_xticks(np.arange(0, 49, 4))
        ax.set_yticks(np.arange(np.ceil(ymin/spacing), np.floor(ymax/spacing)+1) * spacing)
        ax.tick_params(axis="both", labelsize=8.4, colors=_MUTED, length=3)
        ax.tick_params(axis="x", labelbottom=(r == 2))
        ax.grid(color="#DAE3EC", lw=0.65)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#BCCBD9")
        ax.fill_between(x, floor, ceiling, facecolor=fill, edgecolor="none", zorder=1)
        ax.plot(x, floor, color=edge, lw=0.95, zorder=2)
        ax.plot(x, ceiling, color=edge, lw=0.95, zorder=2)
        ax.axhline(0, color="#66798F", ls=(0, (4, 4)), lw=0.7, zorder=2)
        ax.axvline(32, color="#627993", ls=(0, (2, 3)), lw=0.9, zorder=2)
        ax.plot(_TIME, y, color=_INK, lw=1.9, zorder=3)
        fig.text(0.279, bottom+0.11, symbol, fontsize=15, fontweight="bold", color=edge, ha="center")
        fig.text(0.279, bottom+0.078, label, fontsize=8.9, color=_MUTED, ha="center")
    ax.set_xlabel("Time  (model units)", fontsize=9.5, color=_INK, labelpad=6)
    return _save_figure(fig, out_path)


def arc_instruction(scene: Dict[str, Any]) -> str:
    return f"""# TinyLab · `{scene['task_id']}` · Neuroendocrine Homeostasis Repair

Inspect `/inputs/scene.png`. The dark traces are signed deviations from rest. The stimulus
ribbons share their time axis: cold starts at 2 and 16. The first feeding cue is a sham;
only the second is followed by nutrients. The pathway map shows stimulation (+) and inhibition (−).

- **S1 — Repair Target (green):** Keep both H (TRH) and T (thyroid hormone) inside their
  respective moving green bands at **every sample**, including the dips and recovery.
- **S2 — Protected Subsystem (blue):** Keep G (glucose) inside the blue corridor throughout.
  It narrows at time 32; stay inside the narrow band through time 48. Band edges count as inside.

## Controls
Send all seven entries in a single `controls` object. Use integer choices, not booleans.

| Name | Type | Range or choices | Default | Effect |
| --- | --- | --- | --- | --- |
| `k` | continuous | [0.2, 2.0] | 0.35 | Thyroid activation by pituitary TSH (P); receptors deplete with use. |
| `f` | continuous | [0.2, 1.6] | 0.6 | Strength of delayed negative feedback from T to H. |
| `i` | continuous | [0.4, 5.0] | 1.5 | Insulin gain when glucose is high; insulin lowers G. |
| `j` | continuous | [0.4, 5.0] | 1.0 | Glucagon gain when glucose is low; glucagon raises G. |
| `trim` | continuous | [-0.4, 0.4] | 0.0 | Adrenal damping trim. Positive clears A faster; negative sustains its glucose support. |
| `b` | binary | {{0, 1}} | 0 | Cephalic reflex blockade: 0 allows cue-driven insulin; 1 blocks that cue only. |
| `cold_mode` | categorical | {{0, 1}} | 0 | Cold-stress pathway: 0 drives A directly from cold; 1 routes it through positive P. |

**The controls are physically coupled.** The naive thyroid-only repair triggers collateral
damage: higher T consumes glucose, and low G suppresses H. Delayed counter-regulation can
also cause rebound. Check both episodes and the late tail before committing.

Use `render_preview` for up to **{scene.get('max_previews', 3)} previews** (`max_previews`), then send one
JSON object `{{"controls": {{...}}}}` with all seven final controls via `submit`.
"""
