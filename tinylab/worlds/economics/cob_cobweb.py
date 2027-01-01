"""Family 33 (COB): Grain Cobweb & Strategic Reserve.

Six successive harvests clear in competing feed and household markets. Farmers
plant against yesterday's expectations; reserve grain and imports go to households
but depress the return on the domestic crop. A producer floor is a deficiency
payment, not a retail price constraint.

V_A clears quantities forward with rational arithmetic. V_B instead evolves the
planting plan in quantity space, clips intersections on inverse-demand lines and
measures the resulting surplus polygons and inventory bars.
"""
from __future__ import annotations

import math
import pathlib
import random
from fractions import Fraction as _Fraction
from typing import Any, Dict, List, NamedTuple as _NamedTuple, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from ..common import make_verdict as _make_verdict, save_figure as _save_figure, stable_seed as _stable_seed
from ..controls import default_controls_from_schema as _defaults, parse_typed_controls as _parse_typed_controls

__all__ = ("generate_cob_instance", "render_cob_scene", "verify_cob", "cob_instruction")

# Coupling tier, feed price half-width, surplus floor, terminal reserve floor.
_LEVELS = {
    "moderate": (0, 0.50, 60.5, 2.00),
    "hard": (1, 0.31, 61.5, 2.25),
    "extreme": (2, 0.19, 62.5, 2.45),
}


def _schema() -> List[Dict[str, Any]]:
    return [
        {"name": "a", "type": "continuous", "min": 0.34, "max": 0.56, "default": 0.40},
        {"name": "s", "type": "continuous", "min": 0.0, "max": 3.0, "default": 0.0},
        {"name": "release_rate", "type": "continuous", "min": 0.0, "max": 1.0, "default": 1.0},
        {"name": "damping_tax", "type": "continuous", "min": 0.0, "max": 0.8, "default": 0.0},
        {"name": "import_trim", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
        {"name": "trigger", "type": "categorical", "choices": [0, 1, 2], "default": 0},
        {"name": "floor_mode", "type": "categorical", "choices": [0, 1], "default": 0},
    ]


def _parse(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return _parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        # Oversized JSON integers and incomparable non-JSON keys must fail closed.
        return False, "invalid control keys or numeric values", {}


def _rat(x: float) -> _Fraction:
    return _Fraction(str(x))  # Exact decimals as serialized in the scene/submission.


class _Season(_NamedTuple):
    feed: float | _Fraction
    home: float | _Fraction
    quantity: float | _Fraction
    surplus: float | _Fraction
    reserve: float | _Fraction
    expected: float | _Fraction
    next_expected: float | _Fraction


def _harvests(h: Dict[str, Any], u: Dict[str, Any], *, exact: bool = True) -> List[_Season]:
    """V_A. Only the witness search uses the cheaper floating-point recurrence."""
    num = _rat if exact else float
    a, subsidy, tax = num(u["a"]), num(u["s"]), num(u["damping_tax"])
    cap = num(h["release_limit"]) * num(u["release_rate"])
    threshold = num(h["triggers"][u["trigger"]])
    imports = num(h["buffer_gain"]) * num(u["import_trim"])
    floor = num(h["price_floor"]) if u["floor_mode"] else 0
    supply, speed = num(h["supply_response"]), num(h["adjustment"])
    memory = num(h["tax_memory"])
    bf, bh = num(h["feed_slope"]), num(h["home_slope"])
    anchor = expected = num(9.6)
    reserve = num(3)
    rows = []
    for shock in h["shocks"]:
        crop = 20 + supply * (expected - anchor) + num(shock)
        feed_qty, home_qty = a * crop, (1 - a) * crop + imports
        release = min(reserve, cap, max(0, threshold - home_qty))
        home_qty += release
        reserve -= release
        pf, ph = 20 - bf * feed_qty, 20 - bh * home_qty
        # Tax windfalls over a benchmark that follows the planting forecast.
        farm_price = a * pf + (1 - a) * ph
        offer = max(floor, farm_price) + subsidy
        benchmark = anchor + memory * (expected - anchor)
        net = offer - tax * max(0, offer - benchmark)
        updated = expected + speed * (net - expected)
        rows.append(_Season(pf, ph, home_qty, bh * home_qty ** 2 / 2, reserve, expected, updated))
        expected = updated
    return rows


def _geometry(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[bool, bool, List[_Season]]:
    """V_B. Reconstruct all six diagrams from the policy, without V_A's state.

    Work from the horizontal intercepts of the demand lines. A release moves
    the clearing point down the household line, bounded by two vertical supply
    lines. Project the trigger onto that segment, then read off the implied
    inventory draw. Rational coordinates keep inclusive boundaries exact.
    """
    h = scene["hidden"]
    xf, xh = 20 / _rat(h["feed_slope"]), 20 / _rat(h["home_slope"])
    low, high = map(_rat, scene["feed_band"])
    left, right = xf * (20 - high) / 20, xf * (20 - low) / 20
    trigger_price = 20 * (1 - _rat(h["triggers"][u["trigger"]]) / xh)
    capacity = _rat(u["release_rate"]) * _rat(h["release_limit"])
    trade = _rat(u["import_trim"]) * _rat(h["buffer_gain"])
    response, rate = _rat(h["supply_response"]), _rat(h["adjustment"])
    memory, tax = _rat(h["tax_memory"]), _rat(u["damping_tax"])
    share, subsidy = _rat(u["a"]), _rat(u["s"])
    anchor, floor = _rat(9.6), _rat(h["price_floor"])
    plan, drawn = 20, 0
    points = []
    target_hits = 0
    for t, weather in enumerate(h["shocks"], 1):
        total = plan + _rat(weather)
        qf = share * total
        pf = 20 * (xf - qf) / xf
        if t >= 4 and left <= qf <= right:
            target_hits += 1

        base = total - qf + trade
        end = base + min(capacity, 3 - drawn)
        ph = sorted((20 * (xh - base) / xh, trigger_price, 20 * (xh - end) / xh))[1]
        qh = xh * (20 - ph) / 20
        drawn += qh - base
        # Trapezoid under demand less the expenditure rectangle.
        area = qh * (20 + ph) / 2 - qh * ph

        receipts = qf * pf + (total - qf) * ph
        if u["floor_mode"]:
            receipts = max(receipts, total * floor)
        # Transform the tax kink to a crop level, then interpolate planned quantities.
        desired = 20 + response * (receipts / total + subsidy - anchor)
        kink = (1 - memory) * 20 + memory * plan
        if desired > kink:
            desired = (1 - tax) * desired + tax * kink
        before = anchor + (plan - 20) / response
        plan = (1 - rate) * plan + rate * desired
        after = anchor + (plan - 20) / response
        points.append(_Season(pf, ph, qh, area, 3 - drawn, before, after))

    areas_ok = min(pt.surplus for pt in points) >= _rat(scene["surplus_min"])
    return target_hits == 3, areas_ok and drawn <= 3 - _rat(scene["reserve_min"]), points


def verify_cob(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return _make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False,
                             s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
                             details={"error": msg})

    rows = _harvests(scene["hidden"], u)
    low, high = map(_rat, scene["feed_band"])
    local = all(low <= row.feed <= high for row in rows[3:])
    surplus_ok = min(row.surplus for row in rows) >= _rat(scene["surplus_min"])
    reserve_ok = rows[-1].reserve >= _rat(scene["reserve_min"])
    protected = surplus_ok and reserve_ok
    b_local, b_protected, points = _geometry(scene, u)
    # Check every plotted coordinate, even for policies both verifiers reject.
    fidelity = len(rows) == 6 and rows == points and all(
        0 < r.feed < 20 and 0 < r.home < 20 and 0 <= r.reserve <= 3 for r in rows
    )
    return _make_verdict(
        s0_valid=True, s1_local_fix=local, s2_preservation=protected, s3_visual_fidelity=fidelity,
        verifier_a_pass=local and protected, verifier_b_pass=b_local and b_protected,
        details={"household_ok": surplus_ok, "terminal_ok": reserve_ok,
                 "geometry_feed_ok": b_local, "geometry_protection_ok": b_protected},
    )


def _center_feed(h: Dict[str, Any], u: Dict[str, Any], name: str, lo: float, hi: float) -> None:
    """Balance the highest and lowest late prices about the public target center."""
    for _ in range(15):
        u[name] = (lo + hi) / 2
        prices = [r.feed for r in _harvests(h, u, exact=False)[3:]]
        if max(prices) + min(prices) > 20:
            lo = u[name]
        else:
            hi = u[name]
    u[name] = round(u[name], 5 if name == "a" else 4)


def _metrics(h: Dict[str, Any], u: Dict[str, Any]) -> Tuple[float, float, float]:
    rows = _harvests(h, u, exact=False)
    return max(abs(r.feed - 10) for r in rows[3:]), min(r.surplus for r in rows), rows[-1].reserve


def generate_cob_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    tier, radius, cs_min, stock_min = _LEVELS[difficulty]
    schema = _schema()
    default = _defaults(schema)
    seed = _stable_seed("COB", idx, salt=f"visrepair_v5_{difficulty}")
    while True:
        rng = random.Random(seed)
        seed += 1

        def draw(lo: float, hi: float) -> float:
            return round(rng.uniform(lo, hi), 3)

        # Pick a witness regime. The cautious trigger may cover a small deficit
        # or stop short; the early trigger risks exhausting the reserve budget.
        bf, bh = draw(0.935, 1.070), draw(0.96, 1.04)
        need = math.sqrt(2 * cs_min / bh)
        drought = draw(0.80, 1.20)
        trigger = rng.choice((1, 2))
        gap = draw(0.10, 0.25) if trigger == 1 else draw(-0.28, -0.075)
        h = {
            "feed_slope": bf, "home_slope": bh,
            "supply_response": draw(1.36 + 0.225 * tier, 1.54 + 0.225 * tier),
            "adjustment": draw(0.56 + 0.08 * tier, 0.625 + 0.08 * tier),
            "shocks": [draw(-0.14, 0.14), draw(-0.13, 0.13), -drought,
                       round(draw(-0.09, 0.09) - 0.245 * tier * drought, 3),
                       draw(-0.11, 0.11), draw(-0.11, 0.11)],
            "release_limit": draw(0.87, 1.13),
            "buffer_gain": draw(0.72 + 0.135 * tier, 0.94 + 0.135 * tier),
            "triggers": [0.0, round(need + gap, 3), round(need + draw(0.58, 0.95), 3)],
            "price_floor": draw(9.35, 10.22), "tax_memory": draw(0.15, 0.40),
        }
        # Invert feed demand for a plausible expanded crop. Back out imports so
        # the first household clearing needs a release, leaving room for drought.
        oracle = dict(default, a=round(10 / (bf * draw(21.1, 22.35)), 4),
                      damping_tax=draw(0.16 + 0.035 * tier, 0.52 + 0.035 * tier), trigger=trigger,
                      floor_mode=rng.randint(0, 1))
        release = (3 - stock_min) * (draw(0.32, 0.52) if trigger == 1 else draw(0.22, 0.33))
        oracle["release_rate"] = round(release / h["release_limit"], 3)
        shortfall = release * draw(0.42, 0.72)
        initial_home = (20 + h["shocks"][0]) * (1 - oracle["a"])
        oracle["import_trim"] = round((need - shortfall - initial_home) / h["buffer_gain"], 3)
        if not 0.05 <= abs(oracle["import_trim"]) < 1:
            continue

        # Price-only intervention: divert grain without replacing it. In the
        # full repair instead adjust planting, retaining clear visual margins.
        err, surplus, _ = _metrics(h, default)
        if err < 1.2 * radius or surplus < cs_min + 0.65:
            continue
        naive = dict(default)
        _center_feed(h, naive, "a", 0.35, 0.56)
        err, surplus, _ = _metrics(h, naive)
        if err > 0.78 * radius or surplus > cs_min - 3:
            continue
        _center_feed(h, oracle, "s", 0.05, 2.8)
        err, surplus, stock = _metrics(h, oracle)
        if err > 0.74 * radius or surplus < cs_min + 0.55 or stock < stock_min + 0.075:
            continue

        # Neither categorical control may be a cosmetic choice at the witness.
        alternatives = (dict(oracle, floor_mode=1 - oracle["floor_mode"]),
                        dict(oracle, trigger=3 - trigger), dict(oracle, trigger=0))
        if any(e <= 1.04 * radius and c >= cs_min - 0.05 and r >= stock_min - 0.01
               for e, c, r in (_metrics(h, alt) for alt in alternatives)):
            continue

        scene = {
            "task_id": f"COB_{idx:03d}", "family": "COB", "discipline": "F",
            "split_role": "Sealed_OOD", "difficulty": difficulty, "version": "5.0.0",
            "provenance": "MUSE:F01", "max_previews": 3, "control_schema": schema,
            "feed_band": [10 - radius, 10 + radius], "surplus_min": cs_min, "reserve_min": stock_min,
            "hidden": h, "oracle_submission": {"controls": oracle}, "naive_submission": {"controls": naive},
        }
        # Admit only exact, dual-verified triples; never return a best-effort draw.
        solved = verify_cob(scene, scene["oracle_submission"])
        start = verify_cob(scene, {"controls": default})
        trap = verify_cob(scene, scene["naive_submission"])
        if (solved["s4_pass"] and start["s2_preservation"] and not start["s1_local_fix"]
                and trap["collateral_damage"] and all(v["verifier_agree"] and v["s3_visual_fidelity"]
                                                    for v in (solved, start, trap))):
            return scene


_INK, _MUTED, _GRID = "#172C42", "#496079", "#DBE4EC"
_FEED, _HOME = "#BC520D", "#833F85"
_GREEN, _GREEN_BG = "#147746", "#C2F0D4"
_BLUE, _BLUE_BG = "#1A61AC", "#D6EAFF"


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor("#FBFCFE")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=_GRID, linewidth=0.65)
    ax.tick_params(labelsize=9, colors=_MUTED, length=3, pad=4)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color("#95A8BB")


def _zone(ax: plt.Axes, left: float, right: float, low: float, high: float, repair: bool = False) -> None:
    color, fill = (_GREEN, _GREEN_BG) if repair else (_BLUE, _BLUE_BG)
    ax.add_patch(mpatches.Rectangle((left, low), right - left, high - low,
                                    facecolor=fill, edgecolor=color, linewidth=1.35, zorder=1))


def _cobweb(ax: plt.Axes, rows: List[_Season]) -> None:
    _style(ax)
    prices = [float(rows[0].expected)] + [float(r.next_expected) for r in rows]
    lo, hi = min(prices), max(prices)
    mid, span = (hi + lo) / 2, max(0.55, (hi - lo) * 1.28)
    bounds = (mid - span / 2, mid + span / 2)
    ax.set_xlim(*bounds)
    ax.set_ylim(*bounds)
    ax.locator_params(nbins=5)
    ax.plot(bounds, bounds, "--", color="#8B9EB0", linewidth=1.2)
    for a, b in zip(prices, prices[1:]):
        ax.plot([a, a, b], [a, b, b], color="#197C83", linewidth=1.75)
        ax.plot(a, b, "o", color="#197C83", markersize=4)
        if abs(b - a) > 0.20 * span:
            ax.plot(a, (a + b) / 2, marker="^" if b > a else "v", color="#197C83", markersize=6)
    ax.plot(prices[0], prices[0], "o", color=_INK, markerfacecolor="white", mew=1.6, ms=7, label="Start")
    ax.plot(prices[-1], prices[-1], "s", color=_INK, markeredgecolor="white", ms=7, label="End")
    ax.set_xlabel("Current expected price", color=_MUTED)
    ax.set_ylabel("Next expected price", color=_MUTED)
    ax.set_title("Planting cobweb", loc="left", pad=12, color=_INK, weight="bold")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.015), frameon=False, fontsize=9,
              handlelength=1.0, handletextpad=0.4, columnspacing=1.0, ncol=2)


def _triangles(fig: plt.Figure, rows: List[_Season]) -> None:
    """Six equally scaled surplus diagrams: under demand, above clearing price."""
    fig.text(0.68, 0.401, "Household surplus triangles", fontsize=12, weight="bold", color=_INK)
    fig.text(0.641, 0.205, "Price", ha="center", va="center", rotation=90, color=_MUTED)
    fig.text(0.822, 0.031, "Household quantity", ha="center", color=_MUTED)
    xmax = max(16, math.ceil(max(r.quantity for r in rows)) + 1)
    for i, row in enumerate(rows):
        line, col = divmod(i, 3)
        ax = fig.add_axes([0.68 + col * 0.102, 0.235 - line * 0.15, 0.08, 0.11])
        _style(ax)
        q, p = float(row.quantity), float(row.home)
        ax.fill([0, 0, q], [20, p, p], color="#ECD2ED", zorder=1)
        ax.plot([0, xmax], [20, 20 - (20 - p) * xmax / q], color=_INK, lw=1.3)
        ax.plot([0, q, q], [p, p, 0], "--", color=_HOME, lw=1.2)
        ax.plot(q, p, "D", color=_HOME, markersize=4.5)
        ax.set(xlim=(0, xmax), ylim=(0, 21), xticks=[0, 5, 10, 15], yticks=[0, 10, 20])
        ax.tick_params(labelsize=8, labelleft=(col == 0), labelbottom=(line == 1), length=2)
        ax.set_title(f"H{i + 1}", color=_MUTED, fontsize=9, pad=5, weight="bold")


def render_cob_scene(scene: Dict[str, Any], out_path: pathlib.Path | str,
                     submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    u = _defaults(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = _parse(scene, submission)
        if ok:
            u = parsed
    rows = _harvests(scene["hidden"], u)
    feed, home = [float(r.feed) for r in rows], [float(r.home) for r in rows]
    areas, stocks = [float(r.surplus) for r in rows], [float(r.reserve) for r in rows]
    seasons = range(1, 7)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "text.color": _INK, "axes.formatter.useoffset": False}):
        fig = plt.figure(figsize=(12.0, 8.4), dpi=100, facecolor="white")
        fig.text(0.06, 0.963, scene["task_id"], color=_MUTED, weight="bold", fontsize=9)
        fig.text(0.06, 0.921, "Grain cobweb & strategic reserve", fontsize=17, weight="bold")
        fig.add_artist(mlines.Line2D([0.06, 0.965], [0.896, 0.896], color=_GRID, lw=1.2))
        market = fig.add_axes([0.06, 0.645, 0.532, 0.18])
        welfare = fig.add_axes([0.06, 0.365, 0.532, 0.18])
        reserve = fig.add_axes([0.06, 0.085, 0.532, 0.18])
        for ax, title, window, color in (
            (market, "Market clearing prices", "Feed  /  harvests 4–6", _GREEN),
            (welfare, "Household consumer surplus", "All six harvests", _BLUE),
            (reserve, "Strategic reserve", "Closing stock  /  harvest 6", _BLUE),
        ):
            _style(ax)
            ax.set(xlim=(0.5, 6.5), xticks=list(seasons))
            ax.set_title(title, loc="left", weight="bold", pad=12)
            ax.set_title(window, loc="right", weight="bold", pad=12, fontsize=10, color=color)

        market.set_ylim(min(7, math.floor(min(feed + home) - 0.3)),
                        max(13, math.ceil(max(feed + home) + 0.3)))
        _zone(market, 3.5, 6.5, *scene["feed_band"], repair=True)
        # Draw the target series last: the two markets can clear at the same price.
        hp, = market.plot(seasons, home, "--D", color=_HOME, lw=1.8, ms=6, mec="white", label="Household price")
        fp, = market.plot(seasons, feed, "-o", color=_FEED, lw=2.1, ms=6, mec="white", label="Feed price")
        fig.legend(handles=[fp, hp, mpatches.Patch(fc=_GREEN_BG, ec=_GREEN, label="S1 · Repair"),
                            mpatches.Patch(fc=_BLUE_BG, ec=_BLUE, label="S2 · Protection")],
                   loc="center right", bbox_to_anchor=(0.973, 0.944), ncol=4, frameon=False,
                   columnspacing=1.4, handlelength=2.0, handletextpad=0.6)

        upper = max(80, 5 * math.ceil((max(areas) + 2) / 5))
        welfare.set_ylim(min(50, 5 * math.floor((min(areas) - 2) / 5)), upper)
        _zone(welfare, 0.5, 6.5, scene["surplus_min"], upper)
        welfare.plot(seasons, areas, "-D", lw=2, color=_HOME, ms=5.5, mec="white")
        reserve.set_ylim(0, 3.4)
        _zone(reserve, 5.5, 6.5, scene["reserve_min"], 3.4)
        reserve.bar(seasons, stocks, width=0.49, color="#4E687F", edgecolor=_INK, lw=0.9, zorder=2)
        reserve.set_xlabel("Harvest", color=_MUTED)
        _cobweb(fig.add_axes([0.68, 0.516, 0.284, 0.309]), rows)
        _triangles(fig, rows)
        return _save_figure(fig, out_path)


def cob_instruction(scene: Dict[str, Any]) -> str:
    descriptions = {
        "a": "Feed allocation: fraction of the domestic crop sent to feed; the rest goes to households.",
        "s": "Planting subsidy per unit. Raises expected returns for later harvests.",
        "release_rate": "Fraction of seasonal storage release capacity allowed when triggered.",
        "damping_tax": "Tax on returns above a moving benchmark. Dampens the planting response to windfalls.",
        "import_trim": "Signed household buffer adjustment: positive adds imports, negative diverts grain away.",
        "trigger": "Reserve release: 0 off, 1 cautious, 2 earlier intervention at a higher supply threshold.",
        "floor_mode": "Producer price floor: 0 off, 1 compensate growers for low returns before subsidy.",
    }
    controls = []
    for spec in scene["control_schema"]:
        name = spec["name"]
        domain = (f"[{spec['min']}, {spec['max']}]" if spec["type"] == "continuous"
                  else "{" + ", ".join(map(str, spec["choices"])) + "}")
        controls.append(f"- `{name}` — {spec['type']} `{domain}` (default `{spec['default']}`): {descriptions[name]}")
    low, high = scene["feed_band"]
    budget = scene.get("max_previews", 3)
    control_list = "\n".join(controls)
    return f"""# TinyLab · `{scene['task_id']}` · Grain Cobweb & Strategic Reserve

Inspect `/inputs/scene.png`. Choose one policy for all six harvests. The upper-right staircase shows how each expected price becomes the next planting forecast. The shaded triangles below it show household surplus: area below demand and above the household clearing price.

- **S1 — Repair Target (green):** Put the centers of the orange feed-price circles for harvests **4, 5 and 6** inside the green band `[{low}, {high}]`. The dashed household price is for context.
- **S2 — Protected Subsystem (blue):** Keep the center of **every** consumer-surplus diamond at or above `{scene['surplus_min']}` and the **last reserve bar's top** at or above `{scene['reserve_min']}`. Both must stay in their blue zones. Boundaries count.

## Controls
{control_list}

**These controls are physically coupled.** A naive feed-only repair causes collateral damage by taking grain from households. Releases draw down a finite reserve, and changes in either market's price affect later harvests.

## Execution
Use `render_preview` for up to **{budget}** PNG-only previews (`max_previews={budget}`), then `submit` your final policy. For both calls, send `{{"controls": {{...}}}}` with all seven numeric settings. Use integers, not booleans, for the two switches.
"""
