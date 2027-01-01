"""Family 29 (SOL): Two-Horizon Solar Clearance Repair.

A single UTC clock serves two spherical-Earth observatories. On the western
roof two eccentric PV tables ride inclined rails and share a counterweight.
V_A intersects ENU rays with triangles at every shadow event and between
events; V_B independently certifies hour-angle arcs on the receiver sky.
Coordinates are east/north/up in metres; angles in the scene are degrees.
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.collections as mcollections
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..common import make_verdict as _make_verdict, save_figure as _save_figure, stable_seed as _stable_seed
from ..controls import default_controls_from_schema as _defaults, parse_typed_controls as _parse

__all__ = ["generate_sol_instance", "render_sol_scene", "verify_sol", "sol_instruction"]

_DECL = (-23.44, 0.0, 23.44)
_SLOTS = (7.0, 7.25, 7.5, 7.75, 8.0, 9.0, 10.0)
_RAD = math.pi / 180.0
_RATE = 15 * _RAD
_EPS = 1e-11


def _schema():
    schema = [
        {"name": "utc_slot", "type": "categorical", "choices": list(range(7)), "default": 0},
        {"name": "diff_lift", "type": "continuous", "min": -0.8, "max": 3.0, "default": 0.0},
    ]
    for side in (1, 2):
        for axis, limit in (("rail", 2.8), ("tilt", 20.0), ("yaw", 25.0)):
            schema.append({"name": f"{axis}_{side}", "type": "continuous", "min": -limit,
                           "max": limit, "default": 0.0})
    return schema


def _canopy(h, side, u):
    # Rail centre is the pivot, not the centroid of the overhanging glass.
    mount = h["canopies"][side - 1]
    centre = np.array(mount["anchor"]) + u[f"rail_{side}"] * np.array(mount["rail"])
    centre[2] += (1 if side == 1 else -1) * mount["gain"] * u["diff_lift"]
    yaw = _RAD * (mount["yaw"] + u[f"yaw_{side}"])
    tilt = _RAD * (mount["tilt"] + u[f"tilt_{side}"])
    c, s = math.cos(yaw), math.sin(yaw)
    across = np.array([c * math.cos(tilt), s * math.cos(tilt), math.sin(tilt)])
    along = np.array([-s, c, 0.0])
    centre += mount["eccentricity"] * across
    dx, dy = mount["half_width"] * across, mount["half_length"] * along
    return np.array([centre - dx - dy, centre + dx - dy, centre + dx + dy, centre - dx + dy])


def _faces(h, u):
    return np.array([_canopy(h, 1, u), _canopy(h, 2, u)] + h["parapet"] + h["terrain"])


# V_A: Earth-fixed subsolar vector, local tangent frames, event partition.
def _frame(site):
    lat, lon = (x * _RAD for x in site)
    c, s, a, b = math.cos(lat), math.sin(lat), math.cos(lon), math.sin(lon)
    return np.array([[-b, a, 0.0], [-s * a, -s * b, c], [c * a, c * b, s]])


def _sun(t, dec):
    lon = _RATE * (12.0 - np.asarray(t))
    c = math.cos(_RAD * dec)
    return np.stack((c * np.cos(lon), c * np.sin(lon), np.full_like(lon, math.sin(_RAD * dec))), axis=-1)


def _event_grid(start, dec, planes):
    """Root all horizon/edge equations n.q = 0, including double roots.

    Shadow membership is constant on the open cells. Keep the events too:
    touching a vertex or the horizon even momentarily interrupts a session.
    The extra minute knots give a dense, equally timed reference grid.
    """
    a, b, z = planes.T
    c = -z * math.tan(_RAD * dec)
    radius = np.hypot(a, b)
    ok = (radius > 0.0) & (np.abs(c) <= radius * (1.0 + _EPS))
    phase = np.arctan2(b[ok], a[ok])
    step = np.arccos(np.clip(c[ok] / radius[ok], -1.0, 1.0))
    roots = 12.0 - np.mod(np.concatenate((phase - step, phase + step)), 2 * math.pi) / _RATE
    inside = roots[(roots > start) & (roots < start + 1)]
    knots = np.unique(np.concatenate((np.linspace(start, start + 1, 61), inside)))
    times = np.empty(2 * len(knots) - 1)
    times[::2], times[1::2] = knots, (knots[1:] + knots[:-1]) * 0.5
    return times


def _ray_codes(receivers, tri, rays, edge_tol):
    """Two-sided Möller–Trumbore, indexed by receiver, instant, triangle."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = np.linalg.norm(np.cross(e1, e2), axis=1)
    p = np.cross(rays[:, None], e2)
    det = np.einsum("tij,ij->ti", p, e1)
    parallel = np.abs(det) <= _EPS * area
    delta = receivers[:, None] - tri[:, 0]
    q = np.cross(delta, e1)
    num = np.einsum("rij,ij->ri", q, e2)
    distance = num[:, None] * np.divide(1.0, det, out=np.zeros_like(det), where=~parallel)
    # Compare barycentric numerators before dividing by the determinant.
    # Per-edge area scales give the same angular roundoff at all ranges.
    sign = np.sign(det)
    u = np.einsum("rij,tij->rti", delta, p) * sign
    v = np.einsum("rij,tj->rti", q, rays) * sign
    valid = ((distance > 0) & (u >= -edge_tol[:, None, :, 2]) & (v >= -edge_tol[:, None, :, 0])
             & (u + v <= np.abs(det) + edge_tol[:, None, :, 1]))
    distance[~valid] = np.inf

    # An exactly edge-on table projects to an arc, not an empty polygon.
    # In that plane intersect the ray with each finite segment instead.
    for r, i in np.argwhere(np.abs(num) <= _EPS * area):
        rel = tri[i] - receivers[r]
        for t in np.flatnonzero(parallel[:, i]):
            for a, b in zip(rel, np.roll(rel, -1, axis=0)):
                cross = np.cross(rays[t], b - a)
                k = np.argmax(np.abs(cross))
                if abs(cross[k]) > _EPS:
                    d = np.cross(a, b)[k] / cross[k]
                    w = np.cross(a, rays[t])[k] / cross[k]
                    if d > 0 and -_EPS <= w <= 1 + _EPS:
                        distance[r, t, i] = min(distance[r, t, i], d)

    # 0 = clear, 1/2 = C1/C2, 3 = fixed skyline, 4 = night.
    codes = np.minimum(distance.argmin(axis=2) // 2 + 1, 3)
    codes[~np.isfinite(distance.min(axis=2))] = 0
    codes[:, rays[:, 2] <= _EPS] = 4
    return codes


def _trace(h, faces, group, start):
    receivers = np.asarray(h[group])
    tri = faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    rel = tri[None] - receivers[:, None, None]
    # Form each edge plane as a × (b-a), avoiding cancellation for short edges.
    edges = np.cross(rel, np.roll(tri, -1, axis=1) - tri)
    edge_tol = _EPS * np.linalg.norm(edges, axis=-1)
    west, east = _frame(h["west"]), _frame(h["east"])
    planes = np.vstack((edges.reshape(-1, 3) @ west, west[2], east[2]))
    trace = []
    for dec in _DECL:
        times = _event_grid(start, dec, planes)
        sun = _sun(times, dec)
        codes = _ray_codes(receivers, tri, sun @ west.T, edge_tol)
        if group == "green":
            codes = np.vstack((codes, 4 * ((sun @ east[2]) <= _EPS)))
        trace.append((times, codes))
    return trace


def _verify_a(h, faces, start, guard):
    calibration = _trace(h, faces, "green", start)
    protected = _trace(h, faces, "blue", guard)
    return {
        "s1": all(not codes[:-1].any() for _, codes in calibration),
        "s2_east": all(not codes[-1].any() for _, codes in calibration),
        "s2_blue": all(not codes.any() for _, codes in protected),
    }


# V_B: no ray tests, triangle splits, global coordinates or event times.
# A convex blocker subtends the intersection of four spherical hemispheres.
def _cones(receivers, faces):
    rays = faces[None] - np.asarray(receivers)[:, None, None]
    rays = rays.reshape(-1, 4, 3)
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    edges = np.cross(rays, np.roll(rays, -1, axis=1))
    orient = np.einsum("pij,pj->pi", edges, rays.sum(axis=1))
    edges *= np.sign(orient)[:, :, None]
    for i in np.flatnonzero(np.max(np.abs(orient), axis=1) < _EPS):
        # A coplanar receiver sees just the minor arc of the two extreme rays.
        r = rays[i]
        j, k = divmod(int(np.argmin(r @ r.T)), 4)
        a, b = r[j], r[k]
        n = np.cross(a, b)
        edges[i] = [n, -n, np.cross(n, a), np.cross(b, n)]
    return edges / np.linalg.norm(edges, axis=2, keepdims=True)


def _arc_clear(site, start, cones):
    """Certify all three small-circle arcs by conservative subdivision.

    For a unit sky-edge normal n, f(H) = n.s(H) has |f''| bounded by
    the length of n perpendicular to Earth's axis. The chord interpolation
    error on [a,b] is thus at most that length times (b-a)^2/8. A single
    separating edge certifies the whole interval against its polygon.
    """
    lat, lon = (x * _RAD for x in site)
    c, s = math.cos(lat), math.sin(lat)
    sd, cd = np.sin(np.radians(_DECL)), np.cos(np.radians(_DECL))
    curvature = np.linalg.norm(np.cross(cones, [0.0, c, s]), axis=2)

    def sample(hour_angle):
        meridian = cd * math.cos(hour_angle)
        enu = np.column_stack((-cd * math.sin(hour_angle), c * sd - s * meridian, s * sd + c * meridian))
        return np.einsum("dk,pjk->dpj", enu, cones)

    def certify(a, b, left, right, depth):
        upper = np.maximum(left, right) + curvature * ((b - a) ** 2 / 8.0)
        if not np.all(upper >= -_EPS, axis=2).any():
            return True
        if depth == 0:  # unresolved grazing contact
            return False
        mid = (a + b) * 0.5
        centre = sample(mid)
        if np.all(centre >= -_EPS, axis=2).any():
            return False
        return certify(a, mid, left, centre, depth - 1) and certify(mid, b, centre, right, depth - 1)

    a = lon + _RATE * (start - 12)
    b = a + _RATE
    left, right = sample(a), sample(b)
    if np.all(left >= -_EPS, axis=2).any() or np.all(right >= -_EPS, axis=2).any():
        return False
    return certify(a, b, left, right, 28)


def _verify_b(h, faces, start, guard):
    night = np.tile([0.0, 0.0, -1.0], (1, 4, 1))
    green = np.concatenate((night, _cones(h["green"], faces)))
    blue = np.concatenate((night, _cones(h["blue"], faces)))
    return {
        "s1": _arc_clear(h["west"], start, green),
        "s2_east": _arc_clear(h["east"], start, night),
        "s2_blue": _arc_clear(h["west"], guard, blue),
    }


def _parse_submission(schema, submission):
    try:
        return _parse(schema, submission)
    except (OverflowError, TypeError, ValueError):
        # JSON integers can exceed float range before the parser's bounds check.
        return False, "controls must contain finite numbers and string keys", {}


def verify_sol(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse_submission(scene["control_schema"], submission)
    if not ok:
        return _make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False,
                             s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
                             details={"error": msg})

    h = scene["hidden"]
    faces = _faces(h, u)
    start, guard = scene["utc_slots"][u["utc_slot"]], scene["protected_utc_start"]
    a = _verify_a(h, faces, start, guard)
    b = _verify_b(h, faces, start, guard)
    # Both panels must still be above the roof, each in its own rail bay.
    intact = bool(np.isfinite(faces).all() and (faces[:2, :, 2] > 0).all()
                  and (faces[0, :, 1].max() < faces[1, :, 1].min()
                       or faces[1, :, 1].max() < faces[0, :, 1].min()))
    return _make_verdict(s0_valid=True, s1_local_fix=a["s1"],
                         s2_preservation=a["s2_east"] and a["s2_blue"], s3_visual_fidelity=intact,
                         verifier_a_pass=all(a.values()), verifier_b_pass=all(b.values()),
                         details={"va": a, "vb": b})


# Backwards construction: first choose a common daylight window and a pair
# of poses, then bracket their swept shadows with physical receiver points.
def _station(lat, limit, dawn):
    dec = -math.copysign(23.44, lat)
    half_day = math.acos(-math.tan(lat * _RAD) * math.tan(dec * _RAD)) / _RATE
    return [lat, 15.0 * (12.0 + (-half_day if dawn else half_day) - limit)]


def _mount(rng, level, side, north, travel):
    a = side == 1
    dx = rng.uniform(0.12, 0.22) + level * 0.07
    dz = rng.uniform(0.06, 0.10) + level * 0.045
    return {
        "anchor": [(5.0 if a else 7.0) + rng.uniform(-0.3, 0.3),
                   north * (-6.55 if a else 6.55) + rng.uniform(-0.12, 0.12),
                   (5.35 if a else 5.75) + rng.uniform(-0.15, 0.15)],
        "rail": [-travel * dx, math.sqrt(1.0 - dx * dx - dz * dz), travel * dz],
        "gain": (0.92 + 0.10 * level if a else 0.97 + 0.12 * level) + rng.uniform(-0.03, 0.03),
        "eccentricity": rng.choice((-1, 1)) * (rng.uniform(0.08, 0.16) + level * 0.06),
        "half_width": rng.uniform(1.10, 1.36), "half_length": rng.uniform(2.72, 2.95),
        "yaw": rng.uniform(-4.0, 4.0), "tilt": rng.uniform(-3.0, 3.0),
    }


def _shadow(panel, site, dec, t):
    ray = _frame(site) @ _sun(t, dec)
    return panel[:, :2] - panel[:, 2:] * ray[:2] / ray[2]


def _edge(foot, east, north):
    """Point on a projected panel in signed half-width/half-length units."""
    return foot[0] + 0.5 * ((east + 1) * (foot[1] - foot[0]) + (north + 1) * (foot[3] - foot[0]))


def _receivers(rng, h, pose, default, naive, guard, margin):
    west = h["west"]
    summer = math.copysign(23.44, west[0])
    start = _SLOTS[pose["utc_slot"]]
    a, b = (_canopy(h, side, pose) for side in (1, 2))
    first = _shadow(a, west, summer, start)
    last = _shadow(a, west, summer, start + 1)
    equinox = _shadow(a, west, 0, start + 1)
    gap = np.array([margin, 0.0])
    green = [_edge(last, 1, y) + gap for y in (-0.80, 0.0, 0.80)]
    green += [_edge(first, -1, y) - gap for y in (-0.60, 0.60)]
    green.append(_edge(equinox, 1, rng.uniform(-0.2, 0.2)) + gap)

    # C2's new east edge must miss the neighbors; two more sit beyond
    # the travel-side edge to prevent just running the slide to its stop.
    sign = math.copysign(1.0, pose["rail_2"])
    end = _shadow(b, west, summer, guard + 1)
    blue = [_edge(end, 1, -sign * y) + gap for y in (-0.30, 0.28, 0.86)]
    tips = [_edge(_shadow(_canopy(h, 2, u), west, summer, guard + 1), 1, -sign * 0.81)
            for u in (default, naive)]
    blue.append(0.45 * tips[0] + 0.55 * tips[1])
    if sign * west[0] > 0:  # Poleward: the equinoctial shadow runs parallel to east.
        rim = _shadow(b, west, 0, guard + 1)
        y = sign * (np.max(sign * rim[:, 1]) + margin)
        blue.extend([np.array([_edge(rim, x, sign)[0], y]) for x in (-0.57, 0.86)])
    else:
        rim = _shadow(b, west, summer, guard)
        blue.extend([_edge(foot, x, sign) + [0, sign * margin] for foot, x in ((rim, -0.8), (end, 0.8))])
    h["green"], h["blue"] = ([[float(x), float(y), 0.0] for x, y in pts] for pts in (green, blue))


def _skyline(rng, h, start):
    # Set the ridge below the lowest ray of the witness, not below every
    # earlier ray. Its broken crest and the roof parapet have separate meshes.
    west = h["west"]
    low = _frame(west) @ _sun(start, -math.copysign(23.44, west[0]))
    nearest = max(p[0] for p in h["green"])

    slope = float(low[2] / low[0])

    def strip(x, ys, setback):
        crest = [[x, y, (x - nearest) * slope * rng.uniform(0.28, 0.61)] for y in ys]
        # Constant setback per vertical metre keeps each facet planar.
        for v in crest:
            v[0] += setback * v[2]
        return [[[x, a[1], 0.0], [x, b[1], 0.0], b, a] for a, b in zip(crest, crest[1:])]

    h["parapet"] = strip(rng.uniform(12.0, 13.0), [-32.0, 32.0], 0.0)
    h["terrain"] = strip(rng.uniform(30.0, 39.0), [-65.0, rng.uniform(-5, 5), 65.0], 2.5)


def _candidate(idx: int, difficulty: str, rng: random.Random) -> Dict[str, Any]:
    """Shrink daylight slack (minutes) and shadow gaps (metres) by tier.

    The physics and numeric epsilon stay fixed; steeper tracks, larger hinge
    offsets and stronger counterweights amplify the same commands instead.
    """
    level = {"moderate": 0, "hard": 1, "extreme": 2}[difficulty]
    schema = _schema()
    default = _defaults(schema)
    north, da, db = (rng.choice((-1, 1)) for _ in range(3))
    pose = {
        "utc_slot": rng.choice((2, 3, 4)), "diff_lift": round(rng.uniform(1.90, 2.57), 2),
        "rail_1": da * round(rng.uniform(0.55, 1.72), 2),
        "tilt_1": rng.choice((-1, 1)) * round(rng.uniform(5.0, 15.0), 1),
        "yaw_1": rng.choice((-1, 1)) * round(rng.uniform(6.0, 17.0), 1),
        "rail_2": db * round(rng.uniform(1.53, 2.24), 2),
        "tilt_2": round(rng.uniform(-10, 14), 1), "yaw_2": -db * round(rng.uniform(4.0, 15.0), 1),
    }
    # The local-only intervention leaves the counterweighted table untrimmed.
    naive = dict(pose, rail_2=0.0, tilt_2=0.0, yaw_2=0.0)
    start = _SLOTS[pose["utc_slot"]]
    lead = (17.0, 11.0, 6.0)[level]
    dawn = start - (lead + rng.uniform(-1.5, 1.5)) / 60
    dusk = start + 1 + (lead + rng.uniform(-1.5, 1.5)) / 60
    h = {
        "west": _station(north * rng.uniform(32, 38), dawn, True),
        "east": _station(-north * rng.uniform(32, 38), dusk, False),
        "canopies": [_mount(rng, level, 1, north, da), _mount(rng, level, 2, north, db)],
    }
    guard = 8.5
    margin = (0.48, 0.24, 0.11)[level] * rng.uniform(0.92, 1.08)
    _receivers(rng, h, pose, default, naive, guard, margin)
    _skyline(rng, h, start)
    return {
        "task_id": f"SOL_{idx:03d}", "family": "SOL", "discipline": "E", "split_role": "Sealed_OOD",
        "difficulty": difficulty, "version": "5.0.0", "provenance": "MUSE:E05,E06",
        "control_schema": schema, "utc_slots": list(_SLOTS), "protected_utc_start": guard, "max_previews": 3,
        "oracle_submission": {"controls": pose}, "naive_submission": {"controls": naive}, "hidden": h,
    }


def _clock_trap(h, default):
    """The last slot clears the roof but loses the east; no clock-only fix."""
    roof = _cones(h["green"], _faces(h, default))
    night = np.tile([0.0, 0.0, -1.0], (1, 4, 1))
    west = np.concatenate((night, roof))
    if not _arc_clear(h["west"], _SLOTS[-1], west):
        return False
    return not any(_arc_clear(h["east"], t, night) and _arc_clear(h["west"], t, west) for t in _SLOTS)


def generate_sol_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = _stable_seed("SOL", idx, salt=f"visrepair_v5_{difficulty}")
    while True:
        scene = _candidate(idx, difficulty, random.Random(seed))
        seed += 1
        default = _defaults(scene["control_schema"])
        if not _clock_trap(scene["hidden"], default):
            continue
        base = verify_sol(scene, {"controls": default})
        oracle = verify_sol(scene, scene["oracle_submission"])
        naive = verify_sol(scene, scene["naive_submission"])
        if base["s1_local_fix"] or not base["s2_preservation"] or not oracle["s4_pass"]:
            continue
        if not naive["collateral_damage"] or not naive["details"]["va"]["s2_east"]:
            continue
        if all(v["details"]["va"] == v["details"]["vb"] for v in (oracle, base, naive)):
            return scene


# Preview. All marks come from the submitted geometry, never the witness.
_INK, _MUTE = "#142C45", "#52667B"
_GREEN, _BLUE = "#047D56", "#1764B3"
_PANEL = ("#7945B5", "#BC630E")
_NIGHT, _DAY, _RED = "#40546D", "#FFF3D2", "#DA3641"
_SEASONS = ("Dec", "Eqx", "Jun")


def _utc(t):
    hour, minute = divmod(round(t * 60), 60)
    return f"{hour:02d}:{minute:02d}"


def _runs(mask):
    """Inclusive index ranges, retaining even a single closed-contact event."""
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(bounds[::2], bounds[1::2] - 1)


def _globe(ax, site, west, t):
    # Orthographic view of each station's own shortest-day terminator.
    view = _frame((0, 0 if west else 120))
    winter = 0 if site[0] > 0 else 2
    q = view @ _sun(t, _DECL[winter])
    xy = np.linspace(-1, 1, 301)
    x, y = np.meshgrid(xy, xy)
    r2 = x * x + y * y
    cosine = q[0] * x + q[1] * y + q[2] * np.sqrt(np.maximum(0.0, 1.0 - r2))
    cosine[r2 > 1] = np.nan
    ax.contourf(x, y, cosine, [-1.01, 0, 1.01], colors=[_NIGHT, _DAY])
    theta = np.linspace(-math.pi / 2, math.pi / 2, 81)
    for angle in np.radians(np.arange(-60, 61, 20)):
        span = math.cos(angle)
        ax.plot([-span, span], [math.sin(angle)] * 2, color="#97A7B3", lw=0.5, alpha=0.64)
        ax.plot(math.sin(angle) * np.cos(theta), np.sin(theta), color="#97A7B3", lw=0.5, alpha=0.64)
    ax.contour(x, y, cosine, [0], colors=[_INK], linewidths=1.1)
    ax.add_patch(mpatches.Circle((0, 0), 1, fc="none", ec=_MUTE, lw=0.8))
    point = view @ _frame(site)[2]
    color = _GREEN if west else _BLUE
    for size, edge, width in ((154, "white", 3.6), (154, color, 1.9), (6, color, 1.0)):
        ax.scatter(*point[:2], s=size, edgecolor=edge, facecolor="none", linewidth=width, zorder=4)
    label = "West at start" if west else "East at finish"
    ax.set_title(f"{label}  ·  {_SEASONS[winter]}", color=color, weight="bold", fontsize=11, pad=8)
    ax.set(xlim=(-1.03, 1.03), ylim=(-1.03, 1.03), aspect="equal")
    ax.axis("off")


def _timeline(ax, h, calibration, neighbors):
    lo, hi = _SLOTS[0] - 0.05, _SLOTS[-1] + 1.05
    grid = np.linspace(lo, hi, 1601)
    # Only the background is sampled. Red interruptions use the exact events.
    for i, (label, trace, rows, site, color) in enumerate((
        ("West", calibration, slice(0, 6), "west", _GREEN),
        ("East", calibration, slice(6, 7), "east", _BLUE),
        ("Neighbors", neighbors, slice(None), "west", _BLUE),
    )):
        ax.text(-0.074, 3 * i + 1, label, transform=ax.get_yaxis_transform(), color=color,
                fontsize=10, weight="bold", ha="right", va="center")
        for j, (times, codes) in enumerate(trace):
            y = 3 * i + j
            ax.axhspan(y - 0.46, y + 0.46, fc=_DAY)
            night = _sun(grid, _DECL[j]) @ _frame(h[site])[2] <= 0
            for a, b in _runs(night):
                ax.fill_between([grid[a], grid[b]], y - 0.46, y + 0.46, fc=_NIGHT)
            shade = "#80E5BDA8" if i == 0 else "#8CBFFFC0"
            ax.add_patch(mpatches.Rectangle((times[0], y - 0.42), 1, 0.84, fc=shade, ec=color, lw=1.15, zorder=3))
            for a, b in _runs(codes[rows].any(axis=0)):
                ax.plot([times[a], times[b]], [y, y], color=_RED, marker="o" if a == b else None,
                        markersize=3.5, lw=3.5, solid_capstyle="round", zorder=4)
    ticks = np.arange(7.0, 11.01, 0.5)
    ax.set_xticks(ticks, [_utc(t) for t in ticks])
    ax.set_yticks(np.arange(9), _SEASONS * 3)
    ax.set(xlim=(lo, hi), ylim=(8.5, -0.5))
    ax.grid(axis="x", color=_MUTE, lw=0.45, alpha=0.45)
    ax.tick_params(axis="y", length=0, pad=8)
    for y in (2.5, 5.5):
        ax.axhline(y, color="white", lw=2, zorder=5)
    ax.set_title("Daylight and required windows   /   UTC", pad=10, weight="bold", color=_INK, fontsize=11)


def _plan(ax, h, faces, start, guard, calibration, neighbors):
    # The summer sweeps separate the rails most clearly. The two sky panels
    # and UTC chart below/above them cover both tables and all seasons.
    summer = 2 if h["west"][0] > 0 else 0
    ax.set_title(f"Western roof   /   {_SEASONS[summer]} shadow sweeps", pad=12, weight="bold", color=_INK, fontsize=11)
    ax.set_facecolor("#F8FAFD")
    ax.set_axisbelow(True)
    ax.grid(color="#DBE4EC", lw=0.6)
    ax.axvline(faces[2, 0, 0], color="#8899A9", lw=3.3)
    for i, (t, color) in enumerate(zip((start, guard), _PANEL)):
        panel = faces[i]
        sweep = [_shadow(panel, h["west"], _DECL[summer], r) for r in np.linspace(t, t + 1, 15)]
        ax.add_collection(mcollections.PolyCollection(sweep, facecolors=color, edgecolors="none", alpha=0.038))
        for foot, style in ((sweep[0], "--"), (sweep[-1], "-")):
            ax.add_patch(mpatches.Polygon(foot, fc="none", ec=color, lw=1.25, ls=style))
        # Crossbars distinguish the physical PV modules from their shadows.
        ax.add_patch(mpatches.Polygon(panel[:, :2], fc="white", ec=color, lw=1.6, zorder=3))
        for f in np.linspace(0.1, 0.9, 5):
            line = (1 - f) * panel[:2] + f * panel[[3, 2]]
            ax.plot(*line[:, :2].T, color=color, lw=2.7, alpha=0.48, zorder=4)
        mount = h["canopies"][i]
        anchor, rail = np.array(mount["anchor"][:2]), np.array(mount["rail"][:2])
        ax.annotate("", xy=anchor + 2.8 * rail, xytext=anchor - 2.8 * rail, zorder=5,
                    arrowprops=dict(arrowstyle="-|>", lw=1.7, color=color, mutation_scale=13))

    for group, trace, color, marker in (("green", calibration, _GREEN, "o"), ("blue", neighbors, _BLUE, "D")):
        points = np.array(h[group])[:, :2]
        covered = np.logical_or.reduce([np.isin(codes[:6], (1, 2)).any(axis=1) for _, codes in trace])
        ax.scatter(*points.T, marker=marker, s=133, color=color, alpha=0.20, edgecolor="none", zorder=6)
        ax.scatter(*points.T, marker=marker, s=46, color=color, edgecolor="white", lw=0.9, zorder=7)
        ax.scatter(*points[covered].T, marker=marker, s=114, facecolor="none", edgecolor=_RED, lw=1.3, zorder=8)
    ax.set(xlim=(-17, 14), ylim=(-16.5, 16.5), aspect="equal", xlabel="East  (m)", ylabel="North  (m)")
    ax.set_xticks(np.arange(-15, 14, 5))
    ax.set_yticks(np.arange(-15, 16, 5))


def _silhouettes(ax, receivers, faces):
    """Union of all six receiver skies, without an azimuth seam at zenith.

    At any fixed azimuth each projected edge cuts a half-line in tan(elevation).
    Intersect the four half-lines before plotting; do not use a fictitious
    centroid receiver, which can show gaps even when a real sensor is shaded.
    """
    az = np.linspace(0, 180, 901)
    edges = _cones(receivers, faces)
    e, n, u = np.moveaxis(edges, -1, 0)[..., None]
    lateral = e * np.sin(az * _RAD) + n * np.cos(az * _RAD)
    cut = np.divide(-lateral, u, out=np.zeros_like(lateral), where=(u != 0))
    lower = np.max(np.where(u > 0, cut, -np.inf), axis=1)
    upper = np.min(np.where(u < 0, cut, np.inf), axis=1)
    visible = (lower <= upper) & np.all((u != 0) | (lateral >= 0), axis=1)
    polygons, colors = [], []
    for j, keep in enumerate(visible):
        k = j % len(faces)
        for first, last in _runs(keep):
            sl = slice(first, last + 1)
            x = np.r_[az[sl], az[sl][::-1]]
            y = np.degrees(np.arctan(np.r_[lower[j, sl], upper[j, sl][::-1]]))
            polygons.append(np.column_stack((x, y)))
            colors.append(_PANEL[k] if k < 2 else _MUTE)
    ax.add_collection(mcollections.PolyCollection(polygons, facecolors=colors, edgecolors="none", alpha=0.16))


def _sky(ax, h, faces, group, trace):
    green = group == "green"
    color = _GREEN if green else _BLUE
    title = "West sky   /   calibration" if green else "Neighbor sky   /   fixed hour"
    ax.set_title(title, color=color, weight="bold", pad=12, fontsize=11)
    ax.set_facecolor("#FAFCFE")
    ax.grid(color="#DDE5ED", lw=0.55)
    ax.set_axisbelow(True)
    _silhouettes(ax, h[group], faces)
    ax.axhspan(-14, 0, color="#DCE4ED", zorder=2)
    ax.axhline(0, color=_MUTE, lw=1, zorder=3)
    for season, dec, (times, codes) in zip(_SEASONS, _DECL, trace):
        rays = _sun(times, dec) @ _frame(h["west"]).T
        az = np.degrees(np.arctan2(rays[:, 0], rays[:, 1]))
        alt = np.degrees(np.arcsin(rays[:, 2]))
        ax.plot(az, alt, lw=7.0, color=color, alpha=0.19, solid_capstyle="round", zorder=4)
        ax.plot(az, alt, lw=2.6, color=color, solid_capstyle="round", zorder=5)
        for a, b in _runs(codes[:6].any(axis=0)):
            ax.plot(az[a:b+1], alt[a:b+1], lw=2.6, color=_RED, solid_capstyle="round",
                    marker="o" if a == b else None, markersize=3.5, zorder=6)
        rising = az[-1] > az[0]
        ax.annotate(season, (az[0], alt[0]), xytext=(-7 if rising else 7, 0), textcoords="offset points",
                    ha="right" if rising else "left", va="center", color=_INK, fontsize=8.5, weight="bold",
                    bbox=dict(fc="white", ec="none", alpha=0.87, pad=1.3), zorder=7)
    ax.set(xlim=(0, 180), ylim=(-14, 82), xlabel="Azimuth from north  (°)", ylabel="Solar altitude  (°)")
    ax.set_xticks(np.arange(0, 181, 30))
    ax.set_yticks(np.arange(-10, 81, 10))


def render_sol_scene(scene: Dict[str, Any], out_path: pathlib.Path | str,
                     submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    u = _defaults(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = _parse_submission(scene["control_schema"], submission)
        if ok:
            u = parsed
    h = scene["hidden"]
    faces = _faces(h, u)
    start, guard = scene["utc_slots"][u["utc_slot"]], scene["protected_utc_start"]
    calibration = _trace(h, faces, "green", start)
    neighbors = _trace(h, faces, "blue", guard)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#95A5B5",
                         "axes.labelcolor": _MUTE, "xtick.color": _MUTE, "ytick.color": _MUTE}):
        fig = plt.figure(figsize=(14, 9), dpi=100, facecolor="white")
        fig.text(0.038, 0.958, "Two-Horizon Solar Clearance Repair", weight="bold", fontsize=17,
                 color=_INK, va="center")
        fig.text(0.963, 0.958, f"{scene['task_id']}     /     Slot {u['utc_slot']}     ·     "
                 f"{_utc(start)}–{_utc(start+1)} UTC", color=_INK, weight="bold", fontsize=12,
                 ha="right", va="center")
        handles = [mlines.Line2D([], [], ls="none", marker=s, color=c, label=l, markersize=8)
                   for s, c, l in (("o", _GREEN, "S1   West target"), ("D", _BLUE, "S2   Protected"))]
        handles += [mpatches.Patch(fc=c, label=l) for c, l in (
            (_PANEL[0], "Canopy 1"), (_PANEL[1], "Canopy 2"), (_DAY, "Daylight"), (_NIGHT, "Night"))]
        handles.append(mlines.Line2D([], [], color=_RED, lw=3, label="Interrupted light"))
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.911), frameon=False,
                   ncol=len(handles), fontsize=10, labelcolor=_INK, columnspacing=2.6)
        _globe(fig.add_axes([0.046, 0.655, 0.138, 0.19]), h["west"], True, start)
        _globe(fig.add_axes([0.212, 0.655, 0.138, 0.19]), h["east"], False, start + 1)
        _timeline(fig.add_axes([0.467, 0.663, 0.497, 0.18]), h, calibration, neighbors)
        _plan(fig.add_axes([0.049, 0.105, 0.306, 0.473]), h, faces, start, guard, calibration, neighbors)
        _sky(fig.add_axes([0.414, 0.105, 0.244, 0.473]), h, faces, "green", calibration)
        _sky(fig.add_axes([0.721, 0.105, 0.244, 0.473]), h, faces, "blue", neighbors)
        fig.text(0.50, 0.024, "Roof: arrows show positive rail travel. Dashed to solid = shadow sweep. Red rings mark canopy shade."
                 "      |      Sky: shading combines all six views. Red arcs mark interruptions.",
                 color=_MUTE, fontsize=9.5, ha="center")
        return _save_figure(fig, out_path)


def sol_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    guard = scene["protected_utc_start"]
    slots = ", ".join(f"{k} → {_utc(t)}" for k, t in enumerate(scene["utc_slots"]))
    controls = []
    for spec in scene["control_schema"]:
        domain = ("{" + ", ".join(map(str, spec["choices"])) + "}" if spec["type"] == "categorical"
                  else f"[{spec['min']}, {spec['max']}]")
        controls.append(f"- `{spec['name']}`: {spec['type']} `{domain}`, default `{spec['default']}`")
    control_list = "\n".join(controls)
    return f"""# TinyLab · `{scene['task_id']}` · Two-Horizon Solar Clearance Repair

Inspect `/inputs/scene.png`. Choose **one** canopy configuration and **one** UTC start slot for both observatories, unchanged at the December solstice (Dec), equinox (Eqx) and June solstice (Jun). The same uninterrupted **60 minutes** must work on all three dates, including both endpoints.

- **S1 — Repair Target (green):** Give all six green circles on the western roof direct sunlight for the entire calibration session.
- **S2 — Protected Subsystem (blue):** Keep the eastern reference station in daylight throughout that same session. Also keep all six blue diamonds on the western roof sunlit during their **fixed {_utc(guard)}–{_utc(guard+1)} UTC** hour on every date. The slot does not move this hour.

## Reading the preview
- **Globes and UTC chart:** The globes show each station's winter limit: west at opening, east at closing. Fit the shaded green and blue windows inside daylight on every row. A red bar means light is interrupted.
- **Roof:** The labeled season's shadows sweep from dashed to solid: canopy 1 over calibration, canopy 2 over the fixed hour. A red ring means either canopy shades that sensor on at least one date.
- **Sky:** Shading combines the views from all six sensors in that group. Keep all three arcs above the horizon and off the canopies and gray skyline. A red segment means at least one sensor loses sunlight. Even grazing contact blocks the sun.

## Controls
{control_list}

`utc_slot` is an integer. UTC starts: {slots}.

The controls are **physically coupled**. Positive `diff_lift` (m) raises canopy 1 but lowers canopy 2 through a counterweight. Subscripts identify the canopy. `rail` moves in metres along an inclined track (arrow = positive); `tilt` in degrees raises the local east edge when positive, and positive `yaw` rotates counterclockwise as seen from above. Both angles are changes from the initial pose.

**Beware collateral damage:** a naive lift can clear green sensors but drop a shadow onto the blue neighbors. Delaying to escape western shadows can run past eastern sunset. Use `render_preview` for up to **{previews}** PNG previews (`max_previews = {previews}`). Then call `submit` once with all eight numeric controls in `{{"controls": {{...}}}}`.
"""
