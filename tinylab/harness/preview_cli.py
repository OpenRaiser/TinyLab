#!/usr/bin/env python3
"""Public, 100% secret-free pixel-aligned visual overlay preview CLI (v2.0).

Uses ONLY /inputs/scene.png, /inputs/public_meta.json (which contains ONLY the 4-pixel
plot frame box `axes_bbox_px` — ZERO secret object coordinates!), and /workspace/candidate.json
to composite proposed visual edits DIRECTLY ON TOP OF /inputs/scene.png!
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def _reflect(pt: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]) -> Tuple[float, float]:
    x, y = pt
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return pt
    t = ((x - x1) * dx + (y - y1) * dy) / l2
    return (2.0 * (x1 + t * dx) - x, 2.0 * (y1 + t * dy) - y)


def _side(pt: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return (p2[0] - p1[0]) * (pt[1] - p1[1]) - (p2[1] - p1[1]) * (pt[0] - p1[0])


def _clip(poly: List[Tuple[float, float]], p1: Tuple[float, float], p2: Tuple[float, float], keep_pos: bool) -> List[Tuple[float, float]]:
    if not poly:
        return []
    def inside(pt):
        s = _side(pt, p1, p2)
        return s >= -1e-9 if keep_pos else s <= 1e-9
    def inter(a, b):
        sa, sb = _side(a, p1, p2), _side(b, p1, p2)
        d = sa - sb
        if abs(d) < 1e-12:
            return a
        t = sa / d
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    out = []
    for i in range(len(poly)):
        cur, prev = poly[i], poly[i - 1]
        if inside(cur):
            if not inside(prev):
                out.append(inter(prev, cur))
            out.append(cur)
        elif inside(prev):
            out.append(inter(prev, cur))
    return out


def _point_in_poly(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1):
            inside = not inside
    return inside


def _sim_origami(folds: List[Dict[str, Any]], punches: List[List[float]]) -> List[Tuple[float, float]]:
    layers = [([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)], [])]
    for f in folds:
        p1 = (float(f["p1"][0]), float(f["p1"][1]))
        p2 = (float(f["p2"][0]), float(f["p2"][1]))
        kp = str(f["keep_side"]).lower() == "left"
        nl = []
        for poly, st in layers:
            k = _clip(poly, p1, p2, kp)
            m = _clip(poly, p1, p2, not kp)
            if len(k) >= 3:
                nl.append((k, st))
            if len(m) >= 3:
                nl.append(([_reflect(pt, p1, p2) for pt in m], st + [(p1, p2)]))
        layers = nl
    holes: List[Tuple[float, float]] = []
    for p in punches:
        px, py = float(p[0]), float(p[1])
        for poly, st in layers:
            if _point_in_poly((px, py), poly):
                ux, uy = px, py
                for c1, c2 in reversed(st):
                    ux, uy = _reflect((ux, uy), c1, c2)
                if all(math.hypot(ux - hx, uy - hy) > 0.5 for hx, hy in holes):
                    holes.append((ux, uy))
    return holes


def _w2p_fn(meta: Dict[str, Any]):
    ax_bb = meta.get("axes_bbox_px")
    xlim = meta.get("world_xlim", [0.0, 100.0])
    ylim = meta.get("world_ylim", [0.0, 70.0])
    if not ax_bb:
        ax_bb = [80.0, 63.0, 970.0, 630.0]
    x0, y_top, x1, y_bot = ax_bb
    def w2p(wx: float, wy: float) -> Tuple[float, float]:
        px = x0 + (wx - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
        py = y_bot - (wy - ylim[0]) / (ylim[1] - ylim[0]) * (y_bot - y_top)
        return (px, py)
    px_per_unit = (x1 - x0) / (xlim[1] - xlim[0])
    return w2p, px_per_unit


def preview_v3d_v2(sub: Dict[str, Any], meta: Dict[str, Any], out_png: pathlib.Path) -> None:
    n = int(meta.get("grid_n", 7))
    z_t, y_t, z_r = int(meta["z_t"]), int(meta["y_t"]), int(meta["z_r"])
    arr = np.zeros((n, n, n), dtype=np.int8)
    for item in sub.get("voxels", []):
        x, y, z = int(item[0]), int(item[1]), int(item[2])
        mat = int(item[3]) if len(item) >= 4 else 1
        if 0 <= x < n and 0 <= y < n and 0 <= z < n and mat in (1, 2):
            arr[x, y, z] = mat

    # Compute frontmost depth-colored orthographic views matching f3_voxel3d v2!
    def first_nonzero(a, axis, reverse=False):
        out = np.zeros(a.shape[:axis] + a.shape[axis + 1:], dtype=np.int8)
        idxs = range(a.shape[axis] - 1, -1, -1) if reverse else range(a.shape[axis])
        for k in idxs:
            sl = np.take(a, k, axis=axis)
            mask = (out == 0) & (sl > 0)
            out[mask] = sl[mask]
        return out

    front_xz = first_nonzero(arr, axis=1, reverse=False)  # looking from y=0 toward +y
    top_xy   = first_nonzero(arr, axis=2, reverse=True)   # looking from z=n-1 down toward -z
    left_yz  = first_nonzero(arr, axis=0, reverse=False)  # looking from x=0 toward +x
    sl_zt = arr[:, :, z_t]
    sl_yt = arr[:, y_t, :]
    sl_zr = arr[:, :, z_r]

    v1_cnt = int((arr == 1).sum())
    v2_cnt = int((arr == 2).sum())
    panels = [
        (front_xz, "Preview Front (X vs Z, y=0)", "X", "Z"),
        (top_xy,   "Preview Top (X vs Y, top)",   "X", "Y"),
        (left_yz,  "Preview Left (Y vs Z, x=0)",  "Y", "Z"),
        (sl_zt,    f"Preview Slice z={z_t}",      "X", "Y"),
        (sl_yt,    f"Preview Slice y={y_t}",      "X", "Z"),
        (sl_zr,    f"Preview Ref Slice z={z_r}",  "X", "Y"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.6), dpi=105)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(f"Submission Preview · Mat1(Blue)={v1_cnt}, Mat2(Red)={v2_cnt}", fontsize=11, fontweight="bold")
    cmap = {0: "#FFFFFF", 1: "#3B82F6", 2: "#EF4444"}
    for ax, (mat, ttl, xl, yl) in zip(axes.flat, panels):
        ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal")
        for i in range(n):
            for j in range(n):
                val = int(mat[i, j])
                ax.add_patch(patches.Rectangle((i + 0.05, j + 0.05), 0.90, 0.90, facecolor=cmap.get(val, "#FFFFFF"),
                                               edgecolor="#0F172A" if val > 0 else "#CBD5E1", lw=0.9))
        ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels([str(k) for k in range(n)], fontsize=7.5)
        ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels([str(k) for k in range(n)], fontsize=7.5)
        ax.set_xlabel(xl, fontsize=8); ax.set_ylabel(yl, fontsize=8); ax.set_title(ttl, fontsize=9, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=105, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/inputs/scene.png")
    ap.add_argument("--meta", default="/inputs/public_meta.json")
    ap.add_argument("--submission", default="/workspace/candidate.json")
    ap.add_argument("--out", default="/workspace/preview.png")
    args = ap.parse_args()

    meta_p = pathlib.Path(args.meta)
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    sub = json.loads(pathlib.Path(args.submission).read_text())
    family = meta.get("family", "UNKNOWN")
    inp = pathlib.Path(args.input)
    out = pathlib.Path(args.out)

    if family == "V3D":
        preview_v3d_v2(sub, meta, out)
        print(f"Rendered V3D preview to {out}")
        return

    # Direct pixel-perfect composite directly ON TOP OF /inputs/scene.png!
    im = Image.open(inp).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w2p, ppu = _w2p_fn(meta)

    if family == "FLD":
        holes = _sim_origami(sub.get("folds", []), sub.get("punches", []))
        for f in sub.get("folds", []):
            p1 = w2p(float(f["p1"][0]), float(f["p1"][1]))
            p2 = w2p(float(f["p2"][0]), float(f["p2"][1]))
            draw.line([p1, p2], fill=(37, 99, 235, 210), width=3)
        for hx, hy in holes:
            px, py = w2p(hx, hy)
            r = 8
            draw.line([(px - r, py - r), (px + r, py + r)], fill=(29, 78, 216, 255), width=3)
            draw.line([(px - r, py + r), (px + r, py - r)], fill=(29, 78, 216, 255), width=3)
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], outline=(29, 78, 216, 255), width=2)
        print(f"Simulated {len(holes)} unfolded holes overlaid onto {out}")

    elif family == "CIR":
        for poly in sub.get("add_wires", []):
            pts = [w2p(float(p[0]), float(p[1])) for p in poly]
            if len(pts) >= 2:
                draw.line(pts, fill=(16, 185, 129, 235), width=4)
                for ep in (pts[0], pts[-1]):
                    draw.ellipse([ep[0] - 5, ep[1] - 5, ep[0] + 5, ep[1] + 5], fill=(5, 150, 105, 255))
        for jpt in sub.get("add_junctions", []):
            px, py = w2p(float(jpt[0]), float(jpt[1]))
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(16, 185, 129, 255), outline=(6, 78, 59, 255), width=2)
        for jpt in sub.get("remove_junctions", []):
            px, py = w2p(float(jpt[0]), float(jpt[1]))
            draw.line([(px - 7, py - 7), (px + 7, py + 7)], fill=(220, 38, 38, 255), width=3)
            draw.line([(px - 7, py + 7), (px + 7, py - 7)], fill=(220, 38, 38, 255), width=3)
        print(f"Overlaid circuit wire/junction edits onto {out}")

    elif family == "GEO":
        route = sub.get("route", [])
        if len(route) >= 2:
            pts = [w2p(float(p[0]), float(p[1])) for p in route]
            draw.line(pts, fill=(37, 99, 235, 240), width=4)
            for p in pts:
                draw.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=(29, 78, 216, 255))
        relays = sub.get("relays") or ([sub["relay"]] if "relay" in sub else [])
        r_pxs = []
        for rl in relays:
            if isinstance(rl, (list, tuple)) and len(rl) == 2:
                px, py = w2p(float(rl[0]), float(rl[1]))
                r_pxs.append((px, py))
                draw.polygon([(px, py - 8), (px + 8, py), (px, py + 8), (px - 8, py)], fill=(234, 88, 12, 240), outline=(255, 255, 255, 255))
        if len(r_pxs) == 2:
            draw.line(r_pxs, fill=(234, 88, 12, 180), width=2)
        print(f"Overlaid GEO route + {len(r_pxs)} relay(s) onto {out}")

    elif family == "GEC":
        for cname, col in [("c2", (6, 182, 212, 220)), ("c3", (168, 85, 247, 220))]:
            c = sub.get(cname)
            if isinstance(c, dict) and all(k in c for k in ("cx", "cy", "r")):
                px, py = w2p(float(c["cx"]), float(c["cy"]))
                rp = float(c["r"]) * ppu
                draw.ellipse([px - rp, py - rp, px + rp, py + rp], outline=col, width=4)
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
        for pid, rect in (sub.get("plate_rects") or {}).items():
            if isinstance(rect, list) and len(rect) == 4:
                p0 = w2p(float(rect[0]), float(rect[3]))
                p1 = w2p(float(rect[2]), float(rect[1]))
                draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(16, 185, 129, 80), outline=(5, 150, 105, 240), width=3)
        print(f"Overlaid GEC circles & plate edits onto {out}")

    elif family == "OPT":
        for op in sub.get("operations", []):
            # Draw proposed target mirror line if agent supplied center/angle or annotate vector
            if all(k in op for k in ("cx", "cy", "angle_deg")):
                cx, cy, ang = float(op["cx"]), float(op["cy"]), math.radians(float(op["angle_deg"]))
                half = float(op.get("length", 7.0)) / 2.0
                p1 = w2p(cx - half * math.cos(ang), cy - half * math.sin(ang))
                p2 = w2p(cx + half * math.cos(ang), cy + half * math.sin(ang))
                draw.line([p1, p2], fill=(16, 185, 129, 250), width=5)
                cp = w2p(cx, cy)
                draw.ellipse([cp[0] - 4, cp[1] - 4, cp[0] + 4, cp[1] + 4], fill=(6, 78, 59, 255))
        print(f"Overlaid OPT mirror proposals onto {out}")

    merged = Image.alpha_composite(im, overlay).convert("RGB")
    merged.save(out)


if __name__ == "__main__":
    main()
