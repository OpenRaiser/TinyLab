"""Shared deterministic utilities for TinyLab engines and dual verifiers.

All visual scenes are rendered deterministically with fixed matplotlib Agg backend,
DejaVu Sans typography, explicit world-to-pixel ruler borders, and exact axes_bbox_px
recording (ONLY the 4-pixel plot frame box — zero object coordinates!) so public
tinylab-preview can composite agent edits pixel-perfectly onto /inputs/scene.png.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import os
DRAWING_DATA_ROOT = pathlib.Path(os.environ.get("TINYLAB_DATA_ROOT", "."))
MUSE_FIL_SUMMARY = DRAWING_DATA_ROOT / "muse_fil" / "summary.json"
VISLIFT_ROOT = DRAWING_DATA_ROOT / "vislift"

WORLD_W = 100.0
WORLD_H = 70.0


def stable_seed(family: str, idx: int, salt: str = "visrepair_v2") -> int:
    h = hashlib.sha256(f"{salt}:{family}:{idx}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def load_drawing_data_provenance() -> Dict[str, Any]:
    out: Dict[str, Any] = {"drawing_data_root": str(DRAWING_DATA_ROOT)}
    if MUSE_FIL_SUMMARY.exists():
        try:
            s = json.loads(MUSE_FIL_SUMMARY.read_text())
            out["muse_total"] = s.get("total_questions")
            out["muse_by_tier"] = s.get("by_tier")
        except Exception:
            pass
    return out


def setup_world_figure(
    world_w: float = WORLD_W,
    world_h: float = WORLD_H,
    figsize: Tuple[float, float] = (10.0, 7.0),
    dpi: int = 100,
    title: str = "",
    grid_step: float = 10.0,
    minor_step: float = 2.0,
    bg_color: str = "#FAFAFC",
):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.1,
    })
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    # Fixed subplot margins so world <-> pixel mapping is 100% exact and deterministic!
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.10, top=0.91)
    ax.set_facecolor(bg_color)
    ax.set_xlim(0.0, world_w)
    ax.set_ylim(0.0, world_h)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xticks(np.arange(0, world_w + 0.1, grid_step))
    ax.set_yticks(np.arange(0, world_h + 0.1, grid_step))
    if minor_step > 0:
        ax.set_xticks(np.arange(0, world_w + 0.1, minor_step), minor=True)
        ax.set_yticks(np.arange(0, world_h + 0.1, minor_step), minor=True)
        ax.grid(which="minor", color="#E2E8F0", linewidth=0.45, linestyle=":")
    ax.grid(which="major", color="#CBD5E1", linewidth=0.8, linestyle="-")
    ax.tick_params(axis="both", which="major", labelsize=8, colors="#334155")
    ax.set_xlabel("X (world units)", fontsize=9, color="#1E293B")
    ax.set_ylabel("Y (world units)", fontsize=9, color="#1E293B")
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    return fig, ax


def save_figure(fig: plt.Figure, out_path: pathlib.Path | str, ax: Optional[plt.Axes] = None) -> Dict[str, Any]:
    """Save figure deterministically (no bbox_inches='tight' distortion) and return exact axes_bbox_px."""
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    bbox_info: Dict[str, Any] = {"img_size": [int(w_px), int(h_px)]}
    if ax is not None:
        bb = ax.get_window_extent()
        # Convert display coords (origin bottom-left) to PIL image pixel coords (origin top-left)
        x0 = float(bb.x0)
        x1 = float(bb.x1)
        y_top = float(h_px - bb.y1)
        y_bot = float(h_px - bb.y0)
        bbox_info["axes_bbox_px"] = [round(x0, 2), round(y_top, 2), round(x1, 2), round(y_bot, 2)]
        bbox_info["world_xlim"] = [float(ax.get_xlim()[0]), float(ax.get_xlim()[1])]
        bbox_info["world_ylim"] = [float(ax.get_ylim()[0]), float(ax.get_ylim()[1])]
    fig.savefig(p, dpi=fig.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return bbox_info


def seg_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
    eps: float = 1e-9,
) -> Tuple[bool, float, float, Optional[Tuple[float, float]]]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    rx, ry = x2 - x1, y2 - y1
    sx, sy = x4 - x3, y4 - y3
    denom = rx * sy - ry * sx
    if abs(denom) < eps:
        return False, 0.0, 0.0, None
    qpx, qpy = x3 - x1, y3 - y1
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        return True, t, u, (x1 + t * rx, y1 + t * ry)
    return False, t, u, None


def point_to_seg_dist(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def seg_intersects_rect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    rect: Tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    x0, y0, x1, y1 = rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad
    if (x0 <= p1[0] <= x1 and y0 <= p1[1] <= y1) or (x0 <= p2[0] <= x1 and y0 <= p2[1] <= y1):
        return True
    for e1, e2 in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        hit, _, _, _ = seg_intersect(p1, p2, e1, e2)
        if hit:
            return True
    return False


def point_in_poly(pt: Tuple[float, float], poly: Sequence[Tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1):
            inside = not inside
    return inside


def rasterize_world_mask(
    shapes: List[Dict[str, Any]],
    world_w: float = WORLD_W,
    world_h: float = WORLD_H,
    scale: int = 5,
) -> np.ndarray:
    W = int(round(world_w * scale))
    H = int(round(world_h * scale))
    mask = np.zeros((H, W), dtype=bool)
    yy, xx = np.mgrid[0:H, 0:W]
    wx = (xx + 0.5) / scale
    wy = (yy + 0.5) / scale

    for sh in shapes:
        kind = sh["type"]
        if kind == "rect":
            x0, y0, x1, y1 = sh["rect"]
            pad = float(sh.get("pad", 0.0))
            mask |= (wx >= x0 - pad) & (wx <= x1 + pad) & (wy >= y0 - pad) & (wy <= y1 + pad)
        elif kind == "circle":
            cx, cy, r = sh["cx"], sh["cy"], sh["r"]
            mask |= (wx - cx) ** 2 + (wy - cy) ** 2 <= r * r
        elif kind == "segment":
            (x1, y1), (x2, y2) = sh["p1"], sh["p2"]
            w = float(sh.get("half_width", 0.4))
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy
            if l2 < 1e-12:
                mask |= (wx - x1) ** 2 + (wy - y1) ** 2 <= w * w
            else:
                t = np.clip(((wx - x1) * dx + (wy - y1) * dy) / l2, 0.0, 1.0)
                dist2 = (wx - (x1 + t * dx)) ** 2 + (wy - (y1 + t * dy)) ** 2
                mask |= dist2 <= w * w
    return mask


def make_verdict(
    *,
    s0_valid: bool,
    s1_local_fix: bool,
    s2_preservation: bool,
    s3_visual_fidelity: bool,
    verifier_a_pass: bool,
    verifier_b_pass: bool,
    details: Dict[str, Any],
) -> Dict[str, Any]:
    s4_pass = bool(s0_valid and s1_local_fix and s2_preservation and s3_visual_fidelity and verifier_a_pass and verifier_b_pass)
    # P0-5 fix: verifier_agree is strictly None when submission was not valid/executed!
    va_exec = bool(s0_valid)
    vb_exec = bool(s0_valid)
    agree: Optional[bool] = bool(verifier_a_pass == verifier_b_pass) if (va_exec and vb_exec) else None
    return {
        "reward": 1.0 if s4_pass else 0.0,
        "s0_valid": bool(s0_valid),
        "s1_local_fix": bool(s1_local_fix),
        "s2_preservation": bool(s2_preservation),
        "s3_visual_fidelity": bool(s3_visual_fidelity),
        "s4_pass": s4_pass,
        "verifier_a_executed": va_exec,
        "verifier_b_executed": vb_exec,
        "verifier_a_pass": bool(verifier_a_pass),
        "verifier_b_pass": bool(verifier_b_pass),
        "verifier_agree": agree,
        "collateral_damage": bool(s1_local_fix and not s2_preservation),
        "details": details,
    }
