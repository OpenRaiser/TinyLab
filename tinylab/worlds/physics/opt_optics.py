"""Family F1 (OPT v3.0): Closed-Loop Coupled 5-Beam Optical Bench Alignment.

Grounded in drawing_data/muse_fil/B07 (1,967 geometric optics) + vislift/family4/gen_4c.py.
v3.0 Closed-Loop Coupled Physics:
  - 5 optical beams on a 100x70 bench with opaque baffles:
      * 2 Protected Reference Beams (S1->T1 solid navy, S2->T2 solid slate-purple) — INITIALLY ALIGNED (S2=True)!
      * 3 Broken Target Beams (S3->T3 dashed crimson, S4->T4 dashed amber, S5->T5 dashed teal) — INITIALLY MISALIGNED (S1=False)!
  - 8 Adjustable Mirror Mounts (`m1`..`m8` in [-1, 1]):
      * `m1`, `m2` sit on the protected beams (S1, S2).
      * `m3`..`m8` sit on the 3 broken target beams (2 adjustable mirrors per beam, non-orthogonal angles!).
      * Coupled rail/vibration actuator law `x(u) = x_init + S * ((I+B)u + gamma*tanh(Cu))`:
        adjusting target mounts `m3..m8` perturbs coupled protected mounts `m1, m2` and neighboring mounts!
  - `render_opt_scene(scene, out_path, submission)` renders the ACTUAL ray-traced paths of ALL 5 beams
    under `x(u)` — ZERO scores, angles, or numeric diagnostics printed!
"""
from __future__ import annotations

import copy
import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import numpy as np

from ..common import (
    WORLD_H,
    WORLD_W,
    make_verdict,
    rasterize_world_mask,
    save_figure,
    seg_intersect,
    seg_intersects_rect,
    setup_world_figure,
    stable_seed,
)
from ..coupling import (
    eval_coupled_state,
    format_coupling_table,
    parse_controls,
    sample_coupled_actuator,
)


def mirror_endpoints(m: Dict[str, Any]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    ang = math.radians(m["angle_deg"])
    half = m["length"] / 2.0
    dx = half * math.cos(ang)
    dy = half * math.sin(ang)
    return (m["cx"] - dx, m["cy"] - dy), (m["cx"] + dx, m["cy"] + dy)


def _reflect_dir(dx: float, dy: float, angle_deg: float) -> Tuple[float, float]:
    a = math.radians(angle_deg)
    nx, ny = -math.sin(a), math.cos(a)
    dot = dx * nx + dy * ny
    rx = dx - 2.0 * dot * nx
    ry = dy - 2.0 * dot * ny
    n = math.hypot(rx, ry)
    return (rx / n, ry / n) if n > 1e-12 else (dx, dy)


def _bisector_mirror_angle(d_in: Tuple[float, float], d_out: Tuple[float, float]) -> float:
    ix, iy = d_in
    ox, oy = d_out
    n1 = math.hypot(ix, iy)
    n2 = math.hypot(ox, oy)
    ix, iy = ix / n1, iy / n1
    ox, oy = ox / n2, oy / n2
    nx, ny = ox - ix, oy - iy
    nn = math.hypot(nx, ny)
    if nn < 1e-9:
        return (math.degrees(math.atan2(iy, ix)) + 90.0) % 180.0
    nx, ny = nx / nn, ny / nn
    tx, ty = ny, -nx
    return math.degrees(math.atan2(ty, tx)) % 180.0


def trace_beam(
    source: Dict[str, Any],
    mirrors: List[Dict[str, Any]],
    obstacles: List[Dict[str, Any]],
    target: Dict[str, Any],
    angle_offset_deg: float = 0.0,
    max_bounces: int = 12,
) -> Dict[str, Any]:
    ang = math.radians(source["angle_deg"] + angle_offset_deg)
    ox, oy = float(source["x"]), float(source["y"])
    dx, dy = math.cos(ang), math.sin(ang)
    pts: List[Tuple[float, float]] = [(ox, oy)]
    hit_target = False
    hit_obstacle: Optional[str] = None
    hit_mirrors: List[str] = []

    for _ in range(max_bounces):
        best_t = 1e9
        best_kind = "wall"
        best_obj: Any = None
        best_pt: Optional[Tuple[float, float]] = None

        # Bounds
        for bx1, by1, bx2, by2 in [
            (0.0, 0.0, WORLD_W, 0.0), (WORLD_W, 0.0, WORLD_W, WORLD_H),
            (WORLD_W, WORLD_H, 0.0, WORLD_H), (0.0, WORLD_H, 0.0, 0.0),
        ]:
            hit, t_ray, _, pt = seg_intersect((ox, oy), (ox + dx * 200.0, oy + dy * 200.0), (bx1, by1), (bx2, by2))
            if hit and t_ray * 200.0 > 1e-4 and t_ray * 200.0 < best_t:
                best_t = t_ray * 200.0; best_kind = "wall"; best_pt = pt

        # Target circle
        fx, fy = ox - target["x"], oy - target["y"]
        b_c = 2.0 * (fx * dx + fy * dy)
        c_c = fx * fx + fy * fy - target["r"] ** 2
        disc = b_c * b_c - 4.0 * c_c
        if disc >= 0.0:
            sd = math.sqrt(disc)
            for t_c in ((-b_c - sd) / 2.0, (-b_c + sd) / 2.0):
                if 1e-4 < t_c < best_t:
                    best_t = t_c; best_kind = "target"; best_obj = target
                    best_pt = (ox + dx * t_c, oy + dy * t_c)

        # Obstacles
        for obs in obstacles:
            x0, y0, x1, y1 = obs["rect"]
            for e1, e2 in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
                hit, t_ray, _, pt = seg_intersect((ox, oy), (ox + dx * 200.0, oy + dy * 200.0), e1, e2)
                if hit and t_ray * 200.0 > 1e-4 and t_ray * 200.0 < best_t:
                    best_t = t_ray * 200.0; best_kind = "obstacle"; best_obj = obs; best_pt = pt

        # Mirrors
        for m in mirrors:
            p1, p2 = mirror_endpoints(m)
            hit, t_ray, _, pt = seg_intersect((ox, oy), (ox + dx * 200.0, oy + dy * 200.0), p1, p2)
            if hit and t_ray * 200.0 > 1e-3 and t_ray * 200.0 < best_t:
                best_t = t_ray * 200.0; best_kind = "mirror"; best_obj = m; best_pt = pt

        if best_pt is None:
            break
        pts.append(best_pt)
        if best_kind == "target":
            hit_target = True
            break
        if best_kind == "obstacle":
            hit_obstacle = best_obj["id"]
            break
        if best_kind == "wall":
            break
        if best_kind == "mirror":
            hit_mirrors.append(best_obj["id"])
            dx, dy = _reflect_dir(dx, dy, best_obj["angle_deg"])
            ox, oy = best_pt[0] + dx * 1e-3, best_pt[1] + dy * 1e-3

    return {"points": pts, "hit_target": hit_target, "hit_obstacle": hit_obstacle, "hit_mirrors": hit_mirrors}


def _apply_angles_to_mirrors(scene: Dict[str, Any], angles: np.ndarray) -> List[Dict[str, Any]]:
    mirrors = copy.deepcopy(scene["mirrors_base"])
    ctrl_ids = scene["control_mirror_ids"]
    by_id = {m["id"]: m for m in mirrors}
    for i, mid in enumerate(ctrl_ids):
        by_id[mid]["angle_deg"] = float(angles[i]) % 180.0
    return mirrors


def generate_opt_instance(idx: int, difficulty: str = "hard") -> Dict[str, Any]:
    rng = random.Random(stable_seed("OPT", idx, salt="visrepair_v3"))

    for _ in range(400):
        # 5 non-orthogonal beams laid out cleanly across 100x70 bench without mirror collisions:
        # Protected Beam 1 (S1 -> M1 -> T1) upper-left
        s1 = {"id": "S1", "x": round(rng.uniform(5.0, 9.0), 1), "y": round(rng.uniform(56.0, 62.0), 1)}
        m1_p = (round(rng.uniform(22.0, 30.0), 1), round(rng.uniform(58.0, 64.0), 1))
        t1 = {"id": "T1", "x": round(rng.uniform(44.0, 50.0), 1), "y": round(rng.uniform(56.0, 64.0), 1), "r": 1.8}
        s1["angle_deg"] = round(math.degrees(math.atan2(m1_p[1] - s1["y"], m1_p[0] - s1["x"])), 2)
        a_m1 = _bisector_mirror_angle((m1_p[0] - s1["x"], m1_p[1] - s1["y"]), (t1["x"] - m1_p[0], t1["y"] - m1_p[1]))

        # Protected Beam 2 (S2 -> M2 -> T2) lower-left
        s2 = {"id": "S2", "x": round(rng.uniform(5.0, 9.0), 1), "y": round(rng.uniform(8.0, 14.0), 1)}
        m2_p = (round(rng.uniform(22.0, 30.0), 1), round(rng.uniform(7.0, 13.0), 1))
        t2 = {"id": "T2", "x": round(rng.uniform(44.0, 50.0), 1), "y": round(rng.uniform(8.0, 16.0), 1), "r": 1.8}
        s2["angle_deg"] = round(math.degrees(math.atan2(m2_p[1] - s2["y"], m2_p[0] - s2["x"])), 2)
        a_m2 = _bisector_mirror_angle((m2_p[0] - s2["x"], m2_p[1] - s2["y"]), (t2["x"] - m2_p[0], t2["y"] - m2_p[1]))

        # Broken Target Beam 3 (S3 -> M3 -> M4 -> T3) upper-right zig-zag
        s3 = {"id": "S3", "x": round(rng.uniform(54.0, 59.0), 1), "y": round(rng.uniform(60.0, 65.0), 1)}
        m3_p = (round(rng.uniform(73.0, 80.0), 1), round(rng.uniform(58.0, 64.0), 1))
        m4_p = (round(rng.uniform(86.0, 93.0), 1), round(rng.uniform(44.0, 50.0), 1))
        t3 = {"id": "T3", "x": round(rng.uniform(65.0, 72.0), 1), "y": round(rng.uniform(42.0, 48.0), 1), "r": 1.8}
        s3["angle_deg"] = round(math.degrees(math.atan2(m3_p[1] - s3["y"], m3_p[0] - s3["x"])), 2)
        a_m3 = _bisector_mirror_angle((m3_p[0] - s3["x"], m3_p[1] - s3["y"]), (m4_p[0] - m3_p[0], m4_p[1] - m3_p[1]))
        a_m4 = _bisector_mirror_angle((m4_p[0] - m3_p[0], m4_p[1] - m3_p[1]), (t3["x"] - m4_p[0], t3["y"] - m4_p[1]))

        # Broken Target Beam 4 (S4 -> M5 -> M6 -> T4) center band
        s4 = {"id": "S4", "x": round(rng.uniform(6.0, 11.0), 1), "y": round(rng.uniform(34.0, 42.0), 1)}
        m5_p = (round(rng.uniform(26.0, 33.0), 1), round(rng.uniform(36.0, 43.0), 1))
        m6_p = (round(rng.uniform(43.0, 50.0), 1), round(rng.uniform(25.0, 32.0), 1))
        t4 = {"id": "T4", "x": round(rng.uniform(16.0, 23.0), 1), "y": round(rng.uniform(22.0, 28.0), 1), "r": 1.8}
        s4["angle_deg"] = round(math.degrees(math.atan2(m5_p[1] - s4["y"], m5_p[0] - s4["x"])), 2)
        a_m5 = _bisector_mirror_angle((m5_p[0] - s4["x"], m5_p[1] - s4["y"]), (m6_p[0] - m5_p[0], m6_p[1] - m5_p[1]))
        a_m6 = _bisector_mirror_angle((m6_p[0] - m5_p[0], m6_p[1] - m5_p[1]), (t4["x"] - m6_p[0], t4["y"] - m6_p[1]))

        # Broken Target Beam 5 (S5 -> M7 -> M8 -> T5) lower-right zig-zag
        s5 = {"id": "S5", "x": round(rng.uniform(55.0, 61.0), 1), "y": round(rng.uniform(26.0, 33.0), 1)}
        m7_p = (round(rng.uniform(73.0, 80.0), 1), round(rng.uniform(24.0, 31.0), 1))
        m8_p = (round(rng.uniform(86.0, 93.0), 1), round(rng.uniform(10.0, 16.0), 1))
        t5 = {"id": "T5", "x": round(rng.uniform(62.0, 69.0), 1), "y": round(rng.uniform(8.0, 14.0), 1), "r": 1.8}
        s5["angle_deg"] = round(math.degrees(math.atan2(m7_p[1] - s5["y"], m7_p[0] - s5["x"])), 2)
        a_m7 = _bisector_mirror_angle((m7_p[0] - s5["x"], m7_p[1] - s5["y"]), (m8_p[0] - m7_p[0], m8_p[1] - m7_p[1]))
        a_m8 = _bisector_mirror_angle((m8_p[0] - m7_p[0], m8_p[1] - m7_p[1]), (t5["x"] - m8_p[0], t5["y"] - m8_p[1]))

        mirrors_base = [
            {"id": "M1", "cx": m1_p[0], "cy": m1_p[1], "angle_deg": round(a_m1, 3), "length": 7.5},
            {"id": "M2", "cx": m2_p[0], "cy": m2_p[1], "angle_deg": round(a_m2, 3), "length": 7.5},
            {"id": "M3", "cx": m3_p[0], "cy": m3_p[1], "angle_deg": round(a_m3, 3), "length": 7.5},
            {"id": "M4", "cx": m4_p[0], "cy": m4_p[1], "angle_deg": round(a_m4, 3), "length": 7.5},
            {"id": "M5", "cx": m5_p[0], "cy": m5_p[1], "angle_deg": round(a_m5, 3), "length": 7.5},
            {"id": "M6", "cx": m6_p[0], "cy": m6_p[1], "angle_deg": round(a_m6, 3), "length": 7.5},
            {"id": "M7", "cx": m7_p[0], "cy": m7_p[1], "angle_deg": round(a_m7, 3), "length": 7.5},
            {"id": "M8", "cx": m8_p[0], "cy": m8_p[1], "angle_deg": round(a_m8, 3), "length": 7.5},
        ]
        # Place 3 clean opaque baffles that don't intersect GT beams or mirrors
        obstacles = [
            {"id": "B1", "rect": [34.0, 46.0, 39.5, 52.0]},
            {"id": "B2", "rect": [55.0, 37.0, 60.5, 42.5]},
            {"id": "B3", "rect": [35.0, 15.0, 40.5, 20.5]},
        ]
        # Verify all 5 GT beams pass cleanly (including +/-0.2 deg robustness)
        beams_spec = [
            {"id": "S1", "source": s1, "target": t1, "protected": True},
            {"id": "S2", "source": s2, "target": t2, "protected": True},
            {"id": "S3", "source": s3, "target": t3, "protected": False},
            {"id": "S4", "source": s4, "target": t4, "protected": False},
            {"id": "S5", "source": s5, "target": t5, "protected": False},
        ]
        gt_ok = True
        for b in beams_spec:
            for da in (-0.2, 0.0, 0.2):
                tr = trace_beam(b["source"], mirrors_base, obstacles, b["target"], angle_offset_deg=da)
                if not tr["hit_target"] or tr["hit_obstacle"] is not None:
                    gt_ok = False
                    break
            if not gt_ok:
                break
        if not gt_ok:
            continue

        # Build coupled 8-control actuator over the 8 mirror angles!
        # Protected mounts: M1, M2 (idx 0, 1); Broken target mounts: M3..M8 (idx 2..7)
        ctrl_names = [f"m{i}" for i in range(1, 9)]
        x_gt = [m["angle_deg"] for m in mirrors_base]
        nom_scales = [16.0] * 8  # +/- ~16 deg full stroke
        act = sample_coupled_actuator(
            rng, ctrl_names, x_gt, nom_scales,
            target_indices=[2, 3, 4, 5, 6, 7],
            protected_indices=[0, 1],
            difficulty=difficulty,
        )

        scene = {
            "task_id": f"OPT_{idx:03d}",
            "family": "OPT",
            "version": "3.2",
            "difficulty": difficulty,
            "beams": beams_spec,
            "obstacles": obstacles,
            "mirrors_base": mirrors_base,
            "control_mirror_ids": [f"M{i}" for i in range(1, 9)],
            "actuator": act,
            "oracle_submission": {"controls": act["u_oracle"]},
            "max_previews": 5,
            "provenance": "muse_fil/B07 + vislift/gen_4c (v3.0 coupled 5-beam closed-loop)",
        }

        # Verify 3 mandatory gates:
        # (1) u=0 (noop): S2 passes (protected beams S1,S2 aligned!), S1 fails (all 3 target beams miss!)
        v0 = verify_opt(scene, {"controls": {k: 0.0 for k in ctrl_names}})
        if not (v0["s2_preservation"] and not v0["s1_local_fix"]):
            continue
        # Ensure all 3 broken beams visibly miss at u=0
        if v0["details"]["target_hits"] != 0:
            continue
        # (2) Oracle passes 100%
        vo = verify_opt(scene, scene["oracle_submission"])
        if not (vo["s4_pass"] and vo["verifier_agree"]):
            continue
        # (3) Coupled decoy gate: naive uncoupled fix u_naive MUST break S2 (real Collateral Damage!)
        vn = verify_opt(scene, {"controls": act["u_naive"]})
        if vn["s2_preservation"]:
            continue

        return scene
    raise RuntimeError("Failed to generate valid OPT v3.0 scene")


def render_opt_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if submission is not None:
        ok, _, u = parse_controls(scene["actuator"], submission)
        angles = eval_coupled_state(scene["actuator"], u) if ok and u is not None else np.array(scene["actuator"]["x_init"])
    else:
        angles = np.array(scene["actuator"]["x_init"], dtype=float)
    mirrors = _apply_angles_to_mirrors(scene, angles)

    fig, ax = setup_world_figure(
        title=f"{scene['task_id']} · Coupled 5-Beam Optical Bench (S1,S2=Protected; S3,S4,S5=Repair)",
        grid_step=10.0, minor_step=2.0, bg_color="#F8FAFC",
    )
    for obs in scene["obstacles"]:
        x0, y0, x1, y1 = obs["rect"]
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#334155", edgecolor="#0F172A", hatch="///", alpha=0.88, zorder=3))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, obs["id"], color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=4)

    palette = {
        "S1": ("#1E3A8A", "-",  "S1->T1 (Protected)"),
        "S2": ("#5B21B6", "-",  "S2->T2 (Protected)"),
        "S3": ("#B91C1C", "--", "S3->T3 (Repair)"),
        "S4": ("#C2410C", "--", "S4->T4 (Repair)"),
        "S5": ("#0F766E", "--", "S5->T5 (Repair)"),
    }
    for b in scene["beams"]:
        col, ls, lbl = palette[b["id"]]
        src, tgt = b["source"], b["target"]
        ax.add_patch(patches.Circle((tgt["x"], tgt["y"]), tgt["r"], facecolor=col, alpha=0.16, edgecolor=col, lw=2.0, zorder=4))
        ax.text(tgt["x"], tgt["y"], tgt["id"], color=col, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=5)
        ax.scatter([src["x"]], [src["y"]], color=col, s=55, marker="o", zorder=6)
        ax.text(src["x"] - 1.2, src["y"] + 2.2, src["id"], color=col, fontsize=8.0, fontweight="bold", zorder=6)
        tr = trace_beam(src, mirrors, scene["obstacles"], tgt)
        if len(tr["points"]) >= 2:
            xs, ys = zip(*tr["points"])
            ax.plot(xs, ys, color=col, linewidth=2.0, linestyle=ls, alpha=0.88, zorder=5, label=lbl)

    for m in mirrors:
        p1, p2 = mirror_endpoints(m)
        is_prot = m["id"] in ("M1", "M2")
        col = "#1E293B" if is_prot else "#475569"
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, linewidth=3.4, solid_capstyle="round", zorder=6)
        ax.scatter([m["cx"]], [m["cy"]], color="#FFFFFF", edgecolor=col, s=22, zorder=7)
        ax.text(m["cx"] + 1.8, m["cy"] - 2.6, m["id"], color="#0F172A", fontsize=7.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#64748B", alpha=0.90, lw=0.6), zorder=8)

    ax.legend(loc="lower center", ncol=3, fontsize=7.2, framealpha=0.92)
    return save_figure(fig, out_path, ax=ax)


def verify_opt(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_controls(scene["actuator"], submission)
    if not ok or u is None:
        return make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False, s3_visual_fidelity=False,
                            verifier_a_pass=False, verifier_b_pass=False, details={"error": msg})
    angles = eval_coupled_state(scene["actuator"], u)
    mirrors = _apply_angles_to_mirrors(scene, angles)

    prot_ok_list, targ_ok_list = [], []
    traces = {}
    for b in scene["beams"]:
        tr0 = trace_beam(b["source"], mirrors, scene["obstacles"], b["target"])
        traces[b["id"]] = tr0
        rob = all(
            trace_beam(b["source"], mirrors, scene["obstacles"], b["target"], angle_offset_deg=da)["hit_target"]
            and trace_beam(b["source"], mirrors, scene["obstacles"], b["target"], angle_offset_deg=da)["hit_obstacle"] is None
            for da in (-0.2, 0.0, 0.2)
        )
        if b["protected"]:
            prot_ok_list.append(rob)
        else:
            targ_ok_list.append(rob)

    s1_local = all(targ_ok_list)
    s2_preserve = all(prot_ok_list)

    # Verifier B: independent rasterized beam-vs-sensor and beam-vs-baffle mask check
    obs_mask = rasterize_world_mask([{"type": "rect", "rect": o["rect"]} for o in scene["obstacles"]], scale=5)
    vb_all_hit = True
    vb_no_obs = True
    for b in scene["beams"]:
        tr = traces[b["id"]]
        bm = rasterize_world_mask(
            [{"type": "segment", "p1": tr["points"][i], "p2": tr["points"][i + 1], "half_width": 0.22}
             for i in range(len(tr["points"]) - 1)],
            scale=5,
        )
        tm = rasterize_world_mask([{"type": "circle", "cx": b["target"]["x"], "cy": b["target"]["y"], "r": b["target"]["r"]}], scale=5)
        if not bool((bm & tm).any()):
            vb_all_hit = False
        if bool((bm & obs_mask).any()):
            vb_no_obs = False

    s3_vis = vb_no_obs
    verifier_a = s1_local and s2_preserve
    verifier_b = vb_all_hit and vb_no_obs and s1_local and s2_preserve

    return make_verdict(
        s0_valid=True, s1_local_fix=s1_local, s2_preservation=s2_preserve, s3_visual_fidelity=s3_vis,
        verifier_a_pass=verifier_a, verifier_b_pass=verifier_b,
        details={
            "protected_hits": sum(prot_ok_list), "protected_total": len(prot_ok_list),
            "target_hits": sum(targ_ok_list), "target_total": len(targ_ok_list),
            "vb_all_hit": vb_all_hit, "vb_no_obs": vb_no_obs,
        },
    )


def opt_instruction(scene: Dict[str, Any]) -> str:
    descs = {
        "m1": "Mirror M1 angle (Protected Beam S1->T1)",
        "m2": "Mirror M2 angle (Protected Beam S2->T2)",
        "m3": "Mirror M3 angle (Target Beam S3->T3)",
        "m4": "Mirror M4 angle (Target Beam S3->T3)",
        "m5": "Mirror M5 angle (Target Beam S4->T4)",
        "m6": "Mirror M6 angle (Target Beam S4->T4)",
        "m7": "Mirror M7 angle (Target Beam S5->T5)",
        "m8": "Mirror M8 angle (Target Beam S5->T5)",
    }
    tbl = format_coupling_table(scene["actuator"], descs)
    return f"""# TinyLab · Task `{scene['task_id']}` (Coupled 5-Beam Optical Bench Repair)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing a coupled 5-beam optical bench at initial control vector `u = 0`:
- **Protected Reference Beams (`S1 -> T1` navy, `S2 -> T2` purple)**: Currently ALIGNED and hitting their sensors. **BOTH MUST REMAIN ALIGNED.**
- **Broken Target Beams (`S3 -> T3` crimson dashed, `S4 -> T4` orange dashed, `S5 -> T5` teal dashed)**: Currently misaligned. **ALL THREE MUST HIT THEIR TARGET SENSORS (`T3, T4, T5`).**
- **Opaque Baffles (`B1..B3`)**: No beam may hit a baffle.

## Coupled Physical Actuators (Hidden Instance Calibration!)
Submit 8 normalized mount dial settings `m1..m8` in `[-1.0, 1.0]` (starting from `0.0`). Each mount rotates its mirror by ~`+/- 16 deg` nominal (with hidden instance-specific gain variation) AND mechanically perturbs its coupled neighbors via a smooth hidden coupled response (`~24%-42%` signed cross-gain + mild nonlinearity):

{tbl}

## Closed-Loop Visual Execution
Use `render_preview` (up to **{scene['max_previews']} executions**, strictly enforced; returns ONLY the rendered PNG under your proposed `controls` — no numeric scores) to observe how beams actually move, identify cross-coupling & any collateral drift on `S1`/`S2`, and converge before calling `submit`.

## Required Submission (`/workspace/candidate.json` then call `submit`)
```json
{{
  "controls": {{"m1": 0.0, "m2": 0.0, "m3": 0.0, "m4": 0.0, "m5": 0.0, "m6": 0.0, "m7": 0.0, "m8": 0.0}}
}}
```
"""
