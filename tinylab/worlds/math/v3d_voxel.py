"""Family F3 (V3D v3.0): Closed-Loop Coupled 9x9x9 3D CAD Multi-Module Alignment.

Grounded in drawing_data/muse_fil/A02+A05 (4,904 orthographic/3D views) + vislift/family3/gen_3c.py.
v3.0 Closed-Loop Coupled Physics:
  - 9x9x9 lattice containing 4 rigid 3D sub-assemblies:
      * 2 Protected Structural Assemblies (Blue `A1`, Teal `A2`) — INITIALLY ALIGNED to their dashed target silhouettes (S2=True)!
      * 2 Broken Movable Modules (Red `A3`, Orange `A4`) — INITIALLY MISALIGNED from their dashed target silhouettes (S1=False)!
  - 8 Continuous Linkage Actuators (`a1`..`a8` in [-1, 1]) driving coupled 3D translations of all 4 sub-assemblies
    (2 axes per assembly: `(dx, dy)` or `(dx, dz)` or `(dy, dz)`, quantized via `round()` to integer voxel shifts
    on the 9x9x9 grid!) through hidden mechanical cross-coupling `x(u) = x_init + S * ((I+B)u + gamma*tanh(Cu))`!
  - `render_v3d_scene` renders 6 depth-colored engineering views (Front X-Z, Top X-Y, Left Y-Z, plus 3 slices)
    with crisp dashed target outlines overlaid — NO coordinates or counts printed!
  - Moving `A3`/`A4` pulls coupled protected assemblies `A1`/`A2` off their target outlines or causes voxel collision!
"""
from __future__ import annotations

import pathlib
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from ..common import make_verdict, save_figure, stable_seed
from ..coupling import (
    eval_coupled_state,
    format_coupling_table,
    parse_controls,
    sample_coupled_actuator,
)


def _assemble_grid(scene: Dict[str, Any], x_vec: np.ndarray) -> Tuple[np.ndarray, bool, bool]:
    """Place the 4 rigid voxel modules at rounded integer shifts from x_vec.
    Returns (grid[9,9,9] with mat_id 1..4, in_bounds, no_collision).
    """
    n = int(scene["grid_n"])
    arr = np.zeros((n, n, n), dtype=np.int8)
    in_bounds = True
    no_coll = True
    for mi, mod in enumerate(scene["modules"]):
        axes = mod["axes"]  # e.g. [0, 2] meaning x_vec[2*mi], x_vec[2*mi+1] shift axes 0 and 2
        shift = [0, 0, 0]
        shift[axes[0]] = int(round(float(x_vec[2 * mi])))
        shift[axes[1]] = int(round(float(x_vec[2 * mi + 1])))
        mat = int(mod["mat"])
        for vx, vy, vz in mod["base_voxels"]:
            nx, ny, nz = vx + shift[0], vy + shift[1], vz + shift[2]
            if not (0 <= nx < n and 0 <= ny < n and 0 <= nz < n):
                in_bounds = False
                continue
            if arr[nx, ny, nz] != 0:
                no_coll = False
            arr[nx, ny, nz] = mat
    return arr, in_bounds, no_coll


def _depth_views(arr: np.ndarray, z_s: int, y_s: int, x_s: int) -> Dict[str, np.ndarray]:
    def first_nz(a: np.ndarray, axis: int, reverse: bool = False) -> np.ndarray:
        out = np.zeros(a.shape[:axis] + a.shape[axis + 1:], dtype=np.int8)
        idxs = range(a.shape[axis] - 1, -1, -1) if reverse else range(a.shape[axis])
        for k in idxs:
            sl = np.take(a, k, axis=axis)
            m = (out == 0) & (sl > 0)
            out[m] = sl[m]
        return out
    return {
        "front_xz": first_nz(arr, axis=1, reverse=False),
        "top_xy":   first_nz(arr, axis=2, reverse=True),
        "left_yz":  first_nz(arr, axis=0, reverse=False),
        "slice_z":  arr[:, :, z_s],
        "slice_y":  arr[:, y_s, :],
        "slice_x":  arr[x_s, :, :],
    }


def generate_v3d_instance(idx: int, difficulty: str = "hard") -> Dict[str, Any]:
    rng = random.Random(stable_seed("V3D", idx, salt="visrepair_v3"))
    n = 9

    for _ in range(400):
        # Create 4 distinct non-overlapping L/T-shaped 3D voxel assemblies inside [2..6]^3 so +/-2 shifts stay in [0..8]^3
        shapes = [
            [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],  # corner-L
            [(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 0, 1)],  # T-bar
            [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],  # Z-step
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)],  # stair
        ]
        rng.shuffle(shapes)
        # Anchor centers in 4 octants so they don't collide at GT
        anchors = [
            (rng.choice([2, 3]), rng.choice([2, 3]), rng.choice([2, 3])),
            (rng.choice([2, 3]), rng.choice([5, 6]), rng.choice([5, 6])),
            (rng.choice([5, 6]), rng.choice([2, 3]), rng.choice([5, 6])),
            (rng.choice([5, 6]), rng.choice([5, 6]), rng.choice([2, 3])),
        ]
        modules = []
        occ: Set[Tuple[int, int, int]] = set()
        valid_gt = True
        axes_choices = [[0, 2], [1, 2], [0, 1], [0, 2]]
        for mi in range(4):
            ax_pair = axes_choices[mi]
            ox, oy, oz = anchors[mi]
            vox = []
            for dx, dy, dz in shapes[mi]:
                p = (ox + dx, oy + dy, oz + dz)
                if not (1 <= p[0] <= n - 2 and 1 <= p[1] <= n - 2 and 1 <= p[2] <= n - 2):
                    valid_gt = False
                if p in occ:
                    valid_gt = False
                occ.add(p)
                vox.append(list(p))
            modules.append({
                "id": f"A{mi+1}",
                "mat": mi + 1,  # 1=Blue(Prot), 2=Teal(Prot), 3=Red(Repair), 4=Orange(Repair)
                "protected": (mi < 2),
                "axes": ax_pair,
                "base_voxels": vox,
            })
        if not valid_gt:
            continue

        # Pick 3 informative slice indices hitting the repair & protected modules
        z_s = rng.choice([2, 3, 5, 6])
        y_s = rng.choice([2, 3, 5, 6])
        x_s = rng.choice([2, 3, 5, 6])

        # GT shift vector is all zeros (modules at base_voxels!)
        ctrl_names = ["a1x", "a1z", "a2y", "a2z", "a3x", "a3y", "a4x", "a4z"]
        x_gt = [0.0] * 8
        nom_scales = [4.6] * 8  # +/- ~4.6 voxels full stroke -> shifts up to 3 voxels!
        act = sample_coupled_actuator(
            rng, ctrl_names, x_gt, nom_scales,
            target_indices=[4, 5, 6, 7],
            protected_indices=[0, 1, 2, 3],
            difficulty=difficulty,
        )

        # Ensure initial integer shift is EXACTLY 0 for protected A1,A2 and NON-ZERO for BOTH repair A3,A4!
        init_r = [int(round(v)) for v in act["x_init"]]
        if any(init_r[k] != 0 for k in range(4)):
            continue
        if (init_r[4] == 0 and init_r[5] == 0) or (init_r[6] == 0 and init_r[7] == 0):
            continue

        gt_arr, gt_ib, gt_nc = _assemble_grid({"grid_n": n, "modules": modules}, np.zeros(8))
        if not (gt_ib and gt_nc):
            continue
        gt_views = _depth_views(gt_arr, z_s, y_s, x_s)

        scene = {
            "task_id": f"V3D_{idx:03d}",
            "family": "V3D",
            "version": "3.2",
            "difficulty": difficulty,
            "grid_n": n,
            "z_s": z_s, "y_s": y_s, "x_s": x_s,
            "modules": modules,
            "gt_views": {k: v.tolist() for k, v in gt_views.items()},
            "actuator": act,
            "oracle_submission": {"controls": act["u_oracle"]},
            "max_previews": 5,
            "provenance": "muse_fil/A02+A05 + vislift/gen_3c (v3.0 coupled 9x9x9 4-module CAD)",
        }

        v0 = verify_v3d(scene, {"controls": {k: 0.0 for k in ctrl_names}})
        if not (v0["s2_preservation"] and not v0["s1_local_fix"]):
            continue
        vo = verify_v3d(scene, scene["oracle_submission"])
        if not (vo["s4_pass"] and vo["verifier_agree"]):
            continue
        vn = verify_v3d(scene, {"controls": act["u_naive"]})
        if vn["s2_preservation"]:
            continue

        return scene
    raise RuntimeError("Failed to generate valid V3D v3.0 scene")


def _draw_v3d_panel(ax, cur_mat: np.ndarray, tgt_mat: np.ndarray, title: str, xl: str, yl: str) -> None:
    n = cur_mat.shape[0]
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal")
    ax.set_facecolor("#F8FAFC")
    cmap = {0: "#FFFFFF", 1: "#2563EB", 2: "#0D9488", 3: "#DC2626", 4: "#EA580C"}
    for i in range(n):
        for j in range(n):
            v = int(cur_mat[i, j])
            ax.add_patch(patches.Rectangle((i + 0.06, j + 0.06), 0.88, 0.88,
                                           facecolor=cmap.get(v, "#FFFFFF"),
                                           edgecolor="#0F172A" if v > 0 else "#E2E8F0", lw=0.8, alpha=0.88))
            tv = int(tgt_mat[i, j])
            if tv > 0:
                # Draw crisp dashed target outline in matching module hue!
                ax.add_patch(patches.Rectangle((i + 0.02, j + 0.02), 0.96, 0.96,
                                               facecolor="none", edgecolor=cmap[tv], ls="--", lw=1.8, zorder=5))
    ax.set_xticks(np.arange(n) + 0.5); ax.set_xticklabels([str(k) for k in range(n)], fontsize=7.0)
    ax.set_yticks(np.arange(n) + 0.5); ax.set_yticklabels([str(k) for k in range(n)], fontsize=7.0)
    ax.set_xlabel(xl, fontsize=7.8); ax.set_ylabel(yl, fontsize=7.8); ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4)


def render_v3d_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if submission is not None:
        ok, _, u = parse_controls(scene["actuator"], submission)
        xv = eval_coupled_state(scene["actuator"], u) if ok and u is not None else np.array(scene["actuator"]["x_init"])
    else:
        xv = np.array(scene["actuator"]["x_init"], dtype=float)
    arr, _, _ = _assemble_grid(scene, xv)
    cur_v = _depth_views(arr, scene["z_s"], scene["y_s"], scene["x_s"])
    gt_v = {k: np.array(v, dtype=np.int8) for k, v in scene["gt_views"].items()}

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.6), dpi=105)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        f"{scene['task_id']} · Coupled 9x9x9 3D Assembly (Blue A1 & Teal A2=Protected; Red A3 & Orange A4=Repair; Dashed=Target)",
        fontsize=9.8, fontweight="bold", color="#0F172A", y=0.98,
    )
    specs = [
        ("front_xz", "Front Depth View (X vs Z, from y=0)", "X", "Z"),
        ("top_xy",   "Top Depth View (X vs Y, from z=8)",   "X", "Y"),
        ("left_yz",  "Left Depth View (Y vs Z, from x=0)",  "Y", "Z"),
        ("slice_z",  f"Cross-Section z={scene['z_s']} (X vs Y)", "X", "Y"),
        ("slice_y",  f"Cross-Section y={scene['y_s']} (X vs Z)", "X", "Z"),
        ("slice_x",  f"Cross-Section x={scene['x_s']} (Y vs Z)", "Y", "Z"),
    ]
    for ax, (key, ttl, xl, yl) in zip(axes.flat, specs):
        _draw_v3d_panel(ax, cur_v[key], gt_v[key], ttl, xl, yl)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save_figure(fig, out_path)


def verify_v3d(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_controls(scene["actuator"], submission)
    if not ok or u is None:
        return make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False, s3_visual_fidelity=False,
                            verifier_a_pass=False, verifier_b_pass=False, details={"error": msg})
    xv = eval_coupled_state(scene["actuator"], u)
    shifts = [int(round(float(v))) for v in xv]
    arr, in_bounds, no_coll = _assemble_grid(scene, xv)
    cur_v = _depth_views(arr, scene["z_s"], scene["y_s"], scene["x_s"])
    gt_v = {k: np.array(v, dtype=np.int8) for k, v in scene["gt_views"].items()}

    # S1: repair modules A3 (idx 4,5) and A4 (idx 6,7) aligned to exact target shifts (0,0)
    s1_local = all(shifts[k] == 0 for k in (4, 5, 6, 7))
    # S2: protected modules A1 (idx 0,1) and A2 (idx 2,3) remain at (0,0), in_bounds, and zero voxel collision!
    s2_preserve = all(shifts[k] == 0 for k in (0, 1, 2, 3)) and in_bounds and no_coll

    # Verifier B: exact pixel-by-pixel match across ALL 6 depth-colored & cross-section engineering views!
    vb_views = all(bool(np.array_equal(cur_v[k], gt_v[k])) for k in gt_v)
    s3_vis = in_bounds and no_coll
    verifier_a = s1_local and s2_preserve
    verifier_b = vb_views and in_bounds and no_coll

    return make_verdict(
        s0_valid=True, s1_local_fix=s1_local, s2_preservation=s2_preserve, s3_visual_fidelity=s3_vis,
        verifier_a_pass=verifier_a, verifier_b_pass=verifier_b,
        details={"shifts": shifts, "in_bounds": in_bounds, "no_coll": no_coll, "vb_views": vb_views},
    )


def v3d_instruction(scene: Dict[str, Any]) -> str:
    descs = {
        "a1x": "Protected Blue Module A1 X-shift",
        "a1z": "Protected Blue Module A1 Z-shift",
        "a2y": "Protected Teal Module A2 Y-shift",
        "a2z": "Protected Teal Module A2 Z-shift",
        "a3x": "Repair Red Module A3 X-shift",
        "a3y": "Repair Red Module A3 Y-shift",
        "a4x": "Repair Orange Module A4 X-shift",
        "a4z": "Repair Orange Module A4 Z-shift",
    }
    tbl = format_coupling_table(scene["actuator"], descs)
    return f"""# TinyLab · Task `{scene['task_id']}` (Coupled 9x9x9 3D Multi-Module Alignment)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing 6 depth-colored engineering views (Front, Top, Left + 3 cross-sections) of 4 rigid 3D voxel assemblies at `u = 0`:
- **Dashed outlines** show each module's exact target silhouette in every view!
- **Protected Modules (`A1` Blue, `A2` Teal)**: Already aligned to their dashed target outlines. **BOTH MUST REMAIN ALIGNED with ZERO collisions.**
- **Broken Modules (`A3` Red, `A4` Orange)**: Currently displaced off their dashed target outlines. **BOTH MUST BE ALIGNED TO MATCH ALL 6 VIEWS.**

## Coupled Linkage Actuators (Hidden Gain & Cross-Coupling!)
Adjust 8 continuous linkage controls in `[-1.0, 1.0]` (quantized to integer voxel shifts after coupled linkage response):

{tbl}

## Closed-Loop Visual Execution
Use `render_preview` (up to **{scene['max_previews']} executions**, returns ONLY the updated 6-view engineering sheet) to visually observe how all 4 assemblies move, catch any drift on Blue `A1` / Teal `A2`, and converge before calling `submit`.

## Required Submission (`/workspace/candidate.json` then call `submit`)
```json
{{
  "controls": {{"a1x": 0.0, "a1z": 0.0, "a2y": 0.0, "a2z": 0.0, "a3x": 0.0, "a3y": 0.0, "a4x": 0.0, "a4z": 0.0}}
}}
```
"""
