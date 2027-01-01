"""Family F2 (CIR v3.0): Closed-Loop Coupled Analog Bridge & Dial-Meter Calibration.

Grounded in drawing_data/muse_fil/B05 (2,333 electric circuits) + vislift/family2/gen_2d.py.
v3.0 Closed-Loop Coupled Physics:
  - 5-branch coupled resistive Wheatstone/ladder network powered by V_DD = 24V with 8 trimmer potentiometers
    (`r1`..`r8` in [-1, 1], ganged mechanical/thermal coupling + shared bridge current interactions!).
  - 6 **ANALOG DIAL METERS** rendered cleanly below the schematic (`M1..M3` Protected Meters initially inside
    their green tolerance arcs; `M4..M6` Broken Target Meters initially outside their green arcs!):
      * NO digital numbers printed for actual needle readings — the agent MUST visually read analog
        needle angles relative to each dial's shaded green acceptance band (`+/- 3.0%` of full scale)!
  - Fixing `M4..M6` shifts shared bridge currents AND perturbs coupled trimmers on `M1..M3`, causing
    visible needle drift on the protected meters (Collateral Damage!).
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import numpy as np

from ..common import (
    make_verdict,
    rasterize_world_mask,
    save_figure,
    stable_seed,
)
from ..coupling import (
    eval_coupled_state,
    format_coupling_table,
    parse_controls,
    sample_coupled_actuator,
)


def _solve_bridge_meters(v_dd: float, r_vals: np.ndarray, r_fixed: List[float]) -> Dict[str, float]:
    """Solve 4-node coupled bridged resistive ladder via exact MNA.
    Nodes: N1, N2, N3, N4 (ground = 0, V_DD = v_dd).
    Branch k (k=1..4): top resistor r_vals[2*k-2] (V_DD -> Nk), bottom resistor r_vals[2*k-1] (Nk -> GND).
    Coupling bridges: R_b12 (N1-N2), R_b23 (N2-N3), R_b34 (N3-N4), R_b13 (N1-N3).
    Returns 6 analog meter readings (all in [0, 100] % full scale):
      M1: V(N1) [0..24V -> 0..100]  (Protected)
      M2: V(N2) [0..24V -> 0..100]  (Protected)
      M3: I_top1 [0..6A -> 0..100]  (Protected)
      M4: V(N3) [0..24V -> 0..100]  (Repair)
      M5: V(N4) [0..24V -> 0..100]  (Repair)
      M6: I_bridge23 + I_top4 scaled [0..100] (Repair)
    """
    rv = np.clip(r_vals, 1.5, 40.0)
    rt = rv[0::2]  # rt[0..3]
    rb = rv[1::2]  # rb[0..3]
    gb12, gb23, gb34, gb13 = [1.0 / float(x) for x in r_fixed]

    G = np.zeros((4, 4), dtype=float)
    I_rhs = np.zeros(4, dtype=float)
    for k in range(4):
        gt_k = 1.0 / rt[k]
        gb_k = 1.0 / rb[k]
        G[k, k] += gt_k + gb_k
        I_rhs[k] += v_dd * gt_k

    for (i, j, gij) in [(0, 1, gb12), (1, 2, gb23), (2, 3, gb34), (0, 2, gb13)]:
        G[i, i] += gij; G[j, j] += gij
        G[i, j] -= gij; G[j, i] -= gij

    V = np.linalg.solve(G, I_rhs)
    i_top1 = (v_dd - V[0]) / rt[0]
    i_top3 = (v_dd - V[2]) / rt[2]
    i_top4 = (v_dd - V[3]) / rt[3]
    # Scale to 0..100 analog gauge scale cleanly
    return {
        "M1": float(V[0] / v_dd * 100.0),
        "M2": float(V[1] / v_dd * 100.0),
        "M3": float(np.clip(i_top1 / 3.2 * 100.0, 0.0, 100.0)),
        "M4": float(V[2] / v_dd * 100.0),
        "M5": float(V[3] / v_dd * 100.0),
        "M6": float(np.clip((i_top3 + i_top4) / 5.5 * 100.0, 0.0, 100.0)),
    }


def generate_cir_instance(idx: int, difficulty: str = "hard") -> Dict[str, Any]:
    rng = random.Random(stable_seed("CIR", idx, salt="visrepair_v3"))
    v_dd = 24.0
    tol = 2.3  # +/- 2.3% of analog full-scale dial!

    for _ in range(400):
        r_gt = [round(rng.uniform(7.5, 16.5), 2) for _ in range(8)]
        r_fixed = [round(rng.uniform(12.0, 24.0), 1) for _ in range(4)]
        m_gt = _solve_bridge_meters(v_dd, np.array(r_gt), r_fixed)
        # Keep all GT dial targets cleanly inside [18, 82] so green arcs never clip gauge ends
        if any(not (18.0 <= val <= 82.0) for val in m_gt.values()):
            continue

        ctrl_names = [f"r{i}" for i in range(1, 9)]
        nom_scales = [6.5] * 8  # +/- ~6.5 Ohm stroke
        # Protected controls: r1..r4 (branches 1,2 -> M1,M2,M3); Target controls: r5..r8 (branches 3,4 -> M4,M5,M6)
        act = sample_coupled_actuator(
            rng, ctrl_names, r_gt, nom_scales,
            target_indices=[4, 5, 6, 7],
            protected_indices=[0, 1, 2, 3],
            difficulty=difficulty,
        )
        # Ensure initial resistances are strictly positive (>= 2.5 Ohm)
        if any(x < 2.8 or x > 36.0 for x in act["x_init"]):
            continue

        scene = {
            "task_id": f"CIR_{idx:03d}",
            "family": "CIR",
            "version": "3.2",
            "difficulty": difficulty,
            "v_dd": v_dd,
            "r_fixed": r_fixed,
            "tol_pct": tol,
            "target_meters": {k: round(v, 3) for k, v in m_gt.items()},
            "protected_meters": ["M1", "M2", "M3"],
            "repair_meters": ["M4", "M5", "M6"],
            "actuator": act,
            "oracle_submission": {"controls": act["u_oracle"]},
            "max_previews": 5,
            "provenance": "muse_fil/B05 + vislift/gen_2d (v3.0 coupled analog dial bridge)",
        }

        v0 = verify_cir(scene, {"controls": {k: 0.0 for k in ctrl_names}})
        # Require at u=0: ALL 3 protected meters M1..M3 inside green band (S2=True), and >=2 repair meters outside band (S1=False)!
        if not (v0["s2_preservation"] and not v0["s1_local_fix"]):
            continue
        if v0["details"]["repair_ok_count"] > 1:
            continue
        vo = verify_cir(scene, scene["oracle_submission"])
        if not (vo["s4_pass"] and vo["verifier_agree"]):
            continue
        vn = verify_cir(scene, {"controls": act["u_naive"]})
        if vn["s2_preservation"]:
            continue

        return scene
    raise RuntimeError("Failed to generate valid CIR v3.0 scene")


def _draw_analog_gauge(ax, value: float, target: float, tol: float, label: str, is_protected: bool) -> None:
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.35, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")

    # Outer semicircular bezel (180 deg -> 0 deg maps 0 -> 100%)
    theta_bg = np.linspace(0, math.pi, 120)
    ax.plot(np.cos(theta_bg), np.sin(theta_bg), color="#1E293B", lw=2.4, zorder=2)
    ax.plot([-1.05, 1.05], [0.0, 0.0], color="#475569", lw=1.2, zorder=2)

    # Shaded green target acceptance arc [target - tol, target + tol]
    a_lo = math.radians(180.0 * (1.0 - max(0.0, target - tol) / 100.0))
    a_hi = math.radians(180.0 * (1.0 - min(100.0, target + tol) / 100.0))
    th_arc = np.linspace(a_hi, a_lo, 40)
    r_in, r_out = 0.72, 0.98
    poly_x = np.concatenate([r_out * np.cos(th_arc), r_in * np.cos(th_arc[::-1])])
    poly_y = np.concatenate([r_out * np.sin(th_arc), r_in * np.sin(th_arc[::-1])])
    band_col = "#10B981" if is_protected else "#059669"
    ax.fill(poly_x, poly_y, color=band_col, alpha=0.45, edgecolor="#065F46", lw=1.1, zorder=3)

    # Tick marks every 10% (major) and 5% (minor)
    for pct in range(0, 101, 5):
        ang = math.radians(180.0 * (1.0 - pct / 100.0))
        r0 = 0.84 if pct % 10 == 0 else 0.90
        ax.plot([r0 * math.cos(ang), 1.0 * math.cos(ang)], [r0 * math.sin(ang), 1.0 * math.sin(ang)],
                color="#334155", lw=1.2 if pct % 10 == 0 else 0.7, zorder=4)
        if pct % 20 == 0:
            ax.text(1.14 * math.cos(ang), 1.14 * math.sin(ang), str(pct), fontsize=7.0,
                    color="#334155", ha="center", va="center")

    # Actual analog needle (NO printed digital value!)
    val_c = max(0.0, min(100.0, value))
    n_ang = math.radians(180.0 * (1.0 - val_c / 100.0))
    ax.plot([0.0, 0.90 * math.cos(n_ang)], [0.0, 0.90 * math.sin(n_ang)],
            color="#0F172A", lw=2.8, solid_capstyle="round", zorder=6)
    ax.scatter([0.0], [0.0], color="#DC2626", edgecolor="#0F172A", s=45, zorder=7)

    tag = f"{label} [PROTECTED]" if is_protected else f"{label} [REPAIR]"
    tag_col = "#1E3A8A" if is_protected else "#991B1B"
    ax.text(0.0, -0.22, tag, fontsize=8.5, fontweight="bold", color=tag_col, ha="center", va="center")


def render_cir_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    import matplotlib.pyplot as plt
    if submission is not None:
        ok, _, u = parse_controls(scene["actuator"], submission)
        rv = eval_coupled_state(scene["actuator"], u) if ok and u is not None else np.array(scene["actuator"]["x_init"])
    else:
        rv = np.array(scene["actuator"]["x_init"], dtype=float)
    meters = _solve_bridge_meters(float(scene["v_dd"]), rv, scene["r_fixed"])
    targets = scene["target_meters"]
    tol = float(scene["tol_pct"])

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(10.5, 7.6), dpi=105)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(f"{scene['task_id']} · Coupled 4-Branch Analog Bridge Calibration (Align All 6 Needles Inside Green Arcs)",
                 fontsize=10.5, fontweight="bold", color="#0F172A", y=0.97)

    # Top panel: clean schematic topology showing trimmers r1..r8 & bridges
    ax_top = fig.add_axes([0.05, 0.56, 0.90, 0.36])
    ax_top.set_xlim(0, 100); ax_top.set_ylim(0, 42); ax_top.axis("off")
    ax_top.add_patch(patches.Rectangle((1, 1), 98, 40, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2))
    # Supply rails
    ax_top.plot([8, 92], [36, 36], color="#1E293B", lw=2.2)
    ax_top.plot([8, 92], [6, 6], color="#1E293B", lw=2.2)
    ax_top.plot([8, 8], [6, 18], color="#1E293B", lw=2.0)
    ax_top.plot([8, 8], [24, 36], color="#1E293B", lw=2.0)
    ax_top.plot([5, 11], [24, 24], color="#DC2626", lw=2.8)
    ax_top.plot([6.5, 9.5], [18, 18], color="#1E293B", lw=2.0)
    ax_top.text(4.5, 21, "24V", fontsize=8.5, fontweight="bold", color="#991B1B", ha="center", va="center")

    bx = [24, 44, 66, 86]
    ax_top.add_patch(patches.Rectangle((16, 4), 36, 34, facecolor="#EFF6FF", edgecolor="#2563EB", ls="--", lw=1.2, alpha=0.55))
    ax_top.text(34, 39.2, "PROTECTED SECTION (M1, M2, M3)", fontsize=7.6, fontweight="bold", color="#1D4ED8", ha="center")
    for k, x in enumerate(bx):
        ax_top.plot([x, x], [6, 36], color="#334155", lw=1.8)
        # Top trimmer r_{2k+1} & bottom trimmer r_{2k+2}
        ax_top.add_patch(patches.Rectangle((x - 3.5, 24.5), 7, 8.5, facecolor="#FEF3C7", edgecolor="#B45309", lw=1.4, zorder=4))
        ax_top.text(x, 28.7, f"r{2*k+1}", fontsize=8.2, fontweight="bold", color="#78350F", ha="center", va="center", zorder=5)
        ax_top.add_patch(patches.Rectangle((x - 3.5, 9.0), 7, 8.5, facecolor="#FEF3C7", edgecolor="#B45309", lw=1.4, zorder=4))
        ax_top.text(x, 13.2, f"r{2*k+2}", fontsize=8.2, fontweight="bold", color="#78350F", ha="center", va="center", zorder=5)
        ax_top.scatter([x], [21.0], color="#0F172A", s=30, zorder=6)
        ax_top.text(x - 4.8, 21.0, f"N{k+1}", fontsize=8.0, fontweight="bold", color="#0F172A", ha="right", va="center")
    # Bridges
    for x1, x2, lbl in [(24, 44, "Rb12"), (44, 66, "Rb23"), (66, 86, "Rb34")]:
        ax_top.plot([x1, x2], [21, 21], color="#475569", lw=1.6, zorder=3)
        mx = (x1 + x2) / 2
        ax_top.add_patch(patches.Rectangle((mx - 4.2, 19.0), 8.4, 4.0, facecolor="#E2E8F0", edgecolor="#475569", lw=1.1, zorder=4))
        ax_top.text(mx, 21.0, lbl, fontsize=7.0, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
    # Long bridge N1-N3 arc
    ax_top.plot([24, 24, 66, 66], [21, 3.0, 3.0, 21], color="#64748B", lw=1.2, ls=":", zorder=2)
    ax_top.text(45, 2.0, "Rb13 (cross-rail)", fontsize=6.8, color="#475569", ha="center")

    # Bottom 2x3 grid: 6 Analog Dial Meters!
    order = ["M1", "M2", "M3", "M4", "M5", "M6"]
    for idx_m, mid in enumerate(order):
        r_row = idx_m // 3
        c_col = idx_m % 3
        left = 0.06 + c_col * 0.31
        bot = 0.29 if r_row == 0 else 0.03
        ax_g = fig.add_axes([left, bot, 0.26, 0.23])
        _draw_analog_gauge(ax_g, meters[mid], targets[mid], tol, mid, is_protected=(mid in scene["protected_meters"]))

    return save_figure(fig, out_path)


def verify_cir(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_controls(scene["actuator"], submission)
    if not ok or u is None:
        return make_verdict(s0_valid=False, s1_local_fix=False, s2_preservation=False, s3_visual_fidelity=False,
                            verifier_a_pass=False, verifier_b_pass=False, details={"error": msg})
    rv = eval_coupled_state(scene["actuator"], u)
    meters = _solve_bridge_meters(float(scene["v_dd"]), rv, scene["r_fixed"])
    targets = scene["target_meters"]
    tol = float(scene["tol_pct"])

    prot_ok = [abs(meters[m] - targets[m]) <= tol for m in scene["protected_meters"]]
    rep_ok = [abs(meters[m] - targets[m]) <= tol for m in scene["repair_meters"]]
    s1_local = all(rep_ok)
    s2_preserve = all(prot_ok) and bool(np.all(rv >= 1.5))

    # Verifier B: independent angular gauge-needle containment check (in degrees!)
    vb_ok = True
    for m in scene["protected_meters"] + scene["repair_meters"]:
        ang_val = 180.0 * (1.0 - max(0.0, min(100.0, meters[m])) / 100.0)
        ang_tgt = 180.0 * (1.0 - targets[m] / 100.0)
        if abs(ang_val - ang_tgt) > 180.0 * (tol / 100.0) + 1e-6:
            vb_ok = False

    s3_vis = bool(np.all(rv >= 1.5)) and all(0.0 <= v <= 100.0 for v in meters.values())
    verifier_a = s1_local and s2_preserve
    verifier_b = vb_ok and s3_vis

    return make_verdict(
        s0_valid=True, s1_local_fix=s1_local, s2_preservation=s2_preserve, s3_visual_fidelity=s3_vis,
        verifier_a_pass=verifier_a, verifier_b_pass=verifier_b,
        details={
            "protected_ok_count": sum(prot_ok), "repair_ok_count": sum(rep_ok),
            "max_err_protected": round(max(abs(meters[m] - targets[m]) for m in scene["protected_meters"]), 3),
            "max_err_repair": round(max(abs(meters[m] - targets[m]) for m in scene["repair_meters"]), 3),
        },
    )


def cir_instruction(scene: Dict[str, Any]) -> str:
    descs = {
        "r1": "Branch 1 top trimmer (Protected M1/M3)",
        "r2": "Branch 1 bottom trimmer (Protected M1/M3)",
        "r3": "Branch 2 top trimmer (Protected M2)",
        "r4": "Branch 2 bottom trimmer (Protected M2)",
        "r5": "Branch 3 top trimmer (Repair M4/M6)",
        "r6": "Branch 3 bottom trimmer (Repair M4/M6)",
        "r7": "Branch 4 top trimmer (Repair M5/M6)",
        "r8": "Branch 4 bottom trimmer (Repair M5/M6)",
    }
    tbl = format_coupling_table(scene["actuator"], descs)
    return f"""# TinyLab · Task `{scene['task_id']}` (Coupled Analog Bridge & Dial-Meter Calibration)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing a 4-branch bridged DC circuit and **6 Analog Dial Meters** at initial trimmer settings `u = 0`:
- **Protected Meters (`M1, M2, M3`)**: Needles are initially INSIDE their shaded green acceptance bands (`+/- {scene['tol_pct']}%` full scale). **ALL THREE MUST STAY INSIDE THEIR GREEN BANDS.**
- **Repair Meters (`M4, M5, M6`)**: Needles are initially OUTSIDE their green bands. **ALL THREE MUST BE BROUGHT INSIDE THEIR GREEN BANDS.**
- Readings are displayed ONLY visually via analog gauge needles (no printed digital readouts).

## Coupled Trimmer Controls (Hidden Taper & Ganged Cross-Coupling!)
Adjust 8 normalized trimmer dials `r1..r8` in `[-1.0, 1.0]`. Each trimmer has hidden instance-specific gain around `+/- 6.5 Ohm` AND is both electrically coupled via bridge rails (`Rb12, Rb23, Rb34, Rb13`) and mechanically ganged to neighboring trimmers:

{tbl}

## Closed-Loop Visual Execution
Use `render_preview` (up to **{scene['max_previews']} executions**, returns ONLY the updated analog gauge image) to observe how all 6 needles respond, detect collateral needle drift on `M1..M3`, and converge before calling `submit`.

## Required Submission (`/workspace/candidate.json` then call `submit`)
```json
{{
  "controls": {{"r1": 0.0, "r2": 0.0, "r3": 0.0, "r4": 0.0, "r5": 0.0, "r6": 0.0, "r7": 0.0, "r8": 0.0}}
}}
```
"""
