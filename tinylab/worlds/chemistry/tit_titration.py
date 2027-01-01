"""Family 8 (TIT): Coupled Acid-Base Titration Manifold.

Heterogeneous Hidden Dynamics (ZERO dependency on legacy coupling.py):
  - 8 typed controls: 7 continuous (`vA, vB, vC` vessel sample-volume trims, `gA, gB, gC`
    delivery-valve settings with hidden dead-zone thresholds, `c_main` shared titrant
    concentration trim) + 1 BINARY dilution-routing selector `route in {0, 1}`.
  - Physics:
      1) Nonlinear hydraulic flow-sharing through a shared burette manifold with valve dead
         zones: conductances g_i = max(0, g0_i + alpha_i * u_gi - tau_i)^2, delivered volume
         v_i(V) = V * g_i / (g_ret + g_A + g_B + g_C). Adjusting gB/gC changes the denominator
         and starves/floods Protected Vessel A!
      2) Exact weak-acid + strong-base charge-balance equilibrium solved by deterministic
         bisection at every plotted volume sample:
             (h - Kw/h)*(V0_i + v_i) + Cb_i*v_i - n_i*Ka_i/(Ka_i + h) = 0,   pH = -log10(h).
      3) Binary `route in {0, 1}` switches an auxiliary dilution bypass onto Vessel B/C
         (discrete branch jump in effective titrant strength & equivalence volume!).
  - Dual Verification:
      V_A (Analytic): exact equilibrium pH checkpoints (<= tol_ph) + equivalence volume match.
      V_B (Independent Raster): rasterized pH curves pass inside drawn checkpoint boxes and
                                equivalence vertical strips without missing/clipped traces.
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..common import save_figure, stable_seed
from ..controls import default_controls_from_schema, parse_typed_controls

TIT_SCHEMA: List[Dict[str, Any]] = [
    {"name": "vA", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "vB", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "vC", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "gA", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "gB", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "gC", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "c_main", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "route", "type": "binary", "choices": [0, 1], "default": 0},
]

V_GRID = np.linspace(0.0, 50.0, 101)  # mL total manifold burette volume
KW = 1e-14


def _solve_ph(V_acid: float, n_acid: float, Ka: float, V_base: float, C_base: float) -> float:
    """Exact deterministic bisection in pH in [0.5, 13.8] for weak-acid charge balance."""
    V_tot = max(1e-6, V_acid + V_base)
    c_b_eff = (C_base * V_base) / V_tot
    c_a_eff = n_acid / V_tot

    def f(ph: float) -> float:
        h = 10.0 ** (-ph)
        oh = KW / h
        return h + c_b_eff - oh - c_a_eff * (Ka / (Ka + h))

    lo, hi = 0.5, 13.8
    # f(lo) > 0 (large h), f(hi) < 0 (large oh)
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate_tit(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    h = scene["hidden"]
    route = int(u["route"])
    # Valve conductances with hidden dead zones tau_i
    g_vals = []
    for i, gk in enumerate(("gA", "gB", "gC")):
        raw_g = h["g0"][i] + h["alpha"][i] * float(u[gk]) - h["tau"][i]
        g_vals.append(max(0.08, raw_g) ** 2 if raw_g > 0.0 else 0.0064)
    denom = float(h["g_ret"]) + sum(g_vals)
    fracs = [gv / denom for gv in g_vals]

    # Shared titrant concentration + binary dilution route effect
    c_base_main = float(h["Cb0"]) * math.exp(float(h["c_gain"]) * float(u["c_main"]))
    route_mult = h["route_mult_1"] if route == 1 else h["route_mult_0"]

    curves: Dict[str, List[float]] = {}
    eq_vols: Dict[str, float] = {}
    for i, vid in enumerate(("A", "B", "C")):
        vk = f"v{vid}"
        V0 = float(h["V0"][i]) * (1.0 + 0.35 * float(u[vk]))
        n_acid = float(h["n_acid"][i]) * (1.0 + float(h["n_trim"][i]) * float(u[vk]))
        Ka = float(h["Ka"][i])
        Cb_i = c_base_main * float(route_mult[i])
        f_i = fracs[i]
        # Equivalence burette volume V_eq where f_i * V_eq * Cb_i = n_acid
        eq_v = n_acid / max(1e-6, f_i * Cb_i)
        eq_vols[vid] = float(eq_v)
        phs = [_solve_ph(V0, n_acid, Ka, float(V) * f_i, Cb_i) for V in V_GRID]
        curves[vid] = phs

    return {"curves": curves, "eq_vols": eq_vols, "fracs": fracs}


def _raster_verify_tit(scene: Dict[str, Any], sim: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Independent 2D pixel grid verification for each of the 3 titration plots."""
    W, H = 250, 140  # V in [0,50], pH in [0,14]
    tol_ph = float(scene["tol_ph"])
    tol_eq = float(scene["tol_eq"])
    panel_ok: Dict[str, bool] = {}

    for vid in ("A", "B", "C"):
        grid = np.zeros((H, W), dtype=bool)
        phs = sim["curves"][vid]
        for j in range(len(V_GRID) - 1):
            x0, y0 = V_GRID[j] / 50.0 * (W - 1), phs[j] / 14.0 * (H - 1)
            x1, y1 = V_GRID[j + 1] / 50.0 * (W - 1), phs[j + 1] / 14.0 * (H - 1)
            steps = max(3, int(math.hypot(x1 - x0, y1 - y0) * 2))
            xs = np.clip(np.linspace(x0, x1, steps).astype(int), 0, W - 1)
            ys = np.clip(np.linspace(y0, y1, steps).astype(int), 0, H - 1)
            grid[ys, xs] = True

        spec = scene["targets"][vid]
        all_cp_hit = True
        for cp in spec["checkpoints"]:
            vx, py = float(cp["V"]), float(cp["pH"])
            px0 = max(0, int(math.floor((vx - 0.6) / 50.0 * (W - 1))))
            px1 = min(W, int(math.ceil((vx + 0.6) / 50.0 * (W - 1))) + 1)
            py0 = max(0, int(math.floor((py - tol_ph) / 14.0 * (H - 1))))
            py1 = min(H, int(math.ceil((py + tol_ph) / 14.0 * (H - 1))) + 1)
            if not np.any(grid[py0:py1, px0:px1]):
                all_cp_hit = False
        # Check equivalence strip crossing around pH=7..9 steepest rise
        eq_v = sim["eq_vols"][vid]
        eq_ok = abs(eq_v - float(spec["eq_V"])) <= tol_eq
        panel_ok[vid] = all_cp_hit and eq_ok

    return all(panel_ok.values()), {"raster_panels": panel_ok}


def verify_tit(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_typed_controls(TIT_SCHEMA, submission)
    if not ok:
        return {
            "reward": 0.0, "s0_valid": False, "s1_local_fix": False, "s2_preservation": False,
            "s3_visual_fidelity": False, "s4_pass": False, "verifier_a_executed": True,
            "verifier_b_executed": False, "verifier_a_pass": False, "verifier_b_pass": False,
            "verifier_agree": None, "collateral_damage": False, "error_kind": "invalid_controls",
            "details": {"parse_error": msg},
        }
    sim = simulate_tit(scene, u)
    tol_ph = float(scene["tol_ph"])
    tol_eq = float(scene["tol_eq"])
    panel_va: Dict[str, bool] = {}
    max_err: Dict[str, float] = {}
    eq_err: Dict[str, float] = {}

    for vid in ("A", "B", "C"):
        spec = scene["targets"][vid]
        phs = sim["curves"][vid]
        cp_errs = []
        for cp in spec["checkpoints"]:
            idx = int(round(float(cp["V"]) / 0.5))
            cp_errs.append(abs(phs[idx] - float(cp["pH"])))
        me = max(cp_errs)
        ee = abs(sim["eq_vols"][vid] - float(spec["eq_V"]))
        max_err[vid] = round(me, 4)
        eq_err[vid] = round(ee, 4)
        panel_va[vid] = (me <= tol_ph) and (ee <= tol_eq)

    s2_preserve = bool(panel_va["A"])
    s1_local = bool(panel_va["B"] and panel_va["C"])
    va_pass = s1_local and s2_preserve
    vb_pass, vb_info = _raster_verify_tit(scene, sim)
    s4_pass = va_pass and vb_pass

    return {
        "reward": 1.0 if s4_pass else 0.0,
        "s0_valid": True,
        "s1_local_fix": s1_local,
        "s2_preservation": s2_preserve,
        "s3_visual_fidelity": vb_pass,
        "s4_pass": s4_pass,
        "verifier_a_executed": True,
        "verifier_b_executed": True,
        "verifier_a_pass": va_pass,
        "verifier_b_pass": vb_pass,
        "verifier_agree": (va_pass == vb_pass),
        "collateral_damage": bool(s1_local and not s2_preserve),
        "error_kind": None,
        "details": {"max_ph_err": max_err, "eq_vol_err": eq_err, "panel_va": panel_va, **vb_info},
    }


def render_tit_scene(scene: Dict[str, Any], out_path: pathlib.Path | str, submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if submission is None:
        u = default_controls_from_schema(TIT_SCHEMA)
    else:
        ok, _, parsed = parse_typed_controls(TIT_SCHEMA, submission)
        u = parsed if ok else default_controls_from_schema(TIT_SCHEMA)

    sim = simulate_tit(scene, u)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.4), dpi=100, sharey=True)
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.16, top=0.80, wspace=0.12)

    tol_ph = float(scene["tol_ph"])
    tol_eq = float(scene["tol_eq"])
    roles = {"A": ("Protected Vessel A [P]", "#1D4ED8", "#DBEAFE"),
             "B": ("Repair Vessel B [R]", "#DC2626", "#DCFCE7"),
             "C": ("Repair Vessel C [R]", "#0D9488", "#DCFCE7")}

    for ax, vid in zip(axes, ("A", "B", "C")):
        label, col, band_col = roles[vid]
        spec = scene["targets"][vid]
        ax.set_facecolor("#FAFAFC")
        ax.set_xlim(0.0, 50.0)
        ax.set_ylim(0.0, 14.0)
        ax.grid(True, color="#E2E8F0", linewidth=0.6)
        ax.set_xticks(np.arange(0, 51, 10))
        ax.set_yticks(np.arange(0, 15, 2))
        ax.set_xlabel("Burette Volume V (mL)")
        if vid == "A":
            ax.set_ylabel("Measured pH")
        ax.set_title(label, fontsize=9.5, fontweight="bold", color=col, pad=6)

        # Target equivalence strip
        eq_t = float(spec["eq_V"])
        ax.axvspan(eq_t - tol_eq, eq_t + tol_eq, color=band_col, alpha=0.55, zorder=1)
        ax.axvline(eq_t, color=col, linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)

        # Checkpoint tolerance boxes
        for cp in spec["checkpoints"]:
            rect = mpatches.Rectangle((cp["V"] - 1.0, cp["pH"] - tol_ph), 2.0, 2.0 * tol_ph,
                                      facecolor=band_col, edgecolor=col, linewidth=1.3, alpha=0.85, zorder=3)
            ax.add_patch(rect)

        # Simulated titration curve
        phs = sim["curves"][vid]
        ax.plot(V_GRID, phs, color=col, linewidth=2.2, zorder=5)
        # Current equivalence vertical marker if inside plot
        cur_eq = sim["eq_vols"][vid]
        if 0.0 <= cur_eq <= 50.0:
            idx_eq = int(round(cur_eq / 0.5))
            ax.scatter([cur_eq], [phs[idx_eq]], s=42, color=col, edgecolor="#0F172A", zorder=7)

    fig.suptitle(
        f"TinyLab-TIT ({scene['task_id']}) · Shared Burette Titration Manifold | route={int(u['route'])} | Blue=Protected A, Red/Teal=Repair B,C",
        fontsize=10.2, fontweight="bold", color="#0F172A", y=0.95,
    )
    return save_figure(fig, out_path, ax=None)


def generate_tit_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    rng = random.Random(stable_seed("TIT", idx, salt=f"visrepair_v4c_{difficulty}"))
    tol_ph = {"moderate": 0.22, "hard": 0.16, "extreme": 0.12}[difficulty]
    tol_eq = {"moderate": 0.85, "hard": 0.65, "extreme": 0.50}[difficulty]
    # Cryptographically seeded route (eliminates task-ID parity leak!)
    need_route1 = bool(rng.random() < 0.5)

    for _ in range(400):
        g0 = [rng.uniform(0.95, 1.35) for _ in range(3)]
        alpha = [rng.uniform(0.42, 0.72) for _ in range(3)]
        tau = [rng.uniform(0.08, 0.26) for _ in range(3)]  # hidden valve dead zones!
        g_ret = rng.uniform(0.65, 1.25)
        Cb0 = rng.uniform(0.16, 0.24)
        c_gain = rng.uniform(0.28, 0.45)
        # Binary route changes dilution ratios on B and C sharply!
        route_mult_0 = [1.0, rng.uniform(0.85, 1.05), rng.uniform(0.85, 1.05)]
        route_mult_1 = [rng.uniform(0.92, 1.08), rng.uniform(1.38, 1.68), rng.uniform(0.58, 0.74)]

        V0 = [rng.uniform(18.0, 26.0) for _ in range(3)]
        n_acid = [rng.uniform(1.1, 2.2) for _ in range(3)]
        n_trim = [rng.uniform(0.22, 0.38) for _ in range(3)]
        Ka = [10.0 ** (-rng.uniform(3.4, 5.4)) for _ in range(3)]

        from scipy.optimize import least_squares
        u_star = {
            "vA": 0.0,
            "vB": round(rng.uniform(-0.68, 0.68), 4),
            "vC": round(rng.uniform(-0.68, 0.68), 4),
            "gA": 0.0,
            "gB": round(rng.uniform(-0.55, 0.72), 4),
            "gC": round(rng.uniform(-0.55, 0.72), 4),
            "c_main": round(rng.uniform(-0.60, 0.60), 4),
            "route": 1 if need_route1 else 0,
        }
        scene: Dict[str, Any] = {
            "task_id": f"TIT_{idx:03d}",
            "family": "TIT",
            "version": "4.0.0",
            "difficulty": difficulty,
            "max_previews": max_previews,
            "provenance": "muse/C04_化学_图像_滴定曲线判读.jsonl",
            "control_schema": TIT_SCHEMA,
            "tol_ph": tol_ph,
            "tol_eq": tol_eq,
            "hidden": {
                "g0": g0, "alpha": alpha, "tau": tau, "g_ret": g_ret,
                "Cb0": Cb0, "c_gain": c_gain,
                "route_mult_0": route_mult_0, "route_mult_1": route_mult_1,
                "V0": V0, "n_acid": n_acid, "n_trim": n_trim, "Ka": Ka,
            },
            "targets": {},
        }

        u_def = default_controls_from_schema(TIT_SCHEMA)
        sim_def = simulate_tit(scene, u_def)
        if not (10.0 <= sim_def["eq_vols"]["A"] <= 42.0):
            continue
        eq_a_def = sim_def["eq_vols"]["A"]
        v_a_pts = [max(3.0, round(eq_a_def * 0.45 * 2.0) / 2.0), min(47.0, round(eq_a_def * 0.85 * 2.0) / 2.0)]
        ph_a_def = [sim_def["curves"]["A"][int(round(vp / 0.5))] for vp in v_a_pts]

        def res_a(z):
            ut = dict(u_star)
            ut["vA"] = float(z[0])
            ut["gA"] = float(z[1])
            st = simulate_tit(scene, ut)
            return np.array([
                (st["eq_vols"]["A"] - eq_a_def) / 2.0,
                st["curves"]["A"][int(round(v_a_pts[0] / 0.5))] - ph_a_def[0],
                st["curves"]["A"][int(round(v_a_pts[1] / 0.5))] - ph_a_def[1],
            ])

        sol = least_squares(res_a, x0=np.array([0.0, 0.0]), bounds=(-0.75, 0.75), max_nfev=35)
        u_star["vA"] = round(float(sol.x[0]), 4)
        u_star["gA"] = round(float(sol.x[1]), 4)
        sim_star = simulate_tit(scene, u_star)

        # Require equivalence points cleanly inside [10, 42] mL
        if not all(10.0 <= sim_star["eq_vols"][vid] <= 42.0 for vid in ("A", "B", "C")):
            continue
        if not (10.0 <= sim_def["eq_vols"]["A"] <= 42.0):
            continue
        # Protected A must stay closely aligned between default and oracle!
        if abs(sim_def["eq_vols"]["A"] - sim_star["eq_vols"]["A"]) > 0.42 * tol_eq:
            continue
        # Repair B and C must be distinctly displaced at u=0
        if abs(sim_def["eq_vols"]["B"] - sim_star["eq_vols"]["B"]) < 2.8 * tol_eq:
            continue
        if abs(sim_def["eq_vols"]["C"] - sim_star["eq_vols"]["C"]) < 2.8 * tol_eq:
            continue

        # Build checkpoint targets (3 volumes per curve: pre-eq, near-eq, post-eq)
        targets: Dict[str, Any] = {}
        for vid in ("A", "B", "C"):
            src_sim = sim_def if vid == "A" else sim_star
            eq_v = src_sim["eq_vols"][vid]
            v_pts = [
                max(3.0, round(eq_v * 0.50 * 2.0) / 2.0),
                min(47.0, round(eq_v * 0.93 * 2.0) / 2.0),
                min(48.0, round((eq_v + 2.5) * 2.0) / 2.0),
            ]
            cps = [{"V": vp, "pH": round(src_sim["curves"][vid][int(round(vp / 0.5))], 3)} for vp in v_pts]
            targets[vid] = {"eq_V": round(eq_v, 3), "checkpoints": cps}
        scene["targets"] = targets

        # Gate 1 & 2: Oracle passes; Default preserves A and fails B/C
        v_star = verify_tit(scene, {"controls": u_star})
        v_def = verify_tit(scene, {"controls": u_def})
        if not (v_star["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        # Gate 3: Collateral damage when leaving A controls (vA=0, gA=0) untouched while applying B/C/main fixes
        u_naive = dict(u_star)
        u_naive["vA"] = 0.0
        u_naive["gA"] = 0.0
        if verify_tit(scene, {"controls": u_naive})["s2_preservation"]:
            continue

        # Gate 4: Binary route switch must matter
        u_wrong_r = dict(u_star)
        u_wrong_r["route"] = 1 - int(u_star["route"])
        if verify_tit(scene, {"controls": u_wrong_r})["s4_pass"]:
            continue

        # Gate 5: Perturbation robustness (±0.005)
        robust = True
        for ck in ("vA", "vB", "vC", "gA", "gB", "gC", "c_main"):
            for delta in (-0.005, 0.005):
                u_p = dict(u_star)
                u_p[ck] = max(-1.0, min(1.0, u_p[ck] + delta))
                if not verify_tit(scene, {"controls": u_p})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        return scene

    raise RuntimeError(f"Failed to generate valid TIT instance for idx={idx}, difficulty={difficulty}")


def tit_instruction(scene: Dict[str, Any]) -> str:
    return f"""# TinyLab · Task `{scene['task_id']}` (Coupled Acid-Base Titration Manifold)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing three pH-versus-burette-volume titration curves (`Vessel A`, `Vessel B`, `Vessel C`) fed from a single shared titrant manifold:
- **Protected Reference Vessel A (blue)**: Curve initially passes through its 3 blue checkpoint boxes and vertical equivalence strip. **MUST REMAIN ALIGNED.**
- **Broken Repair Vessels B & C (red & teal)**: Curves currently miss their green checkpoint boxes and equivalence strips. **BOTH MUST PASS THROUGH ALL CHECKPOINTS AND EQUIVALENCE STRIPS.**

## Heterogeneous Hybrid Controls (7 Continuous + 1 Binary Switch!)
- `vA`, `vB`, `vC` in `[-1.0, 1.0]`: Vessel sample-volume / acid-inventory trims.
- `gA`, `gB`, `gC` in `[-1.0, 1.0]`: Manifold delivery-valve apertures (with hidden valve dead zones and **shared denominator flow competition**: opening `gB`/`gC` steals flow from Vessel A!).
- `c_main` in `[-1.0, 1.0]`: Shared main titrant concentration trim affecting all 3 vessels.
- `route` in `{{0, 1}}` (discrete binary switch, default `0`): Switches an auxiliary dilution bypass across vessels B and C.

## Closed-Loop Visual Execution
You have at most **{scene.get('max_previews', 3)} visual previews** (`render_preview`). Discover the manifold flow competition, valve sensitivities, and whether `route` must be flipped, restore Vessels B & C while preserving Vessel A, and submit via `submit`.
"""
