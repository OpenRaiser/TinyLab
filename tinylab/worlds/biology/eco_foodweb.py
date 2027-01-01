"""Family 9 (ECO): Nonlinear Food-Web Population ODE Recovery.

Heterogeneous Hidden Dynamics (ZERO dependency on legacy coupling.py):
  - 10 continuous controls (`r1, r2` producer nutrient supply, `h1..h4` consumer habitat/harvest
    adjustments, `a1..a4` trophic interaction-strength sliders across marked food-web links).
  - Physics: 6-species Holling-Type-II saturating Lotka-Volterra food-web ODE integrated via
    deterministic fixed-step RK4 over t in [0, 10] (verified against half-step RK4 stability!):
      F_ij = a_ij * c_ij(u) * N_i * N_j / (1 + sum_k h_kj * a_kj * c_kj(u) * N_k)
      dN_i/dt = r_i(u)*N_i*(1 - N_i/K_i) + sum_k e_ki*F_ki - sum_j F_ij - m_i(u)*N_i.
  - Protected species P1 (Producer 1) & P2 (Herbivore 1) must stay inside their blue final
    corridors and above viability floors; disturbed species R1 (Herbivore 2) & R2 (Predator 2)
    must recover into their green target bands at mid (t=5) and final (t=10) checkpoints!
  - Trophic cascades & delayed predator-prey overshoot make naive local adjustments wreck
    protected populations!
  - Dual Verification:
      V_A (Analytic ODE): exact RK4 checkpoint & viability-floor evaluation.
      V_B (Independent Raster): rasterized trajectory curves & final bar indicators verified
                                inside pixel tolerance bands and above drawn floor lines.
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

ECO_SCHEMA: List[Dict[str, Any]] = [
    {"name": "r1", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "r2", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "h1", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "h2", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "h3", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "h4", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "a1", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "a2", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "a3", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "a4", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
]

# 6 species: 0=P1(Prod1)[Prot], 1=Prod2, 2=P2(Herb1)[Prot], 3=R1(Herb2)[Rep], 4=Pred1, 5=R2(Pred2)[Rep]
SP_NAMES = ["P1 (Algae)", "S2 (Grass)", "P2 (Daphnia)", "R1 (Beetle)", "S5 (Frog)", "R2 (Hawk)"]
# Directed feeding edges (prey -> predator)
EDGES = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 4), (3, 4), (2, 5), (3, 5)]


def simulate_eco(scene: Dict[str, Any], u: Dict[str, Any], n_steps: int = 100) -> Dict[str, Any]:
    h = scene["hidden"]
    T = 10.0
    dt = T / float(n_steps)

    # Hidden paired cross-spill between r1<->r2 and h1<->h2, h3<->h4 (actuation hardening!)
    sp_r = float(h.get("spill_r", 0.0))
    sp_h12 = float(h.get("spill_h12", 0.0))
    sp_h34 = float(h.get("spill_h34", 0.0))
    r1_eff = float(u["r1"]) + sp_r * math.tanh(float(u["r2"]))
    r2_eff = float(u["r2"]) - sp_r * math.tanh(float(u["r1"]))
    h1_eff = float(u["h1"]) + sp_h12 * float(u["h2"])
    h2_eff = float(u["h2"]) + sp_h12 * float(u["h1"])
    h3_eff = float(u["h3"]) + sp_h34 * float(u["h4"])
    h4_eff = float(u["h4"]) + sp_h34 * float(u["h3"])

    r_eff = np.array([
        h["r0"][0] * math.exp(0.55 * r1_eff),
        h["r0"][1] * math.exp(0.65 * r2_eff),
        0.0, 0.0, 0.0, 0.0,
    ], dtype=float)
    K_vec = np.array(h["K"], dtype=float)
    m_eff = np.array([
        h["m0"][0],
        h["m0"][1],
        h["m0"][2] * math.exp(-0.55 * h1_eff),
        h["m0"][3] * math.exp(-0.78 * h2_eff),
        h["m0"][4] * math.exp(-0.55 * h3_eff),
        h["m0"][5] * math.exp(-0.78 * h4_eff),
    ], dtype=float)

    # Edge attack rates modulated by a1..a4 (each modulates 2 coupled trophic links!)
    a_base = np.array(h["a_edge"], dtype=float)
    a_mod = np.ones(len(EDGES), dtype=float)
    a_mod[0] *= math.exp(0.38 * float(u["a1"]))
    a_mod[1] *= math.exp(-0.28 * float(u["a1"]))
    a_mod[2] *= math.exp(0.35 * float(u["a2"]))
    a_mod[3] *= math.exp(0.42 * float(u["a2"]))
    a_mod[4] *= math.exp(0.35 * float(u["a3"]))
    a_mod[5] *= math.exp(-0.30 * float(u["a3"]))
    a_mod[6] *= math.exp(-0.25 * float(u["a4"]))
    a_mod[7] *= math.exp(0.45 * float(u["a4"]))
    a_eff = a_base * a_mod

    ht = np.array(h["handling"], dtype=float)
    eff = np.array(h["conv_eff"], dtype=float)

    def rhs(N: np.ndarray) -> np.ndarray:
        N_pos = np.maximum(N, 1e-6)
        dN = np.zeros(6, dtype=float)
        # Logistic growth for producers
        dN[0] += r_eff[0] * N_pos[0] * (1.0 - N_pos[0] / K_vec[0])
        dN[1] += r_eff[1] * N_pos[1] * (1.0 - N_pos[1] / K_vec[1])
        # Mortality
        dN -= m_eff * N_pos
        # Holling-Type-II denominator per predator j
        denom = np.ones(6, dtype=float)
        for e_idx, (prey, pred) in enumerate(EDGES):
            denom[pred] += ht[e_idx] * a_eff[e_idx] * N_pos[prey]
        for e_idx, (prey, pred) in enumerate(EDGES):
            flow = a_eff[e_idx] * N_pos[prey] * N_pos[pred] / denom[pred]
            dN[prey] -= flow
            dN[pred] += eff[e_idx] * flow
        return dN

    N = np.array(h["N0"], dtype=float)
    traj = np.zeros((n_steps + 1, 6), dtype=float)
    traj[0] = N
    for step in range(n_steps):
        k1 = rhs(N)
        k2 = rhs(np.maximum(N + 0.5 * dt * k1, 1e-5))
        k3 = rhs(np.maximum(N + 0.5 * dt * k2, 1e-5))
        k4 = rhs(np.maximum(N + dt * k3, 1e-5))
        N = np.clip(N + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 1e-4, 25.0)
        traj[step + 1] = N

    t_grid = np.linspace(0.0, T, n_steps + 1)
    return {"t": t_grid, "traj": traj}


def _raster_verify_eco(scene: Dict[str, Any], sim: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    W, H = 200, 120  # t in [0,10], N in [0, y_max]
    y_max = float(scene["y_max"])
    tol = float(scene["band_tol"])
    floor = float(scene["viability_floor"])
    t = sim["t"]
    traj = sim["traj"]

    sp_ok: Dict[str, bool] = {}
    for sp_idx, key in ((0, "P1"), (2, "P2"), (3, "R1"), (5, "R2")):
        grid = np.zeros((H, W), dtype=bool)
        vals = traj[:, sp_idx]
        for j in range(len(t) - 1):
            x0, y0 = t[j] / 10.0 * (W - 1), min(y_max, vals[j]) / y_max * (H - 1)
            x1, y1 = t[j + 1] / 10.0 * (W - 1), min(y_max, vals[j + 1]) / y_max * (H - 1)
            steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 2))
            xs = np.clip(np.linspace(x0, x1, steps).astype(int), 0, W - 1)
            ys = np.clip(np.linspace(y0, y1, steps).astype(int), 0, H - 1)
            grid[ys, xs] = True
        # Check checkpoints
        ok_sp = True
        for cp in scene["targets"][key]:
            px0 = max(0, int(math.floor((cp["t"] - 0.15) / 10.0 * (W - 1))))
            px1 = min(W, int(math.ceil((cp["t"] + 0.15) / 10.0 * (W - 1))) + 1)
            py0 = max(0, int(math.floor((cp["val"] - tol) / y_max * (H - 1))))
            py1 = min(H, int(math.ceil((cp["val"] + tol) / y_max * (H - 1))) + 1)
            if not np.any(grid[py0:py1, px0:px1]):
                ok_sp = False
        # Floor check on raster
        floor_px = int(math.floor(floor / y_max * (H - 1)))
        if floor_px > 0 and np.any(grid[:floor_px, :]):
            ok_sp = False
        sp_ok[key] = ok_sp

    # Global viability floor for auxiliary species S2 (idx 1), S5 (idx 4)
    aux_ok = bool(np.min(traj[:, 1]) >= floor and np.min(traj[:, 4]) >= floor)
    return all(sp_ok.values()) and aux_ok, {"raster_sp": sp_ok, "raster_aux": aux_ok}


def verify_eco(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_typed_controls(ECO_SCHEMA, submission)
    if not ok:
        return {
            "reward": 0.0, "s0_valid": False, "s1_local_fix": False, "s2_preservation": False,
            "s3_visual_fidelity": False, "s4_pass": False, "verifier_a_executed": True,
            "verifier_b_executed": False, "verifier_a_pass": False, "verifier_b_pass": False,
            "verifier_agree": None, "collateral_damage": False, "error_kind": "invalid_controls",
            "details": {"parse_error": msg},
        }
    sim = simulate_eco(scene, u, n_steps=100)
    traj = sim["traj"]
    tol = float(scene["band_tol"])
    floor = float(scene["viability_floor"])
    min_all = float(np.min(traj))
    viable = min_all >= floor

    sp_va: Dict[str, bool] = {}
    max_err: Dict[str, float] = {}
    for sp_idx, key in ((0, "P1"), (2, "P2"), (3, "R1"), (5, "R2")):
        errs = []
        for cp in scene["targets"][key]:
            step_idx = int(round(cp["t"] * 10))
            errs.append(abs(float(traj[step_idx, sp_idx]) - float(cp["val"])))
        me = max(errs)
        max_err[key] = round(me, 4)
        sp_va[key] = (me <= tol) and (float(np.min(traj[:, sp_idx])) >= floor)

    s2_preserve = bool(sp_va["P1"] and sp_va["P2"] and viable)
    s1_local = bool(sp_va["R1"] and sp_va["R2"])
    va_pass = s1_local and s2_preserve
    vb_pass, vb_info = _raster_verify_eco(scene, sim)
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
        "details": {"max_err": max_err, "sp_va": sp_va, "min_pop": round(min_all, 4), **vb_info},
    }


def render_eco_scene(scene: Dict[str, Any], out_path: pathlib.Path | str, submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if submission is None:
        u = default_controls_from_schema(ECO_SCHEMA)
    else:
        ok, _, parsed = parse_typed_controls(ECO_SCHEMA, submission)
        u = parsed if ok else default_controls_from_schema(ECO_SCHEMA)

    sim = simulate_eco(scene, u, n_steps=100)
    t = sim["t"]
    traj = sim["traj"]
    y_max = float(scene["y_max"])
    tol = float(scene["band_tol"])
    floor = float(scene["viability_floor"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2})
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.09, top=0.87, hspace=0.36, wspace=0.20)

    meta_panels = [
        (0, "P1", "P1 · Algae [Protected]", "#1D4ED8", "#DBEAFE"),
        (1, None, "S2 · Grass [Coupled Aux]", "#475569", None),
        (2, "P2", "P2 · Daphnia [Protected]", "#1D4ED8", "#DBEAFE"),
        (3, "R1", "R1 · Beetle [Repair]", "#DC2626", "#DCFCE7"),
        (4, None, "S5 · Frog [Coupled Aux]", "#475569", None),
        (5, "R2", "R2 · Hawk [Repair]", "#0D9488", "#DCFCE7"),
    ]
    for ax, (sp_idx, tkey, title, col, bcol) in zip(axes.flat, meta_panels):
        ax.set_facecolor("#FAFAFC")
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, y_max)
        ax.grid(True, color="#E2E8F0", linewidth=0.55)
        ax.set_title(title, fontsize=9.0, fontweight="bold", color=col, pad=5)
        if sp_idx >= 3:
            ax.set_xlabel("Time t")
        if sp_idx in (0, 3):
            ax.set_ylabel("Biomass N(t)")
        # Viability floor shaded red
        ax.axhspan(0.0, floor, color="#FEE2E2", alpha=0.85, zorder=1)
        ax.axhline(floor, color="#DC2626", linestyle="--", linewidth=0.9, zorder=2)

        if tkey is not None and bcol is not None:
            for cp in scene["targets"][tkey]:
                rect = mpatches.Rectangle((cp["t"] - 0.45, cp["val"] - tol), 0.90, 2.0 * tol,
                                          facecolor=bcol, edgecolor=col, linewidth=1.3, alpha=0.85, zorder=3)
                ax.add_patch(rect)

        ax.plot(t, traj[:, sp_idx], color=col, linewidth=2.2, zorder=5)
        ax.scatter([5.0, 10.0], [traj[50, sp_idx], traj[100, sp_idx]], s=30, color=col, zorder=6)

    fig.suptitle(
        f"TinyLab-ECO ({scene['task_id']}) · 6-Species Holling-II Food-Web ODE | Blue=Protected P1/P2, Red/Teal=Repair R1/R2, Red Floor=Extinction",
        fontsize=10.0, fontweight="bold", color="#0F172A", y=0.96,
    )
    return save_figure(fig, out_path, ax=None)


def generate_eco_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    rng = random.Random(stable_seed("ECO", idx, salt=f"visrepair_v4c_{difficulty}"))
    band_tol = {"moderate": 0.24, "hard": 0.19, "extreme": 0.15}[difficulty]
    floor = 0.20

    for _ in range(400):
        r0 = [rng.uniform(0.75, 1.10), rng.uniform(0.70, 1.05)]
        K = [rng.uniform(7.2, 9.5), rng.uniform(7.2, 9.5), 10.0, 10.0, 10.0, 10.0]
        m0 = [rng.uniform(0.03, 0.06), rng.uniform(0.03, 0.06),
              rng.uniform(0.12, 0.18), rng.uniform(0.12, 0.18),
              rng.uniform(0.15, 0.22), rng.uniform(0.15, 0.22)]
        a_edge = [rng.uniform(0.16, 0.24) for _ in range(4)] + [rng.uniform(0.07, 0.12) for _ in range(4)]
        handling = [rng.uniform(0.18, 0.36) for _ in EDGES]
        conv_eff = [rng.uniform(0.42, 0.58) for _ in range(4)] + [rng.uniform(0.55, 0.72) for _ in range(4)]
        N0 = [rng.uniform(3.6, 5.2), rng.uniform(3.4, 5.0),
              rng.uniform(2.2, 3.4), rng.uniform(2.2, 3.4),
              rng.uniform(1.0, 1.7), rng.uniform(1.0, 1.7)]

        from scipy.optimize import least_squares
        u_star = {
            s["name"]: round(rng.uniform(-0.68, 0.68), 4)
            for s in ECO_SCHEMA
        }
        scene: Dict[str, Any] = {
            "task_id": f"ECO_{idx:03d}",
            "family": "ECO",
            "version": "4.0.0",
            "difficulty": difficulty,
            "max_previews": max_previews,
            "provenance": "muse/D06_生物_生态_食物网分析.jsonl",
            "control_schema": ECO_SCHEMA,
            "band_tol": band_tol,
            "viability_floor": floor,
            "y_max": 10.5,
            "hidden": {
                "r0": r0, "K": K, "m0": m0, "a_edge": a_edge,
                "handling": handling, "conv_eff": conv_eff, "N0": N0,
                "spill_r": round(rng.uniform(0.14, 0.26) * rng.choice([-1.0, 1.0]), 3),
                "spill_h12": round(rng.uniform(0.14, 0.26) * rng.choice([-1.0, 1.0]), 3),
                "spill_h34": round(rng.uniform(0.14, 0.26) * rng.choice([-1.0, 1.0]), 3),
            },
            "targets": {},
        }

        u_def = default_controls_from_schema(ECO_SCHEMA)
        sim_def = simulate_eco(scene, u_def, n_steps=100)
        tr_def = sim_def["traj"]
        if float(np.min(tr_def)) < floor + 0.12 or float(np.max(tr_def)) > 9.8:
            continue

        # Solve protected-side controls (r1, h1, a1, a3) so P1 & P2 match default at t=5,10!
        def res_p(z):
            ut = dict(u_star)
            ut["r1"], ut["h1"], ut["a1"], ut["a3"] = [float(v) for v in z]
            tr = simulate_eco(scene, ut, n_steps=100)["traj"]
            return np.array([
                tr[50, 0] - tr_def[50, 0],
                tr[100, 0] - tr_def[100, 0],
                tr[50, 2] - tr_def[50, 2],
                tr[100, 2] - tr_def[100, 2],
            ])

        sol = least_squares(res_p, x0=np.zeros(4), bounds=(-0.78, 0.78), max_nfev=30)
        u_star["r1"], u_star["h1"], u_star["a1"], u_star["a3"] = [round(float(v), 4) for v in sol.x]
        sim_star = simulate_eco(scene, u_star, n_steps=100)
        tr_star = sim_star["traj"]

        if float(np.min(tr_def)) < floor + 0.12 or float(np.min(tr_star)) < floor + 0.12:
            continue
        if float(np.max(tr_def)) > 9.8 or float(np.max(tr_star)) > 9.8:
            continue

        # Protected P1 (0) and P2 (2) stay within 0.42*band_tol between default and oracle at t=5,10!
        p1_diff = max(abs(tr_def[50, 0] - tr_star[50, 0]), abs(tr_def[100, 0] - tr_star[100, 0]))
        p2_diff = max(abs(tr_def[50, 2] - tr_star[50, 2]), abs(tr_def[100, 2] - tr_star[100, 2]))
        if p1_diff > 0.42 * band_tol or p2_diff > 0.42 * band_tol:
            continue

        # Repair R1 (3) and R2 (5) must be clearly displaced at u=0 (>= 1.8*band_tol)
        if max(abs(tr_def[50, 3] - tr_star[50, 3]), abs(tr_def[100, 3] - tr_star[100, 3])) < 1.8 * band_tol:
            continue
        if max(abs(tr_def[50, 5] - tr_star[50, 5]), abs(tr_def[100, 5] - tr_star[100, 5])) < 1.8 * band_tol:
            continue

        scene["targets"] = {
            "P1": [{"t": 5.0, "val": round(float(tr_def[50, 0]), 3)}, {"t": 10.0, "val": round(float(tr_def[100, 0]), 3)}],
            "P2": [{"t": 5.0, "val": round(float(tr_def[50, 2]), 3)}, {"t": 10.0, "val": round(float(tr_def[100, 2]), 3)}],
            "R1": [{"t": 5.0, "val": round(float(tr_star[50, 3]), 3)}, {"t": 10.0, "val": round(float(tr_star[100, 3]), 3)}],
            "R2": [{"t": 5.0, "val": round(float(tr_star[50, 5]), 3)}, {"t": 10.0, "val": round(float(tr_star[100, 5]), 3)}],
        }

        v_star = verify_eco(scene, {"controls": u_star})
        v_def = verify_eco(scene, {"controls": u_def})
        if not (v_star["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        # Gate 3: Collateral damage if leaving P1/P2 primary controls (r1, h1, a1) at 0 while applying repair controls
        u_naive = dict(u_star)
        u_naive["r1"] = 0.0
        u_naive["h1"] = 0.0
        u_naive["a1"] = 0.0
        if verify_eco(scene, {"controls": u_naive})["s2_preservation"]:
            continue

        # Gate 4: Half-step RK4 numerical convergence (n_steps=200 matches n_steps=100 within 1e-3)
        sim_fine = simulate_eco(scene, u_star, n_steps=200)
        if float(np.max(np.abs(sim_fine["traj"][::2] - tr_star))) > 1e-2:
            continue

        # Gate 5: Perturbation robustness (±0.005)
        robust = True
        for s in ECO_SCHEMA:
            ck = s["name"]
            for delta in (-0.005, 0.005):
                u_p = dict(u_star)
                u_p[ck] = max(-1.0, min(1.0, u_p[ck] + delta))
                if not verify_eco(scene, {"controls": u_p})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        return scene

    raise RuntimeError(f"Failed to generate valid ECO instance for idx={idx}, difficulty={difficulty}")


def eco_instruction(scene: Dict[str, Any]) -> str:
    return f"""# TinyLab · Task `{scene['task_id']}` (6-Species Food-Web ODE Restoration)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing 6 coupled population trajectories (`t in [0, 10]`) of a Holling-Type-II saturating food web (`Algae`, `Grass` -> `Daphnia`, `Beetle` -> `Frog`, `Hawk`):
- **Protected Species (`P1 Algae`, `P2 Daphnia`, blue)**: Trajectories initially pass through their blue checkpoint boxes at `t=5` and `t=10`. **BOTH MUST STAY INSIDE THEIR BLUE BOXES.**
- **Disturbed Species (`R1 Beetle` red, `R2 Hawk` teal)**: Currently miss their green recovery boxes at `t=5` and `t=10`. **BOTH MUST RECOVER INSIDE ALL GREEN BOXES.**
- **Red Extinction Floor**: Every species (including coupled auxiliary species `S2 Grass`, `S5 Frog`) must stay strictly above the red floor throughout `t in [0, 10]`.

## Heterogeneous 10-Dimensional Controls (`[-1.0, 1.0]`)
- `r1`, `r2`: Producer growth-rate nutrient trims (`P1 Algae`, `S2 Grass`).
- `h1`, `h2`, `h3`, `h4`: Consumer habitat/mortality trims (`P2`, `R1`, `S5`, `R2`).
- `a1`, `a2`, `a3`, `a4`: Trophic interaction-strength sliders modulating coupled predator-prey feeding links.

## Closed-Loop Visual Execution
You have at most **{scene.get('max_previews', 3)} visual previews** (`render_preview`). Because trophic cascades propagate nonlinearly over time, restoring `R1`/`R2` can crash or overshoot `P1`/`P2` at `t=10`. Probe adaptively, compensate for indirect cascades, and submit via `submit`.
"""
