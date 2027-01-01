"""Family 11 (WAV) Transient Mechanical Wave PDE.

Heterogeneous Hidden Dynamics (ZERO dependency on legacy coupling.py):
  - 8 continuous controls (`a1..a4` exciter amplitudes, `d1..d4` excitation phase delays).
    Intentionally matches legacy d=8 to isolate simulator transfer from action dimensionality!
  - Physics: 1D variable-density damped mechanical string PDE solved by explicit stable
    finite-difference scheme (CFL-guaranteed, verified against half-dt convergence!):
        rho(x)*y_tt + eta(x)*y_t = d/dx[T(x)*y_x] + sum_{i=1}^4 A_i(u)*psi_i(x)*f_i(t - tau_i(u))
    with fixed Dirichlet endpoints y(0,t)=y(L,t)=0 and hidden density jump interface (partial
    reflections + phase interference!).
  - Visual Scene: Two synchronized waveform panels at t1=1.2 and t2=2.2.
      - Protected windows: 2 blue windows at t1 (P1, P2) must remain inside tolerance.
      - Repair windows: 3 green windows at t2 (T1, T2, T3) must be restored into tolerance.
      - Red over-displacement bands at |y| > y_clip must be avoided everywhere!
  - Dual Verification:
      V_A (PDE Analytic): exact grid displacement inside windows + over-displacement check.
      V_B (Independent Raster): rasterized waveform strokes pass through target pixel boxes
                                and stay strictly outside red forbidden bands.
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

WAV_SCHEMA: List[Dict[str, Any]] = [
    {"name": f"a{i}", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0}
    for i in range(1, 5)
] + [
    {"name": f"d{i}", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0}
    for i in range(1, 5)
]

NX = 97
X_GRID = np.linspace(0.0, 1.0, NX)
DX = 1.0 / (NX - 1)


def simulate_wav(scene: Dict[str, Any], u: Dict[str, Any], dt: float = 0.004) -> Dict[str, Any]:
    h = scene["hidden"]
    t1 = float(scene["t1"])
    t2 = float(scene["t2"])
    n_steps = int(round(t2 / dt))
    idx_t1 = int(round(t1 / dt))

    # Heterogeneous density rho(x) with hidden material interface at x_iface
    x_if = float(h["x_iface"])
    rho = np.where(X_GRID < x_if, float(h["rho_left"]), float(h["rho_right"]))
    T_tens = np.where(X_GRID < x_if, float(h["T_left"]), float(h["T_right"]))
    eta = np.full(NX, float(h["damping"]), dtype=float)

    # Precompute 4 localized Gaussian exciter profiles psi_i(x)
    psis = []
    amps = []
    delays = []
    freqs = h["freqs"]
    for i in range(4):
        xc = float(h["exc_x"][i])
        w = float(h["exc_w"][i])
        psis.append(np.exp(-0.5 * ((X_GRID - xc) / w) ** 2))
        amps.append(float(h["A0"][i]) + float(h["A_gain"][i]) * float(u[f"a{i+1}"]))
        delays.append(float(h["tau0"][i]) + float(h["tau_gain"][i]) * float(u[f"d{i+1}"]))

    y_prev = np.zeros(NX, dtype=float)
    y_curr = np.zeros(NX, dtype=float)
    y_t1 = None

    # Half-index tension for conservative flux d/dx(T y_x)
    T_half = 0.5 * (T_tens[:-1] + T_tens[1:])
    c_dt2 = dt * dt
    denom = rho + 0.5 * eta * dt
    c1 = 2.0 * rho / denom
    c2 = (rho - 0.5 * eta * dt) / denom
    inv_dx2 = 1.0 / (DX * DX)

    for step in range(1, n_steps + 1):
        t_now = (step - 1) * dt
        # External forcing from 4 delayed tone-bursts
        F = np.zeros(NX, dtype=float)
        for i in range(4):
            dt_rel = t_now - delays[i]
            if dt_rel > 0.0:
                env = math.exp(-0.5 * ((dt_rel - 0.35) / 0.24) ** 2)
                F += amps[i] * env * math.sin(2.0 * math.pi * float(freqs[i]) * dt_rel) * psis[i]

        flux = np.zeros(NX, dtype=float)
        dy_diff = y_curr[1:] - y_curr[:-1]
        flux[1:-1] = (T_half[1:] * dy_diff[1:] - T_half[:-1] * dy_diff[:-1]) * inv_dx2

        y_next = c1 * y_curr - c2 * y_prev + (c_dt2 / denom) * (flux + F)
        y_next[0] = 0.0
        y_next[-1] = 0.0
        y_prev, y_curr = y_curr, y_next
        if step == idx_t1:
            y_t1 = y_curr.copy()

    return {"x": X_GRID, "y_t1": y_t1 if y_t1 is not None else np.zeros(NX), "y_t2": y_curr}


def _raster_verify_wav(scene: Dict[str, Any], sim: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    W, H = 240, 140
    y_lim = float(scene["y_lim"])
    y_clip = float(scene["y_clip"])
    tol = float(scene["win_tol"])
    panel_ok: Dict[str, bool] = {}

    for pname, y_arr in (("t1", sim["y_t1"]), ("t2", sim["y_t2"])):
        grid = np.zeros((H, W), dtype=bool)
        for j in range(NX - 1):
            x0, y0 = X_GRID[j] * (W - 1), (y_arr[j] + y_lim) / (2.0 * y_lim) * (H - 1)
            x1, y1 = X_GRID[j + 1] * (W - 1), (y_arr[j + 1] + y_lim) / (2.0 * y_lim) * (H - 1)
            steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 2))
            xs = np.clip(np.linspace(x0, x1, steps).astype(int), 0, W - 1)
            ys = np.clip(np.linspace(y0, y1, steps).astype(int), 0, H - 1)
            grid[ys, xs] = True

        # Check forbidden over-displacement strips |y| > y_clip
        hi_px = int(math.ceil((y_clip + y_lim) / (2.0 * y_lim) * (H - 1)))
        lo_px = int(math.floor((-y_clip + y_lim) / (2.0 * y_lim) * (H - 1)))
        safe = not (np.any(grid[hi_px:, :]) or np.any(grid[: max(0, lo_px), :]))

        wins_ok = True
        for w in scene["windows"][pname]:
            px0 = max(0, int(math.floor((w["x"] - 0.015) * (W - 1))))
            px1 = min(W, int(math.ceil((w["x"] + 0.015) * (W - 1))) + 1)
            py0 = max(0, int(math.floor((w["y"] - tol + y_lim) / (2.0 * y_lim) * (H - 1))))
            py1 = min(H, int(math.ceil((w["y"] + tol + y_lim) / (2.0 * y_lim) * (H - 1))) + 1)
            if not np.any(grid[py0:py1, px0:px1]):
                wins_ok = False
        panel_ok[pname] = safe and wins_ok

    return all(panel_ok.values()), {"raster_panels": panel_ok}


def verify_wav(scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    ok, msg, u = parse_typed_controls(WAV_SCHEMA, submission)
    if not ok:
        return {
            "reward": 0.0, "s0_valid": False, "s1_local_fix": False, "s2_preservation": False,
            "s3_visual_fidelity": False, "s4_pass": False, "verifier_a_executed": True,
            "verifier_b_executed": False, "verifier_a_pass": False, "verifier_b_pass": False,
            "verifier_agree": None, "collateral_damage": False, "error_kind": "invalid_controls",
            "details": {"parse_error": msg},
        }
    sim = simulate_wav(scene, u, dt=0.004)
    tol = float(scene["win_tol"])
    y_clip = float(scene["y_clip"])
    safe_t1 = float(np.max(np.abs(sim["y_t1"]))) <= y_clip
    safe_t2 = float(np.max(np.abs(sim["y_t2"]))) <= y_clip

    win_errs: Dict[str, float] = {}
    t1_ok = safe_t1
    for w in scene["windows"]["t1"]:
        ix = int(round(w["x"] * (NX - 1)))
        err = abs(float(sim["y_t1"][ix]) - float(w["y"]))
        win_errs[w["id"]] = round(err, 4)
        if err > tol:
            t1_ok = False

    t2_ok = safe_t2
    for w in scene["windows"]["t2"]:
        ix = int(round(w["x"] * (NX - 1)))
        err = abs(float(sim["y_t2"][ix]) - float(w["y"]))
        win_errs[w["id"]] = round(err, 4)
        if err > tol:
            t2_ok = False

    s2_preserve = bool(t1_ok)
    s1_local = bool(t2_ok)
    va_pass = s1_local and s2_preserve
    vb_pass, vb_info = _raster_verify_wav(scene, sim)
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
        "details": {"win_errs": win_errs, "safe_t1": safe_t1, "safe_t2": safe_t2, **vb_info},
    }


def render_wav_scene(scene: Dict[str, Any], out_path: pathlib.Path | str, submission: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if submission is None:
        u = default_controls_from_schema(WAV_SCHEMA)
    else:
        ok, _, parsed = parse_typed_controls(WAV_SCHEMA, submission)
        u = parsed if ok else default_controls_from_schema(WAV_SCHEMA)

    sim = simulate_wav(scene, u, dt=0.004)
    y_lim = float(scene["y_lim"])
    y_clip = float(scene["y_clip"])
    tol = float(scene["win_tol"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 6.0), dpi=100, sharex=True)
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.10, top=0.88, hspace=0.28)

    x_if = float(scene["hidden"]["x_iface"])
    exc_xs = scene["hidden"]["exc_x"]
    configs = [
        (axes[0], "t1", sim["y_t1"], f"Snapshot t1 = {scene['t1']}s (Protected Blue Windows P1, P2)", "#1D4ED8", "#DBEAFE"),
        (axes[1], "t2", sim["y_t2"], f"Snapshot t2 = {scene['t2']}s (Repair Green Windows T1, T2, T3)", "#DC2626", "#DCFCE7"),
    ]
    for ax, pname, y_arr, title, col, bcol in configs:
        ax.set_facecolor("#FAFAFC")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-y_lim, y_lim)
        ax.grid(True, color="#E2E8F0", linewidth=0.6)
        ax.set_ylabel("Displacement y(x)")
        ax.set_title(title, fontsize=9.4, fontweight="bold", color=col, pad=5)

        # Material interface & exciter markers
        ax.axvline(x_if, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
        ax.axhline(0.0, color="#CBD5E1", linewidth=0.8, zorder=1)
        # Over-displacement red bands
        ax.axhspan(y_clip, y_lim, color="#FEE2E2", alpha=0.8, zorder=1)
        ax.axhspan(-y_lim, -y_clip, color="#FEE2E2", alpha=0.8, zorder=1)

        for i, ex in enumerate(exc_xs):
            ax.scatter([ex], [-y_lim + 0.14], marker="^", s=45, color="#475569", zorder=4)
            ax.text(ex, -y_lim + 0.24, f"E{i+1}", ha="center", va="bottom", fontsize=7.2, color="#334155")

        for w in scene["windows"][pname]:
            rect = mpatches.Rectangle((w["x"] - 0.022, w["y"] - tol), 0.044, 2.0 * tol,
                                      facecolor=bcol, edgecolor=col, linewidth=1.4, alpha=0.88, zorder=3)
            ax.add_patch(rect)
            ax.text(w["x"], w["y"] + tol + 0.08, w["id"], ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color=col, zorder=6)

        ax.plot(X_GRID, y_arr, color=col, linewidth=2.2, zorder=5)

    axes[1].set_xlabel("String Position x (normalized)")
    fig.suptitle(
        f"TinyLab-WAV ({scene['task_id']}) · Heterogeneous Damped Wave PDE | Controls: a1..a4 (amp), d1..d4 (delay)",
        fontsize=10.2, fontweight="bold", color="#0F172A", y=0.96,
    )
    return save_figure(fig, out_path, ax=None)


def generate_wav_instance(idx: int, difficulty: str = "hard", max_previews: int = 3) -> Dict[str, Any]:
    rng = random.Random(stable_seed("WAV", idx, salt=f"visrepair_v4b_{difficulty}"))
    win_tol = {"moderate": 0.11, "hard": 0.085, "extreme": 0.065}[difficulty]
    y_lim = 2.4
    y_clip = 2.05

    for _ in range(400):
        x_iface = rng.uniform(0.42, 0.58)
        rho_left = rng.uniform(0.85, 1.15)
        rho_right = rng.uniform(1.35, 2.15) if difficulty != "moderate" else rng.uniform(1.05, 1.35)
        T_left = rng.uniform(0.42, 0.58)
        T_right = rng.uniform(0.32, 0.50)
        damping = rng.uniform(0.35, 0.65)
        exc_x = [0.18, 0.38, 0.62, 0.82]
        exc_w = [rng.uniform(0.055, 0.085) for _ in range(4)]
        freqs = [rng.uniform(1.1, 1.7) for _ in range(4)]
        A0 = [rng.uniform(-55.0, 55.0) for _ in range(4)]
        A_gain = [rng.uniform(75.0, 125.0) for _ in range(4)]
        tau0 = [rng.uniform(0.15, 0.45), rng.uniform(0.20, 0.55), rng.uniform(0.35, 0.75), rng.uniform(0.40, 0.85)]
        tau_gain = [rng.uniform(0.16, 0.28) for _ in range(4)]

        from scipy.optimize import least_squares
        u_star = {s["name"]: round(rng.uniform(-0.68, 0.68), 4) for s in WAV_SCHEMA}
        scene: Dict[str, Any] = {
            "task_id": f"WAV_{idx:03d}",
            "family": "WAV",
            "version": "4.0.0",
            "difficulty": difficulty,
            "max_previews": max_previews,
            "provenance": "muse/B09_物理_机械波_画下一时刻波形.jsonl",
            "control_schema": WAV_SCHEMA,
            "t1": 1.2,
            "t2": 2.2,
            "win_tol": win_tol,
            "y_lim": y_lim,
            "y_clip": y_clip,
            "hidden": {
                "x_iface": x_iface, "rho_left": rho_left, "rho_right": rho_right,
                "T_left": T_left, "T_right": T_right, "damping": damping,
                "exc_x": exc_x, "exc_w": exc_w, "freqs": freqs,
                "A0": A0, "A_gain": A_gain, "tau0": tau0, "tau_gain": tau_gain,
            },
            "windows": {},
        }

        u_def = default_controls_from_schema(WAV_SCHEMA)
        sim_def = simulate_wav(scene, u_def, dt=0.004)
        p_xs = [0.25, 0.45]
        ix0, ix1 = int(round(p_xs[0] * (NX - 1))), int(round(p_xs[1] * (NX - 1)))

        # Solve early exciters (a1, d1, a2, d2) so protected t1 windows match default exactly!
        def res_p(z):
            ut = dict(u_star)
            ut["a1"], ut["d1"], ut["a2"], ut["d2"] = [float(v) for v in z]
            st = simulate_wav(scene, ut, dt=0.004)
            return np.array([
                st["y_t1"][ix0] - sim_def["y_t1"][ix0],
                st["y_t1"][ix1] - sim_def["y_t1"][ix1],
            ])

        sol = least_squares(res_p, x0=np.zeros(4), bounds=(-0.78, 0.78), max_nfev=25)
        u_star["a1"], u_star["d1"], u_star["a2"], u_star["d2"] = [round(float(v), 4) for v in sol.x]
        sim_star = simulate_wav(scene, u_star, dt=0.004)

        if max(float(np.max(np.abs(sim_def["y_t1"]))), float(np.max(np.abs(sim_def["y_t2"]))),
               float(np.max(np.abs(sim_star["y_t1"]))), float(np.max(np.abs(sim_star["y_t2"])))) > y_clip - 0.18:
            continue

        # Protected points at t1: x=0.25, 0.45 must stay closely aligned between default and oracle!
        p_xs = [0.25, 0.45]
        p_ok = True
        for px in p_xs:
            ix = int(round(px * (NX - 1)))
            if abs(sim_def["y_t1"][ix] - sim_star["y_t1"][ix]) > 0.42 * win_tol:
                p_ok = False
        if not p_ok:
            continue

        # Repair points at t2: x=0.30, 0.58, 0.78 must be clearly displaced at u=0!
        r_xs = [0.30, 0.58, 0.78]
        r_ok = True
        for rx in r_xs:
            ix = int(round(rx * (NX - 1)))
            if abs(sim_def["y_t2"][ix] - sim_star["y_t2"][ix]) < 2.2 * win_tol:
                r_ok = False
        if not r_ok:
            continue

        scene["windows"] = {
            "t1": [{"id": f"P{i+1}", "x": px, "y": round(float(sim_def["y_t1"][int(round(px * (NX - 1)))]), 4)}
                   for i, px in enumerate(p_xs)],
            "t2": [{"id": f"T{i+1}", "x": rx, "y": round(float(sim_star["y_t2"][int(round(rx * (NX - 1)))]), 4)}
                   for i, rx in enumerate(r_xs)],
        }

        v_star = verify_wav(scene, {"controls": u_star})
        v_def = verify_wav(scene, {"controls": u_def})
        if not (v_star["s4_pass"] and v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue

        # Gate 3: Collateral damage if leaving early exciters a1,d1,a2,d2 at 0 while applying a3,d3,a4,d4
        u_naive = dict(u_star)
        for k in ("a1", "d1", "a2", "d2"):
            u_naive[k] = 0.0
        if verify_wav(scene, {"controls": u_naive})["s2_preservation"]:
            continue

        # Gate 4: Half-dt PDE convergence (dt=0.002 matches dt=0.004 within 0.015)
        sim_fine = simulate_wav(scene, u_star, dt=0.002)
        if max(float(np.max(np.abs(sim_fine["y_t1"] - sim_star["y_t1"]))),
               float(np.max(np.abs(sim_fine["y_t2"] - sim_star["y_t2"])))) > 0.015:
            continue

        # Gate 5: Perturbation robustness (±0.005)
        robust = True
        for s in WAV_SCHEMA:
            ck = s["name"]
            for delta in (-0.005, 0.005):
                u_p = dict(u_star)
                u_p[ck] = max(-1.0, min(1.0, u_p[ck] + delta))
                if not verify_wav(scene, {"controls": u_p})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        return scene

    raise RuntimeError(f"Failed to generate valid WAV instance for idx={idx}, difficulty={difficulty}")


def wav_instruction(scene: Dict[str, Any]) -> str:
    return f"""# TinyLab · Task `{scene['task_id']}` (Heterogeneous Mechanical Wave PDE)

## Visual Scene (`/inputs/scene.png`)
Inspect `/inputs/scene.png`, showing a driven variable-density string at two timestamps (`t1 = {scene['t1']}s` top, `t2 = {scene['t2']}s` bottom) with 4 exciters (`E1..E4`) and a material interface:
- **Protected Early Snapshot (`t1`, blue windows `P1, P2`)**: Waveform initially passes inside both blue windows. **MUST STAY INSIDE `P1, P2` AND AVOID RED OVER-DISPLACEMENT BANDS.**
- **Broken Late Snapshot (`t2`, green windows `T1, T2, T3`)**: Waveform currently misses green target windows at `t2`. **MUST PASS THROUGH ALL THREE GREEN WINDOWS WITHOUT ENTERING RED BANDS.**

## Heterogeneous 8-Dimensional Wave Controls (`[-1.0, 1.0]`)
- `a1..a4`: Amplitude trims for exciters `E1..E4`.
- `d1..d4`: Excitation phase-delay trims for exciters `E1..E4`.

## Closed-Loop Visual Execution
You have at most **{scene.get('max_previews', 3)} visual previews** (`render_preview`). Because traveling waves reflect at the hidden density interface and interfere across both timestamps, tuning `E3/E4` for `t2` can reflect back and disturb `P1/P2` at `t1`. Probe adaptively and submit via `submit`.
"""
