"""Heterogeneous Budget-Matched Numerical Reference Controllers for TinyLab.

Unlike legacy v3.2 Broyden (which assumed a square 8D exact-state residual x(u)-x* and
nominal diagonal Jacobian diag(S_nom)), v4.0 domains have variable dimensions d in {6,8,10,12},
rectangular physical measurement spaces, nonlinear ODE/PDE responses, active-set switches,
and hybrid continuous + binary controls.

Implemented budget-matched controllers (K=3 queries + 1 unobserved final commit):
  1. `Broyden-LS`: Damped rectangular trust-region Broyden-Update over normalized physical
     measurement residuals r(u) using K=3 sequential evaluations + 1 unseen final commit.
  2. `Hybrid-Broyden`: Mode-aware extension for hybrid families (MAG, TIT, LPX) that tests
     both discrete switch modes within the same K=3 budget, commits to the better-residual
     branch, and applies a secant step + unobserved final commit.
  3. `Random-3`: Uniform random 3-probe + best-probe baseline (sanity floor).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from tinylab.worlds import REGISTRY
from tinylab.worlds.controls import default_controls_from_schema


def _physical_residual(scene: Dict[str, Any], u: Dict[str, Any]) -> np.ndarray:
    """Compute normalized physical measurement residual vector r(u) (ZERO access to hidden params!)."""
    fam = scene["family"]

    if fam == "MAG":
        from tinylab.worlds.physics.mag_spectrometer import simulate_mag
        sim = simulate_mag(scene, u, ds=0.25)
        tol = float(scene["det_tol"])
        res = []
        for bm in scene["beams"]:
            tr = sim["traces"][bm["id"]]
            hy = tr["hit_det_y"]
            if hy is None:
                # Penalize escaped / barrier-hit beam using last y coordinate
                last_y = tr["pts"][-1][1]
                res.append((last_y - float(bm["target_y"])) / tol + (15.0 if last_y >= float(bm["target_y"]) else -15.0))
            else:
                res.append((hy - float(bm["target_y"])) / tol)
        return np.array(res, dtype=float)

    if fam == "TIT":
        from tinylab.worlds.chemistry.tit_titration import simulate_tit
        sim = simulate_tit(scene, u)
        tol_ph = float(scene["tol_ph"])
        tol_eq = float(scene["tol_eq"])
        res = []
        for vid in ("A", "B", "C"):
            spec = scene["targets"][vid]
            res.append((sim["eq_vols"][vid] - float(spec["eq_V"])) / tol_eq)
            phs = sim["curves"][vid]
            for cp in spec["checkpoints"]:
                idx = int(round(float(cp["V"]) / 0.5))
                res.append((phs[idx] - float(cp["pH"])) / tol_ph)
        return np.array(res, dtype=float)

    if fam == "ECO":
        from tinylab.worlds.biology.eco_foodweb import simulate_eco
        sim = simulate_eco(scene, u, n_steps=100)
        traj = sim["traj"]
        tol = float(scene["band_tol"])
        res = []
        for sp_idx, key in ((0, "P1"), (2, "P2"), (3, "R1"), (5, "R2")):
            for cp in scene["targets"][key]:
                step_idx = int(round(cp["t"] * 10))
                res.append((float(traj[step_idx, sp_idx]) - float(cp["val"])) / tol)
        return np.array(res, dtype=float)

    if fam == "ISO":
        from tinylab.worlds.earth.iso_isobars import simulate_iso
        sim = simulate_iso(scene, u)
        res = []
        for st in scene["stations"]:
            w = sim["winds"][st["id"]]
            tang = math.radians(float(st["target_angle_deg"]))
            tspd = float(st["target_speed"])
            tvx, tvy = tspd * math.cos(tang), tspd * math.sin(tang)
            scale = max(1.0, tspd * float(scene["spd_rel_tol"]))
            res.append((w["vx"] - tvx) / scale)
            res.append((w["vy"] - tvy) / scale)
        return np.array(res, dtype=float)

    if fam == "WAV":
        from tinylab.worlds.physics.wav_wave import NX, simulate_wav
        sim = simulate_wav(scene, u, dt=0.004)
        tol = float(scene["win_tol"])
        res = []
        for w in scene["windows"]["t1"]:
            ix = int(round(w["x"] * (NX - 1)))
            res.append((float(sim["y_t1"][ix]) - float(w["y"])) / tol)
        for w in scene["windows"]["t2"]:
            ix = int(round(w["x"] * (NX - 1)))
            res.append((float(sim["y_t2"][ix]) - float(w["y"])) / tol)
        return np.array(res, dtype=float)

    if fam == "LPX":
        from tinylab.worlds.math.lpx_polytope import simulate_lpx
        sim = simulate_lpx(scene, u)
        tol = float(scene["opt_tol"])
        tx, ty = scene["opt_target"]
        if sim["opt_pt"] is None:
            res = [25.0, 25.0]
        else:
            res = [(sim["opt_pt"][0] - tx) / tol, (sim["opt_pt"][1] - ty) / tol]
        # Add signed halfplane margin slack for protected points (positive = violated)
        for pt in scene["protected_pts"]:
            worst = max(a * pt[0] + b * pt[1] - rhs for a, b, rhs in sim["halfplanes"])
            res.append(max(0.0, worst + 0.5) / 2.0)
        fx, fy = scene["forbidden_pt"]
        f_margin = max(a * fx + b * fy - rhs for a, b, rhs in sim["halfplanes"])
        res.append(max(0.0, 0.5 - f_margin) / 2.0)
        return np.array(res, dtype=float)

    raise ValueError(f"Unsupported heterogeneous family {fam}")


def _split_schema(scene: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]]]:
    cont = [s["name"] for s in scene["control_schema"] if s["type"] == "continuous"]
    disc = [s for s in scene["control_schema"] if s["type"] != "continuous"]
    return cont, disc


def _vec_to_u(cont_names: List[str], vec: np.ndarray, disc_vals: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: float(np.clip(v, -1.0, 1.0)) for k, v in zip(cont_names, vec)}
    out.update(disc_vals)
    return out


def _damped_step(J: np.ndarray, r: np.ndarray, lam: float = 0.25, max_step: float = 0.65) -> np.ndarray:
    # Solve min ||J du + r||^2 + lam ||du||^2
    m, d = J.shape
    A = J.T @ J + lam * np.eye(d)
    rhs = -(J.T @ r)
    du = np.linalg.solve(A, rhs)
    inf_n = float(np.max(np.abs(du))) if d > 0 else 0.0
    if inf_n > max_step:
        du = du * (max_step / inf_n)
    return du


def run_broyden_ls(scene: Dict[str, Any], K: int = 3, unobserved_final: bool = True) -> Dict[str, Any]:
    """Damped rectangular Broyden-LS over continuous controls (keeps default discrete switch)."""
    cont_names, disc_specs = _split_schema(scene)
    d = len(cont_names)
    disc_vals = {s["name"]: s["default"] for s in disc_specs}

    u0 = np.zeros(d, dtype=float)
    r0 = _physical_residual(scene, _vec_to_u(cont_names, u0, disc_vals))
    m = len(r0)

    # Generic weak-prior initial Jacobian J0 (no hidden calibration!)
    J = np.zeros((m, d), dtype=float)
    for i in range(min(m, d)):
        J[i, i] = 2.0

    # Deterministic structured initial probe direction (orthogonal sign pattern)
    rng = np.random.RandomState(42 + len(scene["task_id"]))
    u_cur = u0.copy()
    r_cur = r0.copy()
    best_u = u_cur.copy()
    best_norm = float(np.linalg.norm(r_cur))

    for step in range(K):
        if step == 0:
            du = rng.choice([-0.35, 0.35], size=d)
        else:
            du = _damped_step(J, r_cur, lam=0.25, max_step=0.65)
            if float(np.linalg.norm(du)) < 1e-4:
                du = rng.choice([-0.25, 0.25], size=d)
        u_next = np.clip(u_cur + du, -1.0, 1.0)
        s = u_next - u_cur
        r_next = _physical_residual(scene, _vec_to_u(cont_names, u_next, disc_vals))
        y = r_next - r_cur
        s_norm2 = float(np.dot(s, s))
        if s_norm2 > 1e-10:
            J = J + np.outer(y - J @ s, s) / s_norm2
        rn = float(np.linalg.norm(r_next))
        if rn < best_norm:
            best_norm = rn
            best_u = u_next.copy()
        u_cur, r_cur = u_next, r_next

    if unobserved_final:
        du_f = _damped_step(J, r_cur, lam=0.20, max_step=0.65)
        u_final = np.clip(u_cur + du_f, -1.0, 1.0)
    else:
        u_final = best_u

    sub = {"controls": _vec_to_u(cont_names, u_final, disc_vals)}
    v = REGISTRY[scene["family"]]["verify"](scene, sub)
    return {"submission": sub, "verdict": v, "s4_pass": bool(v["s4_pass"])}


def _public_nominal_jacobian(scene: Dict[str, Any], m: int, d: int) -> np.ndarray:
    """Domain-informed nominal Jacobian J0 using ONLY publicly disclosed prompt structure (ZERO hidden params!)."""
    fam = scene["family"]
    J = np.zeros((m, d), dtype=float)
    if fam == "MAG":
        # m=5 (P1, P2, R1, R2, R3) or legacy m=3; d=5 (b1, b2, b3, vacc, yaw)
        signs = [-1.0 if i % 2 == 0 else 1.0 for i in range(m)]
        for i, sg in enumerate(signs):
            J[i, 0] = 1.5 * sg
            J[i, 1] = 1.8 * sg
            J[i, 2] = 1.2 * sg
            J[i, 3] = -0.6 * sg
            J[i, 4] = 2.8 * (-sg)
        return J
    if fam == "TIT":
        # m=12 (A: eq+3cp, B: eq+3cp, C: eq+3cp); d=7 (vA,vB,vC, gA,gB,gC, c_main)
        for vi in range(3):
            row0 = vi * 4
            J[row0, vi] = 4.0       # vX increases acid -> increases eq_V
            J[row0, 3 + vi] = -6.0  # gX increases base flow -> decreases eq_V
            for vj in range(3):
                if vj != vi:
                    J[row0, 3 + vj] = 2.0  # flow competition steals base -> increases eq_V
            J[row0, 6] = -5.0       # c_main increases base strength -> decreases eq_V
            for k in range(1, 4):
                J[row0 + k, vi] = -1.5
                J[row0 + k, 3 + vi] = 2.5
                J[row0 + k, 6] = 2.0
        return J
    if fam == "ECO":
        # m=8 (P1 t5/10, P2 t5/10, R1 t5/10, R2 t5/10); d=10 (r1,r2, h1,h2,h3,h4, a1,a2,a3,a4)
        J[0:2, 0] = [2.5, 3.5]   # r1 -> P1
        J[2:4, 2] = [2.5, 3.5]   # h1 -> P2
        J[4:6, 3] = [2.5, 3.5]   # h2 -> R1
        J[6:8, 5] = [2.5, 3.5]   # h4 -> R2
        J[0:2, 6] = [-1.2, -1.5] # a1 predation on P1
        J[4:6, 7] = [1.2, 1.5]   # a2 grazing for R1
        J[6:8, 9] = [1.5, 2.0]   # a4 predation for R2
        return J
    if fam == "ISO":
        # m=12 (6 stations x vx,vy); d=12 (4 centers x dx,dy,da)
        for i in range(min(m, d)):
            J[i, i] = 1.5
        return J
    if fam == "WAV":
        # m=5 (2 t1 + 3 t2); d=8 (a1..a4, d1..d4)
        for i in range(min(m, 4)):
            J[i, i] = 1.8
            J[i, 4 + i] = 0.8
        J[4, 3] = 1.8
        J[4, 7] = 0.8
        return J
    if fam == "LPX":
        # m=5 (opt_x, opt_y, p1, p2, f1); d=5 (t1..t5)
        J[0, 0] = 2.0
        J[0, 1] = 2.0
        J[1, 2] = 2.0
        J[1, 3] = 2.0
        J[0, 4] = 1.0
        return J
    for i in range(min(m, d)):
        J[i, i] = 2.0
    return J


def run_physics_broyden(scene: Dict[str, Any], K: int = 3, unobserved_final: bool = True) -> Dict[str, Any]:
    """Fair public-physics-prior Broyden-LS (zero hidden params, K=3 + 1 unseen commit).

    Uses nominal public prompt structure for J0 and tests alternate discrete branch only if
    initial residual is large or improves monotonically within the exact K=3 budget.
    """
    cont_names, disc_specs = _split_schema(scene)
    d = len(cont_names)
    def_disc = {s["name"]: s["default"] for s in disc_specs}

    u0 = np.zeros(d, dtype=float)
    r0 = _physical_residual(scene, _vec_to_u(cont_names, u0, def_disc))
    m = len(r0)
    J = _public_nominal_jacobian(scene, m, d)

    u_cur = u0.copy()
    r_cur = r0.copy()
    disc_vals = dict(def_disc)
    best_u = u_cur.copy()
    best_disc = dict(disc_vals)
    best_norm = float(np.linalg.norm(r_cur))
    probes_left = K

    # Step 1: physics-prior damped step on default mode
    du1 = _damped_step(J, r_cur, lam=0.35, max_step=0.65)
    u1 = np.clip(u_cur + du1, -1.0, 1.0)
    r1 = _physical_residual(scene, _vec_to_u(cont_names, u1, disc_vals))
    probes_left -= 1
    s1 = u1 - u_cur
    if float(np.dot(s1, s1)) > 1e-10:
        J = J + np.outer((r1 - r_cur) - J @ s1, s1) / float(np.dot(s1, s1))
    n1 = float(np.linalg.norm(r1))
    if n1 < best_norm:
        best_norm, best_u, best_disc = n1, u1.copy(), dict(disc_vals)

    # For hybrid families: if Step 1 did not cut residual by >=35%, spend Probe 2 testing flipped switch!
    if disc_specs and probes_left >= 2 and n1 > 0.65 * float(np.linalg.norm(r0)):
        ds = disc_specs[0]
        alt_mode = next(c for c in ds["choices"] if c != ds["default"])
        alt_disc = {ds["name"]: alt_mode}
        r_alt = _physical_residual(scene, _vec_to_u(cont_names, u1, alt_disc))
        probes_left -= 1
        if float(np.linalg.norm(r_alt)) < n1:
            disc_vals = alt_disc
            u_cur, r_cur = u1.copy(), r_alt
            J = _public_nominal_jacobian(scene, m, d)
            if float(np.linalg.norm(r_alt)) < best_norm:
                best_norm, best_u, best_disc = float(np.linalg.norm(r_alt)), u1.copy(), dict(alt_disc)
        else:
            u_cur, r_cur = u1, r1
    else:
        u_cur, r_cur = u1, r1

    # Remaining probes on selected mode
    for _ in range(probes_left):
        du = _damped_step(J, r_cur, lam=0.25, max_step=0.65)
        u_next = np.clip(u_cur + du, -1.0, 1.0)
        s = u_next - u_cur
        r_next = _physical_residual(scene, _vec_to_u(cont_names, u_next, disc_vals))
        sn2 = float(np.dot(s, s))
        if sn2 > 1e-10:
            J = J + np.outer((r_next - r_cur) - J @ s, s) / sn2
        rn = float(np.linalg.norm(r_next))
        if rn < best_norm:
            best_norm, best_u, best_disc = rn, u_next.copy(), dict(disc_vals)
        u_cur, r_cur = u_next, r_next

    if unobserved_final:
        du_f = _damped_step(J, r_cur, lam=0.18, max_step=0.65)
        u_final = np.clip(u_cur + du_f, -1.0, 1.0)
        f_disc = disc_vals
    else:
        u_final = best_u
        f_disc = best_disc

    sub = {"controls": _vec_to_u(cont_names, u_final, f_disc)}
    v = REGISTRY[scene["family"]]["verify"](scene, sub)
    return {"submission": sub, "verdict": v, "s4_pass": bool(v["s4_pass"])}


def run_hybrid_broyden(scene: Dict[str, Any], K: int = 3) -> Dict[str, Any]:
    """Mode-aware Broyden-LS within identical K=3 + 1 unseen final commit budget.

    For continuous-only families (ECO, ISO, WAV), delegates identically to Broyden-LS.
    For hybrid continuous+binary families (MAG, TIT, LPX):
      - Probe 1 tests the flipped discrete mode at u=0 (comparing r(0, alt) vs r(0, def)).
      - Commits to the lower-residual discrete mode for Probes 2..K + unobserved final update!
    """
    cont_names, disc_specs = _split_schema(scene)
    if not disc_specs:
        return run_broyden_ls(scene, K=K, unobserved_final=True)

    d = len(cont_names)
    ds = disc_specs[0]
    dname = ds["name"]
    def_choice = ds["default"]
    alt_choice = next(c for c in ds["choices"] if c != def_choice)

    u0 = np.zeros(d, dtype=float)
    r_def = _physical_residual(scene, _vec_to_u(cont_names, u0, {dname: def_choice}))
    # Probe 1: test alternate discrete mode at u=0 (consumes 1 of K queries!)
    r_alt = _physical_residual(scene, _vec_to_u(cont_names, u0, {dname: alt_choice}))

    if float(np.linalg.norm(r_alt)) < float(np.linalg.norm(r_def)):
        chosen_mode = alt_choice
        r_cur = r_alt
    else:
        chosen_mode = def_choice
        r_cur = r_def

    disc_vals = {dname: chosen_mode}
    m = len(r_cur)
    J = np.zeros((m, d), dtype=float)
    for i in range(min(m, d)):
        J[i, i] = 2.0

    rng = np.random.RandomState(42 + len(scene["task_id"]))
    u_cur = u0.copy()
    # Remaining K-1 probes on chosen discrete mode
    for step in range(max(0, K - 1)):
        if step == 0:
            du = rng.choice([-0.35, 0.35], size=d)
        else:
            du = _damped_step(J, r_cur, lam=0.25, max_step=0.65)
        u_next = np.clip(u_cur + du, -1.0, 1.0)
        s = u_next - u_cur
        r_next = _physical_residual(scene, _vec_to_u(cont_names, u_next, disc_vals))
        y = r_next - r_cur
        s_norm2 = float(np.dot(s, s))
        if s_norm2 > 1e-10:
            J = J + np.outer(y - J @ s, s) / s_norm2
        u_cur, r_cur = u_next, r_next

    du_f = _damped_step(J, r_cur, lam=0.20, max_step=0.65)
    u_final = np.clip(u_cur + du_f, -1.0, 1.0)
    sub = {"controls": _vec_to_u(cont_names, u_final, disc_vals)}
    v = REGISTRY[scene["family"]]["verify"](scene, sub)
    return {"submission": sub, "verdict": v, "s4_pass": bool(v["s4_pass"]), "chosen_mode": chosen_mode}
