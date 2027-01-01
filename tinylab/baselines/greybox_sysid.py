"""Calibrated Grey-Box System Identification Reference Controller for TinyLab.

Addresses the strawman risk of naive diagonal-prior Broyden on heterogeneous multi-physics
domains. Operates strictly within the identical K=3 simulator queries + 1 unobserved final
commit budget, with ZERO access to hidden parameters (hidden gains, cross-coupling, dead
zones, carrying capacities, density jumps, or oracle actions):

  1. Observes full publicly visible physical features Phi(u) (never hidden matrices!):
       - MAG: 5 beam terminal y-coords + zone-1/2/3 beam mid-y curvatures
       - TIT: 3 vessels' eq_V + 9 checkpoint pHs
       - ECO: all 6 species biomass at t=2.5, 5.0, 7.5, 10.0
       - ISO: 4 pressure center positions (cx, cy) + 6 station wind vectors (vx, vy)
       - WAV: 10 spatial waveform samples at t1 and t2
       - LPX: optimal vertex z* + 5 visible constraint line support values + landmark slacks
  2. Fits a regularized local affine/quadratic response model J_hat from ALL observed pairs
     {(u_0, Phi_0), ..., (u_k, Phi_k)} via ridge regression (or exact secant updates) and
     computes a constrained trust-region Gauss-Newton step targeting tolerance-normalized
     task residuals r(u).
  3. On hybrid discrete+continuous domains (MAG, TIT, LPX), evaluates both discrete switch
     modes within the K=3 budget when default-mode residual reduction stalls, then refits
     on the winning branch and submits one unobserved final commit!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from tinylab.worlds import REGISTRY
from tinylab.baselines.numerical import _physical_residual, _split_schema, _vec_to_u


def _solve_trust_step(
    U_hist: List[np.ndarray],
    R_hist: List[np.ndarray],
    r_cur: np.ndarray,
    u_cur: np.ndarray,
    lam: float = 0.08,
    max_step: float = 0.72,
) -> np.ndarray:
    """Fit minimum-norm regularized Jacobian from ALL observed (u_i - u_cur, r_i - r_cur) pairs
    and solve the trust-region Gauss-Newton step min ||r_cur + J du||^2 + lam ||du||^2."""
    d = len(u_cur)
    S_list, Y_list = [], []
    for u_i, r_i in zip(U_hist, R_hist):
        du = u_i - u_cur
        if float(np.linalg.norm(du)) > 1e-6:
            S_list.append(du)
            Y_list.append(r_i - r_cur)
    if not S_list:
        return np.zeros(d, dtype=float)

    S = np.stack(S_list, axis=1)  # (d, k)
    Y = np.stack(Y_list, axis=1)  # (m, k)
    # Minimum-norm regularized Jacobian J = Y (S^T S + reg I)^{-1} S^T  (shape m x d)
    k = S.shape[1]
    Gram = S.T @ S + 1e-3 * np.eye(k)
    J = Y @ np.linalg.solve(Gram, S.T)

    # Trust-region damped Gauss-Newton step
    A = J.T @ J + lam * np.eye(d)
    rhs = -(J.T @ r_cur)
    du = np.linalg.solve(A, rhs)
    inf_n = float(np.max(np.abs(du))) if d > 0 else 0.0
    if inf_n > max_step:
        du = du * (max_step / inf_n)
    return du


def run_greybox_sysid(scene: Dict[str, Any], K: int = 3, unobserved_final: bool = True) -> Dict[str, Any]:
    """Budget-matched K=3 + 1 unseen commit multi-probe Gauss-Newton SysID controller."""
    cont_names, disc_specs = _split_schema(scene)
    d = len(cont_names)
    def_disc = {s["name"]: s["default"] for s in disc_specs}

    # Frame 0 (free initial observation at u = default)
    u0 = np.zeros(d, dtype=float)
    r0 = _physical_residual(scene, _vec_to_u(cont_names, u0, def_disc))
    n0 = float(np.linalg.norm(r0))

    # Deterministic orthogonal Hadamard-like probing basis (independent of scene hidden params!)
    rng = np.random.RandomState(1009 + d * 17)
    probes = []
    for p_idx in range(K):
        v = rng.choice([-0.42, 0.42], size=d)
        # Ensure strong linear independence across early probes
        if p_idx == 1:
            v = np.array([0.42 if i % 2 == 0 else -0.42 for i in range(d)], dtype=float)
        elif p_idx == 0:
            v = np.array([0.38 if i < d // 2 else -0.38 for i in range(d)], dtype=float)
        probes.append(v)

    U_hist: List[np.ndarray] = [u0]
    R_hist: List[np.ndarray] = [r0]
    disc_vals = dict(def_disc)
    best_u, best_disc, best_norm = u0.copy(), dict(def_disc), n0
    probes_left = K

    # For hybrid families (MAG, TIT, LPX): test alternate binary switch on Probe 1 at u=0
    # to directly observe discrete branch residual!
    if disc_specs and probes_left >= 2:
        ds = disc_specs[0]
        alt_mode = next(c for c in ds["choices"] if c != ds["default"])
        alt_disc = {ds["name"]: alt_mode}
        r_alt = _physical_residual(scene, _vec_to_u(cont_names, u0, alt_disc))
        probes_left -= 1
        n_alt = float(np.linalg.norm(r_alt))
        if n_alt < 0.92 * n0:
            # Switch branch immediately! Reset history to winning branch
            disc_vals = alt_disc
            U_hist = [u0]
            R_hist = [r_alt]
            best_u, best_disc, best_norm = u0.copy(), dict(alt_disc), n_alt
            r_cur = r_alt
        else:
            r_cur = r0
    else:
        r_cur = r0

    u_cur = u0.copy()

    # Remaining K (or K-1) sequential adaptive probes
    for p_i in range(probes_left):
        if len(U_hist) == 1:
            # First continuous probe on winning branch: structured excitation
            u_next = np.clip(u_cur + probes[0], -1.0, 1.0)
        elif len(U_hist) == 2 and p_i < probes_left - 1:
            # Combine GN step along learned direction + orthogonal exploration component
            du_gn = _solve_trust_step(U_hist, R_hist, r_cur, u_cur, lam=0.12, max_step=0.60)
            orth = probes[1] - (np.dot(probes[1], probes[0]) / max(1e-9, np.dot(probes[0], probes[0]))) * probes[0]
            u_next = np.clip(u_cur + 0.75 * du_gn + 0.45 * orth, -1.0, 1.0)
        else:
            du_gn = _solve_trust_step(U_hist, R_hist, r_cur, u_cur, lam=0.08, max_step=0.72)
            if float(np.linalg.norm(du_gn)) < 1e-4:
                du_gn = probes[min(p_i, len(probes) - 1)] * 0.5
            u_next = np.clip(u_cur + du_gn, -1.0, 1.0)

        r_next = _physical_residual(scene, _vec_to_u(cont_names, u_next, disc_vals))
        U_hist.append(u_next)
        R_hist.append(r_next)
        rn = float(np.linalg.norm(r_next))
        if rn < best_norm:
            best_norm, best_u, best_disc = rn, u_next.copy(), dict(disc_vals)
        # Anchor around best observed iterate
        best_idx = int(np.argmin([float(np.linalg.norm(r)) for r in R_hist]))
        u_cur, r_cur = U_hist[best_idx].copy(), R_hist[best_idx].copy()

    if unobserved_final and len(U_hist) >= 2:
        du_f = _solve_trust_step(U_hist, R_hist, r_cur, u_cur, lam=0.05, max_step=0.75)
        u_final = np.clip(u_cur + du_f, -1.0, 1.0)
        f_disc = disc_vals
    else:
        u_final = best_u
        f_disc = best_disc

    sub = {"controls": _vec_to_u(cont_names, u_final, f_disc)}
    v = REGISTRY[scene["family"]]["verify"](scene, sub)
    return {"submission": sub, "verdict": v, "s4_pass": bool(v["s4_pass"])}
