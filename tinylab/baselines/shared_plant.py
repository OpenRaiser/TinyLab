#!/usr/bin/env python3.12
"""Classical Numerical Closed-Loop Controller Baselines for TinyLab.

Directly addresses construct validity by benchmarking classical non-VLM controllers
under the EXACT same `max_previews = 5` evaluation budget (given exact noise-free
oracle state readout x(u) — a strict upper bound on classical numerical optimization
without visual measurement noise!):
  1. `diag_uncoupled`: Ignores off-diagonal coupling (B=0), uses true initial error & nominal scales.
  2. `broyden_k5`: Classic rank-1 Broyden quasi-Newton updates starting from nominal diagonal Jacobian (5 evals).
  3. `ridge_probe_k5`: 4 orthogonal Rademacher simultaneous probes + L2-regularized Jacobian solve (5 evals).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tinylab.worlds import REGISTRY
from tinylab.worlds.coupling import eval_coupled_state


def run_diag_uncoupled(scene: Dict[str, Any]) -> Dict[str, Any]:
    act = scene["actuator"]
    names = act["control_names"]
    x_gt = np.array(act["x_gt"], dtype=float)
    x_init = np.array(act["x_init"], dtype=float)
    s_nom = np.array(act["nominal_scales"], dtype=float)
    u = np.clip((x_gt - x_init) / s_nom, -1.0, 1.0)
    return {"controls": {names[i]: float(u[i]) for i in range(len(names))}}


def run_broyden_k5(scene: Dict[str, Any], k_budget: int = 5) -> Dict[str, Any]:
    act = scene["actuator"]
    names = act["control_names"]
    d = len(names)
    x_gt = np.array(act["x_gt"], dtype=float)
    s_nom = np.array(act["nominal_scales"], dtype=float)

    u = np.zeros(d, dtype=float)
    f = eval_coupled_state(act, u) - x_gt
    J = np.diag(s_nom)  # Nominal diagonal prior (coupling topology hidden!)

    best_u = u.copy()
    best_err = float(np.linalg.norm(f / s_nom))

    for _ in range(k_budget):
        try:
            du = -np.linalg.solve(J + 1e-4 * np.eye(d), f)
        except np.linalg.LinAlgError:
            du = -f / s_nom
        # Trust-region step clip
        nrm = float(np.max(np.abs(du)))
        if nrm > 0.65:
            du = du * (0.65 / nrm)
        u_new = np.clip(u + du, -1.0, 1.0)
        s = u_new - u
        f_new = eval_coupled_state(act, u_new) - x_gt
        y = f_new - f
        s_dot = float(np.dot(s, s))
        if s_dot > 1e-10:
            # Good Broyden rank-1 update
            J = J + np.outer(y - J @ s, s) / s_dot
        err = float(np.linalg.norm(f_new / s_nom))
        if err < best_err:
            best_err = err
            best_u = u_new.copy()
        u, f = u_new, f_new

    return {"controls": {names[i]: float(best_u[i]) for i in range(d)}}


def run_broyden_final_update(scene: Dict[str, Any], k_budget: int = 3) -> Dict[str, Any]:
    """Budget-matched Broyden: performs k_budget exact-state probes, then submits ONE unobserved final update."""
    act = scene["actuator"]
    names = act["control_names"]
    d = len(names)
    x_gt = np.array(act["x_gt"], dtype=float)
    s_nom = np.array(act["nominal_scales"], dtype=float)

    u = np.zeros(d, dtype=float)
    f = eval_coupled_state(act, u) - x_gt
    J = np.diag(s_nom)

    for _ in range(k_budget):
        try:
            du = -np.linalg.solve(J + 1e-4 * np.eye(d), f)
        except np.linalg.LinAlgError:
            du = -f / s_nom
        nrm = float(np.max(np.abs(du)))
        if nrm > 0.65:
            du = du * (0.65 / nrm)
        u_new = np.clip(u + du, -1.0, 1.0)
        s = u_new - u
        f_new = eval_coupled_state(act, u_new) - x_gt
        y = f_new - f
        s_dot = float(np.dot(s, s))
        if s_dot > 1e-10:
            J = J + np.outer(y - J @ s, s) / s_dot
        u, f = u_new, f_new

    # Unobserved final commit step using the K-th Jacobian update (zero extra simulator evaluations)
    try:
        du_fin = -np.linalg.solve(J + 1e-4 * np.eye(d), f)
    except np.linalg.LinAlgError:
        du_fin = -f / s_nom
    nrm_fin = float(np.max(np.abs(du_fin)))
    if nrm_fin > 0.65:
        du_fin = du_fin * (0.65 / nrm_fin)
    u_fin = np.clip(u + du_fin, -1.0, 1.0)
    return {"controls": {names[i]: float(u_fin[i]) for i in range(d)}}


def run_ridge_probe_k5(scene: Dict[str, Any], k_budget: int = 5) -> Dict[str, Any]:
    act = scene["actuator"]
    names = act["control_names"]
    d = len(names)
    x_gt = np.array(act["x_gt"], dtype=float)
    s_nom = np.array(act["nominal_scales"], dtype=float)
    x0 = eval_coupled_state(act, np.zeros(d))
    r0 = x_gt - x0

    # 4 orthogonal Hadamard/Rademacher probes (k_budget - 1 probes + 1 final refinement)
    H8 = np.array([
        [ 1,  1,  1,  1,  1,  1,  1,  1],
        [ 1, -1,  1, -1,  1, -1,  1, -1],
        [ 1,  1, -1, -1,  1,  1, -1, -1],
        [ 1, -1, -1,  1,  1, -1, -1,  1],
        [ 1,  1,  1,  1, -1, -1, -1, -1],
    ], dtype=float) * 0.35
    n_p = max(1, k_budget - 1)
    U = H8[:n_p, :d]  # (n_p, d)
    Y = np.array([eval_coupled_state(act, U[i]) - x0 for i in range(n_p)])  # (n_p, d)

    # Ridge-regularized deviation from nominal diagonal prior: Y ~ U @ (J0 + dJ)^T
    J0 = np.diag(s_nom)
    res_Y = Y - U @ J0.T
    lam = 0.08
    dJ_T = np.linalg.solve(U.T @ U + lam * np.eye(d), U.T @ res_Y)
    J_est = J0 + dJ_T.T
    try:
        u1 = np.clip(np.linalg.solve(J_est + 1e-3 * np.eye(d), r0), -1.0, 1.0)
    except np.linalg.LinAlgError:
        u1 = np.clip(r0 / s_nom, -1.0, 1.0)

    # 1 final residual correction using the k-th preview
    x1 = eval_coupled_state(act, u1)
    r1 = x_gt - x1
    try:
        du = np.linalg.solve(J_est + 1e-3 * np.eye(d), r1)
    except np.linalg.LinAlgError:
        du = r1 / s_nom
    u_fin = np.clip(u1 + 0.85 * du, -1.0, 1.0)
    return {"controls": {names[i]: float(u_fin[i]) for i in range(d)}}


def evaluate_tasks_dir(tasks_dir: pathlib.Path, k_budget: int = 5) -> Dict[str, Any]:
    controllers = {
        "diag_uncoupled": lambda sc: run_diag_uncoupled(sc),
        f"broyden_k{k_budget}": lambda sc: run_broyden_k5(sc, k_budget=k_budget),
        f"broyden_update_k{k_budget}": lambda sc: run_broyden_final_update(sc, k_budget=k_budget),
        f"ridge_probe_k{k_budget}": lambda sc: run_ridge_probe_k5(sc, k_budget=k_budget),
    }
    manifest = json.loads((tasks_dir / "manifest.json").read_text())
    out: Dict[str, Any] = {}
    for cname, fn in controllers.items():
        tot = pass_c = s1_c = cd_c = 0
        by_diff = defaultdict(lambda: [0, 0, 0, 0])  # [n, pass, s1, cd]
        by_fam = defaultdict(lambda: [0, 0])
        for rec in manifest["tasks"]:
            sc = json.loads((tasks_dir / rec["slug"] / "tests" / "private_scene.json").read_text())
            sub = fn(sc)
            v = REGISTRY[sc["family"]]["verify"](sc, sub)
            tot += 1
            if v["s4_pass"]: pass_c += 1
            if v["s1_local_fix"]: s1_c += 1
            if v["collateral_damage"]: cd_c += 1
            d = sc.get("difficulty", "hard")
            by_diff[d][0] += 1
            by_diff[d][1] += int(v["s4_pass"])
            by_diff[d][2] += int(v["s1_local_fix"])
            by_diff[d][3] += int(v["collateral_damage"])
            by_fam[sc["family"]][0] += 1
            by_fam[sc["family"]][1] += int(v["s4_pass"])
        out[cname] = {
            "n": tot,
            "s4_pass": pass_c, "s4_rate": round(pass_c / max(1, tot), 4),
            "s1_fix": s1_c, "s1_rate": round(s1_c / max(1, tot), 4),
            "final_cd": cd_c, "cd_given_s1": round(cd_c / max(1, s1_c), 4) if s1_c else None,
            "by_difficulty": {k: {"n": a, "pass": b, "rate": round(b / max(1, a), 4), "cd": d_c} for k, (a, b, _, d_c) in by_diff.items()},
            "by_family": {k: {"n": a, "pass": b, "rate": round(b / max(1, a), 4)} for k, (a, b) in by_fam.items()},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", default="/data/visrepair_harbor_tasks_calib_v32")
    ap.add_argument("--k-budget", type=int, default=5)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    res = evaluate_tasks_dir(pathlib.Path(args.tasks_dir), k_budget=args.k_budget)
    print(json.dumps(res, indent=2))
    if args.out_json:
        pathlib.Path(args.out_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
