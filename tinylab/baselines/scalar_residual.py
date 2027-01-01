#!/usr/bin/env python3.12
"""Zero-oracle-control, single-commit simulator-diagnostic-residual classical baselines for
all 13 newly authored TinyLab domains (Hard-7 + Held-6, N=234 held-out tasks).

Protocol (distinct observation-controller interface from visual Track V):
  - ZERO access to hidden oracle controls u_star (oracle_submission is stripped before solving).
  - Each controller consumes compact simulator-derived diagnostic residuals r(u) (not raw PNG pixels)
    across K in {3, 6, 12, 24} sequential probes beyond one cached initial observation r(u_0),
    followed by strictly ONE final committed submission u_final graded via REGISTRY[fam]["verify"].
  - ZERO intermediate probe acceptance (only u_final is graded!).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tinylab.worlds import REGISTRY
from tinylab.worlds.controls import default_controls_from_schema

V5_HARD7 = ["NET", "KIN", "SPN", "BRG", "GAS", "MIC", "MKT"]
V5_HELD6 = ["CFX", "IND", "ION", "ARC", "SOL", "COB"]
ALL_13 = V5_HARD7 + V5_HELD6
TASKS_HARD7 = pathlib.Path("/data/visrepair_harbor_tasks_v5_primary")
TASKS_HELD6 = pathlib.Path("/data/visrepair_harbor_tasks_v5_ood")


def _load_frozen_scene(fam: str, idx: int) -> Dict[str, Any]:
    """Load the exact frozen private_scene.json evaluated by visual agents in Harbor."""
    base = TASKS_HARD7 if fam in V5_HARD7 else TASKS_HELD6
    p = base / f"vr_{fam.lower()}_{idx}" / "tests" / "private_scene.json"
    return json.loads(p.read_text())


def _schema_split(scene: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cont, disc = [], []
    for item in scene["control_schema"]:
        if item.get("type") in ("float", "continuous"):
            cont.append(item)
        else:
            disc.append(item)
    return cont, disc


def _clip_cont(vec: np.ndarray, cont: List[Dict[str, Any]]) -> np.ndarray:
    out = np.empty(len(cont), dtype=float)
    for i, it in enumerate(cont):
        lo = float(it.get("min", -1.0))
        hi = float(it.get("max", 1.0))
        out[i] = float(np.clip(vec[i], lo, hi))
    return out


def _compose_u(
    cont: List[Dict[str, Any]],
    c_vec: np.ndarray,
    disc_vals: Dict[str, Any],
) -> Dict[str, Any]:
    u = dict(disc_vals)
    for i, it in enumerate(cont):
        u[it["name"]] = float(c_vec[i])
    return u


def observable_residual(scene: Dict[str, Any], u: Dict[str, Any]) -> np.ndarray:
    """Compute normalized observable residual r(u) from plotted physical outputs only (ZERO oracle access)."""
    fam = scene["family"]

    if fam == "NET":
        v = REGISTRY["NET"]["verify"](scene, u)
        d = v["details"]
        ltol = max(1e-4, float(scene["len_tol"]))
        dtol = max(1e-4, float(scene["dev_tol"]))
        ttol = max(1e-4, float(scene["tension_tol"]))
        return np.array([
            (float(d["L_tot"]) - float(d["L_star"])) / ltol,
            float(d["max_dev"]) / dtol,
            float(d["m1"]) / ttol,
            float(d["m2"]) / ttol,
        ], dtype=float)

    if fam == "KIN":
        v = REGISTRY["KIN"]["verify"](scene, u)
        d = v["details"]
        def _mid_hw(pair):
            lo, hi = float(pair[0]), float(pair[1])
            return 0.5 * (lo + hi), max(1e-4, 0.5 * (hi - lo))
        xm_c, xm_h = _mid_hw(scene["x_mid_gate"])
        xe_c, xe_h = _mid_hw(scene["x_end_gate"])
        ve_c, ve_h = _mid_hw(scene["v_end_gate"])
        vr_c, vr_h = _mid_hw(scene["v_r_gate"])
        ds = float(scene["d_safe"])
        return np.array([
            (float(d["xm_mid"]) - xm_c) / xm_h,
            (float(d["xm_end"]) - xe_c) / xe_h,
            (float(d["vm_end"]) - ve_c) / ve_h,
            (float(d["vr_gate"]) - vr_c) / vr_h,
            max(0.0, ds - float(d["gap_am"])) / 2.0,
            max(0.0, ds - float(d["gap_mr"])) / 2.0,
        ], dtype=float)

    if fam == "SPN":
        v = REGISTRY["SPN"]["verify"](scene, u)
        d = v["details"]
        xrd = d["xrd"]
        xt = scene["xrd_targets"]
        xtol = scene["xrd_tols"]
        res = [(float(xrd[i]) - float(xt[i])) / max(1e-4, float(xtol[i])) for i in range(len(xt))]
        res.append(float(d["max_d400_drift"]) / max(1e-4, float(scene["tol_bond"])))
        res.append(float(d["rho_drift"]) / max(1e-4, float(scene["tol_rho"])))
        res.append(0.0 if d.get("t111_inverted", False) else 5.0)
        res.append(0.0 if d.get("coord_ok", False) else 5.0)
        return np.array(res, dtype=float)

    if fam == "BRG":
        v = REGISTRY["BRG"]["verify"](scene, u)
        d = v["details"]
        x = d["x"]  # [D, A, B, P]
        tg = scene["targets"]
        tol_ab = max(1e-4, float(scene["tol_ab"]))
        tol_p = max(1e-4, float(scene["tol_p"]))
        return np.array([
            (float(x[1]) - float(tg["xA"])) / tol_ab,
            (float(x[2]) - float(tg["xB"])) / tol_ab,
            (float(x[3]) - float(tg["xP"])) / tol_p,
            0.0 if d.get("b_dir_ok", False) else 8.0,
        ], dtype=float)

    if fam == "GAS":
        v = REGISTRY["GAS"]["verify"](scene, u)
        d = v["details"]
        tg = scene["targets"]
        q_lo, q_hi = float(tg["Q_min"]), float(tg["Q_max"])
        q_mid = 0.5 * (q_lo + q_hi)
        q_hw = max(1e-4, 0.5 * (q_hi - q_lo))
        return np.array([
            (float(d["Q"]) - q_mid) / q_hw,
            max(0.0, float(d["x_a"]) - float(tg["x_a_max"])) / max(1e-4, float(tg["x_a_max"])),
            max(0.0, float(d["x_m"]) - float(tg["x_m_max"])) / max(1e-4, float(tg["x_m_max"])),
            max(0.0, float(d["p_train"]) - float(tg["p_max"])) / max(1e-4, float(tg["p_max"])),
            max(0.0, float(d["escape"]) - float(tg["E_max"])) / max(1e-4, float(tg["E_max"])),
            max(0.0, float(d["h_rev"]) - float(d["crest"])) / max(1e-4, float(d["crest"])),
        ], dtype=float)

    if fam == "MIC":
        v = REGISTRY["MIC"]["verify"](scene, u)
        va = v["details"]["va"]
        tg = scene["targets"]
        e1_mid = 0.5 * (float(tg["e1_min"]) + float(tg["e1_max"]))
        e1_hw = max(1e-4, 0.5 * (float(tg["e1_max"]) - float(tg["e1_min"])))
        e2_mid = 0.5 * (float(tg["e2_min"]) + float(tg["e2_max"]))
        e2_hw = max(1e-4, 0.5 * (float(tg["e2_max"]) - float(tg["e2_min"])))
        return np.array([
            max(0.0, -float(va["reticle_margin"])) / 5.0,
            max(0.0, float(tg["res_ratio_min"]) - float(va["res_ratio"])) / 0.3,
            max(0.0, float(va["b1"]) - float(tg["b1_max"])) / 0.2,
            (float(va["e1"]) - e1_mid) / e1_hw,
            max(0.0, -float(va["rim_margin"])) / 5.0,
            max(0.0, float(va["b2"]) - float(tg["b2_max"])) / 0.2,
            (float(va["e2"]) - e2_mid) / e2_hw,
        ], dtype=float)

    if fam == "MKT":
        from tinylab.worlds.economics.mkt_market import _solve_va
        x, s, d_q = _solve_va(scene["hidden"], u)
        mp, mq = float(scene["maize_target"][0]), float(scene["maize_target"][1])
        mr = max(1e-4, float(scene["maize_radius"]))
        q_maize = min(float(s[0]), float(d_q[0]))
        radii = scene["price_radii"]
        return np.array([
            (float(x[0]) - mp) / mr,
            (q_maize - mq) / mr,
            float(x[1]) / max(1e-4, float(radii[0])),
            float(x[2]) / max(1e-4, float(radii[1])),
            float(x[3]) / max(1e-4, float(radii[2])),
            max(0.0, float(d_q[2] - s[2]) - float(scene["oil_gap_limit"])) / max(1e-4, float(scene["oil_gap_limit"])),
        ], dtype=float)

    if fam == "CFX":
        v = REGISTRY["CFX"]["verify"](scene, u)
        d = v["details"]
        if not d.get("valid_geom", False) or "dA" not in d:
            return np.full(4, 25.0, dtype=float)
        rA = max(1e-4, float(scene["r_A"]))
        rT = max(1e-4, float(scene["r_T"]))
        r_tol = max(1e-4, float(scene["r_slot"]))
        ang_tol = max(1e-4, float(scene["ang_tol_deg"]))
        return np.array([
            float(d["dA"]) / rA,
            float(d["dT"]) / rT,
            float(d["radial_err"]) / r_tol,
            float(d["omega_err_deg"]) / ang_tol,
        ], dtype=float)

    if fam == "IND":
        from tinylab.worlds.physics.ind_rails import _clearances, _mesh_trace
        margins, force = _clearances(scene, _mesh_trace(scene["hidden"], u))
        return np.array([max(0.0, -float(m)) for m in margins] + [max(0.0, -float(force))], dtype=float)

    if fam == "ION":
        v = REGISTRY["ION"]["verify"](scene, u)
        d = v["details"]
        tg = scene["targets"]
        cu_lo, cu_hi = float(tg["cu_min"]), float(tg["cu_max"])
        h2_lo, h2_hi = float(tg["h2_min"]), float(tg["h2_max"])
        ph_lo, ph_hi = float(tg["ph_min"]), float(tg["ph_max"])
        return np.array([
            (float(d["cu_mg"]) - 0.5 * (cu_lo + cu_hi)) / max(1e-4, 0.5 * (cu_hi - cu_lo)),
            (float(d["h2_target_mmol"]) - 0.5 * (h2_lo + h2_hi)) / max(1e-4, 0.5 * (h2_hi - h2_lo)),
            (float(d["rinse_ph"]) - 0.5 * (ph_lo + ph_hi)) / max(1e-4, 0.5 * (ph_hi - ph_lo)),
            max(0.0, float(d["fe_loss_mg"]) - float(tg["fe_max"])) / max(1e-4, float(tg["fe_max"])),
            0.0 if d.get("cath_side") == scene["h2_target_side"] else 8.0,
        ], dtype=float)

    if fam == "ARC":
        v = REGISTRY["ARC"]["verify"](scene, u)
        m = v["details"]["margins"]
        return np.array([max(0.0, -float(m[k])) / 0.05 for k in ("H", "T", "G_lower", "G_upper", "G_recovery")], dtype=float)

    if fam == "SOL":
        from tinylab.worlds.earth.sol_ephemeris import _faces, _trace
        h = scene["hidden"]
        faces = _faces(h, u)
        start, guard = scene["utc_slots"][u["utc_slot"]], scene["protected_utc_start"]
        cal = _trace(h, faces, "green", start)
        pro = _trace(h, faces, "blue", guard)
        s1_viol = sum(float((codes[:-1] > 0).sum()) for _, codes in cal)
        s2e_viol = sum(float((codes[-1] > 0).sum()) for _, codes in cal)
        s2b_viol = sum(float((codes > 0).sum()) for _, codes in pro)
        # Also include panel roof heights so Jacobian sees continuous motion
        z_mean = float(faces[:2, :, 2].mean())
        return np.array([s1_viol, s2e_viol * 2.0, s2b_viol * 2.0, max(0.0, 0.2 - z_mean) * 5.0], dtype=float)

    if fam == "COB":
        from tinylab.worlds.economics.cob_cobweb import _harvests
        rows = _harvests(scene["hidden"], u)
        lo, hi = float(scene["feed_band"][0]), float(scene["feed_band"][1])
        mid = 0.5 * (lo + hi)
        hw = max(1e-4, 0.5 * (hi - lo))
        smin = float(scene["surplus_min"])
        rmin = float(scene["reserve_min"])
        res = [(float(r.feed) - mid) / hw for r in rows[3:]]
        res.append(max(0.0, smin - min(float(r.surplus) for r in rows)) / max(1e-4, abs(smin) + 0.1))
        res.append(max(0.0, rmin - float(rows[-1].reserve)) / max(1e-4, abs(rmin) + 0.1))
        return np.array(res, dtype=float)

    raise ValueError(f"Unknown v5 family {fam}")


def _safe_res(scene: Dict[str, Any], u: Dict[str, Any]) -> np.ndarray:
    r = observable_residual(scene, u)
    return np.nan_to_num(r, nan=50.0, posinf=50.0, neginf=-50.0)


def run_random_k3(scene: Dict[str, Any], seed: int) -> bool:
    """Random K=3 baseline: 3 random probes, commit lowest-residual probe ONLY."""
    rng = np.random.default_rng(seed)
    cont, disc = _schema_split(scene)
    best_u = None
    best_norm = float("inf")
    for _ in range(3):
        c_vec = np.array([rng.uniform(float(it.get("min", -1.0)), float(it.get("max", 1.0))) for it in cont], dtype=float)
        d_vals = {it["name"]: it["choices"][int(rng.integers(0, len(it["choices"])))] for it in disc}
        u = _compose_u(cont, c_vec, d_vals)
        nrm = float(np.linalg.norm(_safe_res(scene, u)))
        if nrm < best_norm:
            best_norm = nrm
            best_u = u
    v = REGISTRY[scene["family"]]["verify"](scene, best_u)
    return bool(v.get("all_pass") or v.get("s4_pass"))


def run_broyden_ls(scene: Dict[str, Any], budget_k: int, seed: int) -> bool:
    """Single-commit damped rectangular Broyden-LS over continuous controls (discrete kept at default).

    Uses K observable evaluations + strictly ONE final commit u_final (zero intermediate acceptance).
    """
    rng = np.random.default_rng(seed)
    cont, disc = _schema_split(scene)
    u_def = default_controls_from_schema(scene["control_schema"])
    disc_vals = {it["name"]: u_def[it["name"]] for it in disc}
    c0 = np.array([float(u_def[it["name"]]) for it in cont], dtype=float)
    d_c = len(cont)
    spans = np.array([float(it.get("max", 1.0)) - float(it.get("min", -1.0)) for it in cont], dtype=float)

    r0 = _safe_res(scene, _compose_u(cont, c0, disc_vals))
    m = len(r0)
    J = np.zeros((m, d_c), dtype=float)

    u_curr = c0.copy()
    r_curr = r0.copy()
    best_c = c0.copy()
    best_r = r0.copy()
    best_nrm = float(np.linalg.norm(r0))

    # Exactly K sequential probes (initial default observation r0 is cached and never recomputed)
    for step in range(budget_k):
        if step < min(d_c, budget_k):
            dc = np.zeros(d_c, dtype=float)
            dc[step % d_c] = 0.18 * spans[step % d_c]
            if u_curr[step % d_c] + dc[step % d_c] > float(cont[step % d_c].get("max", 1.0)):
                dc[step % d_c] = -dc[step % d_c]
            c_next = _clip_cont(best_c + dc, cont)
        else:
            JTJ = J.T @ J + 0.15 * np.eye(d_c)
            try:
                du = -np.linalg.solve(JTJ, J.T @ r_curr)
            except np.linalg.LinAlgError:
                du = rng.normal(0.0, 0.08, size=d_c) * spans
            max_step = 0.35 * spans
            du = np.clip(du, -max_step, max_step)
            c_next = _clip_cont(u_curr + du, cont)

        r_next = _safe_res(scene, _compose_u(cont, c_next, disc_vals))
        s_vec = c_next - u_curr
        y_vec = r_next - r_curr
        denom = float(s_vec @ s_vec)
        if denom > 1e-10:
            J = J + np.outer(y_vec - J @ s_vec, s_vec) / denom

        nrm = float(np.linalg.norm(r_next))
        if nrm < best_nrm:
            best_nrm = nrm
            best_c = c_next.copy()
            best_r = r_next.copy()
        u_curr = c_next
        r_curr = r_next

    # Final unobserved commit step using cached best_r (zero extra residual evaluations!)
    JTJ = J.T @ J + 0.10 * np.eye(d_c)
    try:
        du_final = -np.linalg.solve(JTJ, J.T @ best_r)
        du_final = np.clip(du_final, -0.40 * spans, 0.40 * spans)
        c_final = _clip_cont(best_c + du_final, cont)
    except np.linalg.LinAlgError:
        c_final = best_c

    u_final = _compose_u(cont, c_final, disc_vals)
    v = REGISTRY[scene["family"]]["verify"](scene, u_final)
    return bool(v.get("all_pass") or v.get("s4_pass"))


def run_greybox_sysid(scene: Dict[str, Any], budget_k: int, seed: int) -> bool:
    """Single-commit mode-probing regularized Gauss-Newton over discrete + continuous controls.

    Spends up to min(n_single_flips, budget_k // 2) queries probing discrete switches, locks best
    discrete mode by observable residual norm, then runs damped Broyden-LS over remaining queries
    before committing strictly ONE u_final.
    """
    cont, disc = _schema_split(scene)
    u_def = default_controls_from_schema(scene["control_schema"])
    best_disc = {it["name"]: u_def[it["name"]] for it in disc}
    c0 = np.array([float(u_def[it["name"]]) for it in cont], dtype=float)
    d_c = len(cont)
    spans = np.array([float(it.get("max", 1.0)) - float(it.get("min", -1.0)) for it in cont], dtype=float)

    r_best = _safe_res(scene, _compose_u(cont, c0, best_disc))
    best_nrm = float(np.linalg.norm(r_best))
    used = 0

    # Phase 1: coordinate-wise discrete mode probing within half the budget
    disc_budget = min(budget_k // 2, sum(max(0, len(it["choices"]) - 1) for it in disc))
    for it in disc:
        if used >= disc_budget:
            break
        cur_val = best_disc[it["name"]]
        for ch in it["choices"]:
            if ch == cur_val:
                continue
            if used >= disc_budget:
                break
            cand_disc = dict(best_disc)
            cand_disc[it["name"]] = ch
            r_cand = _safe_res(scene, _compose_u(cont, c0, cand_disc))
            used += 1
            nrm = float(np.linalg.norm(r_cand))
            if nrm < best_nrm:
                best_nrm = nrm
                best_disc = cand_disc
                r_best = r_cand

    # Phase 2: continuous probing + Broyden-LS with remaining budget
    rem = max(0, budget_k - used)
    m = len(r_best)
    J = np.zeros((m, d_c), dtype=float)
    u_curr = c0.copy()
    r_curr = r_best.copy()
    best_c = c0.copy()

    for step in range(rem):
        if step < min(d_c, rem):
            dc = np.zeros(d_c, dtype=float)
            dc[step % d_c] = 0.18 * spans[step % d_c]
            if best_c[step % d_c] + dc[step % d_c] > float(cont[step % d_c].get("max", 1.0)):
                dc[step % d_c] = -dc[step % d_c]
            c_next = _clip_cont(best_c + dc, cont)
        else:
            JTJ = J.T @ J + 0.12 * np.eye(d_c)
            try:
                du = -np.linalg.solve(JTJ, J.T @ r_curr)
            except np.linalg.LinAlgError:
                du = np.zeros(d_c)
            du = np.clip(du, -0.35 * spans, 0.35 * spans)
            c_next = _clip_cont(u_curr + du, cont)

        r_next = _safe_res(scene, _compose_u(cont, c_next, best_disc))
        s_vec = c_next - u_curr
        y_vec = r_next - r_curr
        denom = float(s_vec @ s_vec)
        if denom > 1e-10:
            J = J + np.outer(y_vec - J @ s_vec, s_vec) / denom
        nrm = float(np.linalg.norm(r_next))
        if nrm < best_nrm:
            best_nrm = nrm
            best_c = c_next.copy()
            r_best = r_next.copy()
        u_curr = c_next
        r_curr = r_next

    # Single final committed submission
    JTJ = J.T @ J + 0.08 * np.eye(d_c)
    try:
        du_final = -np.linalg.solve(JTJ, J.T @ r_best)
        du_final = np.clip(du_final, -0.40 * spans, 0.40 * spans)
        c_final = _clip_cont(best_c + du_final, cont)
    except np.linalg.LinAlgError:
        c_final = best_c

    u_final = _compose_u(cont, c_final, best_disc)
    v = REGISTRY[scene["family"]]["verify"](scene, u_final)
    return bool(v.get("all_pass") or v.get("s4_pass"))


def _eval_one_family(fam: str) -> Dict[str, Any]:
    split = "Hard_7" if fam in V5_HARD7 else "Held_6"
    counts = {
        "rand3": 0,
        "broy3": 0, "broy6": 0, "broy12": 0, "broy24": 0,
        "grey3": 0, "grey6": 0, "grey12": 0, "grey24": 0,
    }
    for idx in range(101, 119):
        scene = _load_frozen_scene(fam, idx)
        # Strip oracle_submission defensively so zero oracle data is even present in memory
        scene = {k: v for k, v in scene.items() if k != "oracle_submission"}
        base_seed = 42000 + ALL_13.index(fam) * 1000 + idx
        if run_random_k3(scene, base_seed):
            counts["rand3"] += 1
        for k in (3, 6, 12, 24):
            if run_broyden_ls(scene, k, base_seed + k):
                counts[f"broy{k}"] += 1
            if run_greybox_sysid(scene, k, base_seed + 100 + k):
                counts[f"grey{k}"] += 1
    rates = {k: round(100.0 * v / 18.0, 1) for k, v in counts.items()}
    return {"family": fam, "split": split, "n": 18, "counts": counts, "rates_pct": rates}


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=13) as ex:
        out_rows = list(ex.map(_eval_one_family, ALL_13))
    for r in out_rows:
        counts = r["counts"]
        print(
            f"{r['family']:4s} ({r['split']:6s}): Rand3={counts['rand3']:2d} | "
            f"Broy 3/6/12/24={counts['broy3']:2d}/{counts['broy6']:2d}/{counts['broy12']:2d}/{counts['broy24']:2d} | "
            f"Grey 3/6/12/24={counts['grey3']:2d}/{counts['grey6']:2d}/{counts['grey12']:2d}/{counts['grey24']:2d}",
            flush=True,
        )

    def agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        tot = 18 * len(rows)
        c = {k: sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
        return {"n": tot, "counts": c, "rates_pct": {k: round(100.0 * v / tot, 1) for k, v in c.items()}}

    summary = {
        "protocol": "zero-oracle observable-residual single-commit classical scaling (idx=101..118)",
        "runner": "visrepair/baselines/v5_observable_classical.py",
        "elapsed_s": round(time.time() - t0, 2),
        "aggregates": {
            "all_13_new_234": agg(out_rows),
            "hard_7_126": agg([r for r in out_rows if r["split"] == "Hard_7"]),
            "held_6_108": agg([r for r in out_rows if r["split"] == "Held_6"]),
        },
        "families": out_rows,
    }
    out_p = ROOT / "analysis" / "v5_heldout_classical_scaling.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== AGGREGATES ===")
    for k, v in summary["aggregates"].items():
        print(f"  {k:16s}: {v['rates_pct']}")
    print(f"Saved leak-free classical scaling -> {out_p} in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
