"""Family 21 (BRG): Coupled Redox Bridge Repair.

Four buffered half-cells share an electron-exchange network: donor D, proton-coupled
two-electron acceptor A (S1 target), one-electron acceptor B (S1 target whose transfer
direction must be reversed), and protected Fe3+/Fe2+ reservoir P (S2 protected).

Heterogeneous Typed Controls (7 controls: 5 continuous + 2 categorical):
  - donor_precharge in [-1.0, 1.0]: adjusts initial reduced inventory of donor D.
  - pH in [2.0, 11.0]: shifts proton-coupled Nernst equilibria.
  - ligand_activity in [0.0, 2.0]: chelator activity stabilizing oxidized metal states.
  - ionic_strength in [0.05, 1.0]: Debye-Huckel ionic strength shifting formal potentials.
  - temp_trim in [-1.0, 1.0]: temperature offset (-25 K to +25 K around 298.15 K).
  - masking_ligand in {0, 1, 2}: chelating ligand identity with hidden selectivity matrix.
  - bridge_route in {0, 1}: standard salt bridge (0) vs asymmetric junction bridge (1).

Dual Verification:
  - V_A (Analytic): deterministic monotone bisection in dimensionless potential u, verifying
    exact electron conservation, S1 reduction bands on A & B, B transfer sign reversal, and
    S2 preservation on P.
  - V_B (Independent Newton-Raphson + Rasterized Gauge/Bridge Check): solves the physical
    voltage equation E (Volts) via safeguarded Newton-Raphson with analytic Jacobian, then
    independently checks rasterized fill-bar end masks, target bands, bridge arrowheads,
    and stoichiometric electron-bead balance.
"""
from __future__ import annotations

import math
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..common import make_verdict, save_figure, stable_seed
from ..controls import default_controls_from_schema, parse_typed_controls

__all__ = ["generate_brg_instance", "render_brg_scene", "verify_brg", "brg_instruction"]

T0_K = 298.15
R_GAS = 8.314462618
FARADAY = 96485.33212
A_DH = 0.509
PH_REF = 7.0
I_REF = 0.25
CELL_IDS: Tuple[str, ...] = ("D", "A", "B", "P")
N_ELEC: Tuple[int, ...] = (1, 2, 1, 1)
DZ2: Tuple[float, ...] = (2.0, 0.5, 1.5, 5.0)  # Fe3+/Fe2+ has 3^2 - 2^2 = +5
LIGAND_NAMES: Tuple[str, ...] = ("Citrate", "Oxalate", "EDTA-A")

BRG_SCHEMA: List[Dict[str, Any]] = [
    {"name": "donor_precharge", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "pH", "type": "continuous", "min": 2.0, "max": 11.0, "default": 7.0},
    {"name": "ligand_activity", "type": "continuous", "min": 0.0, "max": 2.0, "default": 0.0},
    {"name": "ionic_strength", "type": "continuous", "min": 0.05, "max": 1.0, "default": 0.25},
    {"name": "temp_trim", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0},
    {"name": "masking_ligand", "type": "categorical", "choices": [0, 1, 2], "default": 0},
    {"name": "bridge_route", "type": "binary", "choices": [0, 1], "default": 0},
]

_LEVELS: Dict[str, Tuple[float, float]] = {
    # (tol_s1_ab, tol_s2_p)
    "moderate": (0.032, 0.026),
    "hard": (0.025, 0.021),
    "extreme": (0.020, 0.017),
}


def _dh_term(ionic_strength: float) -> float:
    s_i = math.sqrt(max(1e-6, ionic_strength))
    s_0 = math.sqrt(I_REF)
    return (s_i / (1.0 + s_i)) - (s_0 / (1.0 + s_0))


def _cell_log_prefactors(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[List[float], List[float], float, List[float]]:
    """Compute log(odds_prefactor_i) at u_pot=0, effective slope factor, T_K, and initial x0."""
    h = scene["hidden"]
    pre = float(u["donor_precharge"])
    ph = float(u["pH"])
    lig_l = float(u["ligand_activity"])
    ion = float(u["ionic_strength"])
    t_k = T0_K + 25.0 * float(u["temp_trim"])
    lig_c = int(u["masking_ligand"])
    route = int(u["bridge_route"])

    dh = _dh_term(ion)
    ln10 = math.log(10.0)
    temp_frac = (t_k - T0_K) / t_k
    t_ratio = T0_K / t_k

    # Bridge junction potential offsets when bridge_route == 1
    delta_junc = float(h["delta_junc"]) if route == 1 else 0.0
    deltas = [-0.25 * delta_junc, 0.0, delta_junc, 0.0]

    log_a: List[float] = []
    slopes: List[float] = []
    for i in range(4):
        r_star = float(h["r_star"][i])
        m_i = float(h["m_prot"][i])
        eta_i = float(h["eta_ent"][i])
        k_ic = float(h["K_lig"][i][lig_c])
        n_i = float(N_ELEC[i])
        slope_i = n_i * t_ratio
        val = (
            math.log(r_star)
            - slope_i * deltas[i]
            - ln10 * m_i * (ph - PH_REF)
            - ln10 * A_DH * DZ2[i] * dh
            + eta_i * temp_frac
            - math.log(1.0 + k_ic * lig_l)
        )
        log_a.append(val)
        slopes.append(slope_i)

    x0_d = max(0.04, min(0.96, float(h["x0_base"][0]) + float(h["alpha_d"]) * pre))
    x0 = [x0_d, float(h["x0_base"][1]), float(h["x0_base"][2]), float(h["x0_base"][3])]
    return log_a, slopes, t_k, x0


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def simulate_brg_va(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    """V_A exact solver: deterministic monotone bisection in dimensionless potential u."""
    h = scene["hidden"]
    caps = [float(c) for c in h["C_cap"]]
    log_a, slopes, t_k, x0 = _cell_log_prefactors(scene, u)

    def net_e(u_pot: float) -> float:
        tot = 0.0
        for i in range(4):
            xi = _sigmoid(log_a[i] - slopes[i] * u_pot)
            tot += caps[i] * (xi - x0[i])
        return tot

    lo, hi = -80.0, 80.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if net_e(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    u_eq = 0.5 * (lo + hi)
    xs = [_sigmoid(log_a[i] - slopes[i] * u_eq) for i in range(4)]
    dq = [caps[i] * (xs[i] - x0[i]) for i in range(4)]

    return {
        "u_eq": u_eq,
        "E_eq_V": u_eq * (R_GAS * T0_K / FARADAY),
        "T_K": t_k,
        "x": xs,
        "x0": x0,
        "dq": dq,
        "conservation_err": abs(sum(dq)),
        "log_a": log_a,
        "slopes": slopes,
    }


def _verify_b_newton_and_raster(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[bool, bool, Dict[str, Any]]:
    """Independent V_B: safeguarded Newton-Raphson in physical Volts + rasterized gauge/arrow check."""
    h = scene["hidden"]
    caps = [float(c) for c in h["C_cap"]]
    log_a, _, t_k, x0 = _cell_log_prefactors(scene, u)

    # Solve in physical electrode voltage E (Volts) relative to E_* using F/(R*T)
    frt = FARADAY / (R_GAS * t_k)
    e_lo, e_hi = -2.2, 2.2
    e_cur = 0.0
    for _ in range(50):
        f_val = 0.0
        df_de = 0.0
        for i in range(4):
            z = log_a[i] - float(N_ELEC[i]) * frt * e_cur
            xi = _sigmoid(z)
            f_val += caps[i] * (xi - x0[i])
            df_de -= caps[i] * float(N_ELEC[i]) * frt * xi * (1.0 - xi)
        if f_val > 0.0:
            e_lo = max(e_lo, e_cur)
        else:
            e_hi = min(e_hi, e_cur)
        if abs(f_val) < 1e-12:
            break
        if abs(df_de) > 1e-14:
            e_new = e_cur - f_val / df_de
            if e_lo < e_new < e_hi:
                e_cur = e_new
            else:
                e_cur = 0.5 * (e_lo + e_hi)
        else:
            e_cur = 0.5 * (e_lo + e_hi)

    xs_b = [_sigmoid(log_a[i] - float(N_ELEC[i]) * frt * e_cur) for i in range(4)]
    dq_b = [caps[i] * (xs_b[i] - x0[i]) for i in range(4)]
    cons_ok = abs(sum(dq_b)) < 1e-8

    # Independent rasterized gauge bar check on a 500-pixel [0, 1] scale
    n_pix = 501
    grid = np.linspace(0.0, 1.0, n_pix)
    tol_ab = float(scene["tol_ab"])
    tol_p = float(scene["tol_p"])
    tgt = scene["targets"]

    def _bar_in_band(val: float, center: float, half_w: float) -> bool:
        lo_b = center - half_w
        hi_b = center + half_w
        band_mask = (grid >= lo_b) & (grid <= hi_b)
        end_px = int(np.clip(round(val * (n_pix - 1)), 0, n_pix - 1))
        return bool(band_mask[end_px]) and (lo_b <= val <= hi_b)

    a_ok = _bar_in_band(xs_b[1], float(tgt["xA"]), tol_ab)
    b_ok = _bar_in_band(xs_b[2], float(tgt["xB"]), tol_ab)
    p_ok = _bar_in_band(xs_b[3], float(tgt["xP"]), tol_p)

    # Independent bridge arrowhead orientation check:
    # Arrow direction on B points INTO B (reduction, sign > 0) when x_B > x_B^0 + margin.
    # Quantized stoichiometric electron-bead count (1 bead = 0.05 mol e-).
    b_dir_ok = (xs_b[2] - x0[2]) > 0.015 and dq_b[2] > 0.015
    beads = [int(round(q / 0.02)) for q in dq_b]
    bead_bal_ok = abs(sum(beads)) <= 2

    vb_pass = bool(cons_ok and a_ok and b_ok and b_dir_ok and p_ok and bead_bal_ok)
    fidelity = bool(cons_ok and bead_bal_ok)
    return vb_pass, fidelity, {
        "vb_E_V": round(e_cur, 6),
        "vb_x": [round(v, 5) for v in xs_b],
        "vb_dq": [round(v, 5) for v in dq_b],
        "vb_beads": beads,
        "vb_a_ok": a_ok,
        "vb_b_ok": b_ok,
        "vb_b_dir_ok": b_dir_ok,
        "vb_p_ok": p_ok,
    }


def verify_brg(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = parse_typed_controls(scene["control_schema"], submission)
    if not ok:
        return make_verdict(
            s0_valid=False,
            s1_local_fix=False,
            s2_preservation=False,
            s3_visual_fidelity=False,
            verifier_a_pass=False,
            verifier_b_pass=False,
            details={"parse_error": msg},
        )

    sim = simulate_brg_va(scene, u)
    tol_ab = float(scene["tol_ab"])
    tol_p = float(scene["tol_p"])
    tgt = scene["targets"]

    cons_ok = sim["conservation_err"] < 1e-8
    a_ok = abs(sim["x"][1] - float(tgt["xA"])) <= tol_ab
    b_ok = abs(sim["x"][2] - float(tgt["xB"])) <= tol_ab
    b_dir_ok = sim["dq"][2] > 0.015  # reversed from negative default transfer!
    s1_ok = bool(cons_ok and a_ok and b_ok and b_dir_ok)

    s2_ok = bool(abs(sim["x"][3] - float(tgt["xP"])) <= tol_p)
    va_pass = bool(s1_ok and s2_ok)

    vb_pass, fidelity, vb_info = _verify_b_newton_and_raster(scene, u)
    return make_verdict(
        s0_valid=True,
        s1_local_fix=s1_ok,
        s2_preservation=s2_ok,
        s3_visual_fidelity=fidelity,
        verifier_a_pass=va_pass,
        verifier_b_pass=vb_pass,
        details={
            "x": [round(v, 5) for v in sim["x"]],
            "dq": [round(v, 5) for v in sim["dq"]],
            "u_eq": round(sim["u_eq"], 5),
            "conservation_err": sim["conservation_err"],
            "a_ok": a_ok,
            "b_ok": b_ok,
            "b_dir_ok": b_dir_ok,
            **vb_info,
        },
    )


def _find_naive_brg(scene: Dict[str, Any], route_star: int) -> Optional[Dict[str, Any]]:
    """Find a naive repair (no masking ligand, default ionic/temp) that repairs A & B but damages P."""
    u_base = default_controls_from_schema(BRG_SCHEMA)
    u_base["bridge_route"] = route_star
    tgt_a = float(scene["targets"]["xA"])
    tgt_b = float(scene["targets"]["xB"])
    tol_ab = float(scene["tol_ab"])
    tol_p = float(scene["tol_p"])
    tgt_p = float(scene["targets"]["xP"])

    # Scan pH and donor_precharge to hit A & B without ligand protection
    best: Optional[Dict[str, Any]] = None
    best_p_err = 0.0
    for ph in np.linspace(3.0, 10.5, 31):
        # For fixed pH, find donor_precharge by bisection so x_B hits tgt_b
        lo, hi = -1.0, 1.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            ut = dict(u_base, pH=float(ph), donor_precharge=float(mid))
            s = simulate_brg_va(scene, ut)
            if s["x"][2] < tgt_b:
                lo = mid
            else:
                hi = mid
        ut = dict(u_base, pH=round(float(ph), 4), donor_precharge=round(0.5 * (lo + hi), 4))
        s = simulate_brg_va(scene, ut)
        if (
            abs(s["x"][1] - tgt_a) <= 0.85 * tol_ab
            and abs(s["x"][2] - tgt_b) <= 0.85 * tol_ab
            and s["dq"][2] > 0.02
            and abs(s["x"][3] - tgt_p) >= 2.2 * tol_p
        ):
            p_err = abs(s["x"][3] - tgt_p)
            if p_err > best_p_err:
                best_p_err = p_err
                best = ut
    return best


def generate_brg_instance(idx: int, difficulty: str = "moderate", max_previews: int = 3) -> Dict[str, Any]:
    tol_ab, tol_p = _LEVELS[difficulty]
    seed = stable_seed("BRG", idx, salt=f"visrepair_v5_{difficulty}")
    ln10 = math.log(10.0)

    for attempt in range(400):
        rng = random.Random(seed + attempt)

        # Target & default reduced fractions
        x_a_star = round(rng.uniform(0.48, 0.56), 3)
        x_b_star = round(rng.uniform(0.39, 0.46), 3)
        x_p_star = round(rng.uniform(0.38, 0.44), 3)

        x_a_def = round(rng.uniform(0.17, 0.24), 3)
        x_b_def = round(rng.uniform(0.21, 0.27), 3)
        x_p_def = x_p_star
        x_d_def = round(rng.uniform(0.18, 0.30), 3)

        # Initial pre-equilibration inventories: x_b0 sits strictly between x_b_def and x_b_star
        x_a0 = round(x_a_def - rng.uniform(0.03, 0.06), 4)
        x_b0 = round(0.5 * (x_b_def + x_b_star), 4)
        x_p0 = round(x_p_star - rng.uniform(0.015, 0.03), 4)

        caps = [
            round(rng.uniform(4.0, 5.2), 3),  # D (large donor pool)
            round(rng.uniform(1.1, 1.5), 3),  # A
            round(rng.uniform(1.0, 1.4), 3),  # B
            round(rng.uniform(1.2, 1.6), 3),  # P
        ]
        # Exact default electron conservation at u = 0
        x_d0_base = x_d_def + (
            caps[1] * (x_a_def - x_a0) + caps[2] * (x_b_def - x_b0) + caps[3] * (x_p_def - x_p0)
        ) / caps[0]
        if not (0.16 <= x_d0_base <= 0.42):
            continue

        # Reference odds at default (u = 0)
        r_star = [
            x_d_def / (1.0 - x_d_def),
            x_a_def / (1.0 - x_a_def),
            x_b_def / (1.0 - x_b_def),
            x_p_def / (1.0 - x_p_def),
        ]

        # Hidden selectivity matrix K_lig[cell][ligand]
        lig_star = rng.randrange(3)
        route_star = rng.randrange(2)
        k_lig = [[0.0, 0.0, 0.0] for _ in range(4)]
        for c in range(3):
            if c == lig_star:
                k_lig[0][c] = round(rng.uniform(0.10, 0.35), 3)
                k_lig[1][c] = 1.0  # solved cleanly below from m_a
                k_lig[2][c] = round(rng.uniform(0.08, 0.30), 3)
                k_lig[3][c] = round(rng.uniform(1.20, 2.35), 3)  # selective Fe3+ masking!
            else:
                # Decoy ligands: weak on Fe3+ or strongly suppress B
                k_lig[0][c] = round(rng.uniform(0.25, 0.85), 3)
                k_lig[1][c] = round(rng.uniform(0.30, 1.40), 3)
                k_lig[2][c] = round(rng.uniform(2.20, 5.20), 3)
                k_lig[3][c] = round(rng.uniform(0.15, 0.60), 3)

        # Sample oracle continuous settings
        l_star = round(rng.uniform(0.80, 1.55), 4)
        ion_star = round(rng.uniform(0.42, 0.88), 4)
        temp_star = round(rng.choice((-1.0, 1.0)) * rng.uniform(0.25, 0.72), 4)
        ph_star = round(rng.uniform(4.4, 6.0), 4)
        pre_star = round(rng.uniform(0.38, 0.78), 4)

        t_star = T0_K + 25.0 * temp_star
        dh_star = _dh_term(ion_star)
        tf_star = (t_star - T0_K) / t_star
        tr_star = T0_K / t_star

        eta_ent = [
            round(rng.uniform(-1.4, 1.4), 3),
            round(rng.uniform(-1.8, 1.8), 3),
            round(rng.uniform(-1.5, 1.5), 3),
            round(rng.uniform(-1.8, 1.8), 3),
        ]
        m_d = round(rng.uniform(0.12, 0.38), 3)
        m_a = round(rng.uniform(0.55, 1.15), 4)
        m_b = round(rng.uniform(-0.10, 0.14), 3)

        # Solve for exact oracle u_star so P stays exactly at x_p_star!
        u_pot_star = (
            -ln10 * A_DH * DZ2[3] * dh_star
            + eta_ent[3] * tf_star
            - math.log(1.0 + k_lig[3][lig_star] * l_star)
        ) / (float(N_ELEC[3]) * tr_star)

        if not (-2.1 <= u_pot_star <= -0.65):
            continue

        # Solve for K_A = k_lig[1][lig_star] so A hits x_a_star exactly at oracle!
        target_log_oa = math.log(x_a_star / (1.0 - x_a_star))
        log_oa_nolig = (
            math.log(r_star[1])
            - float(N_ELEC[1]) * tr_star * u_pot_star
            - ln10 * m_a * (ph_star - PH_REF)
            - ln10 * A_DH * DZ2[1] * dh_star
            + eta_ent[1] * tf_star
        )
        delta_oa = log_oa_nolig - target_log_oa
        if not (1.2 <= delta_oa <= 4.6):
            continue
        k_a_need = (math.exp(delta_oa) - 1.0) / l_star
        k_lig[1][lig_star] = round(k_a_need, 4)

        # Determine delta_junc (and adjust K_lig[2][lig_star] if route_star == 0) so B hits x_b_star
        target_log_ob = math.log(x_b_star / (1.0 - x_b_star))
        base_log_ob = (
            math.log(r_star[2])
            - float(N_ELEC[2]) * tr_star * u_pot_star
            - ln10 * m_b * (ph_star - PH_REF)
            - ln10 * A_DH * DZ2[2] * dh_star
            + eta_ent[2] * tf_star
        )
        if route_star == 1:
            # With route=1, delta_junc brings B exactly to x_b_star
            no_junc_ob = base_log_ob - math.log(1.0 + k_lig[2][lig_star] * l_star)
            delta_junc = (no_junc_ob - target_log_ob) / (float(N_ELEC[2]) * tr_star)
            if not (0.28 <= abs(delta_junc) <= 1.35):
                continue
        else:
            # With route=0, solve for K_lig[2][lig_star] >= 0.08 to hit x_b_star, and pick strong delta_junc
            diff_b = base_log_ob - target_log_ob
            if not (0.12 <= diff_b <= 1.85):
                continue
            k_b_need = (math.exp(diff_b) - 1.0) / l_star
            if not (0.08 <= k_b_need <= 3.5):
                continue
            k_lig[2][lig_star] = round(k_b_need, 4)
            delta_junc = round(rng.choice((-1.0, 1.0)) * rng.uniform(0.55, 1.15), 4)

        # Compute exact donor x_D at oracle and required alpha_d for electron conservation
        d_delta = -0.25 * delta_junc if route_star == 1 else 0.0
        log_od = (
            math.log(r_star[0])
            - float(N_ELEC[0]) * tr_star * (u_pot_star + d_delta)
            - ln10 * m_d * (ph_star - PH_REF)
            - ln10 * A_DH * DZ2[0] * dh_star
            + eta_ent[0] * tf_star
            - math.log(1.0 + k_lig[0][lig_star] * l_star)
        )
        x_d_star = _sigmoid(log_od)
        x_d0_star = x_d_star + (
            caps[1] * (x_a_star - x_a0) + caps[2] * (x_b_star - x_b0) + caps[3] * (x_p_star - x_p0)
        ) / caps[0]
        if not (0.48 <= x_d0_star <= 0.91):
            continue
        alpha_d = (x_d0_star - x_d0_base) / pre_star
        if not (0.25 <= alpha_d <= 0.98):
            continue

        u_star = {
            "donor_precharge": pre_star,
            "pH": ph_star,
            "ligand_activity": l_star,
            "ionic_strength": ion_star,
            "temp_trim": temp_star,
            "masking_ligand": lig_star,
            "bridge_route": route_star,
        }
        scene: Dict[str, Any] = {
            "task_id": f"BRG_{idx:03d}",
            "family": "BRG",
            "discipline": "C",
            "split_role": "Primary",
            "difficulty": difficulty,
            "version": "5.0.0",
            "provenance": "MUSE:C02",
            "max_previews": max_previews,
            "control_schema": BRG_SCHEMA,
            "tol_ab": tol_ab,
            "tol_p": tol_p,
            "targets": {"xA": x_a_star, "xB": x_b_star, "xP": x_p_star},
            "hidden": {
                "C_cap": caps,
                "r_star": [round(v, 6) for v in r_star],
                "x0_base": [round(x_d0_base, 6), x_a0, x_b0, x_p0],
                "alpha_d": round(alpha_d, 6),
                "m_prot": [m_d, round(m_a, 6), m_b, 0.0],
                "eta_ent": eta_ent,
                "K_lig": k_lig,
                "delta_junc": round(delta_junc, 6),
            },
        }

        u_def = default_controls_from_schema(BRG_SCHEMA)
        v_star = verify_brg(scene, {"controls": u_star})
        v_def = verify_brg(scene, {"controls": u_def})
        if not (v_star["s4_pass"] and v_star["verifier_agree"]):
            continue
        if not (v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue
        # Ensure B clearly has opposite transfer sign at default
        if v_def["details"]["dq"][2] >= -0.02:
            continue

        # Ensure BOTH discrete switches strictly matter at oracle
        switch_ok = True
        for alt_lig in (0, 1, 2):
            if alt_lig != lig_star and verify_brg(scene, {"controls": dict(u_star, masking_ligand=alt_lig)})["s4_pass"]:
                switch_ok = False
                break
        if not switch_ok:
            continue
        if verify_brg(scene, {"controls": dict(u_star, bridge_route=1 - route_star)})["s4_pass"]:
            continue

        # Find genuine naive repair causing collateral damage to P
        u_naive = _find_naive_brg(scene, route_star)
        if u_naive is None:
            continue
        v_nai = verify_brg(scene, {"controls": u_naive})
        if not (v_nai["s1_local_fix"] and not v_nai["s2_preservation"] and v_nai["collateral_damage"]):
            continue

        # Ensure perturbation robustness around oracle
        robust = True
        for ck, dv in (("donor_precharge", 0.012), ("pH", 0.05), ("ligand_activity", 0.02),
                       ("ionic_strength", 0.015), ("temp_trim", 0.02)):
            spec = next(s for s in BRG_SCHEMA if s["name"] == ck)
            for sgn in (-1.0, 1.0):
                u_p = dict(u_star)
                u_p[ck] = max(float(spec["min"]), min(float(spec["max"]), u_p[ck] + sgn * dv))
                if not verify_brg(scene, {"controls": u_p})["s4_pass"]:
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        scene["naive_submission"] = {"controls": u_naive}
        return scene

    raise RuntimeError(f"Failed to generate BRG instance idx={idx}, difficulty={difficulty}")


# --- Publication-Grade Multi-Panel Visualization ---
_INK = "#0F172A"
_SLATE = "#475569"
_GREEN_DARK = "#047857"
_GREEN_FILL = "#34D399"
_GREEN_PALE = "#D1FAE5"
_BLUE_DARK = "#1D4ED8"
_BLUE_FILL = "#60A5FA"
_BLUE_PALE = "#DBEAFE"
_AMBER = "#D97706"
_CORAL = "#DC2626"
_PURPLE = "#7C3AED"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FCFDFE")
    ax.set_axisbelow(True)
    ax.grid(color="#E2E8F0", linewidth=0.7)
    ax.tick_params(colors=_SLATE, labelsize=8.5, length=3)
    for sp in ax.spines.values():
        sp.set_color("#94A3B8")
        sp.set_linewidth(0.85)


def render_brg_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    u = default_controls_from_schema(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = parse_typed_controls(scene["control_schema"], submission)
        if ok:
            u = parsed

    sim = simulate_brg_va(scene, u)
    xs = sim["x"]
    x0 = sim["x0"]
    dq = sim["dq"]
    tgt = scene["targets"]
    tol_ab = float(scene["tol_ab"])
    tol_p = float(scene["tol_p"])
    lig_name = LIGAND_NAMES[int(u["masking_ligand"])]
    route_lbl = "Split-Junction" if int(u["bridge_route"]) == 1 else "Standard"

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.2, 7.2), dpi=100, facecolor="#FFFFFF")
        fig.text(0.05, 0.955, "Coupled Redox Bridge Repair  (4-Cell Network)",
                 color=_INK, fontsize=14.5, weight="bold", va="center")
        fig.text(0.955, 0.955, f"{scene['task_id']}  |  {lig_name}  |  Bridge: {route_lbl}",
                 color=_SLATE, fontsize=10.0, weight="bold", ha="right", va="center")

        handles = [
            mpatches.Patch(facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.2, label="S1 Target Bands (A, B)"),
            mpatches.Patch(facecolor=_BLUE_PALE, edgecolor=_BLUE_DARK, lw=1.2, label="S2 Protected Fe3+/Fe2+ Band (P)"),
            mlines.Line2D([], [], color=_GREEN_DARK, lw=2.2, marker=">", ms=6, label="Reduction (e- gain)"),
            mlines.Line2D([], [], color=_CORAL, lw=2.2, marker="<", ms=6, label="Oxidation (e- loss)"),
            mlines.Line2D([], [], color=_INK, lw=0, marker="D", ms=5.5, label="Initial x0 mark"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.505, 0.905), frameon=False,
                   ncol=5, handlelength=1.8, columnspacing=1.3, fontsize=8.8, labelcolor=_INK)

        # Panel 1 (Top Wide): Redox Bridge & Half-Cell Schematic
        ax1 = fig.add_axes([0.05, 0.525, 0.905, 0.335])
        ax1.set_facecolor("#FCFDFE")
        ax1.set_xlim(0.0, 10.0)
        ax1.set_ylim(0.0, 4.0)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_color("#CBD5E1")
            sp.set_linewidth(1.0)

        # Salt-bridge bus line at y=3.48 (clear unobstructed channel above beakers!)
        bus_y = 3.48
        ax1.plot([1.3, 8.7], [bus_y, bus_y], color=_SLATE, lw=3.2, solid_capstyle="round", zorder=2)
        if int(u["bridge_route"]) == 1:
            ax1.add_patch(mpatches.FancyBboxPatch((5.35, bus_y - 0.24), 1.55, 0.48,
                                                  boxstyle="round,pad=0.06", facecolor="#FEF3C7",
                                                  edgecolor=_AMBER, lw=1.6, zorder=4))
            ax1.text(6.125, bus_y, "Split Junction", color="#92400E", fontsize=8.2, weight="bold", ha="center", va="center", zorder=5)
        else:
            ax1.add_patch(mpatches.FancyBboxPatch((4.25, bus_y - 0.22), 1.50, 0.44,
                                                  boxstyle="round,pad=0.05", facecolor="#F1F5F9",
                                                  edgecolor=_SLATE, lw=1.3, zorder=4))
            ax1.text(5.0, bus_y, "Salt Bridge", color=_SLATE, fontsize=8.2, weight="bold", ha="center", va="center", zorder=5)

        cell_xs = [1.3, 3.75, 6.25, 8.7]
        cell_titles = ["Donor D  (1e- pool)", "Acceptor A [S1]  (2e- PCET)", "Acceptor B [S1]  (1e- rev)", "Fe3+/Fe2+ P [S2]  (1e-)"]
        cell_cols = [_PURPLE, _GREEN_DARK, _GREEN_DARK, _BLUE_DARK]
        cell_fills = ["#EDE9FE", _GREEN_PALE, _GREEN_PALE, _BLUE_PALE]
        for idx_c, cx in enumerate(cell_xs):
            # Beaker vessel positioned with label cleanly underneath (y=0.58..2.22)
            bw, bh = 1.52, 1.62
            bx0, by0 = cx - bw / 2.0, 0.58
            ax1.add_patch(mpatches.FancyBboxPatch((bx0, by0), bw, bh, boxstyle="round,pad=0.04",
                                                  facecolor="#FFFFFF", edgecolor=cell_cols[idx_c], lw=1.8, zorder=3))
            fill_h = bh * max(0.03, min(0.97, xs[idx_c]))
            ax1.add_patch(mpatches.Rectangle((bx0 + 0.03, by0 + 0.03), bw - 0.06, fill_h - 0.03,
                                             facecolor=cell_fills[idx_c], edgecolor="none", alpha=0.88, zorder=4))
            if idx_c == 1:
                ax1.add_patch(mpatches.Rectangle((bx0, by0 + bh * (tgt["xA"] - tol_ab)), bw, bh * 2 * tol_ab,
                                                 facecolor=_GREEN_FILL, alpha=0.32, edgecolor=_GREEN_DARK, lw=1.0, ls="--", zorder=5))
            elif idx_c == 2:
                ax1.add_patch(mpatches.Rectangle((bx0, by0 + bh * (tgt["xB"] - tol_ab)), bw, bh * 2 * tol_ab,
                                                 facecolor=_GREEN_FILL, alpha=0.32, edgecolor=_GREEN_DARK, lw=1.0, ls="--", zorder=5))
            elif idx_c == 3:
                ax1.add_patch(mpatches.Rectangle((bx0, by0 + bh * (tgt["xP"] - tol_p)), bw, bh * 2 * tol_p,
                                                 facecolor=_BLUE_FILL, alpha=0.32, edgecolor=_BLUE_DARK, lw=1.0, ls="--", zorder=5))
            ax1.plot([bx0 + 0.04, bx0 + bw - 0.04], [by0 + fill_h, by0 + fill_h], color=_INK, lw=2.0, zorder=6)
            ax1.scatter([bx0 + 0.16], [by0 + bh * x0[idx_c]], s=28, c=_INK, marker="D", zorder=7)
            ax1.text(cx, 0.24, cell_titles[idx_c], color=cell_cols[idx_c], fontsize=8.4, weight="bold", ha="center", va="center")

            # Unobstructed vertical electron-transfer stem from beaker top (2.26) to bus (3.42)
            q_val = dq[idx_c]
            y_top = bus_y - 0.08
            y_bot = by0 + bh + 0.10
            if abs(q_val) < 0.012:
                ax1.plot([cx, cx], [y_bot, y_top], color="#94A3B8", lw=1.8, ls=":", zorder=3)
            elif q_val > 0.0:
                ax1.annotate("", xy=(cx, y_bot), xytext=(cx, y_top),
                             arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", color=_GREEN_DARK, lw=2.4), zorder=6)
            else:
                ax1.annotate("", xy=(cx, y_top), xytext=(cx, y_bot),
                             arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", color=_CORAL, lw=2.4), zorder=6)
            n_beads = min(6, max(0, int(round(abs(q_val) / 0.12))))
            for b_i in range(n_beads):
                by = y_bot + 0.14 + b_i * ((y_top - y_bot - 0.28) / max(1, n_beads))
                ax1.scatter([cx + 0.22], [by], s=24, c=_GREEN_DARK if q_val > 0 else _CORAL, edgecolors="#FFFFFF", lw=0.6, zorder=7)

        # Panel 2 (Bottom-Left): Equilibrium Reduced-Fraction Bars with S1/S2 Bands
        ax2 = fig.add_axes([0.120, 0.095, 0.375, 0.365])
        _style_ax(ax2)
        ax2.set_title("Equilibrium Reduced Fractions  (Green=S1, Blue=S2)", color=_INK, fontsize=10.2, weight="bold", pad=6)
        y_pos = np.array([3.0, 2.0, 1.0, 0.0])
        bar_cols = ["#A78BFA", _GREEN_FILL, _GREEN_FILL, _BLUE_FILL]
        ax2.barh(y_pos, [v * 100.0 for v in xs], height=0.52, color=bar_cols, edgecolor=_INK, lw=1.0, zorder=3)
        # Shaded S1 / S2 target bands on rows A, B, P
        for row_y, center, hw, pale, dark in (
            (2.0, tgt["xA"], tol_ab, _GREEN_PALE, _GREEN_DARK),
            (1.0, tgt["xB"], tol_ab, _GREEN_PALE, _GREEN_DARK),
            (0.0, tgt["xP"], tol_p, _BLUE_PALE, _BLUE_DARK),
        ):
            ax2.add_patch(mpatches.Rectangle(((center - hw) * 100.0, row_y - 0.38), 2.0 * hw * 100.0, 0.76,
                                             facecolor=pale, edgecolor=dark, lw=1.3, alpha=0.65, zorder=2))
        # Dark terminal ticks and initial x0 diamond marks
        for i, yp in enumerate(y_pos):
            ax2.vlines(xs[i] * 100.0, yp - 0.30, yp + 0.30, color=_INK, lw=2.3, zorder=5)
            ax2.scatter([x0[i] * 100.0], [yp], s=36, c=_INK, marker="D", zorder=6)
            # Show shift arrow from x0 to x
            if abs(xs[i] - x0[i]) > 0.015:
                col_arr = _GREEN_DARK if xs[i] > x0[i] else _CORAL
                ax2.annotate("", xy=(xs[i] * 100.0, yp + 0.34), xytext=(x0[i] * 100.0, yp + 0.34),
                             arrowprops=dict(arrowstyle="-|>", color=col_arr, lw=1.4), zorder=6)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(["Donor D", "Acceptor A [S1]", "Acceptor B [S1]", "Fe P [S2]"], fontsize=9.0, weight="bold")
        ax2.set_xlim(0.0, 100.0)
        ax2.set_ylim(-0.6, 3.65)
        ax2.set_xlabel("Reduced Fraction (%)", color=_SLATE, fontsize=9.2)
        ax2.grid(False, axis="y")

        # Panel 3 (Bottom-Right): Nernst Equilibrium Curves x_i(u) vs Potential
        ax3 = fig.add_axes([0.555, 0.095, 0.400, 0.365])
        _style_ax(ax3)
        ax3.set_title("Nernst Half-Cell Response Curves & Equilibrium Potential", color=_INK, fontsize=10.2, weight="bold", pad=6)
        u_grid = np.linspace(-3.8, 2.2, 220)
        log_a = sim["log_a"]
        slopes = sim["slopes"]
        curve_styles = [
            ("D", _PURPLE, "--", 1.7),
            ("A [S1]", _GREEN_DARK, "-", 2.3),
            ("B [S1]", "#0D9488", "-.", 2.2),
            ("P [S2]", _BLUE_DARK, "-", 2.3),
        ]
        # Target horizontal bands
        ax3.axhspan((tgt["xA"] - tol_ab) * 100.0, (tgt["xA"] + tol_ab) * 100.0, color=_GREEN_PALE, alpha=0.45, zorder=1)
        ax3.axhspan((tgt["xB"] - tol_ab) * 100.0, (tgt["xB"] + tol_ab) * 100.0, color="#CCFBF1", alpha=0.45, zorder=1)
        ax3.axhspan((tgt["xP"] - tol_p) * 100.0, (tgt["xP"] + tol_p) * 100.0, color=_BLUE_PALE, alpha=0.55, zorder=1)
        for i, (lbl, col, ls, lw) in enumerate(curve_styles):
            ys = [100.0 * _sigmoid(log_a[i] - slopes[i] * float(ug)) for ug in u_grid]
            ax3.plot(u_grid, ys, color=col, ls=ls, lw=lw, label=lbl, zorder=4)
            ax3.scatter([sim["u_eq"]], [xs[i] * 100.0], s=42, c=col, edgecolors=_INK, lw=0.9, zorder=6)
        ax3.axvline(sim["u_eq"], color=_INK, lw=1.6, ls=":", zorder=5)
        ax3.set_xlim(-3.8, 2.2)
        ax3.set_ylim(0.0, 100.0)
        ax3.set_xlabel("Dimensionless Potential  u = F(E - E*) / RT₀", color=_SLATE, fontsize=9.0)
        ax3.set_ylabel("Reduced Fraction (%)", color=_SLATE, fontsize=9.0)
        ax3.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0, ncol=2)

        return save_figure(fig, out_path, ax=None)


def brg_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    tgt = scene["targets"]
    tol_ab_pct = round(float(scene["tol_ab"]) * 100.0, 1)
    tol_p_pct = round(float(scene["tol_p"]) * 100.0, 1)
    return f"""# TinyLab · `{scene['task_id']}` · Coupled Redox Bridge Repair

Inspect `/inputs/scene.png`, showing a four-cell buffered redox electron-transfer network (`Donor D`, `Acceptor A`, `Acceptor B`, and `Protected Fe3+/Fe2+ Reservoir P`):
- **Top panel**: Half-cell beakers connected through the shared salt bridge, with directional electron-transfer arrows (green = reduction / e- gain, coral = oxidation / e- loss) and stoichiometric electron beads.
- **Bottom-left**: Equilibrium reduced fractions (`%`) with initial-state diamonds (`x0`) and shaded target bands.
- **Bottom-right**: Nernst response curves vs dimensionless cell potential `u`, with the solved equilibrium line.

## Objectives
- **S1 — Repair Target (green)**: Restore `Acceptor A` to **{tgt['xA']*100:.1f} ± {tol_ab_pct}%**, restore `Acceptor B` to **{tgt['xB']*100:.1f} ± {tol_ab_pct}%**, AND **reverse Acceptor B's electron-transfer direction** so B gains electrons (green downward arrow, `x_B > x_B0`).
- **S2 — Protected Subsystem (blue)**: Keep `Protected Fe3+/Fe2+ Reservoir P` inside **{tgt['xP']*100:.1f} ± {tol_p_pct}%**.

## Controls (5 Continuous + 2 Categorical)
- `donor_precharge` (continuous `[-1.0, 1.0]`, default `0.0`): raises or lowers Donor D's initial reduced inventory.
- `pH` (continuous `[2.0, 11.0]`, default `7.0`): shifts proton-coupled equilibria (especially 2e- PCET Acceptor A).
- `ligand_activity` (continuous `[0.0, 2.0]`, default `0.0`): concentration/activity of the chosen masking chelator.
- `ionic_strength` (continuous `[0.05, 1.0]`, default `0.25`): buffer ionic strength (Debye-Huckel activity shift strongest on high-charge Fe3+/Fe2+).
- `temp_trim` (continuous `[-1.0, 1.0]`, default `0.0`): temperature trim (`±25 K` around `298.15 K`).
- `masking_ligand` (categorical `{{0, 1, 2}}`, default `0`): chelating ligand selector (`0`=Citrate, `1`=Oxalate, `2`=EDTA-A) with hidden selectivity across cells.
- `bridge_route` (binary `{{0, 1}}`, default `0`): `0`=Standard salt bridge, `1`=Split asymmetric junction bridge.

Raising `donor_precharge` alone repairs A and B but over-reduces protected Fe reservoir P; selective masking also partially suppresses A, requiring coordinated pH, ionic-strength, temperature, and bridge-routing compensation. Use `render_preview` at most **{previews}** times, then `submit` `{{"controls": {{...}}}}` with all seven named controls.
"""
