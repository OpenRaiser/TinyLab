"""Shared Closed-Loop Coupled Nonlinear Physical Actuator Model for TinyLab.

Every v3.2 task exposes `d = 8` named continuous physical controls `u in [-1, 1]^8`.
Under the hood (STRICTLY private on host, NEVER in container), the physical state obeys:

    x(u) = x_init + S * ((I + B) @ u + gamma * tanh(C @ u) + beta * (D @ u) * |u|)

v3.2 Stratified Coupling Regimes (built-in Construct Validity Ablation):
  - `moderate` (1/3 of tasks): Linear-coupled (gamma=0, beta=0, 2-3 off-diagonals B in [0.18, 0.34]).
  - `hard`     (1/3 of tasks): Moderate nonlinear-coupled (gamma in [0.14, 0.22], beta in [0.06, 0.12], 3 off-diagonals B in [0.24, 0.40]).
  - `extreme`  (1/3 of tasks): Dense strongly-nonlinear coupled (gamma in [0.26, 0.38], beta in [0.14, 0.22], 4 off-diagonals B in [0.28, 0.46]).

Audit #2 Fixes:
  - Off-diagonal coupling topology strictly HIDDEN from public prompts.
  - Strict JSON numeric validation in `parse_controls` (rejects bool and str).
  - Generator records realized displacement & Jacobian condition number diagnostics.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REGIME_CONFIGS: Dict[str, Dict[str, Any]] = {
    "moderate": {
        "scale_range": (0.75, 1.30),
        "n_prot_nbrs": (1, 2),
        "n_tot_nbrs": (2, 3),
        "coupling_strength": (0.18, 0.34),
        "gamma_range": (0.0, 0.0),
        "beta_range": (0.0, 0.0),
        "min_target_u": 0.30,
    },
    "hard": {
        "scale_range": (0.68, 1.38),
        "n_prot_nbrs": (2, 2),
        "n_tot_nbrs": (3, 3),
        "coupling_strength": (0.24, 0.40),
        "gamma_range": (0.14, 0.22),
        "beta_range": (0.06, 0.12),
        "min_target_u": 0.34,
    },
    "extreme": {
        "scale_range": (0.60, 1.50),
        "n_prot_nbrs": (2, 3),
        "n_tot_nbrs": (3, 4),
        "coupling_strength": (0.28, 0.46),
        "gamma_range": (0.26, 0.38),
        "beta_range": (0.14, 0.22),
        "min_target_u": 0.36,
    },
}


def _eval_eff(
    u: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    gamma: float,
    D: Optional[np.ndarray] = None,
    beta: float = 0.0,
) -> np.ndarray:
    d = len(u)
    val = (np.eye(d) + B) @ u
    if gamma != 0.0:
        val = val + gamma * np.tanh(C @ u)
    if D is not None and beta != 0.0:
        val = val + beta * (D @ u) * np.abs(u)
    return val


def sample_coupled_actuator(
    rng: random.Random,
    control_names: List[str],
    x_gt: Sequence[float],
    nominal_scales: Sequence[float],
    target_indices: Sequence[int],
    protected_indices: Sequence[int],
    difficulty: str = "hard",
    coupling_strength: Optional[Tuple[float, float]] = None,
    min_target_u: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a deterministic coupled actuator system under the requested difficulty regime."""
    cfg = REGIME_CONFIGS.get(difficulty, REGIME_CONFIGS["hard"])
    cs = coupling_strength if coupling_strength is not None else cfg["coupling_strength"]
    # Blend regime coupling bounds cleanly when caller overrides
    if difficulty in REGIME_CONFIGS:
        cs = cfg["coupling_strength"]
    min_tu = cfg["min_target_u"] if min_target_u is None else max(cfg["min_target_u"], min_target_u)

    d = len(control_names)
    assert len(x_gt) == d and len(nominal_scales) == d

    sr = cfg["scale_range"]
    S = [round(float(ns) * rng.uniform(sr[0], sr[1]), 4) for ns in nominal_scales]

    B = np.zeros((d, d), dtype=float)
    coupling_groups: Dict[str, List[str]] = {name: [] for name in control_names}
    for j in range(d):
        nbrs: List[int] = []
        if j in target_indices and protected_indices:
            k_p = rng.randint(cfg["n_prot_nbrs"][0], cfg["n_prot_nbrs"][1])
            p_pick = rng.sample(list(protected_indices), k=min(len(protected_indices), k_p))
            nbrs.extend(p_pick)
        others = [k for k in range(d) if k != j and k not in nbrs]
        if others:
            k_tot = rng.randint(cfg["n_tot_nbrs"][0], cfg["n_tot_nbrs"][1])
            k_extra = min(len(others), max(1, k_tot - len(nbrs)))
            nbrs.extend(rng.sample(others, k=k_extra))
        for i in nbrs:
            mag = rng.uniform(cs[0], cs[1])
            sign = rng.choice([-1.0, 1.0])
            B[i, j] = round(sign * mag, 4)
            coupling_groups[control_names[j]].append(control_names[i])

    C = np.zeros((d, d), dtype=float)
    D = np.zeros((d, d), dtype=float)
    for i in range(d):
        for j in rng.sample(range(d), k=min(d, 3)):
            C[i, j] = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.80, 1.45), 4)
        for j in rng.sample(range(d), k=min(d, 2)):
            D[i, j] = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.10), 4)
    gr = cfg["gamma_range"]
    br = cfg["beta_range"]
    gamma = round(rng.uniform(gr[0], gr[1]), 4) if gr[1] > 0.0 else 0.0
    beta = round(rng.uniform(br[0], br[1]), 4) if br[1] > 0.0 else 0.0

    z_desired = np.zeros(d, dtype=float)
    for i in target_indices:
        z_desired[i] = rng.choice([-1.0, 1.0]) * rng.uniform(min_tu, 0.70)
    for i in protected_indices:
        z_desired[i] = rng.uniform(-0.015, 0.015)

    A = np.eye(d) + B
    u_star = np.linalg.solve(A, z_desired)
    for _ in range(40):
        f_val = _eval_eff(u_star, B, C, gamma, D, beta) - z_desired
        if float(np.max(np.abs(f_val))) < 1e-11:
            break
        J = np.zeros((d, d), dtype=float)
        eps = 1e-6
        for k in range(d):
            du = np.zeros(d); du[k] = eps
            J[:, k] = (_eval_eff(u_star + du, B, C, gamma, D, beta) - _eval_eff(u_star - du, B, C, gamma, D, beta)) / (2.0 * eps)
        try:
            step = np.linalg.solve(J, f_val)
        except np.linalg.LinAlgError:
            break
        u_star = u_star - 0.8 * step

    max_abs = float(np.max(np.abs(u_star)))
    if max_abs > 0.88:
        u_star = u_star * (0.82 / max_abs)

    u_star = np.round(u_star, 5)
    eff_star = _eval_eff(u_star, B, C, gamma, D, beta)
    x_gt_arr = np.array(x_gt, dtype=float)
    S_arr = np.array(S, dtype=float)
    x_init_arr = x_gt_arr - S_arr * eff_star

    # Diagnostics for generator validity audit (Audit #2 P1)
    realized_target_disp = [abs(float(eff_star[i])) for i in target_indices]
    realized_prot_disp = [abs(float(eff_star[i])) for i in protected_indices]
    cond_A = float(np.linalg.cond(A))

    u_naive = np.zeros(d, dtype=float)
    for i in target_indices:
        u_naive[i] = float(np.clip((x_gt_arr[i] - x_init_arr[i]) / S_arr[i], -1.0, 1.0))

    return {
        "regime": difficulty,
        "control_names": list(control_names),
        "x_gt": [float(v) for v in x_gt_arr],
        "x_init": [float(v) for v in x_init_arr],
        "nominal_scales": [float(v) for v in nominal_scales],
        "S": S,
        "B": B.tolist(),
        "C": C.tolist(),
        "D": D.tolist(),
        "gamma": gamma,
        "beta": beta,
        "target_indices": list(target_indices),
        "protected_indices": list(protected_indices),
        "coupling_groups": coupling_groups,
        "u_oracle": {name: float(u_star[i]) for i, name in enumerate(control_names)},
        "u_naive": {name: float(round(u_naive[i], 5)) for i, name in enumerate(control_names)},
        "diagnostics": {
            "min_target_eff_disp": round(min(realized_target_disp), 4) if realized_target_disp else 0.0,
            "max_prot_eff_disp": round(max(realized_prot_disp), 4) if realized_prot_disp else 0.0,
            "cond_I_plus_B": round(cond_A, 3),
            "oracle_max_abs_u": round(float(np.max(np.abs(u_star))), 4),
        },
    }


def parse_controls(
    actuator: Dict[str, Any],
    submission: Any,
) -> Tuple[bool, str, Optional[np.ndarray]]:
    """Strict JSON schema validation (Audit #2 P2: rejects bool and numeric strings!)."""
    if not isinstance(submission, dict):
        return False, "submission must be a JSON object", None
    ctrl = submission.get("controls")
    if not isinstance(ctrl, dict):
        return False, "submission must contain 'controls' dict mapping control names to numbers in [-1, 1]", None
    names = actuator["control_names"]
    unknown = set(ctrl.keys()) - set(names)
    if unknown:
        return False, f"unknown control keys: {sorted(unknown)}", None
    if len(ctrl) == 0:
        return False, "controls dict cannot be empty", None
    u = np.zeros(len(names), dtype=float)
    for i, name in enumerate(names):
        if name not in ctrl:
            return False, f"missing required control '{name}'", None
        raw_v = ctrl[name]
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            return False, f"control '{name}' must be a JSON number (got {type(raw_v).__name__})", None
        v = float(raw_v)
        if not math.isfinite(v):
            return False, f"non-finite value for control '{name}'", None
        if not (-1.0 - 1e-6 <= v <= 1.0 + 1e-6):
            return False, f"control '{name}'={v} out of allowed range [-1.0, 1.0]", None
        u[i] = max(-1.0, min(1.0, v))
    return True, "ok", u


def eval_coupled_state(actuator: Dict[str, Any], u: np.ndarray) -> np.ndarray:
    x_init = np.array(actuator["x_init"], dtype=float)
    S = np.array(actuator["S"], dtype=float)
    B = np.array(actuator["B"], dtype=float)
    C = np.array(actuator["C"], dtype=float)
    gamma = float(actuator["gamma"])
    D = np.array(actuator["D"], dtype=float) if "D" in actuator else None
    beta = float(actuator.get("beta", 0.0))
    return x_init + S * _eval_eff(u, B, C, gamma, D, beta)


def format_coupling_table(actuator: Dict[str, Any], descriptions: Dict[str, str]) -> str:
    """Public control table (v3.2): discloses ONLY primary roles & range — off-diagonal coupling graph is HIDDEN!"""
    lines = [
        "| Control | Primary Component | Allowed Range |",
        "|---|---|---|",
    ]
    for name in actuator["control_names"]:
        lines.append(f"| `{name}` | {descriptions.get(name, name)} | `[-1.0, 1.0]` |")
    lines.append(
        "\n*Coupling Note*: Each control primarily drives its named component (with hidden per-dial gain variation) "
        "AND exerts **hidden signed cross-coupling** onto 2–4 unknown other components (potentially nonlinear). "
        "The exact coupling topology and gains are NOT disclosed."
    )
    return "\n".join(lines)
