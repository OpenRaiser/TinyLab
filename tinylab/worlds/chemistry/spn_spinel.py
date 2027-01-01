"""Family 20 (SPN): Spinel Crystal Defect Repair.

Partially inverted ZnAl2O4 cubic spinel (32 O2-, 8 tetrahedral T sites, 16 octahedral D
sites). Every oxygen coordinates one tetrahedron and three octahedra; this shared ligand
network mediates anisotropic elastic cross-talk between the marked repair tetrahedron T111
and the protected Al octahedron D400 (which share oxygen O200).

Heterogeneous Typed Controls (7 controls: 3 categorical + 4 continuous):
  - swap_pair_1, swap_pair_2, swap_pair_3 in {0, 1, 2, 3}: discrete Zn2+ <-> Al3+
    cation-exchange pair selectors (slot 1 anchored on T111).
  - strain_x, strain_y, strain_z in [-0.03, 0.03]: imposed axial lattice strains.
  - tet_relax_trim in [-0.03, 0.03]: tetrahedral-cage internal relaxation trim.

Dual Verification:
  - V_A (Analytic): exact 32 x (3x3) SPD harmonic equilibrium solver, periodic bond-length
    coordination, stoichiometry, inversion fraction, superlattice XRD intensities, and
    protected D400 bond/density tolerances.
  - V_B (Independent 3x3x3 Supercell + Raster Mask): explicitly tiles a 3^3 Cartesian
    supercell to verify periodic neighbor multiplicities, force-balance equilibrium, D400
    bond lengths, cell density, and rasterized XRD peak / D400 radial ring masks.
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

__all__ = ["generate_spn_instance", "render_spn_scene", "verify_spn", "spn_instruction"]

A0_ANG = 8.08  # ZnAl2O4 cubic lattice parameter (Angstrom)
F_ZN = 30.0
F_AL = 13.0
F_O = 8.0
HKL_LIST: Tuple[Tuple[int, int, int], ...] = ((2, 1, 0), (2, 1, 1), (1, 1, 0))
HKL_LABELS: Tuple[str, ...] = ("(210)", "(211)", "(110)")

SPN_SCHEMA: List[Dict[str, Any]] = [
    {"name": "swap_pair_1", "type": "categorical", "choices": [0, 1, 2, 3], "default": 0},
    {"name": "swap_pair_2", "type": "categorical", "choices": [0, 1, 2, 3], "default": 0},
    {"name": "swap_pair_3", "type": "categorical", "choices": [0, 1, 2, 3], "default": 0},
    {"name": "strain_x", "type": "continuous", "min": -0.03, "max": 0.03, "default": 0.0},
    {"name": "strain_y", "type": "continuous", "min": -0.03, "max": 0.03, "default": 0.0},
    {"name": "strain_z", "type": "continuous", "min": -0.03, "max": 0.03, "default": 0.0},
    {"name": "tet_relax_trim", "type": "continuous", "min": -0.03, "max": 0.03, "default": 0.0},
]

_LEVELS: Dict[str, Tuple[float, float, float, float]] = {
    # (tol_bond, tol_rho, tol_xrd_rel, tol_xrd_abs)
    "moderate": (0.0080, 0.0020, 0.14, 0.85),
    "hard": (0.0068, 0.0020, 0.11, 0.65),
    "extreme": (0.0056, 0.0020, 0.08, 0.50),
}


def _build_ideal_spinel() -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, List[List[Tuple[int, int, np.ndarray]]]]:
    """Construct exact idealized ZnAl2O4 coordinates (eighth-cell units) and O-cation bonds."""
    fcc = ((0, 0, 0), (0, 4, 4), (4, 0, 4), (4, 4, 0))
    t_coords = [((fx + s) % 8, (fy + s) % 8, (fz + s) % 8) for fx, fy, fz in fcc for s in (1, -1)]
    d_off = ((4, 4, 4), (4, 2, 2), (2, 4, 2), (2, 2, 4))
    d_coords = [((fx + dx) % 8, (fy + dy) % 8, (fz + dz) % 8) for fx, fy, fz in fcc for dx, dy, dz in d_off]
    o_coords = [
        (2 * i, 2 * j, 2 * k)
        for i in range(4)
        for j in range(4)
        for k in range(4)
        if (i + j + k) % 2 == 1
    ]
    t_arr = np.asarray(t_coords, dtype=float)
    d_arr = np.asarray(d_coords, dtype=float)
    o_arr = np.asarray(o_coords, dtype=float)
    d400_idx = d_coords.index((4, 0, 0))
    o200_idx = o_coords.index((2, 0, 0))

    # For each oxygen j, store its 4 bonded cations: (site_kind 0=T/1=D, site_idx, ref_bond_vec_ang)
    # ref_bond_vec points from cation i to oxygen j in Angstrom.
    scale = A0_ANG / 8.0
    o_neighbors: List[List[Tuple[int, int, np.ndarray]]] = []
    for j in range(32):
        nbrs: List[Tuple[int, int, np.ndarray]] = []
        for ti in range(8):
            diff = o_arr[j] - t_arr[ti]
            diff -= 8.0 * np.round(diff / 8.0)
            if abs(float(np.dot(diff, diff)) - 3.0) < 1e-6:
                nbrs.append((0, ti, diff * scale))
        for di in range(16):
            diff = o_arr[j] - d_arr[di]
            diff -= 8.0 * np.round(diff / 8.0)
            if abs(float(np.dot(diff, diff)) - 4.0) < 1e-6:
                nbrs.append((1, di, diff * scale))
        o_neighbors.append(nbrs)
    return t_arr, d_arr, o_arr, d400_idx, o200_idx, o_neighbors


_T_EIGHTH, _D_EIGHTH, _O_EIGHTH, _D400_IDX, _O200_IDX, _O_NBRS = _build_ideal_spinel()
_T_FRAC = _T_EIGHTH / 8.0
_D_FRAC = _D_EIGHTH / 8.0
_O_FRAC = _O_EIGHTH / 8.0

# Precompute the 6 oxygen bonds of protected octahedron D400, ordered by (+x,-x,+y,-y,+z,-z)
def _build_d400_bonds() -> List[Tuple[int, np.ndarray, str]]:
    axis_order = {
        (1, 0, 0): "+x", (-1, 0, 0): "-x",
        (0, 1, 0): "+y", (0, -1, 0): "-y",
        (0, 0, 1): "+z", (0, 0, -1): "-z",
    }
    bonds: List[Tuple[int, np.ndarray, str]] = []
    for oj, nbrs in enumerate(_O_NBRS):
        for kind, idx, vec in nbrs:
            if kind == 1 and idx == _D400_IDX:
                unit = tuple(int(round(c / np.linalg.norm(vec))) for c in vec)
                bonds.append((oj, vec, axis_order[unit]))
    order = ["+x", "-x", "+y", "-y", "+z", "-z"]
    bonds.sort(key=lambda item: order.index(item[2]))
    return bonds


_D400_BONDS = _build_d400_bonds()
_D400_O_SET = {oj for oj, _, _ in _D400_BONDS}
_T_TOUCH_D400 = sorted({
    ti for oj in _D400_O_SET for kind, ti, _ in _O_NBRS[oj] if kind == 0
})
_D_TOUCH_D400 = sorted({
    di for oj in _D400_O_SET for kind, di, _ in _O_NBRS[oj] if kind == 1 and di != _D400_IDX
})


def _occupancy_from_controls(scene: Dict[str, Any], u: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean inversion masks: t_is_al (len 8), d_is_zn (len 16)."""
    t_is_al = np.zeros(8, dtype=bool)
    d_is_zn = np.zeros(16, dtype=bool)
    slots = scene["swap_slots"]
    for slot_idx, cname in enumerate(("swap_pair_1", "swap_pair_2", "swap_pair_3")):
        choice = int(u[cname])
        if choice > 0:
            ti, di = slots[slot_idx][choice - 1]
            t_is_al[ti] = True
            d_is_zn[di] = True
    return t_is_al, d_is_zn


def _solve_harmonic(
    scene: Dict[str, Any],
    u: Dict[str, Any],
    t_is_al: np.ndarray,
    d_is_zn: np.ndarray,
) -> Dict[str, Any]:
    """Exact 32 x (3x3) SPD harmonic relaxation, coordination, bond drifts, density, and XRD."""
    h = scene["hidden"]
    ex = float(u["strain_x"])
    ey = float(u["strain_y"])
    ez = float(u["strain_z"])
    tau = float(u["tet_relax_trim"])
    strain = np.array([ex, ey, ez], dtype=float)

    k_t_zn = float(h["k_t_zn"])
    k_t_al = float(h["k_t_al"])
    k_d_al = float(h["k_d_al"])
    k_d_zn = float(h["k_d_zn"])
    m_t_al = float(h["m_t_al"])
    m_d_zn = float(h["m_d_zn"])
    beta_t = float(h["beta_t"])
    beta_d = float(h["beta_d"])
    lam = float(h["lam"])

    u_ox = np.zeros((32, 3), dtype=float)
    eye3 = np.eye(3, dtype=float)
    for j in range(32):
        A = lam * eye3
        b = np.zeros(3, dtype=float)
        for kind, idx, dvec in _O_NBRS[j]:
            dlen = float(np.linalg.norm(dvec))
            dhat = dvec / dlen
            if kind == 0:
                if t_is_al[idx]:
                    ki = k_t_al
                    mi = m_t_al + beta_t * tau
                else:
                    ki = k_t_zn
                    mi = beta_t * tau
            else:
                if d_is_zn[idx]:
                    ki = k_d_zn
                    mi = m_d_zn + beta_d * tau
                else:
                    ki = k_d_al
                    mi = beta_d * tau
            A = A + ki * np.outer(dhat, dhat)
            ed = strain * dvec
            b = b + ki * (mi * dlen - float(np.dot(dhat, ed))) * dhat
        u_ox[j] = np.linalg.solve(A, b)

    # Protected D400 six bond lengths & relative drifts
    d400_drifts: List[float] = []
    d400_lengths: List[float] = []
    for oj, dvec, _ in _D400_BONDS:
        d0 = float(np.linalg.norm(dvec))
        d_def = (1.0 + strain) * dvec + u_ox[oj]
        d1 = float(np.linalg.norm(d_def))
        d400_lengths.append(d1)
        d400_drifts.append((d1 - d0) / d0)

    # Periodic coordination check across all 8 T and 16 D sites
    t_coord = [0] * 8
    d_coord = [0] * 16
    for j in range(32):
        for kind, idx, dvec in _O_NBRS[j]:
            d1 = float(np.linalg.norm((1.0 + strain) * dvec + u_ox[j]))
            if kind == 0 and 1.35 <= d1 <= 2.15:
                t_coord[idx] += 1
            elif kind == 1 and 1.55 <= d1 <= 2.32:
                d_coord[idx] += 1

    # Density drift from unit-cell volume scaling (mass conserved)
    vol_ratio = (1.0 + ex) * (1.0 + ey) * (1.0 + ez)
    rho_drift = (1.0 / vol_ratio) - 1.0

    # Superlattice XRD intensities in deformed fractional coordinates
    f_t = np.where(t_is_al, F_AL, F_ZN)
    f_d = np.where(d_is_zn, F_ZN, F_AL)
    f_o = np.full(32, F_O, dtype=float)
    o_frac_def = _O_FRAC + u_ox / (A0_ANG * (1.0 + strain)[None, :])

    xrd: List[float] = []
    for hkl in HKL_LIST:
        hv = np.asarray(hkl, dtype=float)
        sf = (
            np.sum(f_t * np.exp(2j * np.pi * (_T_FRAC @ hv)))
            + np.sum(f_d * np.exp(2j * np.pi * (_D_FRAC @ hv)))
            + np.sum(f_o * np.exp(2j * np.pi * (o_frac_def @ hv)))
        )
        xrd.append(float((abs(sf) ** 2) / 100.0))

    return {
        "t_is_al": t_is_al,
        "d_is_zn": d_is_zn,
        "u_ox": u_ox,
        "strain": strain,
        "d400_drifts": d400_drifts,
        "d400_lengths": d400_lengths,
        "max_d400_drift": max(abs(x) for x in d400_drifts),
        "rho_drift": float(rho_drift),
        "t_coord": t_coord,
        "d_coord": d_coord,
        "n_zn": int(np.sum(~t_is_al) + np.sum(d_is_zn)),
        "n_al": int(np.sum(t_is_al) + np.sum(~d_is_zn)),
        "inv_count": int(np.sum(t_is_al)),
        "t111_inverted": bool(t_is_al[0]),
        "xrd": xrd,
    }


def _verify_b_supercell_and_masks(
    scene: Dict[str, Any],
    u: Dict[str, Any],
    t_is_al: np.ndarray,
    d_is_zn: np.ndarray,
    u_ox: np.ndarray,
) -> Tuple[bool, bool, Dict[str, Any]]:
    """Independent V_B: 3x3x3 Cartesian supercell geometry, force balance, and raster masks."""
    h = scene["hidden"]
    ex, ey, ez = float(u["strain_x"]), float(u["strain_y"]), float(u["strain_z"])
    tau = float(u["tet_relax_trim"])
    lat = np.diag([A0_ANG * (1.0 + ex), A0_ANG * (1.0 + ey), A0_ANG * (1.0 + ez)])
    lat_ref = np.diag([A0_ANG, A0_ANG, A0_ANG])

    # Tile 3x3x3 periodic images in Cartesian space (shifts in {-1, 0, +1}^3)
    shifts = np.array([(ix, iy, iz) for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)], dtype=float)
    o_central = _O_FRAC @ lat + u_ox
    t_central = _T_FRAC @ lat
    d_central = _D_FRAC @ lat

    o_super = (shifts[:, None, :] @ lat[None, :, :]) + o_central[None, :, :]
    o_super_flat = o_super.reshape(-1, 3)
    t_super_flat = ((shifts[:, None, :] @ lat[None, :, :]) + t_central[None, :, :]).reshape(-1, 3)
    d_super_flat = ((shifts[:, None, :] @ lat[None, :, :]) + d_central[None, :, :]).reshape(-1, 3)

    # Brute-force Euclidean coordination in 3x3x3 supercell
    t_dists = np.linalg.norm(t_central[:, None, :] - o_super_flat[None, :, :], axis=2)
    d_dists = np.linalg.norm(d_central[:, None, :] - o_super_flat[None, :, :], axis=2)
    t_cn_ok = bool(np.all(np.sum((t_dists >= 1.35) & (t_dists <= 2.15), axis=1) == 4))
    d_cn_ok = bool(np.all(np.sum((d_dists >= 1.55) & (d_dists <= 2.32), axis=1) == 6))

    # Verify every central oxygen has exactly 1 T and 3 D neighbors in the 3x3x3 supercell
    o_t_dists = np.linalg.norm(o_central[:, None, :] - t_super_flat[None, :, :], axis=2)
    o_d_dists = np.linalg.norm(o_central[:, None, :] - d_super_flat[None, :, :], axis=2)
    o_mult_ok = bool(
        np.all(np.sum((o_t_dists >= 1.35) & (o_t_dists <= 2.15), axis=1) == 1)
        and np.all(np.sum((o_d_dists >= 1.55) & (o_d_dists <= 2.32), axis=1) == 3)
    )

    # Independent equilibrium force-balance residual using supercell reference vectors (vectorized)
    o_ref_central = _O_FRAC @ lat_ref
    t_ref_super = ((shifts[:, None, :] @ lat_ref[None, :, :]) + (_T_FRAC @ lat_ref)[None, :, :]).reshape(-1, 3)
    d_ref_super = ((shifts[:, None, :] @ lat_ref[None, :, :]) + (_D_FRAC @ lat_ref)[None, :, :]).reshape(-1, 3)
    strain = np.array([ex, ey, ez], dtype=float)
    ref_t_len = math.sqrt(3.0) * A0_ANG / 8.0
    ref_d_len = 2.0 * A0_ANG / 8.0

    # Precompute all pairwise differences from central oxygens to supercell cations
    dt_mat = o_ref_central[:, None, :] - t_ref_super[None, :, :]  # (32, 216, 3)
    dt_nrm = np.linalg.norm(dt_mat, axis=2)
    t_oj, t_hit = np.where(np.abs(dt_nrm - ref_t_len) < 1e-4)

    dd_mat = o_ref_central[:, None, :] - d_ref_super[None, :, :]  # (32, 432, 3)
    dd_nrm = np.linalg.norm(dd_mat, axis=2)
    d_oj, d_hit = np.where(np.abs(dd_nrm - ref_d_len) < 1e-4)

    grads = 2.0 * float(h["lam"]) * u_ox
    k_t_al, k_t_zn = float(h["k_t_al"]), float(h["k_t_zn"])
    k_d_al, k_d_zn = float(h["k_d_al"]), float(h["k_d_zn"])
    m_t_al, m_d_zn = float(h["m_t_al"]), float(h["m_d_zn"])
    beta_t, beta_d = float(h["beta_t"]), float(h["beta_d"])

    for oj, hit in zip(t_oj.tolist(), t_hit.tolist()):
        ti = hit % 8
        dvec = dt_mat[oj, hit]
        dhat = dvec / ref_t_len
        ki = k_t_al if t_is_al[ti] else k_t_zn
        mi = (m_t_al if t_is_al[ti] else 0.0) + beta_t * tau
        grads[oj] += 2.0 * ki * (float(np.dot(dhat, strain * dvec + u_ox[oj])) - mi * ref_t_len) * dhat

    for oj, hit in zip(d_oj.tolist(), d_hit.tolist()):
        di = hit % 16
        dvec = dd_mat[oj, hit]
        dhat = dvec / ref_d_len
        ki = k_d_zn if d_is_zn[di] else k_d_al
        mi = (m_d_zn if d_is_zn[di] else 0.0) + beta_d * tau
        grads[oj] += 2.0 * ki * (float(np.dot(dhat, strain * dvec + u_ox[oj])) - mi * ref_d_len) * dhat

    max_grad = float(np.max(np.abs(grads)))
    force_eq_ok = max_grad < 1e-7

    # Independent D400 six bond lengths from supercell neighbor distances
    d400_d_super = np.sort(d_dists[_D400_IDX])[:6]
    ref_d_bond = 2.0 * A0_ANG / 8.0
    d400_drifts_b = (d400_d_super - ref_d_bond) / ref_d_bond
    tol_bond = float(scene["tol_bond"])
    tol_rho = float(scene["tol_rho"])

    # Rasterized polar ring mask check for protected D400 cage bonds
    grid_n = 201
    lim = 0.020
    xs = np.linspace(-lim, lim, grid_n)
    gx, gy = np.meshgrid(xs, xs)
    r_grid = np.hypot(gx, gy)
    r0 = 0.010  # nominal center radius on ring plot
    permitted_ring = (r_grid >= r0 - tol_bond) & (r_grid <= r0 + tol_bond)
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring_ok = True
    for k, dr in enumerate(d400_drifts_b):
        rad = r0 + float(dr)
        px = rad * math.cos(float(angles[k]))
        py = rad * math.sin(float(angles[k]))
        ix = int(round((px + lim) / (2.0 * lim) * (grid_n - 1)))
        iy = int(round((py + lim) / (2.0 * lim) * (grid_n - 1)))
        if not (0 <= ix < grid_n and 0 <= iy < grid_n and permitted_ring[iy, ix]):
            ring_ok = False
    bond_ok_b = bool(np.all(np.abs(d400_drifts_b) <= tol_bond)) and ring_ok

    # Independent supercell volume / density check
    vol_super = float(np.linalg.det(3.0 * lat))
    vol_ref_super = float(np.linalg.det(3.0 * lat_ref))
    rho_drift_b = (vol_ref_super / vol_super) - 1.0
    rho_ok_b = abs(rho_drift_b) <= tol_rho

    # Independent XRD intensity evaluation + 1D spectral peak mask check
    inv_lat = np.linalg.inv(lat)
    o_frac_b = o_central @ inv_lat
    f_t = np.where(t_is_al, F_AL, F_ZN)
    f_d = np.where(d_is_zn, F_ZN, F_AL)
    f_o = np.full(32, F_O, dtype=float)
    xrd_targets = scene["xrd_targets"]
    xrd_tols = scene["xrd_tols"]
    xrd_ok_b = True
    xrd_b_vals: List[float] = []
    # Rasterize peak heights onto a 400-pixel intensity axis [0, ymax]
    ymax = max(12.0, max(xrd_targets) * 1.6 + 8.0)
    y_pix = np.linspace(0.0, ymax, 401)
    for k, hkl in enumerate(HKL_LIST):
        hv = np.asarray(hkl, dtype=float)
        # Real/imag cosine+sine formulation (distinct from complex exp in V_A)
        ph_t = 2.0 * np.pi * (_T_FRAC @ hv)
        ph_d = 2.0 * np.pi * (_D_FRAC @ hv)
        ph_o = 2.0 * np.pi * (o_frac_b @ hv)
        re = float(np.dot(f_t, np.cos(ph_t)) + np.dot(f_d, np.cos(ph_d)) + np.dot(f_o, np.cos(ph_o)))
        im = float(np.dot(f_t, np.sin(ph_t)) + np.dot(f_d, np.sin(ph_d)) + np.dot(f_o, np.sin(ph_o)))
        ival = (re * re + im * im) / 100.0
        xrd_b_vals.append(ival)
        lo = max(0.0, float(xrd_targets[k]) - float(xrd_tols[k]))
        hi = float(xrd_targets[k]) + float(xrd_tols[k])
        band_mask = (y_pix >= lo) & (y_pix <= hi)
        ip = int(np.clip(round(ival / ymax * (len(y_pix) - 1)), 0, len(y_pix) - 1))
        if not (lo <= ival <= hi and bool(band_mask[ip])):
            xrd_ok_b = False

    stoich_ok = (int(np.sum(~t_is_al) + np.sum(d_is_zn)) == 8) and (int(np.sum(t_is_al) + np.sum(~d_is_zn)) == 16)
    inv_ok = (int(np.sum(t_is_al)) == 3) and bool(t_is_al[0])

    s1_b = stoich_ok and inv_ok and t_cn_ok and d_cn_ok and o_mult_ok and xrd_ok_b
    s2_b = bond_ok_b and rho_ok_b
    vb_pass = bool(s1_b and s2_b and force_eq_ok)
    fidelity = bool(force_eq_ok and o_mult_ok)
    return vb_pass, fidelity, {
        "supercell_max_grad": round(max_grad, 10),
        "supercell_o_mult_ok": o_mult_ok,
        "supercell_max_d400_drift": round(float(np.max(np.abs(d400_drifts_b))), 6),
        "supercell_rho_drift": round(float(rho_drift_b), 6),
        "supercell_xrd": [round(v, 3) for v in xrd_b_vals],
        "vb_s1": s1_b,
        "vb_s2": s2_b,
    }


def verify_spn(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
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

    t_is_al, d_is_zn = _occupancy_from_controls(scene, u)
    sim = _solve_harmonic(scene, u, t_is_al, d_is_zn)

    tol_bond = float(scene["tol_bond"])
    tol_rho = float(scene["tol_rho"])
    xrd_targets = scene["xrd_targets"]
    xrd_tols = scene["xrd_tols"]

    stoich_ok = (sim["n_zn"] == 8) and (sim["n_al"] == 16)
    inv_ok = (sim["inv_count"] == 3) and sim["t111_inverted"]
    coord_ok = all(c == 4 for c in sim["t_coord"]) and all(c == 6 for c in sim["d_coord"])
    xrd_ok = all(abs(sim["xrd"][k] - float(xrd_targets[k])) <= float(xrd_tols[k]) for k in range(len(HKL_LIST)))
    s1_ok = bool(stoich_ok and inv_ok and coord_ok and xrd_ok)

    bond_ok = sim["max_d400_drift"] <= tol_bond
    rho_ok = abs(sim["rho_drift"]) <= tol_rho
    s2_ok = bool(bond_ok and rho_ok)
    va_pass = bool(s1_ok and s2_ok)

    vb_pass, fidelity, vb_info = _verify_b_supercell_and_masks(scene, u, t_is_al, d_is_zn, sim["u_ox"])
    return make_verdict(
        s0_valid=True,
        s1_local_fix=s1_ok,
        s2_preservation=s2_ok,
        s3_visual_fidelity=fidelity,
        verifier_a_pass=va_pass,
        verifier_b_pass=vb_pass,
        details={
            "inv_count": sim["inv_count"],
            "t111_inverted": sim["t111_inverted"],
            "coord_ok": coord_ok,
            "xrd": [round(v, 3) for v in sim["xrd"]],
            "xrd_ok": xrd_ok,
            "max_d400_drift": round(sim["max_d400_drift"], 6),
            "d400_drifts": [round(v, 6) for v in sim["d400_drifts"]],
            "rho_drift": round(sim["rho_drift"], 6),
            **vb_info,
        },
    )


def _solve_optimal_strain_and_trim(
    scene: Dict[str, Any],
    s1: int,
    s2: int,
    s3: int,
) -> Optional[Dict[str, Any]]:
    """Analytically compute deviatoric strain (ex+ey+ez=0) + tet_relax_trim to minimize D400 bond drift."""
    base_u = {
        "swap_pair_1": s1, "swap_pair_2": s2, "swap_pair_3": s3,
        "strain_x": 0.0, "strain_y": 0.0, "strain_z": 0.0, "tet_relax_trim": 0.0,
    }
    t_is_al, d_is_zn = _occupancy_from_controls(scene, base_u)
    sim0 = _solve_harmonic(scene, base_u, t_is_al, d_is_zn)
    r0 = np.asarray(sim0["d400_drifts"], dtype=float)

    # Parameterize volume-preserving deviatoric strain: ex = p0, ey = p1, ez = -(p0 + p1), tau = p2
    eps = 0.01
    basis = [
        {"strain_x": eps, "strain_y": 0.0, "strain_z": -eps, "tet_relax_trim": 0.0},
        {"strain_x": 0.0, "strain_y": eps, "strain_z": -eps, "tet_relax_trim": 0.0},
        {"strain_x": 0.0, "strain_y": 0.0, "strain_z": 0.0, "tet_relax_trim": eps},
    ]
    J = np.zeros((6, 3), dtype=float)
    for col, delta in enumerate(basis):
        u_try = dict(base_u, **delta)
        sim_d = _solve_harmonic(scene, u_try, t_is_al, d_is_zn)
        J[:, col] = (np.asarray(sim_d["d400_drifts"], dtype=float) - r0) / eps

    # Ridge-regularized least squares for p = (ex, ey, tau)
    A = J.T @ J + 1e-4 * np.eye(3)
    p = -np.linalg.solve(A, J.T @ r0)
    ex, ey, tau = float(p[0]), float(p[1]), float(p[2])
    # Exact volume conservation: (1+ex)(1+ey)(1+ez) = 1
    ez = 1.0 / ((1.0 + ex) * (1.0 + ey)) - 1.0
    if max(abs(ex), abs(ey), abs(ez), abs(tau)) > 0.026:
        return None
    return {
        "swap_pair_1": s1,
        "swap_pair_2": s2,
        "swap_pair_3": s3,
        "strain_x": round(ex, 5),
        "strain_y": round(ey, 5),
        "strain_z": round(ez, 5),
        "tet_relax_trim": round(tau, 5),
    }


def generate_spn_instance(idx: int, difficulty: str = "moderate", max_previews: int = 3) -> Dict[str, Any]:
    tol_bond, tol_rho, tol_xrd_rel, tol_xrd_abs = _LEVELS[difficulty]
    seed = stable_seed("SPN", idx, salt=f"visrepair_v5_{difficulty}")
    avail_d = [i for i in range(16) if i != _D400_IDX]
    d_touch_set = set(_D_TOUCH_D400)
    d_far = [i for i in avail_d if i not in d_touch_set]

    for attempt in range(400):
        rng = random.Random(seed + attempt)
        # Partition non-T111 T sites into slot 2 (3 sites) and slot 3 (3 sites)
        other_t = list(range(1, 8))
        rng.shuffle(other_t)
        t_slot2 = other_t[:3]
        t_slot3 = other_t[3:6]

        # Partition 9 distinct non-D400 D sites across slots 1, 2, 3
        d_touch_shuf = list(_D_TOUCH_D400)
        d_far_shuf = list(d_far)
        rng.shuffle(d_touch_shuf)
        rng.shuffle(d_far_shuf)
        # Mix touching and non-touching D sites across slots for rich elastic response
        d_pool = [
            d_touch_shuf[0], d_far_shuf[0], d_touch_shuf[1],
            d_far_shuf[1], d_touch_shuf[2], d_far_shuf[2],
            d_touch_shuf[3], d_far_shuf[3], d_far_shuf[4],
        ]
        swap_slots = [
            [[0, d_pool[0]], [0, d_pool[1]], [0, d_pool[2]]],
            [[t_slot2[0], d_pool[3]], [t_slot2[1], d_pool[4]], [t_slot2[2], d_pool[5]]],
            [[t_slot3[0], d_pool[6]], [t_slot3[1], d_pool[7]], [t_slot3[2], d_pool[8]]],
        ]

        # Hidden elastic stiffnesses and ionic-radius mismatches
        # Scaled so inversion creates ~1.0-1.5% D400 distortion (breaking S2),
        # while deviatoric strain + tetrahedral relaxation trim restore all 6 bonds < 0.45%.
        hidden = {
            "k_t_zn": round(rng.uniform(1.10, 1.50), 4),
            "k_t_al": round(rng.uniform(1.75, 2.35), 4),
            "k_d_al": round(rng.uniform(1.25, 1.70), 4),
            "k_d_zn": round(rng.uniform(0.90, 1.30), 4),
            "m_t_al": round(-rng.uniform(0.032, 0.048), 4),
            "m_d_zn": round(rng.uniform(0.022, 0.036), 4),
            "beta_t": round(rng.uniform(0.85, 1.35), 4),
            "beta_d": round(-rng.uniform(0.18, 0.42), 4),
            "lam": round(rng.uniform(0.22, 0.42), 4),
        }

        s1_star = rng.randint(1, 3)
        s2_star = rng.randint(1, 3)
        s3_star = rng.randint(1, 3)

        scene: Dict[str, Any] = {
            "task_id": f"SPN_{idx:03d}",
            "family": "SPN",
            "discipline": "C",
            "split_role": "Primary",
            "difficulty": difficulty,
            "version": "5.0.0",
            "provenance": "MUSE:C01",
            "max_previews": max_previews,
            "control_schema": SPN_SCHEMA,
            "swap_slots": swap_slots,
            "tol_bond": tol_bond,
            "tol_rho": tol_rho,
            "hidden": hidden,
            "xrd_targets": [0.0, 0.0, 0.0],
            "xrd_tols": [1.0, 1.0, 1.0],
        }

        u_star = _solve_optimal_strain_and_trim(scene, s1_star, s2_star, s3_star)
        if u_star is None:
            continue

        # Require meaningful continuous compensation (not near zero)
        if max(abs(u_star["strain_x"]), abs(u_star["strain_y"]), abs(u_star["strain_z"])) < 0.0035:
            continue

        u_naive = {
            "swap_pair_1": s1_star, "swap_pair_2": s2_star, "swap_pair_3": s3_star,
            "strain_x": 0.0, "strain_y": 0.0, "strain_z": 0.0, "tet_relax_trim": 0.0,
        }
        t_al, d_zn = _occupancy_from_controls(scene, u_star)
        sim_star = _solve_harmonic(scene, u_star, t_al, d_zn)
        sim_naive = _solve_harmonic(scene, u_naive, t_al, d_zn)

        # Oracle must comfortably preserve D400; Naive must clearly damage D400
        if sim_star["max_d400_drift"] > 0.72 * tol_bond:
            continue
        if sim_naive["max_d400_drift"] < 1.22 * tol_bond:
            continue
        # Require non-trivial XRD signal on at least 2 reflections
        if sum(1 for v in sim_star["xrd"] if v >= 3.5) < 2:
            continue

        # Set XRD target windows centered on oracle intensities
        xrd_targets = [round(v, 3) for v in sim_star["xrd"]]
        xrd_tols = [round(max(tol_xrd_abs, tol_xrd_rel * v), 3) for v in sim_star["xrd"]]
        scene["xrd_targets"] = xrd_targets
        scene["xrd_tols"] = xrd_tols

        # Ensure every single discrete swap selector matters (fast analytic check first)
        discrete_unique = True
        for cname in ("swap_pair_1", "swap_pair_2", "swap_pair_3"):
            for alt in (0, 1, 2, 3):
                if alt == u_star[cname]:
                    continue
                u_alt = dict(u_star)
                u_alt[cname] = alt
                ta_a, dz_a = _occupancy_from_controls(scene, u_alt)
                if int(np.sum(ta_a)) == 3 and bool(ta_a[0]):
                    sim_a = _solve_harmonic(scene, u_alt, ta_a, dz_a)
                    if all(abs(sim_a["xrd"][k] - xrd_targets[k]) <= xrd_tols[k] for k in range(len(HKL_LIST))):
                        discrete_unique = False
                        break
            if not discrete_unique:
                break
        if not discrete_unique:
            continue

        # Fast local continuous perturbation robustness around oracle
        robust = True
        for ck in ("strain_x", "strain_y", "strain_z", "tet_relax_trim"):
            for dval in (-0.0004, 0.0004):
                u_p = dict(u_star)
                u_p[ck] = max(-0.03, min(0.03, u_p[ck] + dval))
                sim_p = _solve_harmonic(scene, u_p, t_al, d_zn)
                if (
                    sim_p["max_d400_drift"] > 0.92 * tol_bond
                    or abs(sim_p["rho_drift"]) > 0.92 * tol_rho
                    or not all(abs(sim_p["xrd"][k] - xrd_targets[k]) <= 0.95 * xrd_tols[k] for k in range(len(HKL_LIST)))
                ):
                    robust = False
                    break
            if not robust:
                break
        if not robust:
            continue

        # Final authoritative dual verification gate (V_A + V_B)
        v_star = verify_spn(scene, {"controls": u_star})
        v_def = verify_spn(scene, {"controls": default_controls_from_schema(SPN_SCHEMA)})
        v_nai = verify_spn(scene, {"controls": u_naive})
        if not (v_star["s4_pass"] and v_star["verifier_agree"]):
            continue
        if not (v_def["s2_preservation"] and not v_def["s1_local_fix"]):
            continue
        if not (v_nai["s1_local_fix"] and not v_nai["s2_preservation"] and v_nai["collateral_damage"]):
            continue

        scene["oracle_submission"] = {"controls": u_star}
        scene["naive_submission"] = {"controls": u_naive}
        return scene

    raise RuntimeError(f"Failed to generate SPN instance idx={idx}, difficulty={difficulty}")


# --- Publication-Grade Multi-Panel Visualization ---
_INK = "#0F172A"
_SLATE = "#475569"
_GREEN_DARK = "#047857"
_GREEN_FILL = "#34D399"
_GREEN_PALE = "#D1FAE5"
_BLUE_DARK = "#1D4ED8"
_BLUE_FILL = "#60A5FA"
_BLUE_PALE = "#DBEAFE"
_ZN_COLOR = "#6366F1"
_AL_COLOR = "#F59E0B"
_O_COLOR = "#DC2626"


def _proj_111(coords_frac: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal projection onto the (111) crystal plane."""
    e1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    e2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    return coords_frac @ e1, coords_frac @ e2


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FCFDFE")
    ax.set_axisbelow(True)
    ax.grid(color="#E2E8F0", linewidth=0.7)
    ax.tick_params(colors=_SLATE, labelsize=8.5, length=3)
    for sp in ax.spines.values():
        sp.set_color("#94A3B8")
        sp.set_linewidth(0.85)


def render_spn_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    u = default_controls_from_schema(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = parse_typed_controls(scene["control_schema"], submission)
        if ok:
            u = parsed

    t_is_al, d_is_zn = _occupancy_from_controls(scene, u)
    sim = _solve_harmonic(scene, u, t_is_al, d_is_zn)
    strain = sim["strain"]
    u_ox = sim["u_ox"]
    o_frac_def = _O_FRAC + u_ox / (A0_ANG * (1.0 + strain)[None, :])

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.0, 7.4), dpi=100, facecolor="#FFFFFF")
        fig.text(0.055, 0.955, "Spinel Crystal Defect Repair  (ZnAl2O4)", color=_INK, fontsize=15.5, weight="bold", va="center")
        fig.text(0.955, 0.955, f"{scene['task_id']}  |  swaps=({u['swap_pair_1']},{u['swap_pair_2']},{u['swap_pair_3']})",
                 color=_SLATE, fontsize=10.5, weight="bold", ha="right", va="center")

        handles = [
            mlines.Line2D([], [], color=_ZN_COLOR, lw=0, marker="o", ms=7.5, markeredgecolor=_INK, label="Zn2+"),
            mlines.Line2D([], [], color=_AL_COLOR, lw=0, marker="s", ms=7.2, markeredgecolor=_INK, label="Al3+"),
            mlines.Line2D([], [], color=_O_COLOR, lw=0, marker="o", ms=4.5, alpha=0.8, label="O2-"),
            mpatches.Patch(facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.2, label="S1 Repair Target (T111 / XRD)"),
            mpatches.Patch(facecolor=_BLUE_PALE, edgecolor=_BLUE_DARK, lw=1.2, label="S2 Protected (D400 / Density)"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.505, 0.905), frameon=False,
                   ncol=5, handlelength=1.8, columnspacing=1.5, fontsize=9.0, labelcolor=_INK)

        # Panel 1 (Top-Left): [001] Projection with periodic ghost neighbors
        ax1 = fig.add_axes([0.065, 0.505, 0.385, 0.345])
        _style_ax(ax1)
        ax1.set_aspect("equal", adjustable="box")
        ax1.set_title("[001] Unit-Cell Projection & Periodic Ghosts", color=_INK, fontsize=10.5, weight="bold", pad=6)
        ax1.set_xlim(-0.18, 1.18)
        ax1.set_ylim(-0.18, 1.18)
        ax1.set_xlabel("x / a", color=_SLATE, fontsize=9)
        ax1.set_ylabel("y / b", color=_SLATE, fontsize=9)
        # Unit cell frame
        ax1.add_patch(mpatches.Rectangle((0.0, 0.0), 1.0, 1.0, fill=False, edgecolor=_SLATE, lw=1.1, ls="--", zorder=1))

        # Periodic ghost atoms around boundaries
        for sx in (-1.0, 0.0, 1.0):
            for sy in (-1.0, 0.0, 1.0):
                if sx == 0.0 and sy == 0.0:
                    continue
                gx = _T_FRAC[:, 0] + sx
                gy = _T_FRAC[:, 1] + sy
                m = (gx >= -0.16) & (gx <= 1.16) & (gy >= -0.16) & (gy <= 1.16)
                if np.any(m):
                    ax1.scatter(gx[m], gy[m], s=32, c="#CBD5E1", edgecolors="#94A3B8", lw=0.6, alpha=0.55, zorder=2)

        # Shared bonds of T111 and D400 in [001]
        t111_xy = _T_FRAC[0, :2]
        d400_xy = _D_FRAC[_D400_IDX, :2]
        for oj, dvec, _ in _D400_BONDS:
            p2 = d400_xy + (dvec[:2] * (1.0 + strain[:2]) + u_ox[oj, :2]) / A0_ANG
            ax1.plot([d400_xy[0], p2[0]], [d400_xy[1], p2[1]], color=_BLUE_DARK, lw=1.8, alpha=0.75, zorder=3)
        for oj in range(32):
            for kind, idx, dvec in _O_NBRS[oj]:
                if kind == 0 and idx == 0:
                    p2 = t111_xy + (dvec[:2] * (1.0 + strain[:2]) + u_ox[oj, :2]) / A0_ANG
                    ax1.plot([t111_xy[0], p2[0]], [t111_xy[1], p2[1]], color=_GREEN_DARK, lw=1.8, alpha=0.75, zorder=3)

        # Plot O, D, T sites
        ax1.scatter(o_frac_def[:, 0], o_frac_def[:, 1], s=20, c=_O_COLOR, alpha=0.55, zorder=4)
        for di in range(16):
            col = _ZN_COLOR if d_is_zn[di] else _AL_COLOR
            mk = "o" if d_is_zn[di] else "s"
            ax1.scatter([_D_FRAC[di, 0]], [_D_FRAC[di, 1]], s=64 if di == _D400_IDX else 42,
                        c=col, marker=mk, edgecolors=_INK, lw=0.8, zorder=5)
        for ti in range(8):
            col = _AL_COLOR if t_is_al[ti] else _ZN_COLOR
            mk = "s" if t_is_al[ti] else "o"
            ax1.scatter([_T_FRAC[ti, 0]], [_T_FRAC[ti, 1]], s=86 if ti == 0 else 58,
                        c=col, marker=mk, edgecolors=_INK, lw=1.0, zorder=6)

        # Highlight rings for T111 (S1 green), D400 (S2 blue), and shared O200
        ax1.add_patch(mpatches.Circle(t111_xy, 0.085, fill=False, edgecolor=_GREEN_DARK, lw=2.2, zorder=7))
        ax1.text(t111_xy[0] + 0.095, t111_xy[1] + 0.05, "T111 [S1]", color=_GREEN_DARK, fontsize=8.5, weight="bold")
        ax1.add_patch(mpatches.Circle(d400_xy, 0.085, fill=False, edgecolor=_BLUE_DARK, lw=2.2, zorder=7))
        ax1.text(d400_xy[0] + 0.095, d400_xy[1] + 0.04, "D400 [S2]", color=_BLUE_DARK, fontsize=8.5, weight="bold")
        o200_xy = o_frac_def[_O200_IDX, :2]
        ax1.scatter([o200_xy[0]], [o200_xy[1]], s=54, facecolors="none", edgecolors=_O_COLOR, lw=1.8, zorder=8)
        ax1.text(o200_xy[0] - 0.02, o200_xy[1] - 0.11, "O200", color=_O_COLOR, fontsize=8, weight="bold", ha="center")

        # Panel 2 (Top-Right): [111] Crystal Plane Projection
        ax2 = fig.add_axes([0.555, 0.505, 0.385, 0.345])
        _style_ax(ax2)
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_title("[111] Projected Kagome/Triangular Layers", color=_INK, fontsize=10.5, weight="bold", pad=6)
        tx1, ty1 = _proj_111(_T_FRAC)
        dx1, dy1 = _proj_111(_D_FRAC)
        ox1, oy1 = _proj_111(o_frac_def)
        ax2.scatter(ox1, oy1, s=18, c=_O_COLOR, alpha=0.45, zorder=2)
        for di in range(16):
            col = _ZN_COLOR if d_is_zn[di] else _AL_COLOR
            mk = "o" if d_is_zn[di] else "s"
            ax2.scatter([dx1[di]], [dy1[di]], s=66 if di == _D400_IDX else 42, c=col, marker=mk,
                        edgecolors=_INK, lw=0.8, zorder=4)
        for ti in range(8):
            col = _AL_COLOR if t_is_al[ti] else _ZN_COLOR
            mk = "s" if t_is_al[ti] else "o"
            ax2.scatter([tx1[ti]], [ty1[ti]], s=86 if ti == 0 else 58, c=col, marker=mk,
                        edgecolors=_INK, lw=1.0, zorder=5)
        # Highlight T111 & D400 in [111]
        ax2.add_patch(mpatches.Circle((tx1[0], ty1[0]), 0.09, fill=False, edgecolor=_GREEN_DARK, lw=2.2, zorder=6))
        ax2.text(tx1[0] + 0.10, ty1[0] + 0.04, "T111", color=_GREEN_DARK, fontsize=8.5, weight="bold")
        ax2.add_patch(mpatches.Circle((dx1[_D400_IDX], dy1[_D400_IDX]), 0.09, fill=False, edgecolor=_BLUE_DARK, lw=2.2, zorder=6))
        ax2.text(dx1[_D400_IDX] + 0.10, dy1[_D400_IDX] - 0.06, "D400", color=_BLUE_DARK, fontsize=8.5, weight="bold")
        # Draw magnified oxygen displacement vectors on D400 oxygens
        for oj, _, _ in _D400_BONDS:
            du1, du2 = _proj_111(u_ox[oj : oj + 1] / A0_ANG)
            ax2.annotate(
                "", xy=(ox1[oj] + 18.0 * du1[0], oy1[oj] + 18.0 * du2[0]),
                xytext=(ox1[oj], oy1[oj]),
                arrowprops=dict(arrowstyle="->", color=_BLUE_DARK, lw=1.2), zorder=6,
            )
        ax2.set_xlim(-0.85, 0.85)
        ax2.set_ylim(-0.85, 0.85)
        ax2.set_xlabel("[1 -1 0] projection", color=_SLATE, fontsize=9)
        ax2.set_ylabel("[1 1 -2] projection", color=_SLATE, fontsize=9)

        # Panel 3 (Bottom-Left): Protected D400 Cage Bond-Length Ring + Density Bar (S2 Blue)
        ax3 = fig.add_axes([0.055, 0.085, 0.255, 0.335])
        ax3.set_facecolor("#FCFDFE")
        ax3.set_aspect("equal", adjustable="box")
        ax3.set_title("S2 Protected D400 Cage Rings", color=_BLUE_DARK, fontsize=10.2, weight="bold", pad=6)
        tol_b = float(scene["tol_bond"])
        r0 = 1.0
        scale_r = 35.0  # maps 0.01 (1%) drift -> 0.35 radial units
        r_in = max(0.15, r0 - tol_b * scale_r)
        r_out = r0 + tol_b * scale_r
        theta_c = np.linspace(0.0, 2.0 * np.pi, 240)
        ax3.fill(
            np.concatenate([r_out * np.cos(theta_c), r_in * np.cos(theta_c[::-1])]),
            np.concatenate([r_out * np.sin(theta_c), r_in * np.sin(theta_c[::-1])]),
            color=_BLUE_PALE, alpha=0.85, zorder=1,
        )
        ax3.plot(r_in * np.cos(theta_c), r_in * np.sin(theta_c), color=_BLUE_DARK, lw=1.2, ls="--", zorder=2)
        ax3.plot(r_out * np.cos(theta_c), r_out * np.sin(theta_c), color=_BLUE_DARK, lw=1.2, ls="--", zorder=2)
        ax3.plot(r0 * np.cos(theta_c), r0 * np.sin(theta_c), color=_SLATE, lw=0.9, ls=":", zorder=2)

        angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        pxs, pys = [], []
        for k, (_, _, lbl) in enumerate(_D400_BONDS):
            ang = float(angles[k])
            rad = np.clip(r0 + sim["d400_drifts"][k] * scale_r, 0.15, 1.72)
            px, py = rad * math.cos(ang), rad * math.sin(ang)
            pxs.append(px)
            pys.append(py)
            ax3.plot([0.0, 1.52 * math.cos(ang)], [0.0, 1.52 * math.sin(ang)], color="#CBD5E1", lw=0.8, zorder=1)
            ax3.text(1.66 * math.cos(ang), 1.66 * math.sin(ang), lbl, color=_SLATE, fontsize=8.5, weight="bold", ha="center", va="center")
        ax3.plot(pxs + [pxs[0]], pys + [pys[0]], color=_INK, lw=1.8, zorder=4)
        ax3.scatter(pxs, pys, s=46, c=_BLUE_FILL, edgecolors=_INK, lw=1.1, zorder=5)
        ax3.set_xlim(-1.85, 1.85)
        ax3.set_ylim(-1.85, 1.85)
        ax3.set_xticks([])
        ax3.set_yticks([])
        for sp in ax3.spines.values():
            sp.set_color("#94A3B8")

        # Panel 3b (Bottom-Center-Left): S2 Density Drift Gauge + S1 T-site Inversion Occupancy Strip
        ax3b = fig.add_axes([0.335, 0.085, 0.140, 0.335])
        _style_ax(ax3b)
        ax3b.set_title("S2 Density", color=_BLUE_DARK, fontsize=10.0, weight="bold", pad=6)
        tol_rho = float(scene["tol_rho"]) * 100.0  # percent
        rho_pct = sim["rho_drift"] * 100.0
        lim_rho = max(0.65, abs(rho_pct) * 1.25)
        ax3b.axhspan(-tol_rho, tol_rho, color=_BLUE_PALE, alpha=0.85, zorder=1)
        ax3b.axhline(-tol_rho, color=_BLUE_DARK, lw=1.1, ls="--", zorder=2)
        ax3b.axhline(tol_rho, color=_BLUE_DARK, lw=1.1, ls="--", zorder=2)
        ax3b.axhline(0.0, color=_SLATE, lw=0.8, ls=":", zorder=2)
        ax3b.bar([0.0], [rho_pct], width=0.45, color=_BLUE_FILL, edgecolor=_INK, lw=1.1, zorder=4)
        ax3b.hlines(rho_pct, -0.35, 0.35, color=_INK, lw=2.2, zorder=5)
        ax3b.set_xlim(-0.6, 0.6)
        ax3b.set_ylim(-lim_rho, lim_rho)
        ax3b.set_xticks([0.0])
        ax3b.set_xticklabels(["Δρ/ρ₀ (%)"])
        ax3b.grid(False, axis="x")

        # Panel 4 (Bottom-Right): S1 Superlattice XRD Spectrum + T-sublattice Inversion Strip
        ax4 = fig.add_axes([0.545, 0.085, 0.410, 0.255])
        _style_ax(ax4)
        ax4.set_title("S1 Superlattice XRD Reflections (Green = Target Bands)", color=_GREEN_DARK, fontsize=10.2, weight="bold", pad=6)
        centers = [1.0, 2.2, 3.4]
        x_spec = np.linspace(0.3, 4.1, 480)
        y_spec = np.zeros_like(x_spec)
        ymax = max(14.0, max(max(scene["xrd_targets"]), max(sim["xrd"])) * 1.32 + 4.0)
        for k, cx in enumerate(centers):
            lo = max(0.0, float(scene["xrd_targets"][k]) - float(scene["xrd_tols"][k]))
            hi = float(scene["xrd_targets"][k]) + float(scene["xrd_tols"][k])
            ax4.add_patch(mpatches.Rectangle((cx - 0.28, lo), 0.56, hi - lo, facecolor=_GREEN_PALE,
                                             edgecolor=_GREEN_DARK, lw=1.2, alpha=0.85, zorder=1))
            y_spec += sim["xrd"][k] * np.exp(-0.5 * ((x_spec - cx) / 0.095) ** 2)
            ax4.plot([cx - 0.18, cx + 0.18], [sim["xrd"][k], sim["xrd"][k]], color=_INK, lw=2.1, zorder=5)
        ax4.fill_between(x_spec, 0.0, y_spec, color=_GREEN_FILL, alpha=0.35, zorder=2)
        ax4.plot(x_spec, y_spec, color=_INK, lw=2.0, zorder=4)
        ax4.set_xlim(0.3, 4.1)
        ax4.set_ylim(0.0, ymax)
        ax4.set_xticks(centers)
        ax4.set_xticklabels(list(HKL_LABELS), fontsize=9.5, weight="bold")
        ax4.set_ylabel("Scaled Intensity |F|²/100", color=_SLATE, fontsize=8.8)

        # Mini strip above XRD showing 8 T-site occupancy slots (target: 3 Al including T111)
        ax4t = fig.add_axes([0.545, 0.375, 0.410, 0.055])
        ax4t.set_facecolor("#FFFFFF")
        ax4t.set_xlim(-0.5, 7.5)
        ax4t.set_ylim(0.0, 1.0)
        for ti in range(8):
            col = _AL_COLOR if t_is_al[ti] else _ZN_COLOR
            ec = _GREEN_DARK if ti == 0 else _INK
            lw = 2.0 if ti == 0 else 0.9
            ax4t.add_patch(mpatches.Rectangle((ti - 0.36, 0.14), 0.72, 0.72, facecolor=col, edgecolor=ec, lw=lw))
            lbl = "T111" if ti == 0 else f"T{ti}"
            ax4t.text(ti, 0.50, lbl, color="#FFFFFF" if not t_is_al[ti] else _INK,
                      fontsize=7.5, weight="bold", ha="center", va="center")
        ax4t.set_xticks([])
        ax4t.set_yticks([])
        ax4t.set_ylabel("T-sites", fontsize=8, color=_SLATE, rotation=0, labelpad=24, va="center")
        for sp in ax4t.spines.values():
            sp.set_visible(False)

        return save_figure(fig, out_path, ax=None)


def spn_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    tol_b_pct = round(float(scene["tol_bond"]) * 100.0, 2)
    tol_r_pct = round(float(scene["tol_rho"]) * 100.0, 2)
    return f"""# TinyLab · `{scene['task_id']}` · Spinel Crystal Defect Repair (ZnAl2O4)

Inspect `/inputs/scene.png`, showing a partially inverted cubic ZnAl2O4 spinel unit cell:
- **Top panels**: `[001]` unit-cell projection (with periodic ghost neighbors) and `[111]` projected layers. Shared oxygen `O200` bridges the marked repair tetrahedron `T111` (green ring) and the protected Al octahedron `D400` (blue ring).
- **Bottom-left (S2 Protected, blue)**: Polar bond-length ring diagram for all 6 bonds (`±x, ±y, ±z`) of `D400` against the blue permitted tolerance annulus (`±{tol_b_pct}%`), plus unit-cell density drift against its blue `±{tol_r_pct}%` band.
- **Bottom-right (S1 Repair Target, green)**: Superlattice XRD reflections `(210)`, `(211)`, `(110)` against green target intensity windows, plus the 8 tetrahedral site occupancy strip (`T111` highlighted).

## Objectives
- **S1 — Repair Target (green)**: Restore cation inversion fraction to **3/8** (3 Al3+ on tetrahedral T sites, **including `T111`**), preserve 4-fold/6-fold oxygen coordination and ZnAl2O4 stoichiometry, and align all three superlattice XRD peaks inside their green target bands.
- **S2 — Protected Subsystem (blue)**: Keep all six `D400`–O bond markers inside the blue tolerance annulus (`±{tol_b_pct}%`) and density drift inside `±{tol_r_pct}%`.

## Controls (3 Categorical + 4 Continuous)
- `swap_pair_1` (categorical `{{0, 1, 2, 3}}`, default `0`): exchange `T111` Zn2+ with one of 3 candidate octahedral Al3+ partners (`0` = no swap).
- `swap_pair_2` (categorical `{{0, 1, 2, 3}}`, default `0`): 2nd disjoint `(T, D)` cation-exchange pair (`0` = no swap).
- `swap_pair_3` (categorical `{{0, 1, 2, 3}}`, default `0`): 3rd disjoint `(T, D)` cation-exchange pair (`0` = no swap).
- `strain_x`, `strain_y`, `strain_z` (continuous `[-0.03, 0.03]`, default `0.0`): axial lattice strains. Pure hydrostatic strain violates the density band; deviatoric compensation is required.
- `tet_relax_trim` (continuous `[-0.03, 0.03]`, default `0.0`): tetrahedral-cage internal relaxation trim.

Inverting `T111` and two partner pairs alone repairs S1 but stretches shared-oxygen `D400` bonds outside the blue annulus. Use `render_preview` at most **{previews}** times, then `submit` a JSON object `{{"controls": {{...}}}}` with all seven named controls.
"""
