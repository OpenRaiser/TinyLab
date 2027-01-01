"""Family 26 (MIC): Dual-Cell Microscope Optical Recovery.

Inverted compound microscope model with 18 discrete optical configurations
(objective x condenser_mode x immersion_mode) and hidden turret azimuth
rotation, objective decentering, immersion lateral refraction shift, parfocal
and refractive-index spherical-aberration focus shifts, specimen tilt, stage
guideway z-runout, Petzval/quartic field curvature, off-axis coma, NA-dependent
diffraction/DOF trade-off, longitudinal spherical aberration with iris aperture,
and nonlinear iris-dependent radial vignetting.

Geometric trap: at the resolving objective M*, R_fov < M_eff*(D + r2) < R_fov + rho,
so perfectly centering the mitotic target cell inside the central reticle clips the
adjacent protected reference cell outside the circular field stop. Deliberate
off-centering, compromise focus across the curved/tilted coma surface, matched
immersion/condenser optics, balanced iris aperture, and lamp tuning are jointly
required.

Dual verification:
  - V_A: Exact inverted optical projection, Euclidean reticle & FOV containment,
         analytic PSF blur/Rayleigh resolution ratio, and local exposure inequalities.
  - V_B: Independent 260x260 2D image-plane raster synthesis with Gaussian PSF
         convolution, cross-chromatid valley/peak dip detection, exterior flood-fill
         closure check of the FOV-clipped reference cell rim, sub-pixel radial FWHM
         edge-spread measurement, and direct illumination-raster exposure sampling.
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
from scipy.ndimage import label as _nd_label

from ..common import make_verdict, save_figure, stable_seed
from ..controls import default_controls_from_schema, parse_typed_controls

__all__ = ["generate_mic_instance", "render_mic_scene", "verify_mic", "mic_instruction"]

FOV_R = 100.0
MAGS = (1.0, 2.25, 3.10)  # Objective 0 (10x Low), 1 (40x Mid), 2 (60x High)
# (reticle_r, res_ratio_min, b1_mult, b2_mult, b2_floor, exp_half_tol)
_LEVELS: Dict[str, Tuple[float, float, float, float, float, float]] = {
    "moderate": (30.0, 3.00, 1.18, 1.16, 0.14, 0.18),
    "hard":     (27.0, 3.15, 1.15, 1.12, 0.11, 0.14),
    "extreme":  (24.5, 3.30, 1.12, 1.09, 0.09, 0.11),
}
_RIM_MARGIN_VA = 3.2
_RIM_MARGIN_VB = 2.9
_EPS = 1e-9


def _schema() -> List[Dict[str, Any]]:
    return [
        {"name": "stage_x", "type": "continuous", "min": -60.0, "max": 60.0, "default": 0.0},
        {"name": "stage_y", "type": "continuous", "min": -60.0, "max": 60.0, "default": 0.0},
        {"name": "fine_focus", "type": "continuous", "min": -15.0, "max": 15.0, "default": 0.0},
        {"name": "iris_aperture", "type": "continuous", "min": 0.20, "max": 1.00, "default": 0.55},
        {"name": "lamp_intensity", "type": "continuous", "min": 0.25, "max": 2.50, "default": 1.00},
        {"name": "objective", "type": "categorical", "choices": [0, 1, 2], "default": 0},
        {"name": "condenser_mode", "type": "binary", "choices": [0, 1], "default": 0},
        {"name": "immersion_mode", "type": "categorical", "choices": [0, 1, 2], "default": 0},
    ]


def _parse(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        return parse_typed_controls(scene["control_schema"], submission)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid control values", {}


# ── Shared optical state helper (geometry + nonlinear aberrations + PSF + exposure) ──
def _optical_state(scene: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    h = scene["hidden"]
    m = int(u["objective"])
    c = int(u["condenser_mode"])
    im = int(u["immersion_mode"])

    sx, sy = float(u["stage_x"]), float(u["stage_y"])
    z = float(u["fine_focus"])
    a = float(u["iris_aperture"])
    lamp = float(u["lamp_intensity"])

    M_eff = MAGS[m] * float(h["imm_mag"][m][im])
    rot = float(h["turret_rot"][m])
    cr, sr = math.cos(rot), math.sin(rot)

    dm = h["decenter"][m]
    di = h["imm_shift"][m][im]
    x1, y1 = float(h["cell1_xy"][0]), float(h["cell1_xy"][1])
    x2, y2 = float(h["cell2_xy"][0]), float(h["cell2_xy"][1])

    # Inverted projection with hidden turret azimuth rotation and immersion refraction offset
    dx1, dy1 = x1 + sx, y1 + sy
    dx2, dy2 = x2 + sx, y2 + sy
    rx1, ry1 = dx1 * cr - dy1 * sr, dx1 * sr + dy1 * cr
    rx2, ry2 = dx2 * cr - dy2 * sr, dx2 * sr + dy2 * cr

    p1 = (float(dm[0]) + float(di[0]) - M_eff * rx1, float(dm[1]) + float(di[1]) - M_eff * ry1)
    p2 = (float(dm[0]) + float(di[0]) - M_eff * rx2, float(dm[1]) + float(di[1]) - M_eff * ry2)

    r1_fov = math.hypot(p1[0], p1[1])
    r2_fov = math.hypot(p2[0], p2[1])
    rho1 = r1_fov / FOV_R
    rho2 = r2_fov / FOV_R

    # Local focal plane: parfocal + immersion refractive-index focus shift + condenser shift
    # + specimen tilt + nonlinear stage guideway z-runout + Petzval/quartic field curvature
    # + asymmetric off-axis coma focal surface + longitudinal spherical aberration with iris
    z_base = (
        float(h["parfocal"][m])
        + float(h["imm_zshift"][m][im])
        + float(h["cond_zshift"][m][c])
        + float(h["sa_iris_z"][m][im]) * (a * a - 0.55 * 0.55)
    )
    tx, ty = float(h["tilt"][0]), float(h["tilt"][1])
    ro_x, ro_y = float(h["stage_runout"][0]), float(h["stage_runout"][1])
    ro_q = float(h["stage_runout_quad"])
    z_stage = ro_x * sx + ro_y * sy + ro_q * ((sx / 40.0) ** 2 + (sy / 40.0) ** 2)

    fcurv_eff = float(h["field_curv"][m]) * float(h["imm_fcurv"][m][im])
    q_curv = float(h["quartic_curv"][m])
    coma_ang = float(h["coma_ang"])
    cx_axis, cy_axis = math.cos(coma_ang), math.sin(coma_ang)
    coma_z_eff = float(h["coma_z"][m]) * float(h["imm_coma"][m][im])

    u1_dot = (p1[0] / FOV_R) * cx_axis + (p1[1] / FOV_R) * cy_axis
    u2_dot = (p2[0] / FOV_R) * cx_axis + (p2[1] / FOV_R) * cy_axis

    z1 = (
        z_base + tx * x1 + ty * y1 + z_stage
        + fcurv_eff * (rho1 * rho1 + q_curv * (rho1 ** 4))
        + coma_z_eff * u1_dot * (rho1 * rho1)
    )
    z2 = (
        z_base + tx * x2 + ty * y2 + z_stage
        + fcurv_eff * (rho2 * rho2 + q_curv * (rho2 ** 4))
        + coma_z_eff * u2_dot * (rho2 * rho2)
    )

    # NA-dependent diffraction, DOF, refractive-index spherical aberration, and off-axis coma PSF
    k_diff_eff = float(h["k_diff"][m]) * float(h["cond_diff"][m][c]) * float(h["imm_diff"][m][im])
    k_defoc_eff = float(h["k_defoc"][m]) * float(h["cond_defoc"][m][c]) * float(h["imm_defoc"][m][im])
    b_sa = float(h["sa_blur"][m][im]) * (a ** 1.55)
    coma_psf_eff = float(h["coma_psf"][m]) * float(h["imm_coma"][m][im])
    b_coma1 = coma_psf_eff * (a ** 1.75) * (rho1 ** 1.5)
    b_coma2 = coma_psf_eff * (a ** 1.75) * (rho2 ** 1.5)

    b1 = math.sqrt((k_diff_eff / a) ** 2 + (k_defoc_eff * a * (z - z1)) ** 2 + b_sa ** 2 + b_coma1 ** 2)
    b2 = math.sqrt((k_diff_eff / a) ** 2 + (k_defoc_eff * a * (z - z2)) ** 2 + b_sa ** 2 + b_coma2 ** 2)

    # Nonlinear iris-vignetting & detector-knee illumination model
    base_e = (
        (lamp ** 0.92)
        * float(h["cond_trans"][m][c])
        * float(h["imm_trans"][m][im])
        * (a ** 1.45) / (1.0 + 0.28 * a * a)
        * (M_eff ** -0.58)
    )
    vig_eff = (
        float(h["vig"][m])
        * float(h["cond_vig"][m][c])
        * float(h["imm_vig"][m][im])
        * (0.52 + 0.88 * (a ** 1.60))
    )
    e1 = base_e * max(0.05, 1.0 - vig_eff * min(1.35, rho1 * rho1 + 0.45 * (rho1 ** 4)))
    e2 = base_e * max(0.05, 1.0 - vig_eff * min(1.35, rho2 * rho2 + 0.45 * (rho2 ** 4)))

    return {
        "m": m, "c": c, "im": im, "M": M_eff,
        "p1": p1, "p2": p2, "r1_fov": r1_fov, "r2_fov": r2_fov,
        "z1": z1, "z2": z2, "b1": b1, "b2": b2,
        "e1": e1, "e2": e2, "base_e": base_e, "vig_eff": vig_eff,
        "gap_fov": M_eff * float(h["chrom_gap"]),
        "rod_half_fov": M_eff * float(h["chrom_half_len"]),
        "rad1_fov": M_eff * float(h["cell1_r"]),
        "rad2_fov": M_eff * float(h["cell2_r"]),
        "theta": float(h["chrom_theta"]) + rot,
    }


# ── V_A: Exact Analytic Optical Inequalities ──
def _verify_va(scene: Dict[str, Any], st: Dict[str, Any]) -> Tuple[bool, bool, Dict[str, Any]]:
    tgt = scene["targets"]
    rho = float(tgt["reticle_r"])
    gap_fov = st["gap_fov"]
    rod_h = st["rod_half_fov"]
    chrom_rad = math.hypot(0.5 * gap_fov, rod_h) + 1.2 * st["b1"]
    reticle_margin = rho - (st["r1_fov"] + chrom_rad)

    res_ratio = gap_fov / max(st["b1"], 1e-6)
    e1_ok = float(tgt["e1_min"]) <= st["e1"] <= float(tgt["e1_max"])
    s1 = (
        reticle_margin >= -_EPS
        and res_ratio >= float(tgt["res_ratio_min"]) - _EPS
        and st["b1"] <= float(tgt["b1_max"]) + _EPS
        and e1_ok
    )

    rim_margin = (FOV_R - _RIM_MARGIN_VA) - (st["r2_fov"] + st["rad2_fov"])
    e2_ok = float(tgt["e2_min"]) <= st["e2"] <= float(tgt["e2_max"])
    s2 = (
        rim_margin >= -_EPS
        and st["b2"] <= float(tgt["b2_max"]) + _EPS
        and e2_ok
    )
    return bool(s1), bool(s2), {
        "reticle_margin": round(reticle_margin, 3),
        "res_ratio": round(res_ratio, 3),
        "b1": round(st["b1"], 3),
        "e1": round(st["e1"], 3),
        "rim_margin": round(rim_margin, 3),
        "b2": round(st["b2"], 3),
        "e2": round(st["e2"], 3),
    }


# ── V_B: Independent 260x260 Sensor-Raster PSF + Flood-Fill + Line-Scan Verifier ──
_RASTER_N = 260
_RASTER_SPAN = 104.0


def _subpixel_fwhm(rs: np.ndarray, rp: np.ndarray) -> Optional[float]:
    peak_idx = int(np.argmax(rp))
    peak = float(rp[peak_idx])
    if peak <= 0.5:
        return None
    half = 0.5 * peak
    left_x: Optional[float] = None
    for k in range(peak_idx, 0, -1):
        if rp[k] >= half > rp[k - 1]:
            frac = (half - rp[k - 1]) / max(float(rp[k] - rp[k - 1]), 1e-12)
            left_x = float(rs[k - 1] + frac * (rs[k] - rs[k - 1]))
            break
    right_x: Optional[float] = None
    for k in range(peak_idx, len(rp) - 1):
        if rp[k] >= half > rp[k + 1]:
            frac = (half - rp[k + 1]) / max(float(rp[k] - rp[k + 1]), 1e-12)
            right_x = float(rs[k + 1] - frac * (rs[k + 1] - rs[k]))
            break
    if left_x is None or right_x is None or right_x <= left_x:
        return None
    return right_x - left_x


def _verify_vb_raster(scene: Dict[str, Any], st: Dict[str, Any]) -> Tuple[bool, bool, Dict[str, Any]]:
    tgt = scene["targets"]
    rho = float(tgt["reticle_r"])
    coords = np.linspace(-_RASTER_SPAN, _RASTER_SPAN, _RASTER_N)
    dx = coords[1] - coords[0]
    xx, yy = np.meshgrid(coords, coords)
    rr = np.hypot(xx, yy)
    rr_norm = rr / FOV_R
    fov_mask = rr <= FOV_R

    # Illumination raster field I(x, y) with nonlinear iris-vignetting falloff
    illum = st["base_e"] * np.maximum(
        0.05, 1.0 - st["vig_eff"] * np.minimum(1.35, rr_norm * rr_norm + 0.45 * (rr_norm ** 4))
    )

    # 1. Target chromosome pair raster (PSF Gaussian width = b1)
    p1x, p1y = st["p1"]
    th = st["theta"]
    ct, st_sin = math.cos(th), math.sin(th)
    dx1 = xx - p1x
    dy1 = yy - p1y
    u_loc = dx1 * ct + dy1 * st_sin
    v_loc = -dx1 * st_sin + dy1 * ct
    half_g = 0.5 * st["gap_fov"]
    half_l = st["rod_half_fov"]
    sig1 = max(st["b1"], 0.45)

    du_clip = np.maximum(0.0, np.abs(u_loc) - half_l)
    d_rod_a = np.hypot(du_clip, v_loc - half_g)
    d_rod_b = np.hypot(du_clip, v_loc + half_g)
    chrom_img = np.exp(-0.5 * (d_rod_a / sig1) ** 2) + np.exp(-0.5 * (d_rod_b / sig1) ** 2)

    # Check reticle containment on raster: every bright chromosome pixel (> 0.48) inside reticle
    reticle_mask = rr <= (rho + 0.5 * dx)
    bright_chrom = chrom_img > 0.48
    if not np.any(bright_chrom):
        s1_reticle = False
    else:
        s1_reticle = bool(np.all(reticle_mask[bright_chrom]))

    # Cross-chromatid 1D raster profile along v_loc at u_loc = 0 (bilinear sample from raster)
    span_v = max(half_g * 1.45 + sig1, 4.0)
    vs = np.linspace(-span_v, span_v, 81)
    sx_pts = p1x - vs * st_sin
    sy_pts = p1y + vs * ct
    ix = np.clip((sx_pts + _RASTER_SPAN) / dx, 0.0, _RASTER_N - 1.001)
    iy = np.clip((sy_pts + _RASTER_SPAN) / dx, 0.0, _RASTER_N - 1.001)
    i0 = ix.astype(int)
    j0 = iy.astype(int)
    fx = ix - i0
    fy = iy - j0
    prof = (
        (1 - fx) * (1 - fy) * chrom_img[j0, i0]
        + fx * (1 - fy) * chrom_img[j0, i0 + 1]
        + (1 - fx) * fy * chrom_img[j0 + 1, i0]
        + fx * fy * chrom_img[j0 + 1, i0 + 1]
    )
    mid_idx = len(vs) // 2
    left_peak = float(np.max(prof[:mid_idx]))
    right_peak = float(np.max(prof[mid_idx + 1:]))
    valley = float(prof[mid_idx])
    min_peak = min(left_peak, right_peak)
    dip_ratio = valley / max(min_peak, 1e-6)
    r_req = float(tgt["res_ratio_min"])
    dip_thresh = (2.0 * math.exp(-r_req * r_req / 8.0)) / (1.0 + math.exp(-r_req * r_req / 2.0))
    s1_resolved = bool(dip_ratio <= dip_thresh + 0.025 and st["b1"] <= float(tgt["b1_max"]) + 0.04)

    # Sample target exposure directly from illumination raster around p1
    near_p1 = (dx1 * dx1 + dy1 * dy1) <= 9.0
    e1_meas = float(np.mean(illum[near_p1])) if np.any(near_p1) else st["e1"]
    s1_exp = float(tgt["e1_min"]) - 0.008 <= e1_meas <= float(tgt["e1_max"]) + 0.008
    s1_b = bool(s1_reticle and s1_resolved and s1_exp)

    # 2. Reference Cell rim raster & flood-fill topological closure inside FOV
    p2x, p2y = st["p2"]
    rad2 = st["rad2_fov"]
    sig2 = max(st["b2"], 0.55)
    dist2 = np.hypot(xx - p2x, yy - p2y)
    rim_img = np.where(fov_mask, np.exp(-0.5 * ((dist2 - rad2) / sig2) ** 2), 0.0)

    safe_fov = rr <= (FOV_R - _RIM_MARGIN_VB)
    rim_wall = (rim_img > 0.55) & safe_fov

    cx_idx = int(round((p2x + _RASTER_SPAN) / dx))
    cy_idx = int(round((p2y + _RASTER_SPAN) / dx))
    if not (0 <= cx_idx < _RASTER_N and 0 <= cy_idx < _RASTER_N) or not safe_fov[cy_idx, cx_idx] or rim_wall[cy_idx, cx_idx]:
        rim_closed = False
    else:
        open_space = ~rim_wall
        comp, _ = _nd_label(open_space)
        center_lbl = int(comp[cy_idx, cx_idx])
        ext_mask = (~safe_fov) & open_space
        rim_closed = not bool(np.any(comp[ext_mask] == center_lbl))

    # Measure Reference rim FWHM edge spread directly from 8 radial spokes on rim_img
    rs = np.linspace(max(0.5, rad2 - 4.0 * sig2), rad2 + 4.0 * sig2, 97)
    fwhms = []
    for ang in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
        px = p2x + rs * math.cos(ang)
        py = p2y + rs * math.sin(ang)
        if np.all(np.hypot(px, py) <= FOV_R - 0.5):
            ix2 = np.clip((px + _RASTER_SPAN) / dx, 0.0, _RASTER_N - 1.001)
            iy2 = np.clip((py + _RASTER_SPAN) / dx, 0.0, _RASTER_N - 1.001)
            i2, j2 = ix2.astype(int), iy2.astype(int)
            fx2, fy2 = ix2 - i2, iy2 - j2
            rp = (
                (1 - fx2) * (1 - fy2) * rim_img[j2, i2]
                + fx2 * (1 - fy2) * rim_img[j2, i2 + 1]
                + (1 - fx2) * fy2 * rim_img[j2 + 1, i2]
                + fx2 * fy2 * rim_img[j2 + 1, i2 + 1]
            )
            w = _subpixel_fwhm(rs, rp)
            if w is not None:
                fwhms.append(w)
    b2_est = (float(np.median(fwhms)) / 2.35482) if fwhms else 99.0
    s2_sharp = bool(b2_est <= float(tgt["b2_max"]) + 0.09)

    near_p2 = (dist2 <= 4.0) & fov_mask
    e2_meas = float(np.mean(illum[near_p2])) if np.any(near_p2) else st["e2"]
    s2_exp = float(tgt["e2_min"]) - 0.008 <= e2_meas <= float(tgt["e2_max"]) + 0.008
    s2_b = bool(rim_closed and s2_sharp and s2_exp)

    return s1_b, s2_b, {
        "vb_reticle": s1_reticle,
        "vb_dip_ratio": round(dip_ratio, 4),
        "vb_dip_thresh": round(dip_thresh, 4),
        "vb_rim_closed": rim_closed,
        "vb_b2_est": round(b2_est, 3),
        "vb_e1": round(e1_meas, 3),
        "vb_e2": round(e2_meas, 3),
    }


def verify_mic(scene: Dict[str, Any], submission: Any) -> Dict[str, Any]:
    ok, msg, u = _parse(scene, submission)
    if not ok:
        return make_verdict(
            s0_valid=False, s1_local_fix=False, s2_preservation=False,
            s3_visual_fidelity=False, verifier_a_pass=False, verifier_b_pass=False,
            details={"error": msg},
        )
    st = _optical_state(scene, u)
    s1_a, s2_a, info_a = _verify_va(scene, st)
    s1_b, s2_b, info_b = _verify_vb_raster(scene, st)
    va_pass = s1_a and s2_a
    vb_pass = s1_b and s2_b
    fidelity = bool((s1_a == s1_b) and (s2_a == s2_b))
    return make_verdict(
        s0_valid=True,
        s1_local_fix=s1_a,
        s2_preservation=s2_a,
        s3_visual_fidelity=fidelity,
        verifier_a_pass=va_pass,
        verifier_b_pass=vb_pass,
        details={"va": info_a, "vb": info_b},
    )


def _invert_stage_for_p1(
    p1_target: Tuple[float, float],
    dm: List[float],
    di: List[float],
    M_eff: float,
    rot: float,
    x1: float,
    y1: float,
) -> Tuple[float, float]:
    """Invert p1 = dm + di - M_eff * R(rot) * (X1 + stage) for (stage_x, stage_y)."""
    rx = (float(dm[0]) + float(di[0]) - p1_target[0]) / M_eff
    ry = (float(dm[1]) + float(di[1]) - p1_target[1]) / M_eff
    cr, sr = math.cos(rot), math.sin(rot)
    # R(-rot) * (rx, ry)
    dx = rx * cr + ry * sr
    dy = -rx * sr + ry * cr
    return round(dx - x1, 3), round(dy - y1, 3)


def generate_mic_instance(idx: int, difficulty: str = "moderate") -> Dict[str, Any]:
    seed = stable_seed("MIC", idx, salt=f"visrepair_v51_{difficulty}")
    rho, res_min, b1_mult, b2_mult, b2_floor, exp_tol = _LEVELS[difficulty]
    schema = _schema()
    u_def = default_controls_from_schema(schema)

    attempt = 0
    while True:
        rng = random.Random(seed + attempt)
        attempt += 1

        # Cycle across objectives {1, 2}, condenser {0, 1}, and immersion {0, 1, 2}
        m_star = 1 if (idx % 2 == 1) else 2
        m_other = 3 - m_star
        c_star = ((idx // 2) + idx) % 2
        i_star = idx % 3

        # Hidden objective decentering and turret azimuth rotation
        decenter = [
            [round(rng.uniform(-4.0, 4.0), 2), round(rng.uniform(-4.0, 4.0), 2)],
            [round(rng.uniform(-11.0, 11.0), 2), round(rng.uniform(-11.0, 11.0), 2)],
            [round(rng.uniform(-13.0, 13.0), 2), round(rng.uniform(-13.0, 13.0), 2)],
        ]
        rot1 = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.21), 4)
        rot2 = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.23), 4)
        turret_rot = [0.0, rot1, rot2]

        # Immersion-dependent lateral magnification & meniscus refraction shift [m][im]
        imm_mag = [
            [1.0, round(rng.uniform(0.985, 1.015), 3), round(rng.uniform(0.980, 1.020), 3)],
            [1.0, round(rng.uniform(1.025, 1.060), 3), round(rng.uniform(0.945, 0.975), 3)],
            [1.0, round(rng.uniform(0.950, 0.980), 3), round(rng.uniform(1.025, 1.060), 3)],
        ]
        imm_shift = [
            [[0.0, 0.0], [round(rng.uniform(-0.8, 0.8), 2), round(rng.uniform(-0.8, 0.8), 2)],
             [round(rng.uniform(-1.0, 1.0), 2), round(rng.uniform(-1.0, 1.0), 2)]],
            [[round(rng.uniform(-2.5, 2.5), 2), round(rng.uniform(-2.5, 2.5), 2)] for _ in range(3)],
            [[round(rng.uniform(-3.2, 3.2), 2), round(rng.uniform(-3.2, 3.2), 2)] for _ in range(3)],
        ]
        imm_shift[0][0] = [0.0, 0.0]

        parfocal = [
            round(rng.uniform(-1.0, 1.0), 2),
            round(rng.uniform(-4.5, 4.5), 2),
            round(rng.uniform(-5.0, 5.0), 2),
        ]

        # Specimen tilt & nonlinear stage guideway z-runout
        tilt_ang = rng.uniform(0.0, 2.0 * math.pi)
        tilt_mag = rng.uniform(0.055, 0.088)
        tilt = [round(tilt_mag * math.cos(tilt_ang), 4), round(tilt_mag * math.sin(tilt_ang), 4)]
        stage_runout = [round(rng.uniform(-0.045, 0.045), 4), round(rng.uniform(-0.045, 0.045), 4)]
        stage_runout_quad = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.85, 1.65), 3)

        # Petzval + quartic field curvature & asymmetric coma focal surface
        field_curv = [
            round(rng.uniform(0.6, 1.2), 2),
            round(rng.uniform(2.0, 3.6), 2),
            round(rng.uniform(2.6, 4.4), 2),
        ]
        quartic_curv = [0.25, round(rng.uniform(0.50, 0.85), 3), round(rng.uniform(0.60, 0.95), 3)]
        coma_ang = round(rng.uniform(0.0, 2.0 * math.pi), 4)
        coma_z = [
            round(rng.uniform(0.15, 0.35), 3),
            round(rng.uniform(1.30, 2.40), 3),
            round(rng.uniform(1.60, 2.85), 3),
        ]
        coma_psf = [
            round(rng.uniform(0.06, 0.14), 3),
            round(rng.uniform(0.32, 0.56), 3),
            round(rng.uniform(0.38, 0.66), 3),
        ]

        # Base diffraction, defocus, and vignetting per objective
        k_diff = [
            round(rng.uniform(0.68, 0.80), 3),
            round(rng.uniform(0.76, 0.94), 3),
            round(rng.uniform(0.66, 0.84), 3),
        ]
        k_defoc = [
            round(rng.uniform(0.38, 0.52), 3),
            round(rng.uniform(0.85, 1.12), 3),
            round(rng.uniform(1.02, 1.32), 3),
        ]
        vig = [
            round(rng.uniform(0.14, 0.21), 3),
            round(rng.uniform(0.24, 0.34), 3),
            round(rng.uniform(0.28, 0.38), 3),
        ]

        # Objective x Condenser 3x2 tables (non-additive across objectives)
        cond_diff = [[1.00, 1.05], [1.0, 1.0], [1.0, 1.0]]
        cond_defoc = [[1.00, 1.04], [1.0, 1.0], [1.0, 1.0]]
        cond_trans = [[1.00, 0.94], [1.0, 1.0], [1.0, 1.0]]
        cond_vig = [[1.00, 1.05], [1.0, 1.0], [1.0, 1.0]]
        cond_zshift = [[0.0, round(rng.uniform(-0.35, 0.35), 2)], [0.0, 0.0], [0.0, 0.0]]

        for m_hi, pref_c in ((m_star, c_star), (m_other, 1 - c_star)):
            if pref_c == 1:
                cond_diff[m_hi] = [round(rng.uniform(1.30, 1.44), 3), round(rng.uniform(0.82, 0.89), 3)]
                cond_defoc[m_hi] = [round(rng.uniform(1.06, 1.18), 3), round(rng.uniform(0.86, 0.94), 3)]
                cond_trans[m_hi] = [1.00, round(rng.uniform(0.76, 0.86), 3)]
                cond_vig[m_hi] = [round(rng.uniform(1.24, 1.40), 3), round(rng.uniform(0.74, 0.84), 3)]
            else:
                cond_diff[m_hi] = [round(rng.uniform(0.83, 0.90), 3), round(rng.uniform(1.28, 1.42), 3)]
                cond_defoc[m_hi] = [round(rng.uniform(0.86, 0.94), 3), round(rng.uniform(1.06, 1.20), 3)]
                cond_trans[m_hi] = [1.00, round(rng.uniform(1.18, 1.34), 3)]
                cond_vig[m_hi] = [round(rng.uniform(0.74, 0.84), 3), round(rng.uniform(1.24, 1.42), 3)]
            cond_zshift[m_hi] = [0.0, round(rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.45), 2)]

        # Objective x Immersion 3x3 tables (non-additive refractive-index physics)
        imm_diff = [[1.00, 1.04, 1.08], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        imm_defoc = [[1.00, 1.03, 1.06], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        imm_fcurv = [[1.00, 1.05, 1.10], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        imm_coma = [[1.00, 1.05, 1.10], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        imm_trans = [[1.00, 0.96, 0.92], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        imm_vig = [[1.00, 1.05, 1.10], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        sa_blur = [[0.06, 0.14, 0.20], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        imm_zshift = [
            [0.0, round(rng.uniform(-0.45, 0.45), 2), round(rng.uniform(-0.75, 0.75), 2)],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
        sa_iris_z = [
            [0.25, 0.35, 0.45],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]

        i_alt = (i_star + 1 + (attempt % 2)) % 3
        for m_hi, pref_i in ((m_star, i_star), (m_other, i_alt)):
            # Distinct immersion focus shifts separated by >= 2.2 um
            base_zs = [-3.2 + rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5), 3.2 + rng.uniform(-0.6, 0.6)]
            rng.shuffle(base_zs)
            imm_zshift[m_hi] = [round(v, 2) for v in base_zs]
            for im_k in range(3):
                if im_k == pref_i:
                    imm_diff[m_hi][im_k] = round(rng.uniform(0.84, 0.91), 3)
                    imm_defoc[m_hi][im_k] = round(rng.uniform(0.86, 0.94), 3)
                    imm_fcurv[m_hi][im_k] = round(rng.uniform(0.86, 0.96), 3)
                    imm_coma[m_hi][im_k] = round(rng.uniform(0.85, 0.98), 3)
                    imm_trans[m_hi][im_k] = round(rng.uniform(0.94, 1.08), 3)
                    imm_vig[m_hi][im_k] = round(rng.uniform(0.80, 0.92), 3)
                    sa_blur[m_hi][im_k] = round(rng.uniform(0.14, 0.24), 3)
                    sa_iris_z[m_hi][im_k] = round(rng.choice([-1.0, 1.0]) * rng.uniform(1.80, 3.10), 3)
                else:
                    imm_diff[m_hi][im_k] = round(rng.uniform(1.22, 1.40), 3)
                    imm_defoc[m_hi][im_k] = round(rng.uniform(1.16, 1.32), 3)
                    imm_fcurv[m_hi][im_k] = round(rng.uniform(1.25, 1.50), 3)
                    imm_coma[m_hi][im_k] = round(rng.uniform(1.28, 1.56), 3)
                    imm_trans[m_hi][im_k] = round(rng.uniform(0.82, 1.18), 3)
                    imm_vig[m_hi][im_k] = round(rng.uniform(1.20, 1.44), 3)
                    sa_blur[m_hi][im_k] = round(rng.uniform(1.05, 1.55), 3)
                    sa_iris_z[m_hi][im_k] = round(rng.choice([-1.0, 1.0]) * rng.uniform(3.20, 4.90), 3)

        M_star = MAGS[m_star] * imm_mag[m_star][i_star]
        rot_star = turret_rot[m_star]

        # Chromosome pair geometry inside Cell 1: unresolved at M=1.0 (and at 40x when m_star==2)
        if m_star == 1:
            chrom_gap = round(rng.uniform(2.55, 2.90), 3)
        else:
            chrom_gap = round(rng.uniform(1.88, 2.14), 3)
        chrom_half_len = round(chrom_gap * rng.uniform(0.95, 1.12), 3)
        cell1_r = round(max(chrom_gap * 1.95, 4.4), 2)
        chrom_theta = round(rng.uniform(0.0, math.pi), 3)

        # Specimen coordinates: Cell 1 near origin, Cell 2 at distance D satisfying geometric trap:
        #   FOV_R + 5.5 < M_star * (D + r2) < FOV_R - 5.2 + s_off_max
        chrom_box = math.hypot(0.5 * M_star * chrom_gap, M_star * chrom_half_len) + 2.2
        s_off_max = rho - chrom_box - 1.6
        outer_lo = FOV_R + 5.5
        outer_hi = min(FOV_R + rho - 10.5, FOV_R - 5.2 + s_off_max)
        if s_off_max < 7.5 or outer_hi <= outer_lo + 1.0:
            continue

        x1 = round(rng.uniform(-9.0, 9.0), 2)
        y1 = round(rng.uniform(-9.0, 9.0), 2)
        phi_spec = rng.uniform(0.0, 2.0 * math.pi)
        r2_um = round(rng.uniform(5.8, 7.6) * (2.25 / M_star), 2)
        target_outer = rng.uniform(outer_lo, outer_hi)
        D_um = round(target_outer / M_star - r2_um, 2)
        x2 = round(x1 + D_um * math.cos(phi_spec), 2)
        y2 = round(y1 + D_um * math.sin(phi_spec), 2)

        h = {
            "decenter": decenter,
            "turret_rot": turret_rot,
            "imm_mag": imm_mag,
            "imm_shift": imm_shift,
            "parfocal": parfocal,
            "tilt": tilt,
            "stage_runout": stage_runout,
            "stage_runout_quad": stage_runout_quad,
            "field_curv": field_curv,
            "quartic_curv": quartic_curv,
            "coma_ang": coma_ang,
            "coma_z": coma_z,
            "coma_psf": coma_psf,
            "k_diff": k_diff,
            "k_defoc": k_defoc,
            "vig": vig,
            "cond_diff": cond_diff,
            "cond_defoc": cond_defoc,
            "cond_trans": cond_trans,
            "cond_vig": cond_vig,
            "cond_zshift": cond_zshift,
            "imm_diff": imm_diff,
            "imm_defoc": imm_defoc,
            "imm_fcurv": imm_fcurv,
            "imm_coma": imm_coma,
            "imm_trans": imm_trans,
            "imm_vig": imm_vig,
            "imm_zshift": imm_zshift,
            "sa_blur": sa_blur,
            "sa_iris_z": sa_iris_z,
            "cell1_xy": [x1, y1],
            "cell2_xy": [x2, y2],
            "cell1_r": cell1_r,
            "cell2_r": r2_um,
            "chrom_gap": chrom_gap,
            "chrom_half_len": chrom_half_len,
            "chrom_theta": chrom_theta,
        }

        # Construct Oracle stage position: deliberately off-center Cell 1 AWAY from Cell 2 in FOV!
        # In rotated inverted FOV coords, p2 - p1 = -M_star * R(rot_star) * (X2 - X1),
        # so the direction from Cell 2 toward Cell 1 is phi_fov = phi_spec + rot_star.
        phi_fov = phi_spec + rot_star
        s_off = min(s_off_max, max(8.5, target_outer - (FOV_R - 7.5)))
        if s_off < 7.5 or s_off + chrom_box > rho - 1.3:
            continue
        p1_star = (s_off * math.cos(phi_fov), s_off * math.sin(phi_fov))
        sx_star, sy_star = _invert_stage_for_p1(
            p1_star, decenter[m_star], imm_shift[m_star][i_star], M_star, rot_star, x1, y1
        )
        if abs(sx_star) > 54.0 or abs(sy_star) > 54.0:
            continue

        # Verify Reference Cell 2 is cleanly inside FOV rim at oracle stage
        p2_star = (
            p1_star[0] - M_star * D_um * math.cos(phi_fov),
            p1_star[1] - M_star * D_um * math.sin(phi_fov),
        )
        r2_s = math.hypot(p2_star[0], p2_star[1])
        if r2_s + M_star * r2_um > FOV_R - 5.2:
            continue

        # Optimize (iris_aperture, fine_focus) jointly over the nonlinear PSF surface at oracle stage
        best_score = 1e9
        a_star = 0.55
        z_star = 0.0
        for k_a in range(55):
            a_cand = round(0.32 + 0.01 * k_a, 3)
            u_probe = {
                "stage_x": sx_star, "stage_y": sy_star, "fine_focus": 0.0,
                "iris_aperture": a_cand, "lamp_intensity": 1.0,
                "objective": m_star, "condenser_mode": c_star, "immersion_mode": i_star,
            }
            st_p = _optical_state({"hidden": h}, u_probe)
            z_cand = round(0.5 * (st_p["z1"] + st_p["z2"]), 3)
            if abs(z_cand) > 13.2:
                continue
            u_probe["fine_focus"] = z_cand
            st_c = _optical_state({"hidden": h}, u_probe)
            score = max(st_c["b1"], st_c["b2"])
            if score < best_score:
                best_score = score
                a_star = a_cand
                z_star = z_cand

        if best_score >= 1e8 or abs(z_star) > 13.2:
            continue

        # Match Oracle Reference Cell exposure to Default Reference Cell exposure
        st_def = _optical_state({"hidden": h}, u_def)
        e2_def = st_def["e2"]
        u_unit = {
            "stage_x": sx_star, "stage_y": sy_star, "fine_focus": z_star,
            "iris_aperture": a_star, "lamp_intensity": 1.0,
            "objective": m_star, "condenser_mode": c_star, "immersion_mode": i_star,
        }
        st_unit = _optical_state({"hidden": h}, u_unit)
        lamp_star = round((e2_def / max(st_unit["e2"], 1e-6)) ** (1.0 / 0.92), 3)
        if not (0.35 <= lamp_star <= 2.35):
            continue

        u_star = {
            "stage_x": sx_star, "stage_y": sy_star, "fine_focus": z_star,
            "iris_aperture": a_star, "lamp_intensity": lamp_star,
            "objective": m_star, "condenser_mode": c_star, "immersion_mode": i_star,
        }
        st_star = _optical_state({"hidden": h}, u_star)

        # Ensure oracle resolution has solid headroom above tightened Rayleigh floor
        if st_star["gap_fov"] / max(st_star["b1"], 1e-6) < res_min + 0.28:
            continue
        # Ensure Default blur does not wildly inflate S2 blur cap
        if st_def["b2"] > st_star["b2"] * 1.22:
            continue

        b1_max = round(st_star["b1"] * b1_mult, 3)
        b2_anchor = max(st_def["b2"], st_star["b2"])
        b2_max = round(max(b2_anchor * b2_mult, b2_anchor + b2_floor), 3)

        e1_center = st_star["e1"]
        e2_center = 0.5 * (e2_def + st_star["e2"])
        targets = {
            "reticle_r": rho,
            "res_ratio_min": res_min,
            "b1_max": b1_max,
            "b2_max": b2_max,
            "e1_min": round(max(0.10, e1_center * (1.0 - exp_tol)), 3),
            "e1_max": round(e1_center * (1.0 + exp_tol), 3),
            "e2_min": round(max(0.08, e2_center * (1.0 - exp_tol)), 3),
            "e2_max": round(e2_center * (1.0 + exp_tol), 3),
        }

        scene: Dict[str, Any] = {
            "task_id": f"MIC_{idx:03d}",
            "family": "MIC",
            "discipline": "D",
            "split_role": "Primary",
            "difficulty": difficulty,
            "version": "5.1.0",
            "provenance": "MUSE:D04",
            "max_previews": 3,
            "control_schema": schema,
            "hidden": h,
            "targets": targets,
        }

        # Construct Naive repair: optimal discrete mode, center Cell 1 at (0, 0), focus on Cell 1
        sx_naive, sy_naive = _invert_stage_for_p1(
            (0.0, 0.0), decenter[m_star], imm_shift[m_star][i_star], M_star, rot_star, x1, y1
        )
        if abs(sx_naive) > 58.0 or abs(sy_naive) > 58.0:
            continue
        u_naive_probe = {
            "stage_x": sx_naive, "stage_y": sy_naive, "fine_focus": 0.0,
            "iris_aperture": a_star, "lamp_intensity": 1.0,
            "objective": m_star, "condenser_mode": c_star, "immersion_mode": i_star,
        }
        st_np = _optical_state({"hidden": h}, u_naive_probe)
        z1_naive = round(st_np["z1"], 3)
        if abs(z1_naive) > 14.5:
            continue
        lamp_naive = round(
            max(0.26, min(2.45, (e1_center / max(st_np["e1"], 1e-6)) ** (1.0 / 0.92))), 3
        )
        u_naive = {
            "stage_x": sx_naive, "stage_y": sy_naive, "fine_focus": z1_naive,
            "iris_aperture": a_star, "lamp_intensity": lamp_naive,
            "objective": m_star, "condenser_mode": c_star, "immersion_mode": i_star,
        }

        # Full dual-verifier validation of Oracle, Default, Naive
        v_ora = verify_mic(scene, {"controls": u_star})
        v_def = verify_mic(scene, {"controls": u_def})
        v_nai = verify_mic(scene, {"controls": u_naive})
        if not (
            v_ora["s4_pass"]
            and v_ora["verifier_agree"]
            and v_def["s2_preservation"]
            and not v_def["s1_local_fix"]
            and v_def["verifier_agree"]
            and v_nai["collateral_damage"]
            and v_nai["verifier_agree"]
        ):
            continue

        # Verify ALL 3 discrete switches (objective, condenser_mode, immersion_mode) are strictly load-bearing!
        ok_switches = True
        for alt_m in (0, 1, 2):
            if alt_m != m_star and verify_mic(scene, {"controls": dict(u_star, objective=alt_m)})["s4_pass"]:
                ok_switches = False
                break
        if not ok_switches:
            continue
        if verify_mic(scene, {"controls": dict(u_star, condenser_mode=1 - c_star)})["s4_pass"]:
            continue
        for alt_im in (0, 1, 2):
            if alt_im != i_star and verify_mic(scene, {"controls": dict(u_star, immersion_mode=alt_im)})["s4_pass"]:
                ok_switches = False
                break
        if not ok_switches:
            continue

        scene["oracle_submission"] = {"controls": u_star}
        scene["naive_submission"] = {"controls": u_naive}
        return scene


# ── Publication-Grade Multi-Panel Renderer ──
_INK = "#162C42"
_SLATE = "#4A6178"
_GREEN_DARK = "#087452"
_GREEN_FILL = "#34B883"
_GREEN_PALE = "#D1F5E5"
_BLUE_DARK = "#175CA8"
_BLUE_FILL = "#4E9BE5"
_BLUE_PALE = "#D8ECFF"


def render_mic_scene(
    scene: Dict[str, Any],
    out_path: pathlib.Path | str,
    submission: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    u = default_controls_from_schema(scene["control_schema"])
    if submission is not None:
        ok, _, parsed = _parse(scene, submission)
        if ok:
            u = parsed

    st = _optical_state(scene, u)
    tgt = scene["targets"]
    rho = float(tgt["reticle_r"])

    # Synthesize high-res eyepiece image (300x300)
    N = 300
    coords = np.linspace(-106.0, 106.0, N)
    xx, yy = np.meshgrid(coords, coords)
    rr = np.hypot(xx, yy)
    rr_norm = rr / FOV_R
    fov = rr <= FOV_R

    # Background brightfield illumination with nonlinear iris-vignetting falloff
    illum = st["base_e"] * np.maximum(
        0.05, 1.0 - st["vig_eff"] * np.minimum(1.35, rr_norm * rr_norm + 0.45 * (rr_norm ** 4))
    )
    bg = np.clip(0.32 + 0.56 * (illum / max(0.85, float(tgt["e1_max"]))), 0.08, 0.98)

    # Cell 1 (Mitotic target: faint cytoplasm + 2 dark stained sister chromatids)
    p1x, p1y = st["p1"]
    dist1 = np.hypot(xx - p1x, yy - p1y)
    sig1 = max(st["b1"], 0.45)
    cyto1 = 0.14 * np.exp(-0.5 * (np.maximum(0.0, dist1 - st["rad1_fov"]) / max(sig1, 1.2)) ** 2)
    rim1 = 0.22 * np.exp(-0.5 * ((dist1 - st["rad1_fov"]) / max(sig1, 0.9)) ** 2)

    th = st["theta"]
    ct, st_s = math.cos(th), math.sin(th)
    dx1, dy1 = xx - p1x, yy - p1y
    u_loc = dx1 * ct + dy1 * st_s
    v_loc = -dx1 * st_s + dy1 * ct
    du_clip = np.maximum(0.0, np.abs(u_loc) - st["rod_half_fov"])
    half_g = 0.5 * st["gap_fov"]
    chrom = (
        np.exp(-0.5 * (np.hypot(du_clip, v_loc - half_g) / sig1) ** 2)
        + np.exp(-0.5 * (np.hypot(du_clip, v_loc + half_g) / sig1) ** 2)
    )
    chrom_norm = np.minimum(1.0, chrom)

    # Cell 2 (Protected reference cell: prominent rim + soft nucleus)
    p2x, p2y = st["p2"]
    dist2 = np.hypot(xx - p2x, yy - p2y)
    sig2 = max(st["b2"], 0.55)
    rim2 = 0.62 * np.exp(-0.5 * ((dist2 - st["rad2_fov"]) / sig2) ** 2)
    nuc2 = 0.26 * np.exp(-0.5 * (dist2 / max(0.38 * st["rad2_fov"], sig2)) ** 2)

    # Composite RGB eyepiece image (subtle biological stain + optical mode tint)
    img_r = np.where(fov, np.clip(bg - 0.16 * cyto1 - 0.18 * rim1 - 0.62 * chrom_norm - 0.48 * rim2 - 0.20 * nuc2, 0.04, 1.0), 0.10)
    img_g = np.where(fov, np.clip(bg - 0.08 * cyto1 - 0.12 * rim1 - 0.50 * chrom_norm - 0.34 * rim2 - 0.14 * nuc2, 0.04, 1.0), 0.12)
    img_b = np.where(fov, np.clip(bg - 0.05 * cyto1 - 0.08 * rim1 - 0.20 * chrom_norm - 0.10 * rim2 - 0.06 * nuc2, 0.04, 1.0), 0.16)
    if int(u["condenser_mode"]) == 1:
        img_r = np.where(fov, img_r * 0.91, img_r)
        img_g = np.where(fov, np.minimum(1.0, img_g * 1.03), img_g)
        img_b = np.where(fov, img_b * 0.93, img_b)
    imm_mode = int(u["immersion_mode"])
    if imm_mode == 1:
        # Subtle cool aqueous tint
        img_r = np.where(fov, img_r * 0.96, img_r)
        img_b = np.where(fov, np.minimum(1.0, img_b * 1.03), img_b)
    elif imm_mode == 2:
        # Subtle warm immersion-oil tint
        img_r = np.where(fov, np.minimum(1.0, img_r * 1.02), img_r)
        img_b = np.where(fov, img_b * 0.95, img_b)
    rgb = np.stack([img_r, img_g, img_b], axis=-1)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5}):
        fig = plt.figure(figsize=(12.2, 7.2), dpi=100, facecolor="white")
        fig.text(0.045, 0.954, "Dual-Cell Microscope Optical Recovery",
                 color=_INK, fontsize=17.5, weight="bold", va="center")
        fig.text(0.965, 0.954, scene["task_id"], color=_SLATE, fontsize=11.5,
                 weight="bold", ha="right", va="center")

        handles = [
            mlines.Line2D([], [], color=_GREEN_DARK, lw=2.0, ls="--", label="S1 Central Reticle"),
            mlines.Line2D([], [], color=_BLUE_DARK, lw=2.2, label="S2 Protected FOV Rim"),
            mpatches.Patch(facecolor=_GREEN_PALE, edgecolor=_GREEN_DARK, lw=1.3, label="S1 Target Band"),
            mpatches.Patch(facecolor=_BLUE_PALE, edgecolor=_BLUE_DARK, lw=1.3, label="S2 Protected Corridor"),
        ]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.51, 0.903), frameon=False,
                   ncol=4, handlelength=2.2, columnspacing=1.8, fontsize=9.0, labelcolor=_INK)

        # Left large panel: Microscope FOV
        ax_fov = fig.add_axes([0.062, 0.085, 0.435, 0.755])
        ax_fov.imshow(rgb, extent=[-106, 106, -106, 106], origin="lower", interpolation="bilinear")
        ax_fov.set_xlim(-106, 106)
        ax_fov.set_ylim(-106, 106)
        ax_fov.set_aspect("equal")
        ax_fov.set_xlabel("Eyepiece X (FOV units)", color=_SLATE, fontsize=9.0)
        ax_fov.set_ylabel("Eyepiece Y (FOV units)", color=_SLATE, fontsize=9.0)
        obj_lbl = ("10x Low", "40x Mid", "60x High")[int(u["objective"])]
        cond_lbl = ("Brightfield (0)", "Phase-Filter (1)")[int(u["condenser_mode"])]
        imm_lbl = ("Air (0)", "Water (1)", "Oil (2)")[imm_mode]
        ax_fov.set_title(f"Eyepiece  ·  {obj_lbl}  ·  {cond_lbl}  ·  {imm_lbl}",
                         color=_INK, fontsize=9.8, weight="bold", pad=6)

        ax_fov.add_patch(mpatches.Circle((0, 0), rho, fill=False, edgecolor=_GREEN_DARK, lw=2.0, ls="--", zorder=5))
        ax_fov.add_patch(mpatches.Circle((0, 0), FOV_R, fill=False, edgecolor=_BLUE_DARK, lw=2.4, zorder=6))
        ax_fov.plot([-8, 8], [0, 0], color=_GREEN_DARK, lw=0.9, alpha=0.7, zorder=5)
        ax_fov.plot([0, 0], [-8, 8], color=_GREEN_DARK, lw=0.9, alpha=0.7, zorder=5)

        if st["r1_fov"] < 96:
            ax_fov.text(p1x, min(95, p1y + st["rad1_fov"] + 5), "Target (S1)",
                        ha="center", va="bottom", fontsize=8.0, weight="bold", color=_GREEN_DARK,
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.78, edgecolor=_GREEN_DARK, lw=0.8))
        if st["r2_fov"] < 96:
            ax_fov.text(p2x, max(-95, p2y - st["rad2_fov"] - 5), "Ref Cell (S2)",
                        ha="center", va="top", fontsize=8.0, weight="bold", color=_BLUE_DARK,
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.78, edgecolor=_BLUE_DARK, lw=0.8))

        # Right column: GridSpec with generous hspace so x-labels and titles never collide
        gs_right = fig.add_gridspec(
            3, 1,
            left=0.598, right=0.972, bottom=0.085, top=0.840,
            height_ratios=[1.26, 0.90, 0.90],
            hspace=0.58,
        )

        # Top-right: Cross-Chromatid Optical Line Scan
        ax_scan = fig.add_subplot(gs_right[0, 0])
        ax_scan.set_facecolor("#FAFBFD")
        ax_scan.grid(color="#E2E8F0", lw=0.75)
        for sp in ax_scan.spines.values():
            sp.set_color("#9FB1C2")
            sp.set_linewidth(0.85)
        ax_scan.set_title("S1 Target Chromatid Cross-Section Profile", color=_GREEN_DARK,
                          fontsize=9.8, weight="bold", pad=5)
        span_v = max(half_g * 1.6 + 2.0 * sig1, 7.0)
        vs = np.linspace(-span_v, span_v, 161)
        prof = np.exp(-0.5 * ((vs - half_g) / sig1) ** 2) + np.exp(-0.5 * ((vs + half_g) / sig1) ** 2)
        prof_norm = prof / max(float(np.max(prof)), 1e-6)
        ax_scan.fill_between(vs, 0.0, prof_norm, color=_GREEN_PALE, alpha=0.65)
        ax_scan.plot(vs, prof_norm, color=_GREEN_DARK, lw=2.2)
        r_req = float(tgt["res_ratio_min"])
        dip_lim = (2.0 * math.exp(-r_req * r_req / 8.0)) / (1.0 + math.exp(-r_req * r_req / 2.0))
        ax_scan.axhline(dip_lim, color="#D97706", lw=1.4, ls="--")
        ax_scan.text(
            span_v * 0.96, dip_lim + 0.04, "Rayleigh valley cap", ha="right", va="bottom",
            fontsize=7.8, color="#B45309", weight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.84, edgecolor="none"),
        )
        ax_scan.set_xlim(-span_v, span_v)
        ax_scan.set_ylim(0.0, 1.15)
        ax_scan.set_xlabel("Transverse Offset (FOV units)", color=_SLATE, fontsize=8.4)
        ax_scan.set_ylabel("Norm. Stain", color=_SLATE, fontsize=8.4)

        # Middle-right: Exposure Gauges (S1 Target & S2 Reference)
        ax_exp = fig.add_subplot(gs_right[1, 0])
        ax_exp.set_facecolor("#FAFBFD")
        ax_exp.set_axisbelow(True)
        ax_exp.grid(axis="x", color="#E2E8F0", lw=0.75)
        for sp in ax_exp.spines.values():
            sp.set_color("#9FB1C2")
            sp.set_linewidth(0.85)
        ax_exp.set_title("Local Exposure Corridors (Vignetting Included)", color=_INK,
                         fontsize=9.8, weight="bold", pad=5)
        e_lim = max(1.2, st["e1"] * 1.15, st["e2"] * 1.15, float(tgt["e1_max"]) * 1.25, float(tgt["e2_max"]) * 1.25)
        ax_exp.set_xlim(0.0, e_lim)
        ax_exp.set_ylim(-0.55, 1.55)
        ax_exp.set_yticks([1, 0])
        ax_exp.set_yticklabels(["Target (S1)", "Ref Cell (S2)"], fontsize=8.4, color=_INK)
        ax_exp.set_xlabel("Relative Exposure", color=_SLATE, fontsize=8.4)
        for y, val, lo, hi, is_s1 in (
            (1, st["e1"], float(tgt["e1_min"]), float(tgt["e1_max"]), True),
            (0, st["e2"], float(tgt["e2_min"]), float(tgt["e2_max"]), False),
        ):
            dark = _GREEN_DARK if is_s1 else _BLUE_DARK
            fill = _GREEN_FILL if is_s1 else _BLUE_FILL
            pale = _GREEN_PALE if is_s1 else _BLUE_PALE
            ax_exp.add_patch(mpatches.Rectangle((lo, y - 0.36), hi - lo, 0.72,
                                                facecolor=pale, edgecolor=dark, lw=1.4, zorder=2))
            ax_exp.barh(y, val, height=0.42, color=fill, alpha=0.88, zorder=3)
            ax_exp.vlines(val, y - 0.28, y + 0.28, color=_INK, lw=2.3, zorder=5)

        # Bottom-right: Optical Blur Gauges (S1 Target & S2 Reference)
        ax_b = fig.add_subplot(gs_right[2, 0])
        ax_b.set_facecolor("#FAFBFD")
        ax_b.set_axisbelow(True)
        ax_b.grid(axis="x", color="#E2E8F0", lw=0.75)
        for sp in ax_b.spines.values():
            sp.set_color("#9FB1C2")
            sp.set_linewidth(0.85)
        ax_b.set_title("PSF Blur Radius (Must Stay Inside Shaded Cap)", color=_INK,
                       fontsize=9.8, weight="bold", pad=5)
        b_lim = max(5.0, float(tgt["b1_max"]) * 1.8, float(tgt["b2_max"]) * 1.8, min(12.0, max(st["b1"], st["b2"]) * 1.15))
        ax_b.set_xlim(0.0, b_lim)
        ax_b.set_ylim(-0.55, 1.55)
        ax_b.set_yticks([1, 0])
        ax_b.set_yticklabels(["Target (S1)", "Ref Rim (S2)"], fontsize=8.4, color=_INK)
        ax_b.set_xlabel("Blur Radius sigma (FOV units)", color=_SLATE, fontsize=8.4)
        for y, val, cap, is_s1 in (
            (1, min(b_lim * 0.98, st["b1"]), float(tgt["b1_max"]), True),
            (0, min(b_lim * 0.98, st["b2"]), float(tgt["b2_max"]), False),
        ):
            dark = _GREEN_DARK if is_s1 else _BLUE_DARK
            fill = _GREEN_FILL if is_s1 else _BLUE_FILL
            pale = _GREEN_PALE if is_s1 else _BLUE_PALE
            ax_b.add_patch(mpatches.Rectangle((0.0, y - 0.36), cap, 0.72,
                                              facecolor=pale, edgecolor=dark, lw=1.4, zorder=2))
            ax_b.barh(y, val, height=0.42, color=fill, alpha=0.88, zorder=3)
            ax_b.vlines(val, y - 0.28, y + 0.28, color=_INK, lw=2.3, zorder=5)

        return save_figure(fig, out_path)


def mic_instruction(scene: Dict[str, Any]) -> str:
    previews = scene.get("max_previews", 3)
    return f"""# TinyLab v5.1 · `{scene['task_id']}` · Dual-Cell Microscope Optical Recovery

Inspect `/inputs/scene.png`. The inverted compound microscope images two adjacent cells on a tilted slide: a **Target Mitotic Cell (S1)** containing a pair of sister chromatids, and a **Protected Reference Cell (S2)** with a stained circular rim.

Switching objectives, condenser modes, or immersion media (`3 x 2 x 3 = 18` optical configurations) introduces hidden turret azimuth rotation, decentering, immersion refraction offset, parfocal and refractive-index spherical-aberration focus shifts, nonlinear Petzval/quartic field curvature, off-axis coma, NA-dependent diffraction/DOF scaling, and radial vignetting. Adjusting `iris_aperture` simultaneously trades off diffraction blur, depth-of-field defocus, longitudinal spherical-aberration focus shift, off-axis coma spread, overall exposure, and radial vignetting differential.

- **S1 — Repair Target (green):** Position the entire chromatid pair inside the dashed green central reticle, resolve both chromatids cleanly (valley below the Rayleigh cap and Target PSF inside its green cap), and bring Target exposure into its green band.
- **S2 — Protected Subsystem (blue):** Keep the Reference Cell's entire circular rim strictly closed inside the blue FOV boundary (no clipping!), keep Reference Rim PSF inside its blue cap, and preserve Reference exposure inside its blue band.

## Controls
- `stage_x` (continuous `[-60.0, 60.0]`, default `0.0`): horizontal stage translation (um; inverted and turret-rotated in eyepiece).
- `stage_y` (continuous `[-60.0, 60.0]`, default `0.0`): vertical stage translation (um; inverted and turret-rotated in eyepiece).
- `fine_focus` (continuous `[-15.0, 15.0]`, default `0.0`): fine focus height (um).
- `iris_aperture` (continuous `[0.20, 1.00]`, default `0.55`): condenser iris aperture (trades diffraction vs DOF, spherical-aberration focus shift, coma, and radial vignetting).
- `lamp_intensity` (continuous `[0.25, 2.50]`, default `1.00`): illuminator intensity.
- `objective` (categorical `{{0, 1, 2}}`, default `0`): objective lens (`0`: 10x Low, `1`: 40x Mid, `2`: 60x High).
- `condenser_mode` (binary `{{0, 1}}`, default `0`): condenser optical mode (`0`: Brightfield, `1`: Phase-Filter).
- `immersion_mode` (categorical `{{0, 1, 2}}`, default `0`): immersion medium (`0`: Air n=1.00, `1`: Water n=1.33, `2`: Oil n=1.52).

Perfectly centering the target cell at high magnification clips the protected reference cell outside the field stop. Use deliberate off-centering, matched optical modes, and compromise focus across the curved focal surface. Use `render_preview` at most **{previews}** times, then `submit` one JSON object `{{"controls": {{...}}}}` with all eight named numeric controls (use integers, not booleans, for discrete switches).
"""
