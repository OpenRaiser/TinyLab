"""Information-Matched Observable-Readout Transcriptions for Track VR (V+R) in TinyLab.

Contract (enforced strictly):
  - Transcribes ONLY marks visually observable in the rendered PNG image (quantized to display
    resolution: e.g. 0.5% needle precision on CIR, 0.25 world units on OPT/GEO/FLD/GEC,
    exact integer 9x9 panel cells on V3D).
  - EXPLICITLY FORBIDDEN: hidden 8D actuator state x(u), hidden resistor values, exact targets
    absent from static display, residuals, hit/pass flags, DEM formulas, fold parameters, or
    coupling matrices (B, C, D, S).
  - Frame 0 is delivered alongside /inputs/scene.png; Frame k is delivered atomically alongside
    /workspace/preview_k.png on each `render_preview` call.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .coupling import eval_coupled_state, parse_controls


def _q(v: float, step: float = 0.25) -> float:
    return round(round(float(v) / step) * step, 4)


def extract_observable_readout(scene: Dict[str, Any], submission: Optional[Dict[str, Any]], frame_idx: int) -> Dict[str, Any]:
    fam = scene["family"]
    if "actuator" not in scene:
        raise ValueError(f"Track VR readouts currently defined for legacy 6 families; got {fam}")

    act = scene["actuator"]
    if submission is None:
        u_vec = np.zeros(len(act["control_names"]), dtype=float)
    else:
        ok, msg, u_vec = parse_controls(act, submission)
        if not ok:
            raise ValueError(f"Invalid controls for readout: {msg}")
    x_cur = eval_coupled_state(act, u_vec)

    if fam == "CIR":
        from .f2_circuit import _solve_bridge_meters
        meters = _solve_bridge_meters(float(scene["v_dd"]), x_cur, list(scene["r_fixed"]))
        # Clipped to [0, 100] and quantized to 0.5% full scale (matching analog needle visibility!)
        vis_meters = {
            k: _q(max(0.0, min(100.0, float(meters[k]))), 0.5)
            for k in ("M1", "M2", "M3", "M4", "M5", "M6")
        }
        payload: Dict[str, Any] = {
            "schema": "visible-readouts-v1",
            "family": "CIR",
            "frame": int(frame_idx),
            "units": "percent_full_scale",
            "resolution": 0.5,
            "meters": vis_meters,
        }
        if frame_idx == 0:
            tol = float(scene["tol_pct"])
            tm = scene["target_meters"]
            payload["visible_green_arcs"] = {
                k: [_q(max(0.0, float(tm[k]) - tol), 0.5), _q(min(100.0, float(tm[k]) + tol), 0.5)]
                for k in ("M1", "M2", "M3", "M4", "M5", "M6")
            }
        return payload

    if fam == "OPT":
        from .f1_optics import _apply_angles_to_mirrors, trace_beam
        mirrors = _apply_angles_to_mirrors(scene, x_cur)
        beams_vis = {}
        for bm in scene["beams"]:
            tr = trace_beam(bm["source"], mirrors, scene["obstacles"], bm["target"], angle_offset_deg=0.0)
            pts = [[_q(px, 0.25), _q(py, 0.25)] for px, py in tr["points"]]
            end_pt = pts[-1] if pts else None
            beams_vis[bm["id"]] = {
                "visible_polyline_pts": pts,
                "terminal_pt": end_pt,
            }
        payload = {
            "schema": "visible-readouts-v1",
            "family": "OPT",
            "frame": int(frame_idx),
            "units": "world_units",
            "resolution": 0.25,
            "beams": beams_vis,
        }
        if frame_idx == 0:
            payload["visible_sensors"] = {
                bm["id"]: {"center": [_q(bm["target"]["x"], 0.25), _q(bm["target"]["y"], 0.25)], "radius": _q(bm["target"]["r"], 0.25)}
                for bm in scene["beams"]
            }
        return payload

    if fam == "V3D":
        from .f3_voxel3d import _assemble_grid, _depth_views
        arr, _, _ = _assemble_grid(scene, x_cur)
        views = _depth_views(arr, int(scene["z_s"]), int(scene["y_s"]), int(scene["x_s"]))
        # Sparse non-zero visible cell coordinates ONLY (exact displayed 9x9 colors!)
        sparse_views = {}
        for vname, mat in views.items():
            cells = []
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    v = int(mat[r, c])
                    if v != 0:
                        cells.append([r, c, v])
            sparse_views[vname] = cells
        payload = {
            "schema": "visible-readouts-v1",
            "family": "V3D",
            "frame": int(frame_idx),
            "units": "grid_cells",
            "resolution": 1,
            "visible_panels": sparse_views,
        }
        if frame_idx == 0:
            gt_sparse = {}
            for vname, mat_raw in scene["gt_views"].items():
                mat = np.asarray(mat_raw)
                gt_sparse[vname] = [[r, c, int(mat[r, c])] for r in range(mat.shape[0]) for c in range(mat.shape[1]) if int(mat[r, c]) != 0]
            payload["visible_dashed_outlines"] = gt_sparse
        return payload

    if fam == "FLD":
        from .f4_origami import _eval_fld_stations
        holes_a, holes_b = _eval_fld_stations(scene, x_cur)
        payload = {
            "schema": "visible-readouts-v1",
            "family": "FLD",
            "frame": int(frame_idx),
            "units": "sheet_units",
            "resolution": 0.25,
            "station_a_navy_x_holes": sorted([[_q(p[0], 0.25), _q(p[1], 0.25)] for p in holes_a]),
            "station_b_amber_plus_holes": sorted([[_q(p[0], 0.25), _q(p[1], 0.25)] for p in holes_b]),
        }
        if frame_idx == 0:
            payload["visible_station_a_rings"] = [[_q(p["cx"], 0.25), _q(p["cy"], 0.25)] for p in scene["protected_targets"]]
            payload["visible_station_b_rings"] = [[_q(p["cx"], 0.25), _q(p["cy"], 0.25)] for p in scene["repair_targets"]]
            payload["visible_ring_radius"] = _q(scene["target_r"], 0.25)
        return payload

    if fam == "GEO":
        from .f5_topo import trace_los_3d
        def _in_vp(x: float, y: float) -> Optional[List[float]]:
            return [_q(x, 0.25), _q(y, 0.25)] if (0.0 <= x <= 100.0 and 0.0 <= y <= 70.0) else None

        masts = {
            "R1": _in_vp(x_cur[0], x_cur[1]),
            "R2": _in_vp(x_cur[2], x_cur[3]),
            "R3": _in_vp(x_cur[4], x_cur[5]),
            "R4": _in_vp(x_cur[6], x_cur[7]),
        }
        # Only visible red-X obstruction points drawn on the map (no DEM formula or numeric clearance!)
        peaks = {pk["id"]: (float(pk["pt"][0]), float(pk["pt"][1])) for pk in scene["peaks"]}
        m_raw = {"R1": (x_cur[0], x_cur[1]), "R2": (x_cur[2], x_cur[3]),
                 "R3": (x_cur[4], x_cur[5]), "R4": (x_cur[6], x_cur[7])}
        links = [
            ("R1", "P1"), ("R1", "P3"), ("R2", "P2"), ("R1", "R2"),
            ("R3", "P4"), ("R4", "P5"), ("R4", "P6"), ("R3", "R4"),
        ]
        obstructions = {}
        for a, b in links:
            pa = m_raw[a]
            pb = m_raw[b] if b in m_raw else peaks[b]
            clear, block_pt = trace_los_3d(scene["terrain"], pa, pb)
            if not clear and block_pt is not None and (0.0 <= block_pt[0] <= 100.0 and 0.0 <= block_pt[1] <= 70.0):
                obstructions[f"{a}->{b}"] = [_q(block_pt[0], 0.25), _q(block_pt[1], 0.25)]
        payload = {
            "schema": "visible-readouts-v1",
            "family": "GEO",
            "frame": int(frame_idx),
            "units": "world_units",
            "resolution": 0.25,
            "visible_masts": masts,
            "visible_red_x_obstructions": obstructions,
        }
        if frame_idx == 0:
            payload["visible_blue_pads"] = [
                {"center": [_q(z["cx"], 0.25), _q(z["cy"], 0.25)], "radius": _q(z["r"], 0.25)}
                for z in scene["protected_zones"]
            ]
            payload["visible_green_pads"] = [
                {"center": [_q(z["cx"], 0.25), _q(z["cy"], 0.25)], "radius": _q(z["r"], 0.25)}
                for z in scene["target_zones"]
            ]
        return payload

    if fam == "GEC":
        from .f6_geom_layers import _state_to_geom
        g = _state_to_geom(scene, x_cur)
        def _in_vp_gec(x: float, y: float) -> Optional[List[float]]:
            return [_q(x, 0.25), _q(y, 0.25)] if (0.0 <= x <= 100.0 and 0.0 <= y <= 70.0) else None

        payload = {
            "schema": "visible-readouts-v1",
            "family": "GEC",
            "frame": int(frame_idx),
            "units": "world_units",
            "resolution": 0.25,
            "visible_circles": {
                "C2": {"center": _in_vp_gec(g["c2"]["cx"], g["c2"]["cy"]), "radius": _q(scene["r2"], 0.25)},
                "C3": {"center": _in_vp_gec(g["c3"]["cx"], g["c3"]["cy"]), "radius": _q(scene["r3"], 0.25)},
            },
            "visible_plates": {
                "P3": {"center": _in_vp_gec(g["p3c"][0], g["p3c"][1])},
                "P5": {"center": _in_vp_gec(g["p5c"][0], g["p5c"][1])},
            },
        }
        if frame_idx == 0:
            payload["visible_dock_boxes"] = {
                "P3_dock": {"center": [_q(scene["p3_gt_center"][0], 0.25), _q(scene["p3_gt_center"][1], 0.25)]},
                "P5_dock": {"center": [_q(scene["p5_gt_center"][0], 0.25), _q(scene["p5_gt_center"][1], 0.25)]},
            }
            payload["visible_c1_locked"] = {
                "center": [_q(scene["c1_locked"]["cx"], 0.25), _q(scene["c1_locked"]["cy"], 0.25)],
                "radius": _q(scene["c1_locked"]["r"], 0.25),
            }
        return payload

    raise ValueError(f"Unsupported family {fam} for observable readout")
