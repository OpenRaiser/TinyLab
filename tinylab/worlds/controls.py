"""Typed variable-dimensional continuous + discrete control schemas for TinyLab.

Decouples new heterogeneous physical engines from legacy v3.2 8D `coupling.py` while
preserving strict fail-closed JSON validation (rejecting bool, str, NaN, Inf, missing/extra
keys, out-of-range floats, and invalid categorical choices).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def default_controls_from_schema(schema: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for spec in schema:
        out[spec["name"]] = spec["default"]
    return out


def parse_typed_controls(
    schema: List[Dict[str, Any]],
    submission: Any,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Strictly validate a submission against a typed family control schema.

    Schema entry formats:
      - {"name": "c1", "type": "continuous", "min": -1.0, "max": 1.0, "default": 0.0}
      - {"name": "pol", "type": "binary", "choices": [-1, 1], "default": 1}
        (also supports {"type": "categorical", "choices": [0, 1], "default": 0})
    """
    if not isinstance(submission, dict):
        return False, "submission must be a JSON object", {}
    raw = submission.get("controls", submission)
    if not isinstance(raw, dict):
        return False, "submission.controls must be a JSON object", {}

    expected = [s["name"] for s in schema]
    exp_set = set(expected)
    got_set = set(raw.keys())
    missing = [k for k in expected if k not in got_set]
    extra = sorted(got_set - exp_set)
    if missing:
        return False, f"missing controls: {missing}", {}
    if extra:
        return False, f"unexpected controls: {extra}", {}

    parsed: Dict[str, Any] = {}
    for spec in schema:
        name = spec["name"]
        ctype = spec["type"]
        val = raw[name]
        if isinstance(val, bool):
            return False, f"control '{name}' must not be boolean", {}
        if ctype == "continuous":
            if not isinstance(val, (int, float)):
                return False, f"continuous control '{name}' must be numeric, got {type(val).__name__}", {}
            fv = float(val)
            if not math.isfinite(fv):
                return False, f"continuous control '{name}' must be finite", {}
            lo = float(spec.get("min", -1.0))
            hi = float(spec.get("max", 1.0))
            if fv < lo - 1e-9 or fv > hi + 1e-9:
                return False, f"control '{name}'={fv} out of bounds [{lo}, {hi}]", {}
            parsed[name] = max(lo, min(hi, fv))
        elif ctype in ("binary", "categorical"):
            choices = spec["choices"]
            # Allow int (or exact integer float like 1.0 -> 1) only if matching an int choice
            matched = None
            for ch in choices:
                if isinstance(ch, int) and isinstance(val, (int, float)) and not isinstance(val, bool):
                    if float(val) == float(ch):
                        matched = ch
                        break
                elif isinstance(ch, str) and isinstance(val, str) and val == ch:
                    matched = ch
                    break
            if matched is None:
                return False, f"discrete control '{name}'={val!r} not in allowed choices {choices}", {}
            parsed[name] = matched
        else:
            return False, f"unknown schema control type {ctype!r}", {}
    return True, "ok", parsed


def is_legacy_scene(scene: Dict[str, Any]) -> bool:
    return "actuator" in scene and "control_schema" not in scene


def parse_any_scene_controls(scene: Dict[str, Any], submission: Any) -> Tuple[bool, str, Any]:
    """Unified control validation for both legacy v3.2 (8D coupling) and v4.0 typed schemas."""
    if is_legacy_scene(scene):
        from .coupling import parse_controls
        return parse_controls(scene["actuator"], submission)
    return parse_typed_controls(scene["control_schema"], submission)


def get_control_names(scene: Dict[str, Any]) -> List[str]:
    if is_legacy_scene(scene):
        return list(scene["actuator"]["control_names"])
    return [s["name"] for s in scene["control_schema"]]


def get_default_submission(scene: Dict[str, Any]) -> Dict[str, Any]:
    if is_legacy_scene(scene):
        return {"controls": {k: 0.0 for k in scene["actuator"]["control_names"]}}
    return {"controls": default_controls_from_schema(scene["control_schema"])}
