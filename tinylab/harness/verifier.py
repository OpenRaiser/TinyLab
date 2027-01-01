#!/usr/bin/env python3
"""Isolated Harbor Verifier v3.2 (runs ONLY during Harbor test phase with private_scene.json).

Audit #2 Fixes Applied:
  - P0: Strict Explicit-Commit gate requires `/workspace/.explicit_submit` marker (written ONLY
        on explicit `submit` action or Oracle `solve.sh`); uncommitted drafts score strictly 0.0
        with `error_kind="uncommitted_draft"` and are reported separately from preview snapshots!
  - P0: `verifier_agree` is strictly `null` when submission is missing/uncommitted/invalid/exception.
  - P1: Separates `cand_p*.json` / `cand_t*.json` preview/draft snapshots from `uncommitted_final.json`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List

sys.path.insert(0, "/tests")
from tinylab.worlds import REGISTRY


def _empty_verdict(error_kind: str, msg: str) -> Dict[str, Any]:
    return {
        "reward": 0.0, "s0_valid": False, "s1_local_fix": False, "s2_preservation": False,
        "s3_visual_fidelity": False, "s4_pass": False,
        "verifier_a_executed": False, "verifier_b_executed": False,
        "verifier_a_pass": False, "verifier_b_pass": False, "verifier_agree": None,
        "collateral_damage": False, "error_kind": error_kind,
        "details": {"error": msg},
    }


def _grade_file(scene: Dict[str, Any], path: pathlib.Path) -> Dict[str, Any]:
    family = scene["family"]
    if not path.exists():
        return _empty_verdict("missing_submission", f"missing {path}")
    try:
        raw = json.loads(path.read_text())
    except Exception as e:
        return _empty_verdict("parse_error", f"json_parse_error: {e}")
    try:
        v = REGISTRY[family]["verify"](scene, raw)
        v["error_kind"] = None if v["s0_valid"] else "schema_invalid"
        return v
    except Exception as e:
        return _empty_verdict("verifier_exception", f"verifier_exception: {type(e).__name__}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="/tests/private_scene.json")
    ap.add_argument("--submission", default="/workspace/submission.json")
    ap.add_argument("--commit-marker", default="/workspace/.explicit_submit")
    ap.add_argument("--snapshots-dir", default="/workspace/_snapshots")
    ap.add_argument("--reward-out", default="/logs/verifier/reward.txt")
    ap.add_argument("--verdict-out", default="/logs/verifier/verdict.json")
    args = ap.parse_args()

    scene = json.loads(pathlib.Path(args.scene).read_text())
    sub_p = pathlib.Path(args.submission)
    marker_p = pathlib.Path(args.commit_marker)

    if not marker_p.exists():
        if sub_p.exists():
            verdict = _empty_verdict("uncommitted_draft", "submission file present without explicit submit commit")
        else:
            verdict = _empty_verdict("missing_submission", f"missing {sub_p} and explicit commit marker")
        verdict["explicit_commit"] = False
    else:
        verdict = _grade_file(scene, sub_p)
        verdict["explicit_commit"] = True
        verdict["commit_source"] = marker_p.read_text().strip()[:64]

    verdict["task_id"] = scene["task_id"]
    verdict["family"] = scene["family"]
    verdict["difficulty"] = scene.get("difficulty", "hard")

    # Grade ONLY preview/draft trajectory snapshots (cand_p*.json / cand_t*.json), strictly excluding uncommitted_final.json!
    snap_dir = pathlib.Path(args.snapshots_dir)
    snaps: List[Dict[str, Any]] = []
    uncommitted_verdict = None
    if snap_dir.exists():
        for sp in sorted(snap_dir.glob("cand_*.json")):
            sv = _grade_file(scene, sp)
            snaps.append({
                "file": sp.name,
                "s0": sv["s0_valid"], "s1": sv["s1_local_fix"], "s2": sv["s2_preservation"],
                "s4": sv["s4_pass"], "collateral": sv["collateral_damage"],
            })
        unc_p = snap_dir / "uncommitted_final.json"
        if unc_p.exists():
            uv = _grade_file(scene, unc_p)
            uncommitted_verdict = {"s0": uv["s0_valid"], "s1": uv["s1_local_fix"], "s2": uv["s2_preservation"], "s4": uv["s4_pass"], "collateral": uv["collateral_damage"]}

    valid_snaps = [s for s in snaps if s["s0"]]
    first_snap = valid_snaps[0] if valid_snaps else None
    last_snap = valid_snaps[-1] if valid_snaps else None
    verdict["trajectory_forensics"] = {
        "n_snapshots": len(snaps),
        "n_valid_snapshots": len(valid_snaps),
        "first_candidate_s1": first_snap["s1"] if first_snap else None,
        "first_candidate_s2": first_snap["s2"] if first_snap else None,
        "first_candidate_s4": first_snap["s4"] if first_snap else None,
        "first_candidate_cd": first_snap["collateral"] if first_snap else None,
        "last_candidate_s4": last_snap["s4"] if last_snap else None,
        "ever_collateral_damage": any(s["collateral"] for s in valid_snaps),
        "recovered_from_cd": bool(any(s["collateral"] for s in valid_snaps) and verdict["s4_pass"]),
        "uncommitted_final": uncommitted_verdict,
        "snapshots": snaps[:20],
    }

    rew_p = pathlib.Path(args.reward_out)
    rew_p.parent.mkdir(parents=True, exist_ok=True)
    rew_p.write_text("1\n" if verdict["s4_pass"] else "0\n")
    pathlib.Path(args.verdict_out).write_text(json.dumps(verdict, indent=2, ensure_ascii=False))
    print(f"[VisRepair Verifier v3.2] {scene['task_id']} ({verdict['difficulty']}): pass={verdict['s4_pass']} commit={verdict['explicit_commit']} s0={verdict['s0_valid']} s1={verdict['s1_local_fix']} s2={verdict['s2_preservation']} cd={verdict['collateral_damage']} agree={verdict['verifier_agree']}")


if __name__ == "__main__":
    main()
