#!/usr/bin/env python3.12
"""Host-side black-box visual preview renderer for TinyLab.

Executes STRICTLY ON THE HOST (never inside the agent Docker container!) using the
private_scene.json and the agent's candidate.json:
  - Default mode (`Track V`/`VB`): emits ONLY a deterministic PNG (ZERO scores, ZERO residuals).
  - Readout mode (`--readout-out`, `Track VR`): atomically emits the deterministic PNG AND a
    strictly pixel/display-quantized observable readout JSON (ZERO hidden state/targets/flags).
  - State-only mode (`--state-only`, `Track S`): legacy exact-state diagnostic control.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tinylab.worlds import REGISTRY
from tinylab.worlds.controls import is_legacy_scene, parse_any_scene_controls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--state-only", action="store_true")
    ap.add_argument("--readout-out", default="")
    ap.add_argument("--readout-only", action="store_true")
    ap.add_argument("--frame-idx", type=int, default=0)
    args = ap.parse_args()

    scene = json.loads(pathlib.Path(args.scene).read_text())
    cand = json.loads(pathlib.Path(args.candidate).read_text())
    fam = scene["family"]
    render_fn = REGISTRY[fam]["render"]

    ok, msg, parsed = parse_any_scene_controls(scene, cand)
    if not ok:
        print(f"INVALID_CONTROLS: {msg}", file=sys.stderr)
        sys.exit(2)

    if args.state_only:
        if not is_legacy_scene(scene):
            print("STATE_ONLY_UNSUPPORTED_FOR_HETEROGENEOUS_ENGINE", file=sys.stderr)
            sys.exit(2)
        from tinylab.worlds.coupling import eval_coupled_state
        act = scene["actuator"]
        names = list(act["control_names"])
        x_cur = [round(float(v), 6) for v in eval_coupled_state(act, parsed)]
        x_gt = [round(float(v), 6) for v in act["x_gt"]]
        res = [round(float(a - b), 6) for a, b in zip(x_cur, x_gt)]
        s_nom = [round(float(v), 6) for v in act["nominal_scales"]]
        payload = {
            "control_names": names,
            "u": [round(float(v), 6) for v in parsed],
            "x_state": x_cur,
            "x_target": x_gt,
            "residual_x_minus_target": res,
            "nominal_scales": s_nom,
        }
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload))
        return

    if args.readout_only:
        from tinylab.worlds.readouts import extract_observable_readout
        ro = extract_observable_readout(scene, cand, frame_idx=int(args.frame_idx))
        if args.readout_out:
            pathlib.Path(args.readout_out).write_text(json.dumps(ro, indent=2))
        print(json.dumps(ro))
        return

    if not args.out:
        print("MISSING --out path", file=sys.stderr)
        sys.exit(2)
    render_fn(scene, args.out, submission=cand)
    if args.readout_out:
        from tinylab.worlds.readouts import extract_observable_readout
        ro = extract_observable_readout(scene, cand, frame_idx=int(args.frame_idx))
        pathlib.Path(args.readout_out).write_text(json.dumps(ro, indent=2))
    print(f"OK: rendered preview to {args.out}")


if __name__ == "__main__":
    main()
