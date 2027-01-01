"""Unified command-line interface for TinyLab."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tinylab.eval.report import print_report
from tinylab.worlds import COHORT_MAP, DISCIPLINE_MAP, FAMILIES, REGISTRY, TITLE_MAP
from tinylab.worlds.controls import get_default_submission


def cmd_list(_args: argparse.Namespace) -> int:
    print(f"{'Code':6s} {'Discipline':14s} {'Cohort':12s} {'Title'}")
    print("-" * 64)
    for code in FAMILIES:
        print(f"{code:6s} {DISCIPLINE_MAP[code]:14s} {COHORT_MAP[code]:12s} {TITLE_MAP[code]}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print_report(Path(args.data_dir) if args.data_dir else None)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    worlds = [w.upper() for w in args.worlds] if args.worlds else list(FAMILIES)
    diffs = ["moderate", "hard", "extreme"]
    n_ok = n_tot = 0
    for fam in worlds:
        entry = REGISTRY[fam]
        fam_ok = True
        for k in range(args.per_world):
            idx = 101 + k
            diff = diffs[k % 3]
            scene = entry["generate"](idx, difficulty=diff)
            v_oracle = entry["verify"](scene, scene["oracle_submission"])
            v_default = entry["verify"](scene, get_default_submission(scene))
            v_blank = entry["verify"](scene, {})
            ok = bool(v_oracle.get("s4_pass")) and not bool(v_default.get("s4_pass")) and not bool(v_blank.get("s4_pass"))
            n_tot += 1
            if ok:
                n_ok += 1
            else:
                fam_ok = False
                print(f"FAIL {fam}_{idx} ({diff}): oracle={v_oracle.get('s4_pass')} default={v_default.get('s4_pass')} blank={v_blank.get('s4_pass')}")
        if fam_ok:
            print(f"[PASS] {fam:4s} ({args.per_world} scene(s): Oracle=100%, Default=0%, Blank=0%)")
    print(f"Witness verification summary: {n_ok}/{n_tot} passed across {len(worlds)} worlds.")
    return 0 if n_ok == n_tot else 1


def cmd_render(args: argparse.Namespace) -> int:
    fam = args.world.upper()
    if fam not in REGISTRY:
        print(f"Unknown world '{fam}'. Available: {', '.join(FAMILIES)}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = REGISTRY[fam]
    scene = entry["generate"](args.index, difficulty=args.difficulty)
    init_p = out_dir / f"{fam}_{args.index}_init.png"
    ora_p = out_dir / f"{fam}_{args.index}_oracle.png"
    entry["render"](scene, init_p)
    entry["render"](scene, ora_p, submission=scene["oracle_submission"])
    v_ora = entry["verify"](scene, scene["oracle_submission"])
    print(f"Rendered {fam}_{args.index} ({args.difficulty}) -> {init_p} & {ora_p} (Oracle s4_pass={v_ora['s4_pass']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinylab", description="TinyLab: 25 Pure Synthetic Scientific Worlds for Agentic Vision")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("list", help="List all 25 worlds with discipline and cohort")
    p_ls.set_defaults(func=cmd_list)

    p_rep = sub.add_parser("report", help="Reproduce archived 10-model leaderboard and replay metrics")
    p_rep.add_argument("--data-dir", default=None, help="Optional path to data/ directory")
    p_rep.set_defaults(func=cmd_report)

    p_ver = sub.add_parser("verify", help="Run constructive witness checks across worlds (Oracle=100%, Default/Blank=0%)")
    p_ver.add_argument("--per-world", type=int, default=1, help="Scenes per world (1=fast smoke, 18=full 450-scene audit)")
    p_ver.add_argument("--worlds", nargs="*", default=None, help="Optional subset of world codes (e.g. NET WAV MIC)")
    p_ver.set_defaults(func=cmd_verify)

    p_ren = sub.add_parser("render", help="Render initial fault and verified oracle PNGs for a world")
    p_ren.add_argument("--world", required=True, help="World code (e.g. NET, OPT, MIC)")
    p_ren.add_argument("--index", type=int, default=113, help="Scene index (default: 113)")
    p_ren.add_argument("--difficulty", default="moderate", choices=["moderate", "hard", "extreme"])
    p_ren.add_argument("--out-dir", default="./rendered", help="Output directory")
    p_ren.set_defaults(func=cmd_render)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
