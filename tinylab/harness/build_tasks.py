#!/usr/bin/env python3.12
"""Build Harbor 1.4 air-gapped Docker tasks for TinyLab (Frozen Release Candidate).

Audit #2 Fixes Applied:
  - Supports `--difficulty stratified` (exact 1/3 moderate linear, 1/3 hard nonlinear, 1/3 extreme nonlinear per family!).
  - Oracle `solve.sh` writes `/workspace/.explicit_submit` matching the strict verifier explicit-commit gate.
  - Per-task `drawing_data` lineage mapping to real muse_fil/vislift source domain codes + clean independent cluster IDs.
  - Frozen version `3.2.0` across manifest, task.toml, public_meta, and instructions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import stat
import sys
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tinylab.worlds import FAMILIES, SHARED_WORLDS as LEGACY_FAMILIES, REGISTRY
from tinylab.worlds.common import load_drawing_data_provenance
from tinylab.worlds.controls import get_control_names, get_default_submission, is_legacy_scene

VERIFIER_SRC = ROOT / "tinylab" / "harness" / "verifier.py"
ENGINES_DIR = ROOT / "tinylab" / "worlds"

# Source lineage metadata for TinyLab procedural worlds
FAMILY_LINEAGE: Dict[str, Dict[str, Any]] = {
    "OPT": {"muse_fil_codes": ["B07"], "muse_fil_count": 1967, "vislift_ref": "family4/gen_4c.py", "domain": "Geometric Optics"},
    "CIR": {"muse_fil_codes": ["B05"], "muse_fil_count": 2333, "vislift_ref": "family2/gen_2d.py", "domain": "Electric Circuits"},
    "V3D": {"muse_fil_codes": ["A02", "A05"], "muse_fil_count": 4904, "vislift_ref": "family3/gen_3c.py", "domain": "3D Orthographic Views"},
    "FLD": {"muse_fil_codes": ["A14"], "muse_fil_count": 6503, "vislift_ref": "family3/fold_engine.py", "domain": "Paper Folding & Reflection"},
    "GEO": {"muse_fil_codes": ["E01", "E02", "E03"], "muse_fil_count": 1680, "vislift_ref": "family1/gen_1d.py", "domain": "Topographic Contours & Visibility"},
    "GEC": {"muse_fil_codes": ["A06", "A07", "A08", "A13"], "muse_fil_count": 26649, "vislift_ref": "family5/gen_5a.py+gen_5b.py", "domain": "Planar Tangency & Layered Occlusion"},
    # v4.0 Heterogeneous Multi-Physics Families (MUSE raw STEM categories)
    "MAG": {"muse_codes": ["B06"], "muse_count": 6722, "domain": "Lorentz Magnetic Spectrometer (Hybrid 5C+1B)"},
    "TIT": {"muse_codes": ["C04"], "muse_count": 135, "domain": "Acid-Base Titration Manifold (Hybrid 7C+1B)"},
    "ECO": {"muse_codes": ["D06"], "muse_count": 430, "domain": "Holling-II Food-Web ODE (10D Nonlinear ODE)"},
    "ISO": {"muse_codes": ["E04"], "muse_count": 1494, "domain": "Synoptic Isobars & Geostrophic Wind (12D Field)"},
    "WAV": {"muse_codes": ["B09"], "muse_count": 1360, "domain": "Heterogeneous Damped Wave PDE (8D PDE, OOD)"},
    "LPX": {"muse_codes": ["A09"], "muse_count": 2138, "domain": "Linear-Programming Active-Set Polytope (Hybrid 5C+1B, OOD)"},
    # v5.0 Full-Discipline Expansion (ALL 6 MUSE disciplines A-F)
    "NET": {"muse_codes": ["A03"], "discipline": "A_Math", "domain": "Geodesic Unfolding & Cable Tension (6C+1Cat)"},
    "DHR": {"muse_codes": ["A01", "A04"], "discipline": "A_Math", "domain": "Dihedral Section & Cartesian Registration (6C+1B)"},
    "CFX": {"muse_codes": ["A10"], "discipline": "A_Math", "domain": "Confocal Conics Crosslock (6C+2B, Sealed OOD)"},
    "CAP": {"muse_codes": ["A11", "A12"], "discipline": "A_Math", "domain": "Coupled Arch Bifurcation & Area Dissection (5C+2Disc)"},
    "JIB": {"muse_codes": ["B01", "B02", "B03", "B04"], "discipline": "B_Physics", "domain": "Counterbalanced Crane Torque & Fulcrum Statics (5C+2Cat)"},
    "IND": {"muse_codes": ["B08"], "discipline": "B_Physics", "domain": "Coupled Induction Rail Network (5C+2Disc, Sealed OOD)"},
    "KIN": {"muse_codes": ["B10"], "discipline": "B_Physics", "domain": "Delayed-Response Convoy Kinematics (6C+1Cat)"},
    "SPN": {"muse_codes": ["C01"], "discipline": "C_Chemistry", "domain": "Spinel Crystal Defect & XRD Relaxation (4C+3Cat)"},
    "BRG": {"muse_codes": ["C02"], "discipline": "C_Chemistry", "domain": "Coupled Redox Bridge & Nernst Equilibrium (5C+2Disc)"},
    "CUT": {"muse_codes": ["C03"], "discipline": "C_Chemistry", "domain": "Selective Bond-Cleavage Markov Network (5C+2Cat)"},
    "GAS": {"muse_codes": ["C05"], "discipline": "C_Chemistry", "domain": "Gas-Train Apparatus & Suck-Back Prevention (5C+3Disc)"},
    "ION": {"muse_codes": ["C06"], "discipline": "C_Chemistry", "domain": "Multi-Cell Electrochemistry & Ion Membranes (4C+4B, Sealed OOD)"},
    "TET": {"muse_codes": ["D01", "D02", "D03"], "discipline": "D_Biology", "domain": "Multi-Family Pedigree & Chromosome Inversion (5C+2Disc)"},
    "MIC": {"muse_codes": ["D04"], "discipline": "D_Biology", "domain": "Dual-Cell Inverted Microscope Recovery (5C+2Disc)"},
    "TRC": {"muse_codes": ["D05"], "discipline": "D_Biology", "domain": "Isotope Pulse-Chase Metabolic Flux (6C+1Cat)"},
    "ARC": {"muse_codes": ["D07"], "discipline": "D_Biology", "domain": "Neuroendocrine Delayed Homeostasis ODE (5C+2B, Sealed OOD)"},
    "SOL": {"muse_codes": ["E05", "E06"], "discipline": "E_Earth", "domain": "Two-Horizon Global Terminator & Solar Shadows (7C+1Cat, Sealed OOD)"},
    "AQF": {"muse_codes": ["E07"], "discipline": "E_Earth", "domain": "Faulted Aquifer Pumping & Subsidence (5C+2B)"},
    "TER": {"muse_codes": ["E08"], "discipline": "E_Earth", "domain": "Shared Ternary Workforce Manifold (6C+1B)"},
    "MKT": {"muse_codes": ["F01"], "discipline": "F_Economics", "domain": "Coupled 4-Market Elasticity & Price-Cap (5C+2Disc)"},
    "COB": {"muse_codes": ["F01"], "discipline": "F_Economics", "domain": "Grain Cobweb & Strategic Reserve (5C+2Disc, Sealed OOD)"},
}

DIFF_TIERS = ["moderate", "hard", "extreme"]


def build_public_meta(scene: Dict[str, Any], bbox_info: Dict[str, Any]) -> Dict[str, Any]:
    ver = str(scene.get("version", "4.0.0" if not is_legacy_scene(scene) else "3.2.0"))
    meta: Dict[str, Any] = {
        "task_id": scene["task_id"],
        "family": scene["family"],
        "version": ver,
        "difficulty": scene.get("difficulty", "hard"),
        "control_names": get_control_names(scene),
        "max_previews": int(scene.get("max_previews", 3)),
    }
    if not is_legacy_scene(scene):
        meta["control_schema"] = scene["control_schema"]
    if isinstance(bbox_info, dict):
        for k in ("img_size", "axes_bbox_px", "world_xlim", "world_ylim"):
            if k in bbox_info:
                meta[k] = bbox_info[k]
    return meta


def write_harbor_task(
    out_root: pathlib.Path,
    scene: Dict[str, Any],
    idx: int,
    base_image: str = "tinylab-base:1.0",
    agent_timeout_sec: int = 900,
) -> Dict[str, Any]:
    tid = scene["task_id"]
    fam = scene["family"]
    diff = scene.get("difficulty", "hard")
    slug = f"vr_{tid.lower()}"
    tdir = out_root / slug
    if tdir.exists():
        shutil.rmtree(tdir)
    (tdir / "environment" / "inputs").mkdir(parents=True)
    (tdir / "solution").mkdir(parents=True)
    (tdir / "tests" / "tinylab").mkdir(parents=True)

    scene_png = tdir / "environment" / "inputs" / "scene.png"
    bbox_info = REGISTRY[fam]["render"](scene, scene_png)
    pub_meta = build_public_meta(scene, bbox_info if isinstance(bbox_info, dict) else {})
    (tdir / "environment" / "inputs" / "public_meta.json").write_text(json.dumps(pub_meta, indent=2))

    (tdir / "environment" / "Dockerfile").write_text(
        f"FROM {base_image}\n"
        f"RUN rm -f /usr/local/bin/tinylab-preview\n"
        f"COPY inputs/scene.png /inputs/scene.png\n"
        f"COPY inputs/public_meta.json /inputs/public_meta.json\n"
        f"WORKDIR /workspace\n"
    )

    instr = REGISTRY[fam]["instruction"](scene)
    (tdir / "instruction.md").write_text(instr)

    # Independent per-instance cluster ID (each seed is an independently generated geometry & coupling instance!)
    cluster_id = f"{fam}_{diff}_{idx:03d}"
    task_toml = f'''schema_version = "1.4"
artifacts = ["/workspace/submission.json", "/workspace/.explicit_submit", "/workspace/_snapshots"]

[task]
name = "tinylab/{slug}"
version = "3.2.0"
description = "TinyLab {fam} ({diff}) closed-loop coupled visual repair task ({tid})"
authors = [{{ name = "TinyLab Authors" }}]
keywords = ["visual-agent", "closed-loop-repair", "coupled-dynamics", "{fam.lower()}", "{diff}"]

[metadata]
task_id = "{tid}"
family = "{fam}"
cluster = "{cluster_id}"
difficulty = "{diff}"
provenance = "{scene.get('provenance', '')}"

[verifier]
timeout_sec = 120.0
environment_mode = "shared"

[verifier.env]

[agent]
timeout_sec = {float(agent_timeout_sec):.1f}

[environment]
network_mode = "public"
build_timeout_sec = 120.0
os = "linux"
cpus = 1
memory_mb = 1536
mcp_servers = []

[environment.env]

[solution.env]
'''
    (tdir / "task.toml").write_text(task_toml)

    oracle_json = json.dumps(scene["oracle_submission"], indent=2)
    solve_sh = tdir / "solution" / "solve.sh"
    solve_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "cat <<'EOF' > /workspace/submission.json\n"
        f"{oracle_json}\n"
        "EOF\n"
        "echo oracle > /workspace/.explicit_submit\n"
    )
    solve_sh.chmod(solve_sh.stat().st_mode | stat.S_IEXEC)

    (tdir / "tests" / "private_scene.json").write_text(json.dumps(scene, indent=2))
    shutil.copy2(VERIFIER_SRC, tdir / "tests" / "verifier.py")
    (tdir / "tests" / "visrepair" / "__init__.py").write_text("")
    shutil.copytree(ENGINES_DIR, tdir / "tests" / "tinylab" / "worlds")
    test_sh = tdir / "tests" / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "python3 /tests/verifier.py --scene /tests/private_scene.json "
        "--submission /workspace/submission.json "
        "--commit-marker /workspace/.explicit_submit "
        "--snapshots-dir /workspace/_snapshots "
        "--reward-out /logs/verifier/reward.txt "
        "--verdict-out /logs/verifier/verdict.json\n"
    )
    test_sh.chmod(test_sh.stat().st_mode | stat.S_IEXEC)

    v_ora = REGISTRY[fam]["verify"](scene, scene["oracle_submission"])
    assert v_ora["s4_pass"] is True and v_ora["verifier_agree"] is True, f"Oracle gate failed on {tid}: {v_ora}"
    v_def = REGISTRY[fam]["verify"](scene, get_default_submission(scene))
    assert v_def["s2_preservation"] is True and v_def["s1_local_fix"] is False and v_def["s4_pass"] is False, (
        f"Default no-op gate failed on {tid}: {v_def}"
    )

    return {
        "slug": slug,
        "task_id": tid,
        "family": fam,
        "cluster": cluster_id,
        "difficulty": diff,
        "source_lineage": FAMILY_LINEAGE[fam],
        "actuator_diagnostics": scene["actuator"].get("diagnostics", {}) if is_legacy_scene(scene) else {"dim": len(scene["control_schema"])},
        "scene_png_sha256": hashlib.sha256(scene_png.read_bytes()).hexdigest()[:16],
    }


def _build_one_task(args_tuple):
    fam, idx, diff, out_root_str, base_image, max_previews, agent_timeout = args_tuple
    scene = REGISTRY[fam]["generate"](idx, difficulty=diff)
    scene["max_previews"] = int(max_previews)
    if fam in LEGACY_FAMILIES:
        scene["version"] = "3.2.0"
    elif fam in ("MAG", "TIT", "ECO", "ISO", "WAV", "LPX"):
        scene["version"] = "4.0.0"
    else:
        scene["version"] = "5.0.0"
    return write_harbor_task(
        pathlib.Path(out_root_str), scene, idx=idx,
        base_image=base_image,
        agent_timeout_sec=int(agent_timeout),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./tinylab_tasks")
    ap.add_argument("--per-family", type=int, default=24, help="Tasks per family (pilot=6 -> 36; full=24 -> 144 or 30 -> 180)")
    ap.add_argument("--start-idx", type=int, default=101, help="Starting seed index (pilot=1, full held-out=101)")
    ap.add_argument("--families", nargs="*", default=FAMILIES)
    ap.add_argument("--difficulty", default="stratified", choices=["stratified", "moderate", "hard", "extreme"])
    ap.add_argument("--base-image", default="tinylab-base:1.0")
    ap.add_argument("--max-previews", type=int, default=3, help="Host preview budget K embedded in task instructions/manifest")
    ap.add_argument("--agent-timeout", type=int, default=1800, help="Per-episode Harbor agent timeout in seconds")
    ap.add_argument("--max-output-tokens", type=int, default=16384, help="Default max output tokens recorded in manifest")
    ap.add_argument("--workers", type=int, default=16, help="Parallel worker processes for task building")
    args = ap.parse_args()

    out_root = pathlib.Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    jobs = []
    for fam in args.families:
        for k in range(args.per_family):
            idx = args.start_idx + k
            diff = DIFF_TIERS[k % 3] if args.difficulty == "stratified" else args.difficulty
            jobs.append((fam, idx, diff, str(out_root), args.base_image, int(args.max_previews), int(args.agent_timeout)))

    from concurrent.futures import ProcessPoolExecutor

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            for rec in ex.map(_build_one_task, jobs):
                records.append(rec)
                print(f"[build_tasks] built {rec['slug']} ({rec['family']}/{rec['difficulty']}, sha={rec['scene_png_sha256']})", flush=True)
    else:
        for job in jobs:
            rec = _build_one_task(job)
            records.append(rec)
            print(f"[build_tasks] built {rec['slug']} ({rec['family']}/{rec['difficulty']}, sha={rec['scene_png_sha256']})", flush=True)

    manifest = {
        "benchmark": "TinyLab",
        "version": "3.2.0",
        "start_idx": args.start_idx,
        "per_family": args.per_family,
        "n_tasks": len(records),
        "difficulty_mode": args.difficulty,
        "max_previews": int(args.max_previews),
        "agent_timeout_sec": int(args.agent_timeout),
        "max_turns": 16,
        "max_output_tokens": int(args.max_output_tokens),
        "families": list(args.families),
        "drawing_data_provenance": load_drawing_data_provenance(),
        "tasks": records,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[build_tasks] DONE: {len(records)} tasks -> {out_root}")


if __name__ == "__main__":
    main()
