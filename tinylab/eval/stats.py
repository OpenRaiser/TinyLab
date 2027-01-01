#!/usr/bin/env python3.12
"""Comprehensive Statistical Aggregator & Independent Host Re-Verifier for TinyLab.

Computes:
  - 5-stage funnel (S0 Valid, S1 Local Fix, S2 Preservation, S3 Visual Fidelity, S4 Pass@1)
  - Stratified 10,000-resample Bootstrap 95% CIs (overall, per-family, per-difficulty regime)
  - Unconditional Final CD P(S1 & ~S2), Conditional Final CD P(~S2 | S1), Ever/Transient CD,
    and Visual Damage Recovery P(S4 | EverCD)
  - Preview-step pass curves (p1..p4)
  - Valid-only Verifier A vs Verifier B agreement + Independent Host Re-Verification check
  - Exact two-sided McNemar tests with Holm-Bonferroni correction across paired tracks (V vs I, I vs T, T vs A0)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def collect_job(job_dir: pathlib.Path, manifest_tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_slug: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    if job_dir.exists():
        for tdir in sorted(job_dir.iterdir()):
            if not tdir.is_dir():
                continue
            slug = tdir.name.split("__")[0]
            verd_p = tdir / "verifier" / "verdict.json"
            traj_p = tdir / "agent" / "agent_trajectory.json"
            res_p = tdir / "result.json"

            verd = json.loads(verd_p.read_text()) if verd_p.exists() else None
            traj = json.loads(traj_p.read_text()) if traj_p.exists() else None
            res = json.loads(res_p.read_text()) if res_p.exists() else None
            mtime = verd_p.stat().st_mtime if verd_p.exists() else (res_p.stat().st_mtime if res_p.exists() else tdir.stat().st_mtime)

            prev = by_slug.get(slug)
            if prev is None or (verd is not None and (prev[1].get("verdict") is None or mtime > prev[0])):
                by_slug[slug] = (mtime, {"verdict": verd, "traj": traj, "result": res, "trial_dir": str(tdir)})

    rows: List[Dict[str, Any]] = []
    for mt in manifest_tasks:
        slug = mt["slug"]
        fam = mt["family"]
        diff = mt.get("difficulty", "hard")
        rec = by_slug[slug][1] if slug in by_slug else {}
        verd = rec.get("verdict")
        traj_sum = (rec.get("traj") or {}).get("summary") or {}
        res = rec.get("result") or {}
        exc = res.get("exception_info")

        if verd is None:
            row = {
                "slug": slug, "task_id": mt["task_id"], "family": fam, "difficulty": diff,
                "cluster": mt.get("cluster", slug), "completed": False, "has_exception": bool(exc),
                "explicit_commit": False, "s0": False, "s1": False, "s2": False, "s3": False, "s4": False,
                "va": False, "vb": False, "agree": None, "collateral": False,
                "ever_cd": False, "recovered_cd": False, "p_pass": [False, False, False, False],
                "status": traj_sum.get("status") or ("exception" if exc else "missing"),
                "turns": int(traj_sum.get("turns_used") or 0),
                "n_previews": int(traj_sum.get("n_previews") or 0),
                "n_bash": int(traj_sum.get("n_bash") or 0),
                "n_view": int(traj_sum.get("n_view") or 0),
                "n_invalid": int(traj_sum.get("n_invalid") or 0),
                "in_tok": int(traj_sum.get("input_tokens") or 0),
                "out_tok": int(traj_sum.get("output_tokens") or 0),
                "wall_sec": float(traj_sum.get("wall_sec") or 0.0),
                "fail_cat": "E0_exec_attrition",
                "trial_dir": rec.get("trial_dir"),
            }
        else:
            s0 = bool(verd["s0_valid"])
            s1 = bool(verd["s1_local_fix"])
            s2 = bool(verd["s2_preservation"])
            s3 = bool(verd["s3_visual_fidelity"])
            s4 = bool(verd["s4_pass"])
            tf = verd.get("trajectory_forensics") or {}
            snaps = tf.get("snapshots") or []
            p_pass = [bool(any(s.get("s4") for s in snaps[:k])) for k in (1, 2, 3, 4)]
            st_lbl = traj_sum.get("status") or "ok"
            if s4:
                fcat = "S_pass"
            elif st_lbl == "policy_block":
                fcat = "E0_policy_block"
            elif st_lbl == "transport_error":
                fcat = "E0_transport_error"
            elif not s0:
                fcat = "E0_exec_attrition"
            elif not s1:
                fcat = "E1_local_fix_fail"
            elif not s2:
                fcat = "E2_collateral_damage"
            else:
                fcat = "E3_visual_fidelity_fail"
            row = {
                "slug": slug, "task_id": mt["task_id"], "family": fam, "difficulty": diff,
                "cluster": mt.get("cluster", slug), "completed": True, "has_exception": bool(exc),
                "explicit_commit": bool(verd.get("explicit_commit", False)),
                "s0": s0, "s1": s1, "s2": s2, "s3": s3, "s4": s4,
                "va": bool(verd["verifier_a_pass"]), "vb": bool(verd["verifier_b_pass"]),
                "agree": verd.get("verifier_agree") if s0 else None,
                "collateral": bool(s1 and not s2),
                "ever_cd": bool(any(bool(s.get("s1")) and not bool(s.get("s2")) for s in snaps)),
                "recovered_cd": bool(s4 and any(bool(s.get("s1")) and not bool(s.get("s2")) for s in snaps)),
                "p_pass": p_pass,
                "status": st_lbl,
                "turns": int(traj_sum.get("turns_used") or 0),
                "n_previews": int(traj_sum.get("n_previews") or 0),
                "n_bash": int(traj_sum.get("n_bash") or 0),
                "n_view": int(traj_sum.get("n_view") or 0),
                "n_invalid": int(traj_sum.get("n_invalid") or 0),
                "in_tok": int(traj_sum.get("input_tokens") or 0),
                "out_tok": int(traj_sum.get("output_tokens") or 0),
                "wall_sec": float(traj_sum.get("wall_sec") or 0.0),
                "fail_cat": fcat,
                "trial_dir": rec.get("trial_dir"),
            }
        rows.append(row)
    return summarize_rows(rows)


def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Exact two-sided Wilson 95% score interval in percentage points."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n))) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def cluster_bootstrap_ci(rows: List[Dict[str, Any]], key: str = "s4", n_boot: int = 10000, seed: int = 42) -> Tuple[float, float]:
    if not rows:
        return (0.0, 0.0)
    # Stratify by (family, difficulty) to preserve exact experimental balance
    by_stratum: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in rows:
        by_stratum[(r["family"], r["difficulty"])].append(1.0 if r[key] else 0.0)

    k_tot = sum(1 for r in rows if r[key])
    if k_tot == 0 or k_tot == len(rows):
        return wilson_ci95(k_tot, len(rows))

    rng = np.random.default_rng(seed)
    strata = sorted(by_stratum.keys())
    arrs = [np.asarray(by_stratum[s], dtype=float) for s in strata]
    weights = np.asarray([len(a) for a in arrs], dtype=float)
    weights /= weights.sum()

    boot_means = np.zeros(n_boot, dtype=float)
    for a, w in zip(arrs, weights):
        idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        boot_means += w * a[idx].mean(axis=1)
    return (round(float(np.percentile(boot_means, 2.5)) * 100.0, 2), round(float(np.percentile(boot_means, 97.5)) * 100.0, 2))


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    s0 = sum(r["s0"] for r in rows)
    s1 = sum(r["s1"] for r in rows)
    s2 = sum(r["s2"] for r in rows)
    s3 = sum(r["s3"] for r in rows)
    s4 = sum(r["s4"] for r in rows)
    coll = sum(r["collateral"] for r in rows)
    ever_cd = sum(r["ever_cd"] for r in rows)
    rec_cd = sum(r["recovered_cd"] for r in rows)
    valid_agree = [r["agree"] for r in rows if r["agree"] is not None]
    agree_pct: Optional[float] = round(100.0 * sum(bool(x) for x in valid_agree) / len(valid_agree), 2) if valid_agree else None

    def _group_stats(sub_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        fn = len(sub_rows)
        if fn == 0:
            return {"n": 0}
        fs1 = sum(r["s1"] for r in sub_rows)
        fs4 = sum(r["s4"] for r in sub_rows)
        fcol = sum(r["collateral"] for r in sub_rows)
        fecd = sum(r["ever_cd"] for r in sub_rows)
        return {
            "n": fn,
            "s0_pct": round(100.0 * sum(r["s0"] for r in sub_rows) / fn, 1),
            "s1_pct": round(100.0 * fs1 / fn, 1),
            "s2_pct": round(100.0 * sum(r["s2"] for r in sub_rows) / fn, 1),
            "s4_pct": round(100.0 * fs4 / fn, 1),
            "uncond_cd_pct": round(100.0 * fcol / fn, 1),
            "cond_cd_pct": round(100.0 * fcol / fs1, 1) if fs1 > 0 else None,
            "ever_cd_pct": round(100.0 * fecd / fn, 1),
        }

    by_fam = {fam: _group_stats([r for r in rows if r["family"] == fam]) for fam in sorted({r["family"] for r in rows})}
    by_diff = {d: _group_stats([r for r in rows if r["difficulty"] == d]) for d in ["moderate", "hard", "extreme"] if any(r["difficulty"] == d for r in rows)}
    waterfall = defaultdict(int)
    for r in rows:
        waterfall[r["fail_cat"]] += 1

    pb_n = waterfall.get("E0_policy_block", 0)
    te_n = waterfall.get("E0_transport_error", 0)
    completed_n = sum(r["completed"] for r in rows)
    clean_rows = [
        r for r in rows
        if r["completed"] and r["fail_cat"] not in ("E0_policy_block", "E0_transport_error") and not r["has_exception"]
    ]
    clean_s4 = sum(r["s4"] for r in clean_rows)

    return {
        "n": n,
        "completed": completed_n,
        "is_complete": (completed_n == n),
        "exceptions": sum(r["has_exception"] for r in rows),
        "policy_blocks": pb_n,
        "transport_errors": te_n,
        "clean_n": len(clean_rows),
        "clean_s4_pct": round(100.0 * clean_s4 / len(clean_rows), 2) if clean_rows else 0.0,
        "explicit_commit_pct": round(100.0 * sum(r["explicit_commit"] for r in rows) / n, 2),
        "s0_pct": round(100.0 * s0 / n, 2),
        "s1_local_pct": round(100.0 * s1 / n, 2),
        "s2_preserve_pct": round(100.0 * s2 / n, 2),
        "s3_visual_pct": round(100.0 * s3 / n, 2),
        "s4_pass_pct": round(100.0 * s4 / n, 2),
        "s4_ci95": cluster_bootstrap_ci(rows, "s4"),
        "uncond_cd_pct": round(100.0 * coll / n, 2),
        "collateral_damage_pct": round(100.0 * coll / s1, 2) if s1 > 0 else None,
        "collateral_denom": s1,
        "repair_retention_pct": round(100.0 * s4 / s1, 2) if s1 > 0 else None,
        "ever_cd_pct": round(100.0 * ever_cd / n, 2),
        "ever_cd_count": ever_cd,
        "damage_recovery_pct": round(100.0 * rec_cd / ever_cd, 2) if ever_cd > 0 else None,
        "preview_curve_pct": [round(100.0 * sum(r["p_pass"][k] for r in rows) / n, 2) for k in range(4)],
        "verifier_agree_pct": agree_pct,
        "verifier_agree_denom": len(valid_agree),
        "mean_turns": round(float(np.mean([r["turns"] for r in rows])), 2),
        "mean_previews": round(float(np.mean([r["n_previews"] for r in rows])), 2),
        "mean_bash": round(float(np.mean([r["n_bash"] for r in rows])), 2),
        "mean_view": round(float(np.mean([r["n_view"] for r in rows])), 2),
        "mean_invalid": round(float(np.mean([r["n_invalid"] for r in rows])), 2),
        "mean_in_tok": round(float(np.mean([r["in_tok"] for r in rows])), 0),
        "mean_out_tok": round(float(np.mean([r["out_tok"] for r in rows])), 0),
        "mean_wall_s": round(float(np.mean([r["wall_sec"] for r in rows])), 1),
        "waterfall": dict(waterfall),
        "by_family": by_fam,
        "by_difficulty": by_diff,
        "rows": rows,
    }


def paired_mcnemar(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]], key: str = "s4") -> Dict[str, Any]:
    map_a = {r["slug"]: bool(r[key]) for r in rows_a if r.get("completed", True)}
    map_b = {r["slug"]: bool(r[key]) for r in rows_b if r.get("completed", True)}
    common = sorted(set(map_a) & set(map_b))
    n10 = sum(1 for k in common if map_a[k] and not map_b[k])
    n01 = sum(1 for k in common if not map_a[k] and map_b[k])
    diff_pp = round(100.0 * (n10 - n01) / len(common), 2) if common else 0.0
    p_val = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"n_common": len(common), "a_only": n10, "b_only": n01, "diff_pp": diff_pp, "mcnemar_p": p_val}


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def reverify_host_side(jobs_dir: pathlib.Path, tasks_dir: pathlib.Path, collected: Dict[str, Any]) -> Dict[str, Any]:
    """Independent host-side re-verification of collected submitted artifacts against container verdicts."""
    from tinylab.worlds import REGISTRY
    checked = matched = mismatches = 0
    for jname, jdata in collected.items():
        for r in jdata.get("rows", []):
            tdir_s = r.get("trial_dir")
            if not tdir_s or not r.get("completed"):
                continue
            tdir = pathlib.Path(tdir_s)
            art_sub = tdir / "artifacts" / "workspace" / "submission.json"
            art_mk = tdir / "artifacts" / "workspace" / ".explicit_submit"
            if not art_sub.exists():
                # Harbor copies artifacts directly under artifacts/ or workspace/ depending on version
                cands = list(tdir.glob("artifacts/**/submission.json"))
                art_sub = cands[0] if cands else art_sub
                mk_c = list(tdir.glob("artifacts/**/.explicit_submit"))
                art_mk = mk_c[0] if mk_c else art_mk
            if not art_sub.exists() or not art_mk.exists():
                continue
            priv = json.loads((tasks_dir / r["slug"] / "tests" / "private_scene.json").read_text())
            hv = REGISTRY[priv["family"]]["verify"](priv, json.loads(art_sub.read_text()))
            checked += 1
            if bool(hv["s4_pass"]) == bool(r["s4"]):
                matched += 1
            else:
                mismatches += 1
    return {"checked": checked, "matched": matched, "mismatches": mismatches}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--jobs-dir", required=True)
    ap.add_argument("--reverify-tasks-dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    mf = json.loads(pathlib.Path(args.manifest).read_text())
    tasks = mf["tasks"]
    jdir = pathlib.Path(args.jobs_dir)
    raw_jobs: Dict[str, Any] = {}
    report: Dict[str, Any] = {"manifest": args.manifest, "n_tasks": len(tasks), "jobs": {}, "paired_contrasts": {}}

    print(f"| Job | Done | Exc | S0 | S1 | S2 | S4 Pass@1 (95% CI) | CondCD | UncondCD | EverCD | Rec | Prev | Turns |")
    print(f"|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sub in sorted(jdir.iterdir()):
        if not sub.is_dir():
            continue
        res = collect_job(sub, tasks)
        raw_jobs[sub.name] = res
        report["jobs"][sub.name] = {k: v for k, v in res.items() if k != "rows"}
        ci = res["s4_ci95"]
        cd_s = f"{res['collateral_damage_pct']:.1f}%" if res["collateral_damage_pct"] is not None else "NA"
        rec_s = f"{res['damage_recovery_pct']:.1f}%" if res["damage_recovery_pct"] is not None else "NA"
        print(
            f"| {sub.name} | {res['completed']}/{res['n']} | {res['exceptions']} | {res['s0_pct']:.1f}% | "
            f"{res['s1_local_pct']:.1f}% | {res['s2_preserve_pct']:.1f}% | "
            f"**{res['s4_pass_pct']:.1f}%** [{ci[0]:.1f},{ci[1]:.1f}] | {cd_s} | {res['uncond_cd_pct']:.1f}% | "
            f"{res['ever_cd_pct']:.1f}% | {rec_s} | {res['mean_previews']:.1f} | {res['mean_turns']:.1f} |"
        )

    # Automatic paired contrasts for any model with V3 (or V) and I/T/A0 jobs
    v_prefix = "full_V3_" if any(k.startswith("full_V3_") for k in raw_jobs) else "full_V_"
    v_tag = "V3" if v_prefix == "full_V3_" else "V"
    models_seen = sorted({k[len(v_prefix):] for k in raw_jobs if k.startswith(v_prefix)})
    contrast_keys = []
    contrast_pvals = []
    for m in models_seen:
        for t1, t2 in [(v_tag, "I"), ("I", "T"), ("T", "A0"), (v_tag, "A0")]:
            k1, k2 = f"full_{t1}_{m}", f"full_{t2}_{m}"
            if k1 in raw_jobs and k2 in raw_jobs and raw_jobs[k1].get("is_complete") and raw_jobs[k2].get("is_complete"):
                mc = paired_mcnemar(raw_jobs[k1]["rows"], raw_jobs[k2]["rows"])
                cname = f"{m}:{t1}_vs_{t2}"
                report["paired_contrasts"][cname] = mc
                contrast_keys.append(cname)
                contrast_pvals.append(mc["mcnemar_p"])
    if contrast_pvals:
        adj = holm_adjust(contrast_pvals)
        for ck, apv in zip(contrast_keys, adj):
            report["paired_contrasts"][ck]["holm_p"] = apv

    if args.reverify_tasks_dir:
        report["host_reverification"] = reverify_host_side(jdir, pathlib.Path(args.reverify_tasks_dir), raw_jobs)
        print("\nHost re-verification:", report["host_reverification"])

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
