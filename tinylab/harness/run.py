#!/usr/bin/env python3
"""Air-gapped Harbor container launcher for TinyLab across OpenAI-compatible vision agents."""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TinyLab air-gapped evaluation via Harbor.")
    ap.add_argument("--model", required=True, help="Model ID (or 'oracle' / 'nop' for built-in checks).")
    ap.add_argument("--track", default="V", choices=["V", "VB", "VR", "S", "I", "T", "A0"])
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--harbor-bin", default=shutil.which("harbor") or "harbor")
    ap.add_argument("--tasks-dir", default="./tinylab_tasks")
    ap.add_argument("--jobs-dir", default="./tinylab_jobs")
    ap.add_argument("--job-name", default="")
    ap.add_argument("--n-concurrent", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--max-previews", type=int, default=3)
    ap.add_argument("--wall-budget-sec", type=int, default=1800)
    ap.add_argument("--max-output-tokens", type=int, default=16384)
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--task-filter", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    safe_m = args.model.replace("/", "_").replace(":", "_")
    job_name = args.job_name or f"tinylab_{args.track.lower()}_{safe_m}"
    job_dir = pathlib.Path(args.jobs_dir) / job_name

    env = os.environ.copy()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}:{prev_pp}" if prev_pp else str(ROOT)

    compose_path = str(ROOT / "visrepair" / "harbor" / "compose_airgap.yaml")

    if args.model in ("oracle", "nop"):
        cmd = [
            args.harbor_bin, "run",
            "-p", args.tasks_dir,
            "--agent", args.model,
            "--n-concurrent", str(args.n_concurrent),
            "--extra-docker-compose", compose_path,
            "--jobs-dir", args.jobs_dir,
            "--job-name", job_name,
        ]
        for tf in args.task_filter:
            cmd.extend(["-i", tf])
        sys.exit(subprocess.call(cmd, env=env))

    if not args.api_key:
        raise SystemExit("Please set OPENAI_API_KEY or pass --api-key.")

    env["OPENAI_API_KEY"] = args.api_key
    env["OPENAI_API_BASE"] = args.base_url.rstrip("/")
    env["OPENAI_BASE_URL"] = args.base_url.rstrip("/")

    if args.resume:
        cmd = [args.harbor_bin, "jobs", "resume", "-p", str(job_dir)]
    else:
        cmd = [
            args.harbor_bin, "run",
            "-p", args.tasks_dir,
            "--agent", "tinylab.harness.agent:VisualTerminalAgent",
            "--model", args.model,
            "--sm",
            "--n-concurrent", str(args.n_concurrent),
            "--extra-docker-compose", compose_path,
            "--jobs-dir", args.jobs_dir,
            "--job-name", job_name,
            "--ak", f"track={args.track}",
            "--ak", f"max_turns={args.max_turns}",
            "--ak", f"max_previews={args.max_previews}",
            "--ak", f"wall_budget_sec={args.wall_budget_sec}",
            "--ak", f"max_output_tokens={args.max_output_tokens}",
        ]
        if args.reasoning_effort:
            cmd.extend(["--ak", f"reasoning_effort={args.reasoning_effort}"])
        for tf in args.task_filter:
            cmd.extend(["-i", tf])

    print(f"[TinyLab-Harbor] Launching model={args.model} track={args.track} job={job_name}", flush=True)
    sys.exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
