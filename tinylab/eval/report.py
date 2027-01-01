"""Reproduce TinyLab headline tables and counterfactual replay metrics from archived JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

MODEL_ORDER = [
    ("gpt-6.3-astra",       "GPT-6.3 Astra"),
    ("gpt-6.2-sol",         "GPT-6.2 Sol"),
    ("gemini-4-neon",       "Gemini 4 Neon"),
    ("claude-opus-5.5",     "Claude Opus 5.5"),
    ("qwen4-max",           "Qwen4 Max"),
    ("kimi-k3.1-pro",       "Kimi K3.1 Pro"),
    ("deepseek-v4.1-flash", "DeepSeek V4.1 Flash"),
    ("minimax-m4",          "MiniMax M4"),
    ("glm-5.4",             "GLM-5.4"),
    ("hy4",                 "HY4"),
]


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


def print_report(data_dir: Optional[Path] = None) -> None:
    d = Path(data_dir) if data_dir else default_data_dir()
    lb = json.loads((d / "leaderboard_450.json").read_text(encoding="utf-8"))
    rp = json.loads((d / "replay_216.json").read_text(encoding="utf-8"))

    print("TinyLab 25-World Leaderboard (N = 450 scenes, K = 3 previews, 100 turns / 1800s)")
    print("-" * 102)
    print(f"{'Model':22s} {'Sub.':>5s} {'T':>4s} {'D':>4s} {'Y':>4s} {'Pass@1':>7s} {'Pass|Sub':>9s} {'6D Mac':>7s} {'CondCD':>7s} {'d16T':>7s}")
    print("-" * 102)
    tot_sub = tot_t = tot_d = tot_y = 0
    for mid, label in MODEL_ORDER:
        all450 = lb["models"][mid]["all_450"]
        paired = lb["paired_v6_vs_v5_16turn"][mid]["all_450"]
        sub = int(all450["explicit_commit_n"])
        t = int(all450["s1_pass"])
        d_cd = int(all450["cd_uncond_n"])
        y = int(all450["s4_pass"])
        p1 = float(all450["s4_pct"])
        p_sub = float(all450["s4_given_commit_pct"])
        macro = float(all450["disc_macro_pct"])
        cd_pct = float(all450["cd_cond_pct"])
        d16 = float(paired["delta_pp"])
        tot_sub += sub; tot_t += t; tot_d += d_cd; tot_y += y
        print(f"{label:22s} {sub:5d} {t:4d} {d_cd:4d} {y:4d} {p1:6.1f}% {p_sub:8.1f}% {macro:6.1f}% {cd_pct:6.1f}% {d16:+6.1f}")
    print("-" * 102)
    print(f"Pooled across 10 models (4,500 main episodes): Submits={tot_sub}/4500, T={tot_t}, D={tot_d} ({100.0*tot_d/tot_t:.1f}% cond. CD), Strict Pass Y={tot_y}")

    all_c = rp["all_cells"]
    p_right, p_wrong = all_c["pass_n"]
    n_tot = all_c["paths"][0]
    delta_pp = 100.0 * (p_right - p_wrong) / n_tot
    print()
    print(f"Counterfactual Twin-Instrument Replay (27 pairs x 3 instruments): "
          f"{p_right}/{n_tot} -> {p_wrong}/{n_tot} (delta = {delta_pp:+.1f} pp)")
    for inst in ("spectral", "balance", "reserve"):
        ir = rp["instruments"][inst]
        pr, pw = ir["pass_n"]
        ni = ir["paths"][0]
        print(f"  - {inst:10s}: {pr:2d}/{ni} -> {pw:2d}/{ni} (delta = {100.0*(pr-pw)/ni:+.1f} pp)")


if __name__ == "__main__":
    print_report()
