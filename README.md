<div align="center">

# 🔬 TinyLab

**Can Simple Synthetic Worlds Measure Agentic Vision?**

[![Project Page](https://img.shields.io/badge/Project%20Page-TinyLab%20Website-3b5bc4?style=flat-square)](https://openraiser.github.io/TinyLab/)
[![Worlds](https://img.shields.io/badge/Worlds-25%20across%206%20disciplines-2864A8?style=flat-square)](#benchmark-scope)
[![Scenes](https://img.shields.io/badge/Scenes-450%20scored%20%2B%2036%20confirm-1F7E5F?style=flat-square)](#benchmark-scope)
[![Protocol](https://img.shields.io/badge/Protocol-Air--Gapped%20K%3D3%20Previews-C95237?style=flat-square)](#reproducing-agents--replay)
[![License](https://img.shields.io/badge/License-MIT-5B6573?style=flat-square)](LICENSE)

[**English**](README.md) · [**简体中文**](README_ZH.md) · [**Leaderboard**](#-leaderboard-overview) · [**Benchmark Scope**](#-benchmark-scope) · [**Quickstart**](#-quickstart-zero-api-keys-required) · [**Citation**](#-citation)

</div>

---

## 📊 Leaderboard Overview (`Overall → 6 Disciplines → 25 Worlds`)

<p align="center">
  <img src="assets/fig1_teaser.png" alt="TinyLab Overall Leaderboard: 63-Fold Frontier Cliff (100-Turn vs 16-Turn Pass@1)" width="100%" />
  <br />
  <em><b>Figure 1.</b> Simple pure-synthetic worlds expose hidden physical coupling and a 63-fold end-to-end Pass@1 cliff (69.3% → 1.1%) across ten frontier models under 100-turn and 16-turn protocols.</em>
</p>

<p align="center">
  <img src="assets/fig6_domain_map.png" alt="TinyLab 25-World Capability Discovery Map" width="100%" />
  <br />
  <em><b>Figure 2.</b> De-cluttered 25-world capability discovery map across all six disciplines (450 scenes). Universal bottlenecks persist on 3D cuboid unfolding (<code>NET</code>, 5.6% max) and wave PDEs (<code>WAV</code>, 22.2% Astra/Sol, 0% all others), while the K=3 classical baseline scores 0% across all 18 native nonlinear worlds.</em>
</p>

---

## ✨ Why TinyLab?

A vision agent can change what it sees by choosing what to probe next, yet static STEM benchmarks cannot separate **active evidence selection** from passive image interpretation, while GUI benchmarks confound visual planning with interface clutter. **TinyLab** strips away GUI noise while preserving coupled physical laws across **25 pure synthetic scientific worlds**, **6 disciplines**, **450 scored scenes (+36 confirmation scenes)**, **9,000 paired episodes**, and **216 counterfactual twin-instrument replays**.

<p align="center">
  <img src="assets/fig3_replay.png" alt="Counterfactual Probe Replay on Visually Identical Twin Instruments" width="100%" />
  <br />
  <em><b>Figure 3.</b> Counterfactual positive-control replay across 27 twin-instrument pairs (Spectrometer, Balance, Reserves). Holding the task, solver (GPT-6.2 Sol, fresh context), and 2-probe budget fixed while swapping probes between visually identical twins drops exact solving from <b>108/108 (100%) to 3/108 (2.8%)</b> (<b>Δ = +97.2 pp</b>, 95% CI [93.5, 100.0]).</em>
</p>

### Key Findings at a Glance

- **Active Probe Choice Carries Causal Value**: Exchanging probes between visually identical twin instruments under one fixed solver collapses accuracy from `108/108 → 3/108` (`Δ = +97.2 pp`). On 36 matched benchmark scenes, open-loop Python scores `0.0%` across every model and replacing sequential previews (`V`) with simultaneous batching (`VB`) drops pooled solving from `55/108 → 18/108`.
- **63-Fold Cliff & 17.3% Hidden Collateral Damage**: End-to-end strict Pass@1 drops from **69.3%** (GPT-6.3 Astra) to **1.1%** (HY4) — `34×` conditional on explicit commit (`78.4% → 2.3%`) — with no main-protocol model reaching 70%. Across 4,500 main episodes, **17.3%** of pooled local target fixes (`262/1,518`) silently violate coupled protected physics across **24 of 25 worlds** (`84/87` on `NET`).
- **Four Horizon Regimes & Zero-Oracle Resistance**: Extending turn limits from `16 → 100` under a `1,800 s` clock separates adaptive climbers (`Gemini 4 Neon +8.4 pp`, `Qwen4 Max +5.8 pp`), short-horizon committers (`Claude Opus 5.5`, 8.4 turns), 100-turn paralysis (`DeepSeek V4.1 Flash`, 77.6% cap hits), and wall-clock thrashing (`MiniMax M4` 44.7%, `HY4` 50.7%). Zero-oracle scalar-residual controllers score **0.0%** at `K=3` and at most **16.2%** even at `K=24`.

---

## 🖥️ Online Interactive Preview

Explore archived final states, multi-step visual preview trajectories (`Preview 1 → Preview 3 → Final Commit`), and sortable discipline scoreboards directly in your browser at **[https://openraiser.github.io/TinyLab/](https://openraiser.github.io/TinyLab/)** ([Data & Trajectories Explorer](https://openraiser.github.io/TinyLab/explorer.html)):

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/fig2_atlas.png" alt="25-World Panoramic Atlas" />
      <p align="center"><sub><b>1. 25-World Case Explorer</b><br>Side-by-side comparison of verified Oracle, Initial fault, and frontier models across all 25 pure synthetic worlds.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/fig4_ladder.png" alt="Causal Ladder & Classical Baselines" />
      <p align="center"><sub><b>2. Causal Ladder &amp; Baselines</b><br>Five-stage controlled feedback ladder (I → VB → V → VR → S) and 13-new-world scalar-residual resistance checks.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/fig5_specialization.png" alt="Six-Discipline Specialization & NET Collapse" />
      <p align="center"><sub><b>3. Six-Discipline Specialization &amp; CD</b><br>Field-by-field leadership matrix and structural preservation collapse on <code>NET</code> (100% target fix → 5.6% strict pass).</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/fig6_horizon.png" alt="Four Horizon Regimes" />
      <p align="center"><sub><b>4. Four Behavioral Horizon Regimes</b><br>Paired 100-turn vs. 16-turn gains, 100-turn cap hits, 1,800 s wall timeouts, and zero-preview failure analysis.</sub></p>
    </td>
  </tr>
</table>

---

## 🗺️ Benchmark Scope

TinyLab spans **25 procedural worlds across 6 disciplines** backed by **19 distinct native engines plus 1 shared six-world nonlinear plant**, organized into four transparent provenance cohorts (6 shared-plant, 6 pre-pilot native, 7 pilot-screened, and 6 pilot-free per-field selection-bias controls):

| Discipline | Code | World | Mechanism | Cohort (N) | Controls |
|---|---|---|---|---|---|
| A. Mathematics | `V3D` | 6-View Voxel CAD | Shared nonlinear plant | Shared (18+6) | 8c |
| A. Mathematics | `FLD` | Dual-Die Origami | Shared nonlinear plant | Shared (18+6) | 8c |
| A. Mathematics | `GEC` | Apollonius Linkage | Shared nonlinear plant | Shared (18+6) | 8c |
| A. Mathematics | `LPX` | Active-Set Polytope | Half-plane clipping | Distinct (18) | 5c + 1d |
| A. Mathematics | `NET` | Cuboid Geodesic Net | 3D unfold + pulley interlock | Screened (18) | 6c + 1d |
| A. Mathematics | `CFX` | Confocal Conics | String payout interlock | Unscreened (18) | 6c + 2d |
| B. Physics | `OPT` | 5-Beam Optics | Shared nonlinear plant | Shared (18+6) | 8c |
| B. Physics | `CIR` | 6-Dial Bridge | Shared nonlinear plant | Shared (18+6) | 8c |
| B. Physics | `MAG` | Lorentz Spectrometer | Circular Lorentz deflection | Distinct (18) | 5c + 1d |
| B. Physics | `WAV` | Mechanical Wave PDE | 1D variable-density PDE | Distinct (18) | 8c |
| B. Physics | `KIN` | Delayed Platoon | Piecewise kinematics | Screened (18) | 6c + 1d |
| B. Physics | `IND` | Coupled EM Rails | Motional EMF | Unscreened (18) | 5c + 2d |
| C. Chemistry | `TIT` | Acid-Base Manifold | Charge-balance bisection | Distinct (18) | 7c + 1d |
| C. Chemistry | `SPN` | Spinel Crystal XRD | 64-swap + lattice relaxation | Screened (18) | 4c + 3d |
| C. Chemistry | `BRG` | Redox Electron Bridge | 4-cell Nernst equilibrium | Screened (18) | 5c + 2d |
| C. Chemistry | `GAS` | Suck-Back Scrubber | Kirchhoff + shutdown transient | Screened (18) | 5c + 3d |
| C. Chemistry | `ION` | Electrodialysis Cell | Membrane routing | Unscreened (18) | 4c + 4d |
| D. Biology | `ECO` | 6-Species Food Web | Holling-II RK4 ODE | Distinct (18) | 10c |
| D. Biology | `MIC` | Inverted Microscope | 18-regime PSF optics | Screened (18) | 5c + 3d |
| D. Biology | `ARC` | Neuro-Reflex Arc | Thermal reflex ODE | Unscreened (18) | 5c + 2d |
| E. Earth & Astro. | `GEO` | RF Contour LOS | Shared nonlinear plant | Shared (18+6) | 8c |
| E. Earth & Astro. | `ISO` | Synoptic Isobars | 2D geostrophic wind | Distinct (18) | 12c |
| E. Earth & Astro. | `SOL` | Dual-Site Solar | Orbital ephemeris | Unscreened (18) | 7c + 1d |
| F. Economics | `MKT` | 4-Staple Equilibrium | 18-regime log-price CES | Screened (18) | 5c + 3d |
| F. Economics | `COB` | Agricultural Cobweb | Dynamic reserve cobweb | Unscreened (18) | 5c + 2d |

---

## ⚡ Quickstart (Zero API Keys Required)

```bash
git clone https://github.com/OpenRaiser/TinyLab.git
cd TinyLab

python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. Reproduce full 10-model leaderboard & counterfactual replay results (< 1s)
tinylab report

# 2. Run constructive witness checks across all 25 worlds (Oracle 100% / Default 0% / Blank 0%)
tinylab verify --per-world 1      # fast 25-world smoke check
tinylab verify --per-world 18     # complete 450-scene witness audit

# 3. Render initial fault & verified oracle PNGs for any world
tinylab render --world NET --index 113 --out-dir ./demo_net
```

---

## 🚀 Reproducing Agents & Counterfactual Replay

All runners use standard OpenAI-compatible environment variables (`OPENAI_BASE_URL`, `OPENAI_API_KEY`). Zero hardcoded gateways or credentials.

### 1. Air-Gapped Container Evaluation (100 Turns / 30 min / `K=3` Previews)

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."

# Generate deterministic Harbor task directories
python -m tinylab.harness.build_tasks --out-dir ./tinylab_tasks

# Launch air-gapped containerized visual agent
python -m tinylab.harness.run \
  --model gpt-4o \
  --track V \
  --tasks-dir ./tinylab_tasks \
  --max-turns 100 \
  --max-previews 3 \
  --wall-budget-sec 1800
```

### 2. Counterfactual Twin-Instrument Replay (`replay/`)

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."

python -m tinylab.replay.run --out ./replay_runs --parallel 16
python -m tinylab.replay.analyze ./replay_runs
```

---

## 📊 Full 10-Model Leaderboard (`N=450`, `K=3`, 100 Turns / 30 min)

| Model | Submits | Local (T) | Damage (D) | Strict (Y) | Pass@1 (%) | Pass \| Sub (%) | 6D Macro (%) | Cond. CD (%) | Δ16T (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6.3 Astra** | 398 | 344 | 30 | 312 | **69.3** | 78.4 | **72.8** | 8.7 | +4.0 |
| **GPT-6.2 Sol** | 395 | 316 | 23 | 293 | 65.1 | 74.2 | 67.5 | **7.3** | +4.9 |
| **Gemini 4 Neon** | 425 | 323 | 32 | 289 | 64.2 | 68.0 | 68.3 | 9.9 | **+8.4** |
| Claude Opus 5.5 | 450 | 188 | 49 | 137 | 30.4 | 30.4 | 33.0 | 26.1 | −1.1 |
| Qwen4 Max | 413 | 130 | 39 | 91 | 20.2 | 22.0 | 23.9 | 30.0 | +5.8 |
| Kimi K3.1 Pro | 404 | 72 | 30 | 41 | 9.1 | 10.1 | 9.5 | 41.7 | +2.2 |
| DeepSeek V4.1 Flash | 274 | 51 | 18 | 33 | 7.3 | 12.0 | 7.3 | 35.3 | +6.4 |
| MiniMax M4 | 235 | 42 | 16 | 26 | 5.8 | 11.1 | 7.3 | 38.1 | +4.7 |
| GLM-5.4 | 240 | 36 | 15 | 21 | 4.7 | 8.8 | 5.0 | 41.7 | +3.6 |
| HY4 | 219 | 16 | 10 | 5 | 1.1 | 2.3 | 2.2 | 62.5 | −0.7 |
| *Oracle / Blank / Default* | *450/0/450* | *450/0/0* | *0/0/0* | *450/0/0* | ***100 / 0 / 0*** | *100 / — / 0* | *100 / 0 / 0* | *0.0* | *—* |

---

## 📂 Repository Structure

```text
tinylab/
├── README.md / README_ZH.md        # Bilingual documentation with figures & tables
├── pyproject.toml                  # Single installable `tinylab` package & CLI
├── assets/                         # High-resolution benchmark figures
├── docs/                           # Static project website & 25-world explorer (GitHub Pages)
├── tinylab/
│   ├── cli.py                      # Unified CLI (`list`, `report`, `verify`, `render`)
│   ├── worlds/                     # All 25 pure synthetic worlds by 6 disciplines
│   │   ├── math/                   # V3D, FLD, GEC, LPX, NET, CFX
│   │   ├── physics/                # OPT, CIR, MAG, WAV, KIN, IND
│   │   ├── chemistry/              # TIT, SPN, BRG, GAS, ION
│   │   ├── biology/                # ECO, MIC, ARC
│   │   ├── earth/                  # GEO, ISO, SOL
│   │   └── economics/              # MKT, COB
│   ├── harness/                    # Air-gapped container runner, preview service & dual verifier
│   ├── replay/                     # Counterfactual twin-instrument experiment (27 pairs)
│   ├── baselines/                  # Zero-oracle scalar-residual, Broyden & GreyBox controllers
│   └── eval/                       # Exact McNemar/bootstrap stats & scoreboard reporter
├── data/                           # Sanitized archived results (`leaderboard_450.json`, `replay_216.json`, ...)
└── tests/                          # Automated pytest suite (`test_worlds.py`, `test_replay.py`, `test_airgap.py`)
```

---

## 📖 Citation

```bibtex
@inproceedings{tinylab2027,
  title     = {TinyLab: Can Simple Synthetic Worlds Measure Agentic Vision?},
  author    = {Anonymous Authors},
  booktitle = {TBD},
  year      = {2027}
}
```

## 📄 License

Released under the [MIT License](LICENSE).
