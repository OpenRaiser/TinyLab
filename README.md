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

## 🧪 Task Setup & Illustrated 25-World Catalog

Every TinyLab episode runs inside an **air-gapped Docker container** under one unified interactive loop:

| Stage | Agent Action | Environment Feedback | Constraint / Guardrail |
|---|---|---|---|
| **1. Observe** | Inspect initial diagram `I₀` (`/inputs/scene.png`) + `instruction.md` | Static scientific diagram with visible **green repair target (S1)** & **blue protected subsystem (S2)** | Zero simulator source code or hidden state `z` exposed |
| **2. Analyze** | Run local Python (`numpy`, `scipy`, `PIL`) inside `/workspace` | Unlimited local computation & image cropping (`view_image`) | No network access; cannot query simulator directly |
| **3. Probe (`K≤3`)** | Request `render_preview(u_t)` with candidate typed controls `u_t` | Host returns **score-free PNG** `I_t = R_w(z, u_t)` only | Hard budget `K = 3` previews; zero scalar score or gradient |
| **4. Commit & Verify** | Explicitly call `submit(u_*)` within `100 turns / 1,800 s` | Dual deterministic verifiers score **Repair `T`** and **Preservation `P`** (`Y = T ∧ P`) | Missing explicit commit scores `0`; `T ∧ ¬P` = **Hidden Collateral Damage (CD)** |

Below is the **complete illustrated catalog of all 25 pure synthetic worlds** across 6 scientific disciplines (19 distinct native engines + 1 shared nonlinear plant; 450 scored scenes + 36 confirmation scenes):

### A. Mathematics (6 Worlds · 108 Scenes)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/V3D.png" alt="V3D - 6-View Voxel CAD" />
      <p><b><code>V3D</code> · 6-View Voxel CAD</b> <sub>(Shared (18+6) · 8c)</sub><br><sub><b>Target (T):</b> Align assemblies A3 & A4 to exact integer voxel outlines across all 6 orthographic views.<br><b>Protected (P):</b> Keep intact assemblies A1 & A2 aligned without even a 1-voxel shift.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/FLD.png" alt="FLD - Dual-Die Origami" />
      <p><b><code>FLD</code> · Dual-Die Origami</b> <sub>(Shared (18+6) · 8c)</sub><br><sub><b>Target (T):</b> Land all 4 unfolded Station B punches inside green target rings T1–T4.<br><b>Protected (P):</b> Keep Station A blue punches P1–P4 aligned and clear of all red NO zones.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/GEC.png" alt="GEC - Apollonius Linkage" />
      <p><b><code>GEC</code> · Apollonius Linkage</b> <sub>(Shared (18+6) · 8c)</sub><br><sub><b>Target (T):</b> Satisfy Apollonius tangency on C3 and dock rigid plate P5 inside its dashed slot.<br><b>Protected (P):</b> Keep protected C2/P3 valid and prevent any circle or plate from occluding stars L1–L4.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/LPX.png" alt="LPX - Active-Set Polytope" />
      <p><b><code>LPX</code> · Active-Set Polytope</b> <sub>(Distinct (18) · 5c + 1d)</sub><br><sub><b>Target (T):</b> Move the LP optimal vertex z* into the upper-right green target disk.<br><b>Protected (P):</b> Keep anchors P1 & P2 strictly inside the blue feasible polytope and forbidden F1 outside.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/NET.png" alt="NET - Cuboid Geodesic Net" />
      <p><b><code>NET</code> · Cuboid Geodesic Net</b> <sub>(Screened (18) · 6c + 1d)</sub><br><sub><b>Target (T):</b> Switch to the globally shortest unfolding face and route cable length into the green geodesic band.<br><b>Protected (P):</b> Keep both blue counterweight markers (m1, m2) inside their registration windows.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/CFX.png" alt="CFX - Confocal Conics" />
      <p><b><code>CFX</code> · Confocal Conics</b> <sub>(Unscreened (18) · 6c + 2d)</sub><br><sub><b>Target (T):</b> Place ellipse focal-chord endpoint A and tangent intersection T inside both green target disks.<br><b>Protected (P):</b> Keep the right hyperbola branch in its blue radial slot and upper asymptote in its angular slot.</sub></p>
    </td>
  </tr>
</table>

### B. Physics (6 Worlds · 108 Scenes)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/OPT.png" alt="OPT - 5-Beam Optics" />
      <p><b><code>OPT</code> · 5-Beam Optics</b> <sub>(Shared (18+6) · 8c)</sub><br><sub><b>Target (T):</b> Steer repair beams S3–S5 onto target sensors T3–T5 within ±0.2°.<br><b>Protected (P):</b> Maintain alignment of protected beams S1–S2 while clearing all three black baffles.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/CIR.png" alt="CIR - 6-Dial Bridge" />
      <p><b><code>CIR</code> · 6-Dial Bridge</b> <sub>(Shared (18+6) · 8c)</sub><br><sub><b>Target (T):</b> Bring repair needles M4–M6 into their ±2.3% green tolerance arcs.<br><b>Protected (P):</b> Keep protected bridge needles M1–M3 inside their safety bands.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/MAG.png" alt="MAG - Lorentz Spectrometer" />
      <p><b><code>MAG</code> · Lorentz Spectrometer</b> <sub>(Distinct (18) · 5c + 1d)</sub><br><sub><b>Target (T):</b> Guide repair ion beams R1–R3 cleanly into green detectors with valid field polarity.<br><b>Protected (P):</b> Keep protected beams P1 & P2 centered on blue detectors without clipping baffles.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/WAV.png" alt="WAV - Mechanical Wave PDE" />
      <p><b><code>WAV</code> · Mechanical Wave PDE</b> <sub>(Distinct (18) · 8c)</sub><br><sub><b>Target (T):</b> Steer the late-time t2 wave profile through all three green target windows T1–T3.<br><b>Protected (P):</b> Keep the earlier t1 snapshot inside blue windows P1–P2 below the red amplitude ceiling.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/KIN.png" alt="KIN - Delayed Platoon" />
      <p><b><code>KIN</code> · Delayed Platoon</b> <sub>(Screened (18) · 6c + 1d)</sub><br><sub><b>Target (T):</b> Route the middle car through its green waypoint into final position and velocity windows.<br><b>Protected (P):</b> Maintain continuous headway Δx(t) ≥ d_min across extrema and keep rear car on schedule.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/IND.png" alt="IND - Coupled EM Rails" />
      <p><b><code>IND</code> · Coupled EM Rails</b> <sub>(Unscreened (18) · 5c + 2d)</sub><br><sub><b>Target (T):</b> Drive branch-1 current I1(t) through both negative and positive green current gates.<br><b>Protected (P):</b> Keep the full Ampere force waveform F_Q(t) on shared bar Q inside the stepped blue corridor.</sub></p>
    </td>
  </tr>
</table>

### C. Chemistry (5 Worlds · 90 Scenes)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/TIT.png" alt="TIT - Acid-Base Manifold" />
      <p><b><code>TIT</code> · Acid-Base Manifold</b> <sub>(Distinct (18) · 7c + 1d)</sub><br><sub><b>Target (T):</b> Calibrate titration curves in vessels B & C into green equivalence and buffer windows.<br><b>Protected (P):</b> Preserve vessel A equivalence point and buffer plateau inside the blue acceptance band.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/SPN.png" alt="SPN - Spinel Crystal XRD" />
      <p><b><code>SPN</code> · Spinel Crystal XRD</b> <sub>(Screened (18) · 4c + 3d)</sub><br><sub><b>Target (T):</b> Restore T111 antisite occupancy and align three superlattice XRD peaks into green bands.<br><b>Protected (P):</b> Hold all six protected D400 octahedral bond lengths within ±0.8% and conserve cell density.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/BRG.png" alt="BRG - Redox Electron Bridge" />
      <p><b><code>BRG</code> · Redox Electron Bridge</b> <sub>(Screened (18) · 5c + 2d)</sub><br><sub><b>Target (T):</b> Bring Acceptors A & B into green reduced-fraction targets and reverse Acceptor B electron flow.<br><b>Protected (P):</b> Hold the protected Fe3+/Fe2+ pool inside its narrow blue band.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/GAS.png" alt="GAS - Suck-Back Scrubber" />
      <p><b><code>GAS</code> · Suck-Back Scrubber</b> <sub>(Screened (18) · 5c + 3d)</sub><br><sub><b>Target (T):</b> Meet green collection flow targets while passing both acid and moisture purity indicators.<br><b>Protected (P):</b> Keep pressure/exhaust safe and hold shutdown suck-back columns below the blue siphon crest.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/ION.png" alt="ION - Electrodialysis Cell" />
      <p><b><code>ION</code> · Electrodialysis Cell</b> <sub>(Unscreened (18) · 4c + 4d)</sub><br><sub><b>Target (T):</b> Match green copper plating mass gain, right-hood H2 yield, and ion migration direction.<br><b>Protected (P):</b> Keep rinse pH inside the blue neutral band and limit iron cathodic mass loss.</sub></p>
    </td>
    <td width="50%"></td>
  </tr>
</table>

### D. Biology (3 Worlds · 54 Scenes)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/ECO.png" alt="ECO - 6-Species Food Web" />
      <p><b><code>ECO</code> · 6-Species Food Web</b> <sub>(Distinct (18) · 10c)</sub><br><sub><b>Target (T):</b> Restore repair species R1 & R2 endpoint biomasses into their green target bands.<br><b>Protected (P):</b> Keep protected species P1 & P2 in blue bands and all 6 species above the red extinction floor.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/MIC.png" alt="MIC - Inverted Microscope" />
      <p><b><code>MIC</code> · Inverted Microscope</b> <sub>(Screened (18) · 5c + 3d)</sub><br><sub><b>Target (T):</b> Center target chromatid pair inside the green reticle and meet Rayleigh contrast & PSF blur caps.<br><b>Protected (P):</b> Keep the off-center reference cell inside the blue FOV with sharp blur σ and valid exposure.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/ARC.png" alt="ARC - Neuro-Reflex Arc" />
      <p><b><code>ARC</code> · Neuro-Reflex Arc</b> <sub>(Unscreened (18) · 5c + 2d)</sub><br><sub><b>Target (T):</b> Align full TRH and thyroid hormone trajectories to green target bands across both cold shocks.<br><b>Protected (P):</b> Hold continuous blood glucose G(t) inside the blue homeostasis corridor through recovery.</sub></p>
    </td>
    <td width="50%"></td>
  </tr>
</table>

### E. Earth & Astronomy (3 Worlds · 54 Scenes)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/GEO.png" alt="GEO - RF Contour LOS" />
      <p><b><code>GEO</code> · RF Contour LOS</b> <sub>(Shared (18+6) · 8c)</sub><br><sub><b>Target (T):</b> Move relay towers R3 & R4 into green pads and restore >0.5 3D ridge line-of-sight clearance.<br><b>Protected (P):</b> Keep protected towers R1 & R2 on blue pads while preserving ridge clearance & avoiding hazards.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/ISO.png" alt="ISO - Synoptic Isobars" />
      <p><b><code>ISO</code> · Synoptic Isobars</b> <sub>(Distinct (18) · 12c)</sub><br><sub><b>Target (T):</b> Calibrate wind speed and bearing vectors at repair stations T1–T4 into green target sectors.<br><b>Protected (P):</b> Hold wind vectors at protected stations P1 & P2 inside blue reference sectors.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/SOL.png" alt="SOL - Dual-Site Solar" />
      <p><b><code>SOL</code> · Dual-Site Solar</b> <sub>(Unscreened (18) · 7c + 1d)</sub><br><sub><b>Target (T):</b> Expose all 6 green west-site sensors across winter solstice, equinox, and summer solstice windows.<br><b>Protected (P):</b> Keep the east site sunlit simultaneously with all 6 blue sensors unoccluded.</sub></p>
    </td>
    <td width="50%"></td>
  </tr>
</table>

### F. Economics (2 Worlds · 36 Scenes)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/MKT.png" alt="MKT - 4-Staple Equilibrium" />
      <p><b><code>MKT</code> · 4-Staple Equilibrium</b> <sub>(Screened (18) · 5c + 3d)</sub><br><sub><b>Target (T):</b> Steer maize equilibrium quantity and price (Q, P) into the green target box.<br><b>Protected (P):</b> Keep rice, oil, and wheat prices inside blue welfare corridors without excess shortage wedges.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/COB.png" alt="COB - Agricultural Cobweb" />
      <p><b><code>COB</code> · Agricultural Cobweb</b> <sub>(Unscreened (18) · 5c + 2d)</sub><br><sub><b>Target (T):</b> Dampen feed-grain prices in seasons 4–6 into the green target band.<br><b>Protected (P):</b> Preserve staple consumer-surplus triangles every season and keep season-6 reserves above floor.</sub></p>
    </td>
  </tr>
</table>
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
