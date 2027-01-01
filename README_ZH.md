<div align="center">

# 🔬 TinyLab

**简单的纯合成世界能否评测 Agentic Vision？**

[![Project Page](https://img.shields.io/badge/Project%20Page-TinyLab%20Website-3b5bc4?style=flat-square)](#在线交互预览)
[![Worlds](https://img.shields.io/badge/Worlds-25%20across%206%20disciplines-2864A8?style=flat-square)](#基准覆盖范围)
[![Scenes](https://img.shields.io/badge/Scenes-450%20scored%20%2B%2036%20confirm-1F7E5F?style=flat-square)](#基准覆盖范围)
[![Protocol](https://img.shields.io/badge/Protocol-Air--Gapped%20K%3D3%20Previews-C95237?style=flat-square)](#复现模型评测与反事实回放)
[![License](https://img.shields.io/badge/License-MIT-5B6573?style=flat-square)](LICENSE)

[**English**](README.md) · [**简体中文**](README_ZH.md) · [**总榜结果**](#-主榜与全量能力分布) · [**25 世界清单**](#-基准覆盖范围) · [**快速开始**](#-快速开始无需-api-key) · [**引用**](#-引用)

</div>

---

## 📊 主榜与全量能力分布（`总榜 → 六大学科 → 25 个纯合成世界`）

<p align="center">
  <img src="assets/fig1_teaser.png" alt="TinyLab 10 模型总榜柱状图（100 轮 vs 16 轮 Pass@1）" width="100%" />
  <br />
  <em><b>图 1.</b> 极简纯合成科学世界暴露隐性物理耦合与 10 个前沿模型间 63 倍端到端 Pass@1 断崖（69.3% → 1.1%，100 轮对比 16 轮）。</em>
</p>

<p align="center">
  <img src="assets/fig6_domain_map.png" alt="TinyLab 25 域能力发现全景图" width="100%" />
  <br />
  <em><b>图 2.</b> 全 6 大学科 25 个世界（450 场景）能力发现图谱。三维长方体展开（<code>NET</code>，全榜最高 5.6%）与变密度波动方程（<code>WAV</code>，Astra/Sol 22.2%、其余全 0%）构成全局瓶颈，K=3 经典数值基线在全部 18 个原生非线性世界上均为 0%。</em>
</p>

---

## ✨ 为什么需要 TinyLab？

视觉智能体可以通过主动选择下一步操作改变所见画面，但静态多模态 STEM 评测集无法区分**主动证据选择**与被动读图，而复杂 GUI 基准又将视觉规划与界面噪声混杂在一起。**TinyLab** 剥离界面冗余、保留真实耦合科学机理，在 **25 个纯合成世界**、**6 大学科**、**450 个计分场景（+36 个确认场景）**、**9,000 次配对回合** 与 **216 次反事实孪生回放** 上系统诊断前沿多模态智能体。

<p align="center">
  <img src="assets/fig3_replay.png" alt="视觉完全相同的孪生仪器反事实探针回放实验" width="100%" />
  <br />
  <em><b>图 3.</b> 27 对孪生仪器（光谱仪、差动天平、储备调度）反事实阳性对照回放。固定任务、固定解题模型（GPT-6.2 Sol 独立上下文）与 2 次探针预算，仅交换孪生对之间的探针序列，求解率即从 <b>108/108 (100%) 断崖跌至 3/108 (2.8%)</b>（<b>Δ = +97.2 pp</b>，95% CI [93.5, 100.0]）。</em>
</p>

### 核心发现一览

- **主动探针选择具有直接因果价值**：在视觉完全相同的孪生仪器上，仅交换探针来源就令固定解题器准确率从 `108/108 → 3/108`（`Δ = +97.2 pp`）；在 36 个主基准场景上，无预览开环写代码全部为 `0.0%`，将串行反馈（`V`）改为一次性批处理（`VB`）使三强合并求解率从 `55/108` 跌至 `18/108`。
- **63 倍断崖与 17.3% 隐性附带损伤**：端到端严格 Pass@1 从 **69.3%**（GPT-6.3 Astra）跌至 **1.1%**（HY4，已提交条件下为 34 倍 `78.4% → 2.3%`），无任何模型在主协议下达到 70%；在 4,500 次主评测中，**17.3%** 的局部目标成功（`262/1,518`）悄悄破坏了耦合保护约束，遍及 **24/25 个世界**（`NET` 上高达 `84/87`）。
- **四类视界行为分化与抗黑盒优化**：将轮数上限从 `16 → 100`（30 分钟计时）清晰分离出自适应建模者（`Gemini 4 Neon +8.4 pp`、`Qwen4 Max +5.8 pp`）、短视界直交（`Claude Opus 5.5` 均 8.4 轮）、100 轮分析瘫痪（`DeepSeek V4.1 Flash` 77.6% 撞顶）与超时抖动（`MiniMax M4` 44.7%、`HY4` 50.7%）；零神谕标量残差求解器在 `K=3` 为 **0.0%**，即便放宽至 8 倍预算 `K=24` 亦最高仅 **16.2%**。

---

## 🖥️ 在线交互预览

无需本地安装，打开浏览器即可查看全部 25 域归档终态、多步视觉预览轨迹（`Preview 1 → Preview 3 → Final Commit`）与可排序榜单：

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/fig2_atlas.png" alt="25 域全景图谱" />
      <p align="center"><sub><b>1. 25 域全景案例浏览器</b><br>同屏对比 Oracle、初始故障态与前沿模型在全 25 个纯合成世界上的最终渲染结果。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/fig4_ladder.png" alt="受控因果梯与零神谕基线" />
      <p align="center"><sub><b>2. 五阶段因果梯与抗黑盒检验</b><br>从开环代码、批处理到串行 PNG、读数与精确状态的受控因果梯，以及 13 新域 K=3..24 标量基线对照。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/fig5_specialization.png" alt="六学科特化与 NET 结构坍塌" />
      <p align="center"><sub><b>3. 六大学科特化与 NET 坍塌</b><br>展示无单模型横扫六学科的互补格局，以及 <code>NET</code> 上局部修复 100% → 严格保护 5.6% 的极端坍塌。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/fig6_horizon.png" alt="四类视界行为分化" />
      <p align="center"><sub><b>4. 四类视界行为分化诊断</b><br>100 轮 vs 16 轮配对增益、撞 100 轮上限、1,800s 超时与零预览比例全解析。</sub></p>
    </td>
  </tr>
</table>

---

## 🗺️ 基准覆盖范围

TinyLab 包含 **6 大学科 25 个程序化世界**（19 个原生独立引擎 + 1 个六域共享非线性工厂），按来源透明划分为四组队列（6 共享 + 6 预筛选原生 + 7 试点筛选 + 6 零调参盲测对照）：

| 学科 | 代码 | 世界名称 | 核心机理 | 队列 (场景数) | 控制维度 |
|---|---|---|---|---|---|
| A. 数学 | `V3D` | 六视图 3D 体素 CAD | 共享非线性耦合 | 共享 (18+6) | 8 连续 |
| A. 数学 | `FLD` | 双工位折纸冲孔 | 共享非线性耦合 | 共享 (18+6) | 8 连续 |
| A. 数学 | `GEC` | 阿波罗尼奥斯连杆 | 共享非线性耦合 | 共享 (18+6) | 8 连续 |
| A. 数学 | `LPX` | 线性规划有效集多面体 | 半平面裁剪 | 原生 (18) | 5 连续 + 1 离散 |
| A. 数学 | `NET` | 长方体测地线展开与滑轮 | 3D 展开 + 配重联锁 | 筛选 (18) | 6 连续 + 1 离散 |
| A. 数学 | `CFX` | 共焦圆锥曲线联锁 | 绳长联动 | 盲测 (18) | 6 连续 + 2 离散 |
| B. 物理 | `OPT` | 五光束耦合光学台 | 共享非线性耦合 | 共享 (18+6) | 8 连续 |
| B. 物理 | `CIR` | 桥式电路六模拟表盘 | 共享非线性耦合 | 共享 (18+6) | 8 连续 |
| B. 物理 | `MAG` | 洛伦兹磁质谱仪 | 圆周洛伦兹偏转 | 原生 (18) | 5 连续 + 1 离散 |
| B. 物理 | `WAV` | 变密度机械波动方程 | 1D 变密度 PDE | 原生 (18) | 8 连续 |
| B. 物理 | `KIN` | 延迟车队运动学 | 分段时滞运动学 | 筛选 (18) | 6 连续 + 1 离散 |
| B. 物理 | `IND` | 耦合电磁导轨 | 动生电动势 | 盲测 (18) | 5 连续 + 2 离散 |
| C. 化学 | `TIT` | 酸碱滴定流形 | 电荷守恒二分 | 原生 (18) | 7 连续 + 1 离散 |
| C. 化学 | `SPN` | 尖晶石晶体 XRD 衍射 | 64 置换 + 晶格弛豫 | 筛选 (18) | 4 连续 + 3 离散 |
| C. 化学 | `BRG` | 四池能斯特氧化还原桥 | 四池能斯特平衡 | 筛选 (18) | 5 连续 + 2 离散 |
| C. 化学 | `GAS` | 防倒吸尾气洗涤塔 | 基尔霍夫 + 停机瞬态 | 筛选 (18) | 5 连续 + 3 离散 |
| C. 化学 | `ION` | 电渗析膜路由电解槽 | 16 态膜路由 | 盲测 (18) | 4 连续 + 4 离散 |
| D. 生物 | `ECO` | 六物种食物网动力学 | Holling-II RK4 ODE | 原生 (18) | 10 连续 |
| D. 生物 | `MIC` | 18 模态倒置荧光显微镜 | 18 态 PSF 光学 | 筛选 (18) | 5 连续 + 3 离散 |
| D. 生物 | `ARC` | 神经内分泌冷刺激反射弧 | 热反射 ODE | 盲测 (18) | 5 连续 + 2 离散 |
| E. 地学 | `GEO` | 3D 地形视距微波中继 | 共享非线性耦合 | 共享 (18+6) | 8 连续 |
| E. 地学 | `ISO` | 天气图等压线地转风 | 2D 地转平衡 | 原生 (18) | 12 连续 |
| E. 地学 | `SOL` | 双站点太阳历表遮挡 | 轨道历表几何 | 盲测 (18) | 7 连续 + 1 离散 |
| F. 经济 | `MKT` | 18 态四主粮市场均衡 | 18 态对数价格 CES | 筛选 (18) | 5 连续 + 3 离散 |
| F. 经济 | `COB` | 六季谷物蛛网与储备 | 动态蛛网递推 | 盲测 (18) | 5 连续 + 2 离散 |

---

## ⚡ 快速开始（无需 API Key）

```bash
git clone https://github.com/OpenRaiser/TinyLab.git
cd TinyLab

python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. 一键复现论文 10 模型总榜与反事实回放指标（< 1 秒）
tinylab report

# 2. 全 25 世界构造性可解核验（Oracle 100% / Default 0% / Blank 0%）
tinylab verify --per-world 1      # 25 域快速冒烟校验
tinylab verify --per-world 18     # 完整 450 场景校验

# 3. 渲染任意世界的初始故障图与 Oracle 正解图
tinylab render --world NET --index 113 --out-dir ./demo_net
```

---

## 🚀 复现模型评测与反事实回放

所有评测入口均使用标准 OpenAI 兼容环境变量（`OPENAI_BASE_URL`、`OPENAI_API_KEY`），无任何硬编码网关或密钥。

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."

# 1. 断网容器主协议评测（100 轮 / 30 分钟 / K=3 视觉预览）
python -m tinylab.harness.build_tasks --out-dir ./tinylab_tasks
python -m tinylab.harness.run \
  --model gpt-4o --track V --tasks-dir ./tinylab_tasks \
  --max-turns 100 --max-previews 3 --wall-budget-sec 1800

# 2. 反事实孪生仪器探针回放实验（27 对 × 3 类仪器）
python -m tinylab.replay.run --out ./replay_runs --parallel 16
python -m tinylab.replay.analyze ./replay_runs
```

---

## 📊 完整 10 模型总榜（`N=450`，`K=3`，100 轮 / 30 分钟）

| 模型 | 提交数 | 局部修复 (T) | 附带破坏 (D) | 严格通过 (Y) | Pass@1 (%) | Pass \| Sub (%) | 六学科宏平均 (%) | 条件附带破坏 (%) | Δ16T (pp) |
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

## 📂 仓库结构

```text
tinylab/
├── README.md / README_ZH.md        # 中英双语完整文档与图表
├── pyproject.toml                  # 单一标准 `tinylab` 包与命令行入口
├── assets/                         # 高清基准结果配图
├── docs/                           # 静态项目主页与 25 世界轨迹浏览器（GitHub Pages）
├── tinylab/
│   ├── cli.py                      # 统一 CLI（`list` / `report` / `verify` / `render`）
│   ├── worlds/                     # 按 6 大学科归类的全部 25 个纯合成世界
│   │   ├── math/                   # V3D, FLD, GEC, LPX, NET, CFX
│   │   ├── physics/                # OPT, CIR, MAG, WAV, KIN, IND
│   │   ├── chemistry/              # TIT, SPN, BRG, GAS, ION
│   │   ├── biology/                # ECO, MIC, ARC
│   │   ├── earth/                  # GEO, ISO, SOL
│   │   └── economics/              # MKT, COB
│   ├── harness/                    # 断网容器评测框架、黑盒预览服务与双验证器
│   ├── replay/                     # 反事实孪生仪器实验（27 对孪生仪器）
│   ├── baselines/                  # 零神谕标量残差、Broyden 与灰盒系统辨识基线
│   └── eval/                       # 配对精确 McNemar/Bootstrap 统计与榜单复现
├── data/                           # 脱敏归档数据（`leaderboard_450.json`、`replay_216.json` 等）
└── tests/                          # 自动化 pytest 单测（25 域可解、反事实回放、断网隔离）
```

---

## 📖 引用

```bibtex
@inproceedings{tinylab2027,
  title     = {TinyLab: Can Simple Synthetic Worlds Measure Agentic Vision?},
  author    = {Anonymous Authors},
  booktitle = {TBD},
  year      = {2027}
}
```

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。
