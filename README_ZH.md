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

## 🧪 任务设定与 25 个纯合成世界图文总览

TinyLab 的每个评测回合均运行在**完全断网的 Docker 容器**内，采用统一交互协议与双确定性验证器：

| 阶段 | 智能体动作 | 环境反馈 | 约束与护栏 |
|---|---|---|---|
| **1. 初始观测** | 读取初始图 `I₀`（`/inputs/scene.png`）与任务说明 `instruction.md` | 静态科学示意图，同时标注**绿色待修复目标（S1）**与**蓝色受保护子系统（S2）** | 隐藏状态 `z` 与仿真源码完全隔离不可见 |
| **2. 编程分析** | 在 `/workspace` 内自由运行 Python（`numpy` / `scipy` / `PIL`） | 不限次像素测量、数值建模与局部放大（`view_image`） | 完全断网，无法直接调用或逆向仿真器 |
| **3. 主动探针（`K≤3`）** | 提交候选控制量 `u_t` 调用 `render_preview(u_t)` | 宿主机仅返回**无分数的纯图像预览** `I_t = R_w(z, u_t)` | 严格上限 `K = 3` 次预览，零分数、零梯度泄露 |
| **4. 显式提交与双校验** | 在 `100 轮 / 1,800 秒` 内显式调用 `submit(u_*)` | 双确定性验证器独立判定**局部修复 `T`** 与**全局保护 `P`**（严格通过 `Y = T ∧ P`） | 无显式提交记 `0` 分；`T ∧ ¬P` 判定为**隐性附带破坏（CD）** |

以下按 **6 大学科**图文展示全部 **25 个纯合成世界**（19 个原生独立引擎 + 1 个六域共享非线性工厂，共 450 计分场景 + 36 确认场景）：

### A. 数学（6 个世界 · 108 场景）

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/V3D.png" alt="V3D - 六视图 3D 体素 CAD" />
      <p><b><code>V3D</code> · 六视图 3D 体素 CAD</b> <sub>(共享 (18+6) · 8c)</sub><br><sub><b>修复目标 (T):</b> 在全部 6 个正交视图中将组件 A3、A4 对齐至精确整数体素轮廓。<br><b>保护约束 (P):</b> 保持已有组件 A1、A2 零位移（不得偏离哪怕 1 个体素）。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/FLD.png" alt="FLD - 双工位折纸冲孔" />
      <p><b><code>FLD</code> · 双工位折纸冲孔</b> <sub>(共享 (18+6) · 8c)</sub><br><sub><b>修复目标 (T):</b> 使展开后的 B 工位 4 个冲孔全部落入绿色目标环 T1–T4 内。<br><b>保护约束 (P):</b> 保持 A 工位蓝色冲孔 P1–P4 对齐并避开所有红色禁区。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/GEC.png" alt="GEC - 阿波罗尼奥斯连杆" />
      <p><b><code>GEC</code> · 阿波罗尼奥斯连杆</b> <sub>(共享 (18+6) · 8c)</sub><br><sub><b>修复目标 (T):</b> 满足圆 C3 的阿波罗尼奥斯相切约束并将刚体板 P5 无碰撞停入虚线槽。<br><b>保护约束 (P):</b> 保持 C2/P3 有效且任何圆或板均不得遮挡星标 L1–L4。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/LPX.png" alt="LPX - 线性规划有效集多面体" />
      <p><b><code>LPX</code> · 线性规划有效集多面体</b> <sub>(原生 (18) · 5c + 1d)</sub><br><sub><b>修复目标 (T):</b> 将线性规划最优顶点 z* 移入右上角绿色目标圆盘内。<br><b>保护约束 (P):</b> 保持锚点 P1、P2 严格位于蓝色可行多面体内，且禁止点 F1 位于外部。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/NET.png" alt="NET - 长方体测地线展开与滑轮" />
      <p><b><code>NET</code> · 长方体测地线展开与滑轮</b> <sub>(筛选 (18) · 6c + 1d)</sub><br><sub><b>修复目标 (T):</b> 切换至全局最短展开面，使总缆线长度落入绿色测地线目标走廊。<br><b>保护约束 (P):</b> 在缆长变化下仍将两个蓝色配重块（m1、m2）锁定在安全注册窗口内。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/CFX.png" alt="CFX - 共焦圆锥曲线联锁" />
      <p><b><code>CFX</code> · 共焦圆锥曲线联锁</b> <sub>(盲测 (18) · 6c + 2d)</sub><br><sub><b>修复目标 (T):</b> 将椭圆焦点弦端点 A 与切线交点 T 精准移入两个绿色目标圆盘。<br><b>保护约束 (P):</b> 保持双曲线右支位于蓝色径向槽内、上渐近线位于远端角槽内。</sub></p>
    </td>
  </tr>
</table>

### B. 物理（6 个世界 · 108 场景）

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/OPT.png" alt="OPT - 五光束耦合光学台" />
      <p><b><code>OPT</code> · 五光束耦合光学台</b> <sub>(共享 (18+6) · 8c)</sub><br><sub><b>修复目标 (T):</b> 将修复光束 S3–S5 以 ±0.2° 精度引导至目标传感器 T3–T5。<br><b>保护约束 (P):</b> 保持保护光束 S1、S2 对准且全部光束绕过三块黑色挡板。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/CIR.png" alt="CIR - 桥式电路六模拟表盘" />
      <p><b><code>CIR</code> · 桥式电路六模拟表盘</b> <sub>(共享 (18+6) · 8c)</sub><br><sub><b>修复目标 (T):</b> 将修复表盘指针 M4–M6 调入 ±2.3% 绿色容差扇区。<br><b>保护约束 (P):</b> 保持保护表盘 M1–M3 指针稳定在安全区间内。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/MAG.png" alt="MAG - 洛伦兹磁质谱仪" />
      <p><b><code>MAG</code> · 洛伦兹磁质谱仪</b> <sub>(原生 (18) · 5c + 1d)</sub><br><sub><b>修复目标 (T):</b> 在正确磁场极性下将修复离子束 R1–R3 偏转至绿色探测器。<br><b>保护约束 (P):</b> 保持保护束 P1、P2 居中命中蓝色探测器且不擦碰挡板。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/WAV.png" alt="WAV - 变密度机械波动方程" />
      <p><b><code>WAV</code> · 变密度机械波动方程</b> <sub>(原生 (18) · 8c)</sub><br><sub><b>修复目标 (T):</b> 调控波源使 t2 时刻波形穿过全部三个绿色目标窗 T1–T3。<br><b>保护约束 (P):</b> 保持早期 t1 波形处于蓝色窗 P1–P2 内且不突破红色幅值上限。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/KIN.png" alt="KIN - 延迟车队运动学" />
      <p><b><code>KIN</code> · 延迟车队运动学</b> <sub>(筛选 (18) · 6c + 1d)</sub><br><sub><b>修复目标 (T):</b> 使中间车辆经绿色路标点并落入终态位置与速度窗口。<br><b>保护约束 (P):</b> 全程满足连续最小车距 Δx(t) ≥ d_min 且尾车按时达标。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/IND.png" alt="IND - 耦合电磁导轨" />
      <p><b><code>IND</code> · 耦合电磁导轨</b> <sub>(盲测 (18) · 5c + 2d)</sub><br><sub><b>修复目标 (T):</b> 驱动支路电流 I1(t) 依次穿过负向与正向绿色电流门。<br><b>保护约束 (P):</b> 保持共享导杆 Q 上的完整安培力波形 F_Q(t) 位于蓝色阶梯走廊内。</sub></p>
    </td>
  </tr>
</table>

### C. 化学（5 个世界 · 90 场景）

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/TIT.png" alt="TIT - 酸碱滴定流形" />
      <p><b><code>TIT</code> · 酸碱滴定流形</b> <sub>(原生 (18) · 7c + 1d)</sub><br><sub><b>修复目标 (T):</b> 校准 B、C 滴定池曲线至绿色等当点与缓冲窗口。<br><b>保护约束 (P):</b> 保持 A 池等当点与缓冲平台处于蓝色容许带内。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/SPN.png" alt="SPN - 尖晶石晶体 XRD 衍射" />
      <p><b><code>SPN</code> · 尖晶石晶体 XRD 衍射</b> <sub>(筛选 (18) · 4c + 3d)</sub><br><sub><b>修复目标 (T):</b> 恢复 T111 反位占据并将三个超晶格 XRD 衍射峰对齐至绿色区间。<br><b>保护约束 (P):</b> 保持全部六条 D400 八面体键长偏差在 ±0.8% 内且晶胞密度守恒。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/BRG.png" alt="BRG - 四池能斯特氧化还原桥" />
      <p><b><code>BRG</code> · 四池能斯特氧化还原桥</b> <sub>(筛选 (18) · 5c + 2d)</sub><br><sub><b>修复目标 (T):</b> 将受体 A、B 还原分数调入绿色目标区并反转受体 B 电子流向。<br><b>保护约束 (P):</b> 将保护铁离子池 Fe3+/Fe2+ 稳定在狭窄的蓝色安全带内。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/GAS.png" alt="GAS - 防倒吸尾气洗涤塔" />
      <p><b><code>GAS</code> · 防倒吸尾气洗涤塔</b> <sub>(筛选 (18) · 5c + 3d)</sub><br><sub><b>修复目标 (T):</b> 达成绿色收集流量目标并同时通过酸度与湿度纯度检测。<br><b>保护约束 (P):</b> 保持压力与尾气安全，且停机倒吸液柱不得越过蓝色虹吸顶。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/ION.png" alt="ION - 电渗析膜路由电解槽" />
      <p><b><code>ION</code> · 电渗析膜路由电解槽</b> <sub>(盲测 (18) · 4c + 4d)</sub><br><sub><b>修复目标 (T):</b> 匹配绿色镀铜增重、右罩产氢量与正确离子迁移方向。<br><b>保护约束 (P):</b> 保持漂洗液 pH 处于蓝色中性带并限制铁阴极质量损失。</sub></p>
    </td>
    <td width="50%"></td>
  </tr>
</table>

### D. 生物（3 个世界 · 54 场景）

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/ECO.png" alt="ECO - 六物种食物网动力学" />
      <p><b><code>ECO</code> · 六物种食物网动力学</b> <sub>(原生 (18) · 10c)</sub><br><sub><b>修复目标 (T):</b> 恢复修复物种 R1、R2 的终态生物量至绿色目标带。<br><b>保护约束 (P):</b> 保持保护物种 P1、P2 在蓝色带内，且 6 物种均不得跌破红色灭绝红线。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/MIC.png" alt="MIC - 18 模态倒置荧光显微镜" />
      <p><b><code>MIC</code> · 18 模态倒置荧光显微镜</b> <sub>(筛选 (18) · 5c + 3d)</sub><br><sub><b>修复目标 (T):</b> 将目标染色单体对居中于绿色视场环，满足瑞利谷值对比度与 PSF 模糊上限。<br><b>保护约束 (P):</b> 保持偏心参考细胞留在蓝色视场内且模糊度 σ 与曝光均合格。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/ARC.png" alt="ARC - 神经内分泌冷刺激反射弧" />
      <p><b><code>ARC</code> · 神经内分泌冷刺激反射弧</b> <sub>(盲测 (18) · 5c + 2d)</sub><br><sub><b>修复目标 (T):</b> 使两次冷刺激下的 TRH 与甲状腺激素轨迹落入绿色目标带。<br><b>保护约束 (P):</b> 全程将血糖曲线 G(t) 维持在蓝色稳态走廊内直至恢复。</sub></p>
    </td>
    <td width="50%"></td>
  </tr>
</table>

### E. 地学与天文（3 个世界 · 54 场景）

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/GEO.png" alt="GEO - 3D 地形视距微波中继" />
      <p><b><code>GEO</code> · 3D 地形视距微波中继</b> <sub>(共享 (18+6) · 8c)</sub><br><sub><b>修复目标 (T):</b> 将中继塔 R3、R4 移入绿色站点并恢复 >0.5 的三维山脊视距净空。<br><b>保护约束 (P):</b> 保持保护塔 R1、R2 在蓝色站点、山脊净空无损且避开危险区。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/ISO.png" alt="ISO - 天气图等压线地转风" />
      <p><b><code>ISO</code> · 天气图等压线地转风</b> <sub>(原生 (18) · 12c)</sub><br><sub><b>修复目标 (T):</b> 将修复气象站 T1–T4 的风速与风向矢量校准至绿色目标扇区。<br><b>保护约束 (P):</b> 保持保护站 P1、P2 风矢量稳定在蓝色参考扇区内。</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/SOL.png" alt="SOL - 双站点太阳历表遮挡" />
      <p><b><code>SOL</code> · 双站点太阳历表遮挡</b> <sub>(盲测 (18) · 7c + 1d)</sub><br><sub><b>修复目标 (T):</b> 使西站点全部 6 个绿色传感器在冬至、二分、夏至窗口均获得光照。<br><b>保护约束 (P):</b> 同时保证东站点全部 6 个蓝色传感器无遮挡受照。</sub></p>
    </td>
    <td width="50%"></td>
  </tr>
</table>

### F. 经济学（2 个世界 · 36 场景）

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="assets/worlds/MKT.png" alt="MKT - 18 态四主粮市场均衡" />
      <p><b><code>MKT</code> · 18 态四主粮市场均衡</b> <sub>(筛选 (18) · 5c + 3d)</sub><br><sub><b>修复目标 (T):</b> 调控市场使玉米均衡量价 (Q, P) 落入绿色目标框。<br><b>保护约束 (P):</b> 保持大米、食用油、小麦价格位于蓝色福利走廊且无超额短缺楔。</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="assets/worlds/COB.png" alt="COB - 六季谷物蛛网与储备" />
      <p><b><code>COB</code> · 六季谷物蛛网与储备</b> <sub>(盲测 (18) · 5c + 2d)</sub><br><sub><b>修复目标 (T):</b> 平抑第 4–6 季饲料粮价格进入绿色目标波动带。<br><b>保护约束 (P):</b> 保住每一季主粮消费者剩余三角形，且第 6 季战略储备不低于红线。</sub></p>
    </td>
  </tr>
</table>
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
