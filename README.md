# What Is Fusion? —— 从第一性原理重构张量融合：数学本质、复杂度根源、CPU/GPU 统一资源模型与架构解耦

> **调研基准与方法论声明**
> 本文档从计算机体系结构与数学的**第一性原理（First Principles）**出发，系统回答关于编译器融合（Operator / Loop / Kernel Fusion）的六个核心问题。
> 分析结合了当前工作区中 `MimIR Tensor` 抽象机与解释器的最新实现（`cpukb/MimIR-group` `dfc458cf3` 的 `tensor.mim` / `gpu.mim` / `lower_to_mem.cpp`、以及 `lean-tam` 的形式化规约）与学术/工业界主流融合研究（Deforestation、Polyhedral、Halide/TVM、MLIR `TilingInterface`、Welder/Roller、CuTe/Triton、FlashAttention-1/2/3、Stream-K、Mirage）。**其中 `MimIR AM` 仅作为实证参考与反例镜鉴，而非标准答案。**

---

## 文档导航

| 文档 | 核心内容 |
| :--- | :--- |
| **`README.md`（本文）** | **总纲与核心结论**：六大核心问题的第一性原理浓缩回答与全景架构图 |
| **[`01-math-and-research-survey.md`](./01-math-and-research-survey.md)** | **数学本质与流派调研**：范畴论 Hylomorphism 与余代数状态提升、纤维拉回（Fiber Pullback）、存储商空间、数值契约退化，以及八大融合研究流派得失对比 |
| **[`02-mimir-am-empirical-audit.md`](./02-mimir-am-empirical-audit.md)** | **MimIR AM 实证审计**：精确到源码行号的 4 套融合机制剖析、`Chain/ScopeSpace` 局限、`29_SwinMLP` $-41\%$ 退化根因、GPU Prologue $+60\%$ vs $-22\%$ 权衡、`C1–C7` / `P1–P7` 漏洞与 PE 边界 |
| **[`03-unified-resource-model-and-next-gen-ir.md`](./03-unified-resource-model-and-next-gen-ir.md)** | **统一模型与下一代架构**：含 Consumer 剩余资源的 CPU/GPU 统一模型 $\mathcal{M} = (\mathcal{H}, \mathcal{S}, \mathcal{L}, \mathcal{A}(u, \omega))$、三层窄腰解耦契约、以及取代单根 `SchedTree` 的 **Scoped Region DAG** 蓝图 |

---

## 核心六问：第一性原理结论速览

### Q1. Fusion 到底是怎么一回事？（物理与计算本质）

张量程序在高级语义上是纯值语义（Value Semantics）算子构成的**有向无环图（DAG）**。其未优化的默认执行模型是 **Bulk-Synchronous Materialization（全量同步物化）**：生产者算子 $P$ 遍历完整迭代空间，将整个中间张量 $T$ 写入容量近乎无限但延迟极高、带宽受限的远端存储（CPU DRAM / GPU HBM），跨过全局同步边界（函数返回或 Kernel Launch），再由消费者 $C$ 从远端存储读回。

**从物理第一性原理看，Fusion 是“时空局部性重构（Spatiotemporal Locality Restructuring）”**：
> 它打破“全量张量物化 + 全局同步屏障”的默认边界，将跨算子的 **Def-Use 因果链**从远端无限存储折叠进**近端有界状态空间（Register / L1D / Shared Memory）**，用**时间上的细粒度交错或流水执行（Temporal Interleaving / Pipelining）**换取**空间上的中间状态收缩（Spatial Elision）**与算术强度（Arithmetic Intensity）的跃迁。

在工程与文献中，“Fusion”之所以经常引发概念混淆，是因为它实际上是**四个正交物理动作的组合**：
1. **存储物化消除（Storage Elision / `store_at`）**：全量缓冲 $O(N)$ $\to$ 滚动 Tile 窗口 $O(B)$ $\to$ 标量/向量寄存器 $O(1)$。
2. **控制与同步合并（Control & Sync Coalescing / `compute_at`）**：消除 Kernel Launch、循环头开销、重复索引寻址与块级 Barrier。
3. **重算与通信折中（Recomputation vs. Sharing）**：面对重叠读取窗口或多并行单元（如不同 GPU CTA）时，故意重复执行部分前驱计算以消除跨单元通信与全局落盘。
4. **多趟归约代数折叠（Algebraic Pass Coalescing）**：改造归约状态表示，消除原本必须等整个维度扫完才能继续下一步的全局数据屏障（如 Online Softmax）。

---

### Q2. 其数学本质是什么？（三大数学支柱）

任何完备的融合理论都必须同时回答**“值怎么流”**、**“迭代空间怎么切”**、**“有限存储怎么复用”**。这对应三大数学支柱（详见 [`01-math-and-research-survey.md`](./01-math-and-research-survey.md)）：

1. **范畴与代数层：Hylomorphism 消去与余代数状态提升（Coalgebraic State Lifting）**
   - 单个张量算子是输入索引上的展开（Anamorphism）与归约轴上的幺半群折叠（Catamorphism）。算子串联 $C \circ P$ 若满足逐点或半环同态分配律，即可通过 **Deforestation（去森林化）** 消去中间张量构造，退化为单趟流式 Hylomorphism（涵盖 Pointwise 与 GEMM Epilogue）。
   - **代数屏障定理**：当 $C$ 依赖 $P$ 的非线性全局归约函数（如 $\operatorname{Softmax}(Q K^\top) V$ 中的归一化分母，或 LayerNorm 的均值方差）时，**纯几何循环切块在数学上不可能实现单趟跨归约轴融合**。唯一出路是 **Tupling / 余代数状态提升**：寻找增广状态空间 $\Sigma$ 及结合律合并算子 $\boxplus: \Sigma \times \Sigma \to \Sigma$（如 Online Softmax 的 $(m, l, \mathbf{o})$ 三元组），把两趟扫描提升为乘积状态上的单个幺半群同态。
   - **数值契约推论**：状态提升在实数域 $\mathbb{R}$ 是严格同构，但在 IEEE-754 浮点域 $\mathbb{F}$ 改变了加法/乘法的舍入树与重标定因子——**跨越归约屏障的强融合必然伴随数值契约从 `Bitwise-Exact` 向 `Reassociative` 的显式放宽**。

2. **几何与序理论层：纤维拉回覆盖（Fiber Pullback Cover）与因果单调性**
   - 设生产者通过归约投影 $\pi_P: I_P \twoheadrightarrow D_T$ 产出张量域 $D_T$，消费者通过读关系 $r_C: I_C \to \mathcal{P}(D_T)$ 消费 $D_T$。
   - 当消费者迭代域被切分为块序列 $\lbrace B_C^{(t)} \rbrace$ 时，不改代数结构的前提下，步 $t$ 所需的生产者最小完备迭代集是**纤维拉回（Fiber Pullback）**：

     $$
     I_P^{(t)} = \pi_P^{-1}\bigl(r_C(B_C^{(t)})\bigr)
     $$

   - Pull 融合（如 Halide `compute_at`、`MimIR` 的 `Stage + aff_box`）正向求超矩形包络 $\widehat{R}^{(t)} \supseteq r_C(B_C^{(t)})$；Push 融合（如 `MimIR` 的 `levels_sink`）反向求消费者切片 $r_C^{-1}(\Delta D_T^{(t)})$。合法性的充要条件是总调度偏序保持所有跨算子纤维的因果偏序。

3. **存储拓扑层：生命周期商映射（Storage Quotient Coloring）**
   - 令时刻 $t$ 的活跃中间元素集为 $L(t) \subseteq D_T$，物理缓冲分配即时间参数化的单射商映射 $\sigma_t: L(t) \hookrightarrow \lbrace 0, \dots, M - 1 \rbrace$（盒原点平移 $y - \mathrm{blo}$、环形模缓冲 $\mathrm{turn} \bmod \mathrm{depth}$），满足同拍无别名冲突且 $\sup_t \lvert L(t) \rvert \le M_{\mathrm{budget}}$。

---

### Q3. 其复杂度体现在哪？（五重非正交维度耦合爆炸）

Fusion 之所以历经三十年仍极难做好，不是因为某个子问题是 NP-hard，而是**五个非正交维度的强耦合与非凸悬崖**（实证案例详见 [`02-mimir-am-empirical-audit.md`](./02-mimir-am-empirical-audit.md)）：

1. **图拓扑（DAG）与控制树（Tree）的结构阻抗**：真实模型充满菱形与多分支（Softmax、LayerNorm、SwiGLU、残差流），而嵌套循环或单根调度树（如 `MimIR` 的 `SchedTree`）是树状的。强压入树必然在“指数克隆重算”、“退回 DRAM”、“引入脆弱跨分支补丁（如 `Stage` / `Env` / `drain` 分裂）”之间顾此失彼。
2. **几何非双射导致的重算与网格冗余放大**：滑窗 Halo 重叠导致盒膨胀；更致命的是并行切分放大——GPU GEMM 按 $(M / B_M) \times (N / B_N)$ 切 Grid 时，把 $A$ 的前驱融进 CTA Prologue 会使 $A$ 被跨 CTA **重复计算** $N / B_N$ 次（`MimIR` 在 H200 上实测：大 $M$ 小 $N$ 收益 $+60\%$，小 $M$ 大 $N$ 倒亏 $-22\%$）。
3. **硬件有界资源的阶跃断崖与共存干涉（Co-Live Cliffs）**：代价函数极度非凸。
   - CPU 上：`MimIR O2` 在 `29_SwinMLP` 中开启 `Prod#Env` 兄弟共享省去一次全局缓冲，却因把多消费者拉入同一内层树并触发 `stage_after` 耦合（迫使内层重复 Stage 与放大驻留盒），导致性能**暴跌 41%**（$1510\text{ ms} \to 2138\text{ ms}$）。
   - GPU 上：寄存器多用 2 个就会触发 **Occupancy 悬崖**（A100 上 256 线程 CTA 从 $128\text{ regs}$ 涨到 $130\text{ regs}$，驻留直接从 $2\text{ CTAs/SM}$ 腰斩到 $1\text{ CTA/SM}$，损失 $20\%$ 以上吞吐）。
4. **集体引擎与分布式数据布局（TV-Layout）的刚性失配**：现代 Tensor Core（`mma.m16n8k16`、`wgmma.m64nNk16`）对线程持有的寄存器分片坐标和 Shared Swizzle 有严格契约。若前驱输出布局与后继输入布局不同构，寄存器直连立刻失效，必须插入跨线程 `shfl` 或 Shared Memory + Barrier 重排。
5. **异步硬件协议与编译期绑定时间脆弱性**：Hopper TMA + `mbarrier` 奇偶相位 + Warp Specialization 混合了多地址代理与异步生命周期；融合代码一旦破坏静态常量折叠导致寄存器数组退化到栈（`STACK > 0`），性能瞬间归零。

---

### Q4. CPU 与 GPU（含 Global / Shared / Register 及 Consumer 当前可用资源）如何统一建模？

静态常量表（或 `MimIR` 当前把 CPU 容量设为 `unbounded`、把 GPU `Regs` 设为 `not counted` 的 `ScopeSpace`）无法指导真正的融合，因为**待融合算子看到的不是一台空机器，而是已经背负着 Consumer 活跃状态的半满机器**。

从第一性原理出发，CPU 与 GPU 完全统一于四元组抽象机 $\mathcal{M} = (\mathcal{H}, \mathcal{S}, \mathcal{L}, \mathcal{A}(u, \omega))$（完整数学形式化见 [`03-unified-resource-model-and-next-gen-ir.md`](./03-unified-resource-model-and-next-gen-ir.md)）：

1. **嵌套收敛执行链** $\mathcal{H}$：
   - CPU：$\mathrm{Socket} \succ \mathrm{Core(Thread)} \succ \mathrm{SuperscalarSlot} \succ \mathrm{SIMD/AMX\ Lane}$（核内天然时间收敛，$\tau_{\mathrm{sync}} = 0$）。
   - GPU：$\mathrm{Grid} \succ \mathrm{Cluster} \succ \mathrm{CTA} \succ \mathrm{Warpgroup/Role} \succ \mathrm{Warp} \succ \mathrm{Lane}$（跨层级需显式屏障）。
2. **四级同构存储抽象** $\mathcal{S}$（统一携带可见域、可写域、配额上限、带宽、分布式布局 $\mathcal{L}_m$，以及**溢出语义** `SoftEvict | HardSpill`）：
   - `Global`：CPU DRAM $\leftrightarrow$ GPU HBM；
   - `MidCache`：CPU L2/L3 $\leftrightarrow$ GPU L2（均为 `SoftEvict`，承载 Tile Swizzle / 软融合）；
   - `LocalTile (Shared)`：CPU L1D 工作集（`SoftEvict`，超限降级至 L2 带宽） $\leftrightarrow$ GPU Shared Memory（`HardSpill`，限缩并发度 $\omega$）；
   - `Register`：CPU ZMM/GPR/TMM（`HardSpill` 至栈） $\leftrightarrow$ GPU Register File / TMEM（`HardSpill` 至 Local Mem 或限缩 $\omega$）。
3. **Consumer 挂载点的“当前可用剩余资源包络”** $\mathcal{A}(u, \omega)$：
   设目标并发驻留度为 $\omega$（GPU 为每 SM 驻留 CTA/WG 数；CPU 通常 $\omega = 1$），单执行单元分得的硬件总配额为 $\mathbf{Q}(\omega) = \bigl(R_{\mathrm{cap}}(\omega), S_{\mathrm{cap}}(\omega), B_{\mathrm{bar}}(\omega)\bigr)$。记 Consumer 自身生命周期**横跨挂载点 $u$ 正在存活（Co-live）的状态占用**为 $\mathbf{U}_{\mathrm{live}}(u)$：
   - 例如在 GEMM / Attention 的 $K$-loop 内部，`acc` 累加器、常驻块（如 $Q$）、流水预取寄存器与多级 Shared Ring 全程存活，剩余可用预算 $\mathbf{Q}(\omega) - \mathbf{U}_{\mathrm{live}}(u_{\mathrm{in\text{-}K}})$ 极窄；
   - 一旦跨出 $K$-loop 到达 **Epilogue 挂载点** $u_{\mathrm{epi}}$，$A/B$ 的 Shared Ring 与预取寄存器全部死亡释放，可用 Shared 容量几乎恢复至整个 $S_{\mathrm{cap}}(\omega)$！
   于是统一资源守恒定律精确涵盖两种融合模式：
   - **同线程时间复用（CPU & GPU `Coop`）**：

     $$
     \Delta \mathbf{U}_{\mathrm{persist}}(T_P) + \mathbf{U}_{\mathrm{peak}}(T_P) \le \mathbf{Q}(\omega) - \mathbf{U}_{\mathrm{live}}(u)
     $$

   - **跨角色空间复用（GPU Warp Specialization `setmaxnreg`）**：不同角色寄存器独立不叠加，在 SM 总池上加权守恒：

     $$
     \sum_{r} N_{\mathrm{threads}}(r) \cdot R_{\mathrm{peak}}(r) \le \frac{R_{\mathrm{SM}}}{\omega}
     $$

---

### Q5. 融合决策（Policy）可以和融合机制（Mechanism）解耦吗？

- **“变换原语执行与合法性验证（Mechanism）”与“代价寻优启发式（Policy）”：100% 可以且必须解耦。** 机制层绝不应包含 `work <= 4` 之类的硬编码经验法则，策略层的任何试探也绝不应引发底层编译器崩溃或静默错算。
- **但“决策层”与“机制层的几何/剩余资源状态转移函数”：绝不能黑盒隔离！** 不看 $\mathcal{A}(u, \omega)$ 和重算放大倍数的盲目贪心融合，在 CPU 和 GPU 上都会造成严重负优化。
- **正确架构是“窄腰状态转移契约（Narrow-Waist Contract）”**：
  1. **底层机制层**：提供无启发式的正交原语（`PullStage`、`ShareRegion`、`PushSink`、`LiftMonoid`、`AsyncPipe`）与确定性代码生成；
  2. **中间窄腰层**：提供静态合法性判定 `Valid(Plan)` + **毫秒级解析状态转移函数** $\Gamma_{\mathrm{out}} = \operatorname{Transfer}\bigl(\mathcal{A}(u, \omega), \mathrm{Action}\bigr)$，精确返回 $(\Delta R, \Delta S, \eta_{\mathrm{recomp}}, \mathrm{LayoutMatch})$；
  3. **顶层决策层**：基于窄腰返回的资源账本做受约束全局优化（解析 Roofline+Occupancy、Welder 式子图枚举或 ILP）。

---

### Q6. 到底需要什么样的 Fusion？（下一代融合系统五大支柱）

1. **以“分层作用域多算子区域图（Scoped Multi-Op Region DAG）”取代“单根消费者 `SchedTree`”**：在一个共享 `(Scope, TileAxes)` 的 Region 内允许并列多个算子节点与具名局部 Tile Buffer，将 Pull Staging、Epilogue、Sibling Sharing、Dual-GEMM（SwiGLU）与 Cascaded GEMM（FlashAttention）统一为**同一 Region 内的局部 Buffer 拓扑连接与生命周期调度**。
2. **一等公民的剩余资源账本与分布式 TV-Layout 类型**：在规划期静态杜绝寄存器溢出、Occupancy 悬崖拆台与 Warp Fragment 布局失配。
3. **显式数值契约门控的“代数 + 结构”双层融合**：上层由数值契约（`Exact` vs `Reassoc` vs `Fast`）门控余代数状态提升（通用 `StateComb`，统一 Online Softmax / Welford / Scan），下层做保持精度的结构化时空融合。
4. **懂得“克制、裂变与 L2 软融合”的代价边界**：当重算放大或寄存器挤占越过悬崖时，自动切分 Region 并退回基于 Tile Swizzling / Persistent 调度的 **L2 Cache 免同步软融合**。
5. **轻量符号规划 + 确定性结构化降级（Structured Lowering）**：保留抽象机的可验证一阶计划思想，但不再用昂贵脆弱的通用部分求值（PE）硬扛底层 TMA/`mbarrier` 线性硬件协议，实现编译速度、形式可靠性与硬件极限性能的统一。
