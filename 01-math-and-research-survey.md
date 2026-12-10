# 专题一：Fusion 的数学本质与融合研究流派全景调研

本文从纯数学结构出发严格形式化张量融合的三大支柱，并以此为标尺横向审视过去三十年学术界与工业界八大融合流派的能力边界与根本局限。

---

## 1. 第一性原理数学形式化

### 1.1 基本对象：带归约纤维的张量算子

一个基础张量算子（涵盖逐点 Elementwise、广播 Broadcast、置换 Permute、切片/填充 Pad/Concat、规约 Reduction 与缩并 Contraction）可统一表示为五元组：

$$
\mathcal{O} = \Bigl(I,\ \lbrace D_{\mathrm{in}}^{(j)} \rbrace_{j=1}^k,\ D_{\mathrm{out}},\ \lbrace r_j: I \to D_{\mathrm{in}}^{(j)} \rbrace_{j=1}^k,\ \pi: I \twoheadrightarrow D_{\mathrm{out}},\ (M, \oplus, e, f, \phi)\Bigr)
$$

其中：
- $I \subset \mathbb{Z}^n$ 为有界整点迭代空间（如 GEMM 的 $M \times N \times K$）；
- $r_j: I \to D_{\mathrm{in}}^{(j)}$ 为第 $j$ 个输入张量的读坐标映射（仿射映射、分段映射或间接索引）；
- $\pi: I \twoheadrightarrow D_{\mathrm{out}}$ 为向输出坐标空间的满射投影。对于任意输出坐标 $y \in D_{\mathrm{out}}$，逆像集 $F(y) = \pi^{-1}(y) \subseteq I$ 称为点 $y$ 的**归约纤维（Reduction Fiber）**：
  - 若 $\lvert F(y) \rvert = 1$（$\pi$ 为双射），算子为**纯映射算子（Pure Map / Data Movement）**；
  - 若 $\lvert F(y) \rvert > 1$，算子在纤维 $F(y)$ 上通过交换幺半群 $(M, \oplus, e)$ 折叠局部贡献 $f\bigl(\mathrm{In}_1[r_1(i)], \dots, \mathrm{In}_k[r_k(i)]\bigr)$，最后经逐点后处理 $\phi: M \to T_{\mathrm{out}}$ 产出最终值：

    $$
    \mathrm{Out}[y] = \phi\left(\bigoplus_{i \in \pi^{-1}(y)} f\bigl(\mathrm{In}_1[r_1(i)], \dots, \mathrm{In}_k[r_k(i)]\bigr)\right)
    $$

这个统一表达式直接揭示了**为什么含归约的边与不含归约的边在融合时有天壤之别**：只要 $\lvert F(y) \rvert > 1$ 且 $\phi$ 非恒等同态，在纤维 $\pi^{-1}(y)$ 全部折叠完毕前，$\mathrm{Out}[y]$ 在代数上处于**未闭合（Open / Partial Accumulator）**状态！

---

### 1.2 支柱一：范畴论与代数视角 —— Hylomorphism 消去与余代数状态提升

考虑算子复合 $C \circ P$，其中 $P$ 产出中间张量 $T \in \operatorname{Tensor}(D_T)$，$C$ 读取 $T$。按代数结构深浅，融合严格分为三个等级：

#### 等级 A：逐点与无归约复合（Pointwise / Map Deforestation）
当消费者 $C$ 沿单射读取刚闭合的纤维点（Epilogue：$\lvert F_C \rvert = 1,\ r_C = \mathrm{id}$），或生产者 $P$ 无归约（Prologue：$\lvert F_P(y) \rvert = 1$）时，范畴论中的 **Fold-Build（Hylomorphism）消去律**直接生效：
- **Prologue 消去（拉入读端）**：将 $\mathrm{In}_C[r_C(i_C)] = \phi_P\bigl(f_P(\mathrm{In}_P[r_P(\pi_P^{-1}(r_C(i_C)))])\bigr)$ 直接内联替换进 $f_C$，中间域 $D_T$ 完全消失（若 $r_C$ 非单射，则产生按重数 $\lvert r_C^{-1}(y) \rvert$ 的重复求值）。
- **Epilogue 消去（推入写端）**：当 $F_P(y)$ 完成折叠闭合的瞬间，$\mathrm{Out}_P[y]$ 尚在寄存器中，直接复合 $\phi_C \circ \phi_P$。

#### 等级 B：半环分配律同态融合（Distributive Semiring Fusion）
当 $(M, \oplus, \otimes)$ 构成半环（如 $(\mathbb{R}, +, \times)$）且 $\phi_P = \mathrm{id}$ 时，即使 $P$ 的归约纤维尚未闭合，若 $C$ 对 $T$ 是线性缩并，分配律允许交换归约顺序：

$$
\sum_{k_2} \left(\sum_{k_1} A_{m, k_1} B_{k_1, k_2}\right) V_{k_2, d}
= \sum_{k_1, k_2} A_{m, k_1} B_{k_1, k_2} V_{k_2, d}
= \sum_{k_1} A_{m, k_1} \left(\sum_{k_2} B_{k_1, k_2} V_{k_2, d}\right)
$$

这允许在不保存整个 $M \times K_2$ 中间矩阵的情况下，沿 $k_2$ 分块流式累加到输出寄存器 $\mathbf{o}_{m, d}$ 中（即无 Softmax 的线性 Attention 或双矩阵连乘 Cascaded GEMM）。

#### 等级 C：跨越非线性全局归约屏障 —— 余代数状态提升（Coalgebraic State Lifting / Tupling）
最具挑战性的情形是：消费者 $C$ **依赖生产者 $P$ 在整条纤维上的非线性全局函数**。典型代表是：
1. **Attention**：$S = Q K^\top$，$m_i = \max_j S_{ij}$，$l_i = \sum_j e^{S_{ij} - m_i}$，$O_{id} = \sum_j \frac{e^{S_{ij} - m_i}}{l_i} V_{jd}$；
2. **LayerNorm / RMSNorm + Linear**：先求整行均值 $\mu$ 与方差 $\sigma^2$（原始公式需两趟，Welford 算法提升为一趟），再归一化乘权重矩阵 $W$。

在原始表达式下，$O_{id}$ 的每一项都除以全局 $l_i$（且指数减去全局 $m_i$），似乎必须在 $j \in [0, N_k)$ 上跑满两趟完整归约才能开始乘 $V$。**任何只做几何循环分块（Tiling / Staging）的机制在此都会彻底卡死**。

数学上的突破口是寻找一个**增广状态空间（Lifted State Space）** $(\Sigma, \boxplus, \Sigma_0)$ 与投影解码映射 $\operatorname{finalize}: \Sigma \to T_{\mathrm{out}}$，使得分块局部折叠结果之间可以通过**重标定同态（Rescaling Homomorphism）**结合！
对 Softmax + MatMul，构造 $\Sigma = \mathbb{R} \times \mathbb{R}_{\ge 0} \times \mathbb{R}^d$，元素为 $(m, l, \mathbf{u})$，保持不变量 $\mathbf{o}_{\mathrm{true}} = \mathbf{u} / l$：
- 局部块映射（在子块 $J_b \subset [0, N_k)$ 上）：

  $$
  \operatorname{lift}(S_{i, J_b}, V_{J_b, :}) = \left(m_b = \max_{j \in J_b} S_{ij},\quad l_b = \sum_{j \in J_b} e^{S_{ij} - m_b},\quad \mathbf{u}_b = \sum_{j \in J_b} e^{S_{ij} - m_b} V_{j, :}\right)
  $$

- 结合律合并算子 $\boxplus: \Sigma \times \Sigma \to \Sigma$：

  $$
  (m_1, l_1, \mathbf{u}_1) \boxplus (m_2, l_2, \mathbf{u}_2) = \bigl(m^*,\ \alpha_1 l_1 + \alpha_2 l_2,\ \alpha_1 \mathbf{u}_1 + \alpha_2 \mathbf{u}_2\bigr)
  $$

  其中 $m^* = \max(m_1, m_2)$，$\alpha_1 = e^{m_1 - m^*}$，$\alpha_2 = e^{m_2 - m^*}$。
- 终态投影：$\operatorname{finalize}(m, l, \mathbf{u}) = \mathbf{u} / l$。

容易验证 $(\Sigma, \boxplus, (-\infty, 0, \mathbf{0}))$ 在实数域 $\mathbb{R}$ 上构成严格的**交换幺半群（Commutative Monoid）**！这不仅解释了单线程块沿 $K$ 轴的流式 FlashAttention（顺序折叠 $\boxplus$），还同时解释了 **FlashDecoding / Split-K Attention**（不同 CTA 并行计算不同 $K$-split 的 $(m_b, l_b, \mathbf{u}_b)$，最后通过同一个 $\boxplus$ 跨块规约合并）！

> **第一性原理洞察（数值契约不可回避性）**：
> 在 IEEE-754 浮点算术 $\mathbb{F}$ 中，$\operatorname{fl}(\alpha_1 \cdot \mathbf{u}_1)$ 引入了原两趟算法中不存在的逐拍重标定乘法舍入（`lean-tam/AM/Tensor/Rewrite/Attention.lean` 在形式化证明 `AttnContract` 时明确指出：该等价性仅在 `ExactSoftmax` 实数公理下可证，在硬件 `Float` 下不等同于两趟结果）。因此，**编译器不可能在不声明数值松弛契约（Numeric Relaxation Contract）的情况下“静默合法地”自动完成此类融合**。

---

### 1.3 支柱二：几何与序理论视角 —— 纤维拉回覆盖（Pullback）与对偶推进（Push）

一旦代数结构固定，算子图上的每条边 $(P \xrightarrow{T} C)$ 就进入几何切块与偏序调度阶段。

#### 1. Pull 模式（Consumer-Driven Pullback，需求拉动）
给定消费者 $C$ 的迭代分块序列 $\lbrace B_C^{(t)} \rbrace_{t=1}^K$（满足 $\bigcup_{t=1}^K B_C^{(t)} = I_C$）：
1. **精确数据足迹（Exact Footprint）**：$F^{(t)} = r_C(B_C^{(t)}) \subseteq D_T$。
2. **包络近似（Bounding Box Approximation）**：为了映射到规则密集数组（避免稀疏哈希寻址），编译器通常选取超矩形包络 $\widehat{F}^{(t)} = [\mathrm{blo}^{(t)}, \mathrm{blo}^{(t)} + \mathrm{bext}^{(t)}) \supseteq F^{(t)}$。
   - **包络膨胀率（Box Dilation）**：$\eta_{\mathrm{box}} = \dfrac{\lvert \widehat{F}^{(t)} \rvert}{\lvert F^{(t)} \rvert} \ge 1$（例如带空洞步幅访问或对角访问时 $\eta_{\mathrm{box}} > 1$）。
3. **重算膨胀率（Overlap / Redundancy Factor）**：

   $$
   \eta_{\mathrm{recomp}} = \frac{\sum_{t=1}^K \bigl\lvert \pi_P^{-1}(\widehat{F}^{(t)}) \bigr\rvert}{\lvert I_P \rvert}
   $$

   - 当 $r_C$ 在分块边界互不相交且无跨 CTA 复制时，$\eta_{\mathrm{recomp}} = 1$（零重算）；
   - 当存在滑窗 Halo（如 $3 \times 3$ 卷积）、广播轴未外提、或跨并行 Grid 重复拉取时，$\eta_{\mathrm{recomp}} > 1$。

#### 2. Push 模式（Producer-Driven Push / Sink，供给推动）
对偶地，给定生产者 $P$ 的输出分块序列 $\lbrace \Delta D_T^{(s)} \rbrace_{s=1}^S$（要求每个 $\Delta D_T^{(s)}$ 对应的纤维 $\pi_P^{-1}(\Delta D_T^{(s)})$ 已经在步 $s$ 完整闭合）：
- 消费者能立即消费该块的迭代子集为**逆像核（Preimage Kernel）**：

  $$
  K_C^{(s)} = \lbrace i_C \in I_C \mid r_C(i_C) \subseteq \Delta D_T^{(s)} \rbrace
  $$

- **Push 成立的严苛几何条件**：必须有 $\bigcup_{s=1}^S K_C^{(s)} = I_C$！这意味着**消费者绝不能在单次迭代 $i_C$ 中同时跨界读取两个不同生产块 $\Delta D_T^{(s_1)}$ 与 $\Delta D_T^{(s_2)}$ 的元素**（例如 $3 \times 3$ 卷积就无法对无重叠的生产块做纯无状态 Push，除非附带跨步 Line Buffer 状态留存）。这解释了为什么纯 Push（如 `MimIR` 的 `levels_sink`）只适用于逐点、整除降采样（Scale/Pooling）或沿同轴对齐的次级归约。

---

### 1.4 支柱三：存储商空间与生命周期干涉图（Interference Graph）

设融合区域内包含组内中间张量集合 $\lbrace T_1, \dots, T_m \rbrace$。在选定的调度全序/偏序下，每个中间张量的 Tile 实例 $v$ 具有产生时刻 $t_{\mathrm{def}}(v)$（填充开始）与消亡时刻 $t_{\mathrm{kill}}(v)$（最后一个消费者读完并同步）。
- 两个实例 $u, v$ 在时间区间 $[t_{\mathrm{def}}, t_{\mathrm{kill}}]$ 相交时，在**存储干涉图（Storage Interference Graph）**上连边。
- 物理内存分配等价于带权区间图着色（Weighted Interval Graph Coloring），且必须额外满足所在硬件存储层的**对齐、Swizzle 相位与双缓冲深度约束**。

---

## 2. 八大融合研究流派全景对比与第一性原理评述

下表将学术界与工业界最具代表性的八大流派置于上述三大数学支柱与硬件现实下进行对照：

| 流派 / 代表系统 | 核心抽象与融合机制 | 抓住了哪部分本质？ | 根本局限 / 在哪里撞墙？ |
| :--- | :--- | :--- | :--- |
| **1. 函数式去森林化**<br>*(Wadler Deforestation, GHC `foldr/build`, Stream Fusion, Lift/RISE)* | 纯代数重写规则消去中间列表/数组构造子 | 支柱一（等级 A）：零副作用值语义组合、编译正确性极强 | 缺乏多维几何分块（Halo/滑窗）、无法直接表达有界物理存储层级（SMEM/Reg 容量）与多消费者菱形共享 |
| **2. 多面体编译**<br>*(Pluto, ISL, PolyMage, Tensor Comprehensions, AKG)* | 整数线性规划（ILP）寻找满足依赖锥的超平面仿射变换（Skewing / Shifting / Tiling） | 支柱二：唯一能原生处理任意仿射滑窗重叠与斜切波前（Wavefront）的数学框架 | ① ILP 目标函数与现代 GPU Tensor Core 刚性布局/异步流水脱节；② 编译时间随算子数指数爆炸；③ 不懂余代数状态提升（推不出 FlashAttention） |
| **3. 调度语言分离派**<br>*(Halide, TVM Schedule / TensorIR / MetaSchedule)* | 算法与调度分离：`compute_at` + `store_at` + `cache_read/write` | 清晰分离了何时算（`compute_at`）与存在哪（`store_at`），释放了自动搜索潜力 | ① 以消费者为中心的语法树在复杂 DAG 多消费者下极别扭；② 调度改写遍充斥隐式前置条件（上游大量边缘输入 Crash）；③ 早期缺乏 Collective MMA/TMA 一等公民抽象 |
| **4. 编译器接口渐进改写派**<br>*(MLIR Linalg + `TilingInterface` + Transform Dialect, IREE)* | 算子实现 `getIterationTilePosition` / `generateResultTileValue` 接口，沿使用链逐步 Tile-and-Fuse | 工程模块化好，新算子只需实现局部逆像接口即可接入拉取式融合 | ① 多步有状态 IR 原地改写脆弱性高；② 贪心局部融合缺乏全局剩余寄存器/SMEM 视角；③ 难以表达跨归约在线状态融合与 Warp Specialization |
| **5. Tile-Graph 子图连接派**<br>*(Roller, Welder [OSDI'23], TileFusion)* | 将每个算子抽象为输入/输出 Tile 形状映射，沿连接边匹配共享 Tile 配置并传播内存流量代价 | 优雅地把多算子融合转化为 **Tile 形状传播与子图边界切分问题**，准确建模跨级内存流量 | ① 假设 Tile 内布局同构，对 Warp Fragment 级重排与寄存器峰值估算粗糙；② 仍限于结构性融合，不含代数状态提升 |
| **6. 块级 SPMD 与布局代数派**<br>*(Triton, CuTe / CUTLASS 3.x, ThunderKittens)* | 程序员指定 CTA 级 Tile 循环，编译器（Triton）或代数库（CuTe Layout $(S:D)$）自动管理 Warp 分布式布局与异步流水 | 精准击中现代 GPU 命门：**分布式线程-值布局代数（TV-Layout）**与块级流水控制 | 把最难的“哪些算子该融进同一个 Kernel、Tile 选多大、何时裂变”留给了人工手写内核或外层 Auto-tuner |
| **7. 算法-系统协同在线融合与超优化**<br>*(FlashAttention-1/2/3, FlashInfer, Mirage [OSDI'24])* | FlashAttention 手工设计余代数在线归约 + Warp Spec 流水；Mirage 在 $\mu$-Graph（Kernel/Block/Thread 三层图）上做代数等价概率验证超优化 | 唯一打通**支柱一（等级 C 代数等价/在线状态）+ 支柱二/三（块/线程多级分块）**的方向 | FlashAttention 靠专家逐个算子手推；Mirage 靠大空间超搜索，搜索耗时高且尚未覆盖全部动态形状与复杂控制流 |
| **8. 持久核与细粒度任务流派**<br>*(Stream-K, Persistent Megakernels, Mirage MPK)* | 打破“一个算子一次 Grid Launch”，让常驻 SM 的 Worker 通过全局/片上信号队列跨算子消费完成块 | 突破了传统静态 Grid 维度失配与小 Batch 波次量化浪费（Wave Quantization） | 片上同步协议复杂，寄存器天花板受限于常驻超核内**最胖分支**的寄存器需求（除非精细做 Role 分工） |

---

## 3. 从调研中提炼的核心启示

纵观八大流派，没有任何单一传统技术能独力解决现代融合问题，原因一目了然：
1. **没有代数层（支柱一 C）**，编译器永远困在逐点 Epilogue/Prologue 里，面对 Attention / Norm / Scan 只能望洋兴叹；
2. **没有多算子共驻区域图（Welder / $\mu$-Graph 思想）**，单根消费者树在面对真实模型 DAG（菱形复用、Dual-GEMM、多路分支）时必然裂变成一堆脆弱补丁；
3. **没有分布式布局代数（CuTe 思想）与 Consumer 剩余资源状态账本**，高层规划器选出的融合方案在落到硬件时就会频繁踩中寄存器溢出、Occupancy 腰斩和 L1 颠簸悬崖。

在下一篇 [`02-mimir-am-empirical-audit.md`](./02-mimir-am-empirical-audit.md) 中，我们将深入当前工作区的 `MimIR Tensor` 最新源码，用真实的实验数据与行级代码证据来检验上述理论定律。
