# 专题三：CPU/GPU 统一硬件剩余资源模型、窄腰解耦契约与 Scoped Region 融合架构

本文给出从第一性原理推导的三项核心建设性设计：
1. 显式建模 `Global / MidCache / Shared(L1) / Register` 与 **Consumer 当前可用剩余资源**的 CPU/GPU 统一模型；
2. **融合决策（Policy）与融合机制（Mechanism）** 的三层窄腰解耦协议；
3. 取代单根 `SchedTree` 的下一代 **Scoped Multi-Op Region DAG** 融合中间表示。

---

## 1. CPU 与 GPU 统一硬件与剩余资源模型

### 1.1 为什么“空机静态常数模型”必然失效？

当编译器考虑把生产者 $P$（Prologue / Sibling）或消费者 $E$（Epilogue / Sink）融合进主算子 $C$（如 GEMM / Conv / Attention）的某个循环层级 $u$ 时，被融合算子**从来不是运行在一台空机器上**。它运行在主算子 $C$ 在位置 $u$ 已经建立的**共驻上下文（Co-Live Context）**之中：
- 在主缩并的 $K$-loop **内部**，累加器寄存器已占去大半寄存器文件，双缓冲/三缓冲面板已占去大半 L1D 或 Shared Memory；
- 在 $K$-loop **刚结束的 Epilogue 处**，输入面板的 Shared Memory / L1D 槽位与预取寄存器已全部死亡（Dead），唯有累加器存活；
- 在 GPU **Warp Specialization** 的专职 Producer Warp 中，线程根本不持有累加器寄存器，只受 SM 跨角色总寄存器池约束！

因此，统一模型的中心对象绝不是“全局硬件上限”，而是**随作用域位置 $u$ 与目标并发度 $\omega$ 动态演化的“可用剩余资源包络” $\mathcal{A}(u, \omega)$**。

---

### 1.2 形式化四元组：$\mathcal{M} = (\mathcal{H}, \mathcal{S}, \mathcal{L}, \mathcal{A}(u, \omega))$

#### (1) 收敛执行作用域格 $\mathcal{H}$（Execution Scope Hierarchy）
令 $\mathcal{H} = (h_0 \succ h_1 \succ \dots \succ h_{d})$ 为从粗到细的并行集体执行域链，每层携带 $(\text{width } W_h,\ \text{sync\_cost } \tau_h^{\text{sync}},\ \text{implicitly\_convergent } \text{bool})$：

| 归一化层级 | CPU 映射（如 Zen 5 / Sapphire Rapids） | GPU 映射（如 A100 / H100） |
| :--- | :--- | :--- |
| $h_0$: **Device** | 多核 Socket（OpenMP Parallel Region） | Device Grid（跨块仅能通过 Global + 原子/跨核信号通信） |
| $h_1$: **Group** | 物理 Core / 硬件线程（核内时间片天然收敛，$\tau^{\text{sync}}=0$） | Thread Block / CTA（`bar.sync` / `mbarrier` 收敛） |
| $h_2$: **Role / WG** | Core 内指令流水线 / AMX Tile 单元 | Warpgroup（128 threads，Hopper `wgmma` 集体域）或 `Ws` 专职角色 |
| $h_3$: **Subgroup** | 超标量多端口向量组 | Warp（32 threads，`mma.sync` / `shfl.sync` 集体域） |
| $h_4$: **Lane** | SIMD 标量通道（AVX-512 的 16×FP32 Lane） | Thread / SIMT Lane |

#### (2) 同构存储层级 $\mathcal{S}$（Unified Memory Space Hierarchy）
任何存储空间 $s \in \mathcal{S}$ 由统一六元组定义（彻底消除 CPU/GPU 硬编码分支）：
$$s = \big(h_{\text{vis}},\ h_{\text{write}},\ C_s(\omega),\ \text{BW}_s,\ \text{mode}_s \in \{\text{HardSpill}, \text{SoftEvict}\},\ \mathcal{L}_s\big)$$
- **`SoftEvict`（硬件透明缓存替换，如 CPU L1D/L2、GPU L2）**：工作集 $U_s > C_s(\omega)$ **合法**，不会编译报错，但有效带宽按超出比例从 $\text{BW}_s$ 平滑/阶跃退化至下一级存储带宽 $\text{BW}_{s_{\text{next}}}$（并在高关联度冲突时产生抖动惩罚）。
- **`HardSpill`（软件显式定址或硬寄存器文件，如 GPU SMEM、GPU Regs、CPU ZMM/GPR/AMX）**：工作集 $U_s > C_s(\omega)$ 时，要么迫使并发驻留度从 $\omega$ 降阶为 $\omega' < \omega$（Occupancy Cliff），要么触发灾难性的栈/Local Memory 溢出读写！

| 统一存储层 | CPU 物理对应 | GPU 物理对应 | 溢出语义 $\text{mode}_s$ |
| :--- | :--- | :--- | :--- |
| **`Global`** | 主存 DRAM | HBM Global Memory | 无上限（带宽基准线） |
| **`MidCache`** | L2 / LLC（如 1MB/Core L2） | L2 Cache（如 40–50MB） | `SoftEvict`（决定块遍历顺序 Swizzle 与软融合命中率） |
| **`LocalTile`** | L1D Cache（如 32–48KB/Core） | Shared Memory（SMEM，如 164–228KB/SM） | CPU: `SoftEvict` $\to$ L2；GPU: `HardSpill` / 限制 $\omega$ |
| **`Register`** | 向量/标量寄存器（32 ZMM, 16 GPR, 8 TMM） | SM Register File（65536×32b/SM）及 Blackwell TMEM | `HardSpill`（CPU 溢栈；GPU 降 $\omega$ 或溢 Local Mem） |

#### (3) 分布式数据布局代数 $\mathcal{L}$（Distributed Thread-Value Layout）
位于 `LocalTile` 或 `Register` 中的每个 Tile Buffer 携带布局类型 $\ell: (\text{Coord}_{\text{thread}}, \text{Coord}_{\text{val}}) \leftrightarrow \text{Coord}_{\text{tensor}}$（采用 CuTe 风格的嵌套 `(Shape : Stride)` 加 Swizzle 置换）：
- CPU AVX-512 向量寄存器：`Lane(16) × Unroll(U) -> ContiguousDim`；
- CPU BLIS Pack 面板：`PanelIdx × K_step × MicroWidth(NR)`；
- GPU `mma.m16n8k16` 累加器：`Lane(32) × Val(4) -> (row = lane/4 + 8*(v/2), col = 2*(lane%4) + v%2)`。
- **零拷贝直连判据**：边 $(P \to C)$ 可在寄存器层零开销融合，**当且仅当** $\ell_{\text{out}}(P) = \ell_{\text{in}}(C)$（或仅差线程内局部寄存器重命名）；若跨 Lane 置换（且同一 Subgroup 内），需计入 `warp_shfl` 代价；若跨 Warp/Warpgroup 置换，则**必须经由 `LocalTile`（SMEM）+ `sync` 中转**。

---

### 1.3 Consumer 挂载点的可用剩余资源转移方程

设硬件单 SM / 单 Core 在并发驻留度 $\omega \in \{1, 2, \dots, \omega_{\max}\}$ 下提供给单个 Group 的物理配额为：
$$\mathbf{Q}(\omega) = \Big(R_{\text{group}}(\omega) = \Big\lfloor \frac{R_{\text{HW}}}{\omega} \Big\rfloor,\quad S_{\text{group}}(\omega) = \Big\lfloor \frac{S_{\text{HW}}}{\omega} \Big\rfloor,\quad B_{\text{group}}(\omega)\Big)$$

对给定的 Consumer 区域骨架，通过标准生命周期分析（Liveness Analysis）可在 $O(|V|)$ 时间内算出任意挂载点 $u$ 处**跨越 $u$ 存活的状态量**：
$$\mathbf{U}_{\text{live}}(u) = \big(R_{\text{live}}(u),\ S_{\text{live}}(u),\ B_{\text{live}}(u)\big)$$

从而挂载点 $u$ 在目标并发度 $\omega$ 下的**当前可用剩余资源包络**为：
$$\mathcal{A}(u, \omega) = \mathbf{Q}(\omega) - \mathbf{U}_{\text{live}}(u)$$

当向挂载点 $u$ 融合一个候选子计划 $T_P$（其跨 $u$ 持续新增占用为 $\Delta \mathbf{U}_{\text{persist}}(T_P)$，内部执行瞬态额外峰值为 $\mathbf{U}_{\text{transient}}(T_P)$）时，统一资源判定遵循两条正交守恒律：

1. **同角色时间交错律（Time-Multiplexed：CPU 常规融合 / GPU `Coop` 模式）**
   $$\Delta R_{\text{persist}}(T_P) + R_{\text{transient}}(T_P) \le \frac{R_{\text{group}}(\omega)}{N_{\text{threads}}} - R_{\text{live}}^{\text{per-thread}}(u)$$
   $$\Delta S_{\text{persist}}(T_P) + S_{\text{transient}}(T_P) \le S_{\text{group}}(\omega) - S_{\text{live}}(u)$$
2. **跨角色空间分立律（Space-Multiplexed：GPU Warp Specialization `Ws` 模式）**
   若 $T_P$ 被分配到专职角色 $r_{\text{prod}}$（线程数 $N_p$），而主消费者运行在 $r_{\text{cons}}$（线程数 $N_c$），二者寄存器生命期互不叠加，直接受 Group 总池约束：
   $$N_p \cdot \big\lceil R_{\text{peak}}(r_{\text{prod}}) \big\rceil_8 + N_c \cdot \big\lceil R_{\text{peak}}(r_{\text{cons}}) \big\rceil_8 \le R_{\text{group}}(\omega)$$

#### 数值算例：一眼看清同一融合在不同挂载点 $u$ 的命运差异
以 **A100 FP16 GEMM**（$B_M=128, B_N=128, B_K=32$，256 线程 = 8 Warps，目标 $\omega = 2\text{ CTAs/SM}$）为例：
- 硬件配额 $\mathbf{Q}(\omega=2)$：每线程最多 $R_{\max} = \lfloor 65536 / (2 \times 256) \rfloor = \mathbf{128\text{ regs}}$；每 CTA 最多 $S_{\max} = 164\text{ KB} / 2 = \mathbf{82\text{ KB}}$。
- **挂载点 $u_1$（$K$-loop 内部 Prologue，3 级异步流水）**：
  - Consumer 活跃占用：$64\times 64$ FP32 累加器占 **64 regs/thread**，$A/B$ MMA 片段占 **24 regs**，循环/地址标量占 **16 regs** $\implies R_{\text{live}}(u_1) = \mathbf{104\text{ regs}}$；3 级 $A+B$ SMEM Ring 占 $3 \times (128+128)\times 32 \times 2\text{B} = \mathbf{48\text{ KB}}$。
  - **此刻剩余可用资源 $\mathcal{A}(u_1, 2)$**：仅剩 **$24\text{ regs/thread}$** 与 **$34\text{ KB SMEM}$**！若强行塞入一个需要 36 regs 的复杂 Prologue，总寄存器达 140 regs $> 128$，**立刻跌落到 $\omega=1$（损失一半并发驻留）**！
- **挂载点 $u_2$（$K$-loop 结束后的 Epilogue）**：
  - $A/B$ 的 48 KB SMEM Ring 与 24 regs MMA 片段已全部死亡回收！$R_{\text{live}}(u_2) = 64 + 12 = \mathbf{76\text{ regs}}$，$S_{\text{live}}(u_2) = \mathbf{0\text{ KB}}$。
  - **此刻剩余可用资源 $\mathcal{A}(u_2, 2)$**：宽裕的 **$52\text{ regs/thread}$** 与整整 **$82\text{ KB SMEM}$**！不仅能做复杂 Epilogue，甚至能无损借用 32 KB SMEM 做合并写回重排或次级归约，完全不掉 Occupancy！

---

## 2. 融合决策（Policy）与融合机制（Mechanism）的三层窄腰解耦架构

回答“决策与机制能否解耦”的精确工程准则：
- **变换语义与正确性（Mechanism）必须对策略零假设**（绝不在机制层写 `work <= 4`）；
- **策略寻优（Policy）必须对机制的资源账本全透明**（通过毫秒级解析状态转移接口查询，而非跑完 12 秒编译才发现溢出）。

### 窄腰接口定义（The Narrow-Waist Fusion API）

```text
  [顶层：Policy / Planner]
     │  输入：算子 DAG + 硬件描述 Device + 数值契约 Contract
     │  算法：DP / 子图枚举 (Welder式) / ILP / 代价引导束搜索
     ▼  调用窄腰查询：QueryTransfer(RegionState, CandidatePrimitive)
  ===================================================================  ◄── 窄腰契约边界
  [中层：Self-Certifying Checker & Analytical Resource Transfer]
     │  1. CheckLegal(RegionPlan, Contract) -> Result<(), ProofError>
     │     • 纤维因果偏序完备性  • 作用域可见/收敛律 (r-order..r-leaf)
     │     • 精确仿射盒包含证明 (补齐 Env 漏洞)  • TV-Layout 兼容性
     │  2. EvalFootprint(RegionPlan, Device) -> ResourceSummary
     │     • 任意点 u 的 U_live(u) 与峰值 (Regs, LocalTile, MidCache)
     │     • 最优可达并发驻留度 ω* 及溢出模式 (None | L2Evict | RegSpill)
     │     • 冗余重算系数 η_recomp、跨级字节流量 Bytes_global/L2/shared
  ===================================================================
     ▼  下发通过验证的一阶闭合计划 VerifiedRegionPlan
  [底层：Mechanism / Deterministic Primitives & Structured Lowering]
     • LiftMonoid(sub_dag, StateComb)    —— 余代数在线状态折叠
     • FormRegion(ops, scope, tile_axes) —— 多算子共驻作用域区域创建
     • PlaceBuffer(buf, space, layout, ring_depth) —— 显式局部存储与布局绑定
     • RecomputeClone(op, into_region)   —— 显式受控重算克隆
     • AsyncSplit(edge, copy_engine, place ∈ {Coop, Ws}) —— 异步/角色分离流水
```

---

## 3. 到底需要什么样的 Fusion？—— 下一代 `Scoped Region DAG` 核心设计

为了彻底克服单根 `SchedTree` 分裂出四套补丁机制的困境，融合的核心中间表示应升级为 **分层作用域区域图（Hierarchical Scoped Region DAG）**。

### 3.1 核心结构定义（概念语法）

```rust
struct ScopedRegion {
    scope: ScopeLevel,                 // Grid | Group(CTA/Core) | Role(WG) | Subgroup(Warp) | Lane
    axes:  Vec<TileAxis>,              // 共享的分块循环轴 (Parallel | Serial | Pipelined(depth))
    Contract: NumericContract,         // BitwiseExact | ReassocMonoid | FastApprox
    buffers: Vec<LocalBufferDecl>,     // 显式声明在 Reg / LocalTile(SMEM/L1) 中的具名局部缓冲 + TV-Layout + 生命周期区间
    nodes:   Vec<RegionNode>,          // 拓扑有序的多个子区域或原子算子（非单根树！）
}

enum RegionNode {
    ComputeOp { op: PrimOp, reads: Vec<PortView>, writes: Vec<PortView> },
    StateStep { comb: StateComb, state_bufs: Vec<BufId>, inputs: Vec<PortView> },
    LayoutCast { src: BufId, dst: BufId, via: TransferKind }, // RegRename | WarpShfl | SharedBounce
    SubRegion(ScopedRegion),
}
```

### 3.2 为什么 `Scoped Region DAG` 一举统一了所有融合形态？

在单根 `SchedTree` 中互不相容的五种模式，在 `ScopedRegion` 中全部退化为**同一个语法结构的自然连接**：

1. **传统 Pull Producer Staging**：在 `Group/Serial` Region 内声明 `buf_a: LocalTile`，节点序列为 `[ComputeOp(Prod -> buf_a), ComputeOp(Cons(buf_a) -> acc)]`。
2. **Epilogue 与多消费者 Push Sink**：在归约 Region 闭合后紧接 `[ComputeOp(Epi(acc) -> buf_t), ComputeOp(Sink1(buf_t)), ComputeOp(Sink2(buf_t))]`，局部缓冲自然被两个下游节点共享，无需额外的 `levels_sink` 机制。
3. **菱形兄弟共享（Softmax / LayerNorm）**：同一行 Region 内顺序排列 `[ReduceMax(x -> buf_m), SubExpSum(x, buf_m -> buf_l), Normalize(x, buf_m, buf_l -> out)]`——`buf_m` 的生命周期覆盖后两个节点，检查器通过区间统一验证盒覆盖与容量，彻底消除 `Prod#Env` 的 `C6/C7` 盲区与 `stage_after` 误伤。
4. **Dual-GEMM 输入共享（如 SwiGLU `silu(X W_gate) * (X W_up)`）**：单根树无法同时以两个 GEMM 为根；而在 `ScopedRegion` 中，同一个 $K$-loop Region 加载一次 `buf_X: SMEM`，内部并列两个 `SubRegion`（`MMA(buf_X, buf_Wgate -> acc_gate)` 与 `MMA(buf_X, buf_Wup -> acc_up)`），出口直接做寄存器级逐点 `silu(acc_gate) * acc_up`！
5. **FlashAttention / 级联缩并（Cascaded Contractions）**：无需像 `gpu.mim` 的 `aam_run` 那样硬编码专用解释器状态——外层 CTA Region 声明常驻寄存器 `buf_Q: Reg`, `acc_O: Reg`, `(m, l): Reg`，内层 `Pipelined K-Region` 顺序排列三个节点：`[MMA(buf_Q, smem_K -> reg_S), StateStep(OnlineSoftmax, (m, l, acc_O), reg_S -> reg_P), MMA(reg_P, smem_V -> acc_O)]`，所有共存寄存器与 SMEM Ring 自动纳入 $\mathcal{A}(u, \omega)$ 统一核算！

---

## 4. 总结：理想融合系统的判据清单

衡量下一代编译器融合设计是否真正成熟，只需用以下五条第一性原理试金石检验：
1. **拓扑完备性**：面对任意子图 DAG（串联、分支、菱形、双缩并、级联缩并），是否只需**同一套 Region 表示**而无需打补丁？
2. **代数可扩张性**：能否在显式数值契约下，通过通用幺半群/余代数状态提升组合子解锁跨归约流式融合？
3. **资源可预见性**：在生成任何底层机器码之前，能否根据 **Consumer 剩余资源包络 $\mathcal{A}(u, \omega)$** 精确预判寄存器峰值、Occupancy 阶跃与 L1/SMEM 溢出？
4. **裂变自觉性（Fission Awareness）**：当重算放大率 $\eta_{\text{recomp}}$ 或资源挤占导致负收益时，能否主动拒绝硬融合并优雅降级为 **L2 Swizzling 免同步软融合**？
5. **降级确定性**：计划一旦通过窄腰检查器，底层代码生成是否快速、确定、零崩溃且无绑定时间退化？
