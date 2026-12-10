# 专题二：MimIR Tensor 抽象机与解释器最新融合实现的实证审计（作为参考与镜鉴）

> **审计对象说明**
> 本报告基于工作区最新代码分支 `cpukb/MimIR-group`（提交 `dfc458cf3`，包含 `Step 0` 统一作用域检查器与 `O2` 一阶 `LevelsGroup` + `Prod#Env` 兄弟盒共享）以及 `lean-tam` / `lean-tam-r5-tree` 形式化工程。
> **遵循第一性原理视角：我们将 `MimIR AM` 视为一份极具价值的“受控实验样本”**——既剖析它相比传统 MLIR/TVM 改写遍的显著优势，更毫不回避地指出其抽象裂缝、性能倒退根因与未覆盖的硬件盲区。

---

## 1. MimIR AM 的核心架构与已验证优势

`MimIR Tensor` 采用 **CESK 抽象机 + 编译期部分求值（Partial Evaluation, PE）** 路线：
- **控制（Control）**：一阶闭合代数数据类型——CPU 上的 `SchedTree (N, Rn)`（`Leaf | Split | Reduce | Pack | Stage | Alloc | Switch`）与 GPU 上的 `gpu.Tree (N, Rn)`（增加 `StageAsync | PackAsync | Pipeline` 与 `Bind` 模式）。
- **解释器（Interpreter）**：CPU 上的 `run_levels_at`（`tensor.mim:2855`），GPU 上的 `simt_run`（`gpu.mim:1580`）与 `aam_run`（`gpu.mim:2830`）。当树满足 `@(core.pe.is_closed node)` 时，PE 在编译期展开分派并擦除解释器状态元组，残余出纯循环与内存操作 IR。

**它做对了什么？（值得下一代架构继承的资产）**
1. **彻底消除了多步有状态 IR 改写的崩溃面**：如 `pe-am-thesis.zh-CN.md` 对比 MLIR/TVM 数十个上游 crash PR 所示，传统改写遍把“合法性不变量”隐含在多趟 pass 的前后顺序里；而在 AM 中，非法调度在入口即被 `sched_check` / `simt_check` / `aam_scope_check` 拦截，合法树经解释器单趟确定性展开，哪怕存在动态尾块或 0 长度归约（`tensor.mim:3188-3200` 专门生成运行时空归约保护分支），也不会产生悬空 SSA 值或越界读写。
2. **一阶闭合组（`LevelsGroup`，O2 Part 1）消除了高阶闭包依赖**：早期融合靠高阶函数 `Prod#Fill(closure)` 嵌套生产者，无法被静态分析器内省；最新 `LevelsGroup = [K, members: «K; LevelsMember»]`（`tensor.mim:2819`）与 `Prod#By j` 将融合组拉平为一阶成员数组，由 `run_levels_at` 与 `levels_fill_by`（`tensor.mim:3204`）互递归求值。

---

## 2. 四套分裂的融合机制：单根 `SchedTree` 如何被 DAG 逼出补丁

因为 `SchedTree (N, Rn)` 的根**只能绑定单个主算子（Single Consumer Root）**，面对真实计算图的 DAG 拓扑，`MimIR` 被迫演化出了 **4 套彼此异构的融合机制**：

| 机制 | 核心源码位置 | 作用方向与原理 | 只能处理什么？不能处理什么？ |
| :--- | :--- | :--- | :--- |
| **1. 拉取式盒物化**<br>(`Stage` + `Prod#By` + `aff_box`) | `tensor.mim:2130, 3098, 3204` | **Pull**：消费者在 `Stage slot` 处通过 `aff_box` 反算子盒 `(blo, bext, bcap)`，调用生产者填入局部缓冲 | 单消费者（或允许完全重算的多消费者）前驱；遇到多消费者重算昂贵时只能放弃 |
| **2. 词法兄弟盒共享**<br>(`Prod#Env j` + `LevelsStaged`) | `tensor.mim:2835, 3118, 3180`<br>`lower_to_mem.cpp:884` | **Lexical Sibling**：外层兄弟 `Stage` 将算好的盒写入 `State#env`；同消费者树内的内层兄弟通过 `levels_env_view` 减去原点原地读取 | 仅限**被同一个直接父消费者同时读取**且满足单位投影对齐的菱形（如 Softmax 的 `max` 与 `sum`） |
| **3. 尾声与完成块顺推**<br>(`epi` + `drain` / `levels_sink`) | `tensor.mim:3195, 3238`<br>`lower_to_mem.cpp:970` | **Push**：主缩并在最后一个归约块闭合时，趁输出块尚热，先跑逐点 `epi`，再通过 `levels_sink` 推给下游次级消费者 | 下游只能沿对齐坐标（$\mathrm{scale} \cdot i + \mathrm{offset}$）单块独立消费，不能跨块滑窗，也不支持复杂级联 |
| **4. 专用寄存器在线扫描**<br>(`aam_run`: `exec_feed/scan/leaf_reg`) | `gpu.mim:2972-3012`<br>`Attention.lean` | **Hardcoded Stateful**：在 `aam_run` 的 `State` 中硬编码 `held / mid / stat / sums` 寄存器槽跑 FlashAttention | 专属于 $Q K^\top \to \operatorname{OnlineSoftmax} \to P V$ 固定骨架，无法泛化到任意新状态组合子 |

**第一性原理诊断**：这四套机制之所以并存且互不通约，根本原因是**把控制流宿主选成了“单算子的迭代树”，而不是“多算子共驻的局部作用域区域（Scoped Region）”**。一旦融合深度 $\ge 3$（如 `lean-tam-r5-tree` 测试的 `65_Conv2d_AvgPool_Sigmoid_Sum`），缓冲别名与指数级重算便立刻暴露。

---

## 3. 关键实证反例深度复盘：为什么省了内存反而变慢？

### 反例 A：CPU `29_SwinMLP` 开启 `Prod#Env` 兄弟共享后退化 41%（$1510\text{ ms} \to 2138\text{ ms}$）

在 `handoff/2026-12-09/fusion-o2` 的基准测试中，`O2` 引入 `Prod#Env` 后 `61_LayerNorm` 等单核微基准如期省去了冗余计算，但在端到端 `29_SwinMLP` 上却慢了 $41\%$（关闭 `pe-sibling=0` 立即恢复 $1510\text{ ms}$）。对照 `lower_to_mem.cpp` 与 `tensor.mim` 源码可精确锁定双重根因：

1. **`LowerToMem::shares` 的引用计数抵扣触发了“跨外层循环的伪划算内联”**（`lower_to_mem.cpp:546-556`）：
   - 在没有 `pe-sibling` 时，前驱（如行级 `mean`）的 `uses == 2`，`fuse_shared` 判定不应重复计算归约，于是将其在消费者外**一次性物化为紧凑一维/二维缓冲**，后续读取命中连续缓存流。
   - 开启 `pe-sibling=1` 后，`shares()` 将兄弟间的共享引用手动 `--uses` 减为 `1`（第 553 行），从而把原本各自只需在 $(B, M)$ 上算一次的一对归约前驱，**双双拉进了下游主消费者的分块循环树内部**！若消费者外层存在不依赖该前驱的切分轴或面板循环，盒子管理与边界分支开销被成倍放大。
2. **`stage_after` 的单向传染强迫慢算子陪跑内层分块**（`lower_to_mem.cpp:1311-1317` & `tensor.mim:2539-2544`）：
   ```mim
   // tensor.mim:2539
   anx lam stage_after (N Rn: Nat) (cheap: [«Rn; Nat», Nat, Nat] → «N; Bool», after: «N; «N; Bool»») ...
   ```
   为了让读取 `Env` 的槽位 `i` 词法上严格位于产出盒子的槽位 `j` 的 `Stage` **内部**，`stage_after` 强制规定：**只要 `j` 在某层循环被判定为 `cheap`（适合在循环内按小块 Stage），`i` 就被无条件强制标记为 `cheap = tt` 下沉到同一层循环内每步重跑**——哪怕 `stage_cheap` 原本算出 `i` 在该层存在严重重叠重算（`extra * work#i > whole`）或破坏了 L1D 工作集！

> **教训**：**“消除一次全局缓冲分配”绝不等价于性能提升**。不建模消费者外层循环重数与 L1D 活跃工作集的拓扑贪心融合，极易造成负收益。

---

### 反例 B：GPU Prologue 融合的 $+60\%$ vs $-22\%$ 两极分化（`pe-tuning.zh-CN.md` 规律 G8）

将矩阵 $A \in \mathbb{R}^{M \times K}$ 的逐点/轻量前驱融合进 GPU GEMM CTA 的 $K$-loop Prologue 时：
- 因为 GPU Grid 按 $(M / B_M) \times (N / B_N)$ 展开，同一行块 $B_M$ 被 $G_N = \lceil N / B_N \rceil$ 个不同 CTA 独立加载计算，**前驱 FLOPs 与非合并访存被硬生生放大了** $G_N$ **倍**，且每个 $K$-step 增加了同步与寄存器活跃期。
- H200 实测数据：当 $M$ 大、$N$ 小时（$G_N$ 小，省去大张量 HBM 落盘占主导）加速 $+60\%$；当 $M$ 小、$N$ 大时（$G_N$ 极大，冗余重算与同步占主导）直接慢了 $22\%$。

---

## 4. 对 `Chain + ScopeSpace` 与静态检查器的盲区审计

结合 `briefs/cpu-checker-gaps.txt` 与 `briefs/gpu-planner-device-constants.txt`，当前 AM 的硬件与合法性模型存在 **三大结构性缺口**：

### 缺口 1：容量与寄存器压力在检查器中形同虚设
- **CPU 侧（`C2`）**：`space_cpu`（`tensor.mim:2596`）定义为 `(0, 0, levels_unbounded)`，`sched_check` 中的 `r-budget` 恒为真！CPU 的 L1D（$32\text{--}48\text{ KB}$）、L2 容量以及 AVX-512 的 $32$ 个 ZMM 向量寄存器上限在抽象机层完全不可见，只能散落在 `cpu_tree` 的启发式经验常数里。
- **GPU 侧（`P2, P4, P5`）**：
  - `chain_space` 对 `Space#Regs` 的预算设为“不计数”；
  - `gpu_plan` 硬编码了 `smem_max = 163840`、$256$ 线程上限等拍脑袋常数，与 `gpu.mim:1143` 的 `device()` 脱节；
  - **Occupancy 断崖盲区**：在 `handoff/2026-12-09/gemm-a100` 实测中，A100 内核因每线程寄存器从 $128$ 涨到 $162$，活跃驻留从 $2\text{ CTAs/SM}$ 跌至 $1\text{ CTA/SM}$，直接卡在约 $75\%$ cuBLAS 吞吐。而规划器完全没有计算 **Consumer 累加器 + 流水预取 + 融合算子** 的总寄存器需求对 $\mathrm{CTAs/SM}$ 的阶跃影响！

### 缺口 2：Consumer 内部共存状态（Co-Live State）未被抽象化
翻开 `gpu.mim` 的两个解释器，可以清楚看到 Consumer 内部极其拥挤的真实活跃状态：
1. 在 `simt_run` 的流水线模式（`gpu.mim:1895-1915` `stepped`）中，下一拍预取的 `vals: «trips; «4; T»»` 在整个计算步 `k` 期间**常驻寄存器**，直到 `k` 返回后才 `commit` 进另一半 Shared Buffer；
2. 在 `aam_run`（`gpu.mim:2892-2895`）中，`State` 一次性写死了 `acc: Acc`、`held: Held`、`mid: Mid`、`stat: Pair`、`sums: Pair` 五组寄存器状态，并在第 2847 行手写了当 `NT > 256` 且非 `Ws` 时截断 `reg_budget` 的补丁。
这说明：**硬件资源占用根本不是某一个 `Stage` 孤立的局部属性，而是整条活跃路径上所有共存缓冲与寄存器分片的总和**。

### 缺口 3：词法兄弟共享缺少静态自证（`C6 / C7`）与通用 PE 的工程瓶颈
- `sched_check` 对 `Prod#Env j` 既不检查生产者槽位是否已在词法外层完成 `Stage`，也不检查外层 `Stage` 的 `(blo, bext)` 是否真正覆盖内层读端所需的坐标盒——安全性完全押注在 C++ `LowerToMem::share_sibling` 的前置构造逻辑上，破坏了“检查器独立自证（Self-Certifying Tree）”的设计初衷。
- 此外，如 `lean-mimir-gpu-design.zh-CN.md` 所总结：用通用部分求值（PE）去展开包含 Hopper TMA 描述符、`mbarrier` 奇偶翻转、混合地址空间代理（`async.shared::cta` vs `generic`）的大型 GPU 内核时，不仅单核编译时间高达 **12 秒以上**，而且极易因一个动态值未能静态折叠（Binding-time 退化）导致寄存器数组落入 Local Memory（`STACK > 0`）。

---

## 5. 审计小结：从 MimIR AM 走向下一代模型需要跨越哪三步？

1. **保留**：一阶可验证计划（Self-checkable Plan）与值语义/存储语义分层的核心思想；
2. **升级表示**：用**多算子共驻的 Scoped Region DAG** 取代单消费者根的 `SchedTree`，把分裂的 `Stage / Env / Sink / Hardcoded-Attn` 收拢为统一的区域内局部 Buffer 拓扑；
3. **补齐物理层与降级路线**：引入**感知 Consumer 剩余资源的统一硬件状态转移函数**，并用确定性的**结构化类型降级（Structured Lowering）**替代昂贵脆弱的底层通用 PE。
