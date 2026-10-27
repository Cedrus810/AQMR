# QM Hessian：从 FP64 稠密计算到低秩、FP32-first GPU 振动求解

> **对话整理与技术设计备忘录**  
> 整理日期：2026-10-11  
> 主题：QM Hessian、振动频率、FP32/FP64、ODLR/HODLR/HSS、结构化谱算法、GPU 实现  
> **定位**：记录本次讨论形成的观点、纠正、已有方法和待验证的技术路线；不是已实现或已完成 benchmark 的方案。

## 0. 一页结论

**核心问题并不是“把现有 FP64 `eigh` 改成 FP32”。** 真正有潜力的方向是：

1. 重新审视 **Hessian 如何构造**：传统数值 Hessian 每个核坐标方向做力/梯度差分；解析 Hessian 又需要相应的电子结构导数与 CPHF/CPKS 响应。
2. 利用 **整体通常满秩、远距离非对角块可低秩（ODLR）** 的结构，避免无差别构造一个完整的稠密矩阵。
3. 使用 **HODLR/HSS/\(\mathcal H\)-matrix** 等结构化表示，必要时通过梯度方向探测或 matrix-free Hessian-vector products（HVP）构造近似 Hessian。
4. 根据实际输出需求选择 **局部模式迭代求解、随机谱估计或结构化分治特征值求解**；不应对所有问题无条件调用稠密全谱 `eigh`。
5. 让整个系统 **FP32-first、FP64-on-demand**：高吞吐模块优先适配消费级 GPU，低频/虚频/近简并及不可信模式再高精度验证或精化。

候选计算路线：

```text
QM gradient / directional second-derivative oracle
                   │
                   ▼
  Atom-wise spatial partition + ODLR probing
                   │
                   ▼
  Hierarchical Hessian (HODLR / HSS / H²)
                   │
                   ▼
   Mass weighting + rigid-mode handling
                   │
                   ▼
  GPU FP32-first structured spectral solver
                   │
                   ▼
  Adaptive error checking / selective FP64
                   │
                   ▼
 Frequencies / selected normal modes / DOS
```

**最关键的待验证假设**：给定实际 QM 方法、不同分子拓扑和允许的频率误差，远程块的有效秩是否能保持足够低；同时，FP32 梯度探测是否有足够的信噪比。这两个问题决定算法能否获得实质性收益。

---

## 1. 讨论是怎样推进的：主张、纠正与最终共识

### 1.1 最初质疑：Hessian 算频率为什么普遍很慢？FP64 是物理必要吗？

出发点：二阶导数和振动频率计算应该具有可利用的数学结构，也很适合 GPU；传统实现过度依赖 FP64、完整矩阵和通用求解器。

需要区分的事实：

- **物理上没有“Hessian 必须使用 FP64”的普适定理**；精度需求取决于求导路径、条件数、分子与目标物理量。
- **FP32 也并非无条件足够**：低频软模、过渡态负曲率、近零刚体模态和响应方程病态会放大误差。
- 最后的密集矩阵对角化并不总是主要耗时；在 QM 中，Hessian 的构造（积分导数、电子响应或重复梯度计算）往往更昂贵。

### 1.2 MACE 纠正：自动微分得到的二阶导数不等于真实二阶曲率

对话中曾引用 MACE 的 FP32 自动微分 Hessian，随后指出一个重要缺陷：**典型 ML 势能以能量和力训练，不一定有显式 Hessian 监督**。

如果

\[
\widehat E(x)=E(x)+\epsilon\sin(kx),
\]

那么

\[
\delta E\sim\epsilon,\qquad
\delta F\sim\epsilon k,\qquad
\delta H\sim\epsilon k^2.
\]

即使能量/力误差很小，也可能有很大的曲率误差。AD 精确求得的是**模型自身**的二阶导数，不自动保证该二阶导数与 QM 参考一致。

关于“FP32 把噪声吃掉了”的判断：

- 这是一个**值得检验的假说**，不能仅凭 FP32 与 FP64 的一致性或不一致性就确认为真实去噪。
- 在**有限差分**中，舍入可能掩盖较小的力变化；但也会掩盖真实弱曲率。
- 在**自动微分**中，舍入对计算图导数的影响不同于直接对函数值作差，不能简单认为 FP32 自动构成低通滤波器。

因此，MACE 论文可支持“AD 往往比有限差分具有更好的数值表现”，但**不能作为 QM Hessian 全面 FP32 化的直接证明**。

### 1.3 从“优化传统解析 Hessian”转向“改变矩阵表示”

传统思路侧重：优化 CPHF/CPKS、积分内核、J/K 构建、数据传输。

用户进一步提出：**整个 Hessian 有可压缩的低秩结构**。经过修正，精确表述是：

> 核坐标 Hessian 通常不是**全局低秩**矩阵，而是具有**非对角块低秩（off-diagonal low rank, ODLR）** 的潜在结构。

这使算法问题变成两个相互关联但独立的部分：

- **A：低代价构造/压缩 Hessian**；
- **B：直接在结构化表示上获得振动谱**。

GPU4PySCF 并非“没有优化”：它持续优化解析 Hessian、VV10、density fitting 和内存等实现；批评的重点应该是**传统计算范式与以 FP32 吞吐为优势的 GPU 之间，仍可能存在结构性不匹配**，而不是否定这些工程工作。

---

## 2. 基本数学对象与误差

### 2.1 Hessian 和质量加权动力学矩阵

设有 \(N\) 个原子，\(n=3N\)，坐标为 \(R\)：

\[
H_{ij}=\frac{\partial^2 E}{\partial R_i\partial R_j},\qquad
H\in\mathbb R^{n\times n}.
\]

质量加权后：

\[
D=M^{-1/2}HM^{-1/2},\qquad Dq_i=\lambda_i q_i,
\]

对于正特征值、并采用一致的单位换算：

\[
\widetilde\nu_i=\frac{\sqrt{\lambda_i}}{2\pi c}.
\]

分子平衡几何处，非线性分子有 6 个平移/转动零模，线性分子有 5 个。虚频对应负特征值（通常将其记为负波数或虚数频率）。在非驻点几何处，转动方向未必是精确的 Hessian 零模。

### 2.2 为什么频率误差不是均匀的？

正特征值受到小扰动时：

\[
\frac{\delta\widetilde\nu_i}{\widetilde\nu_i}
\approx\frac12\frac{\delta\lambda_i}{\lambda_i}.
\]

Weyl 定理给出（对称矩阵）：

\[
|\widetilde\lambda_i-\lambda_i|\le\|\widetilde D-D\|_2.
\]

因而：

- 高频模态允许更大的**绝对**特征值误差，仍可能保持较小的相对频率误差；
- 软模/近零模对绝对误差极为敏感；
- 想正确判定过渡态虚频的个数，需要保证临近零的特征值**符号**可信；
- 近简并模态的单个本征矢并不稳定，应考察**本征子空间**。

### 2.3 传统数值 Hessian 的舍入问题

以能量梯度 \(g=\nabla E\) 为例，中心差分为：

\[
Hv\approx \frac{g(R+hv)-g(R-hv)}{2h}.
\]

典型的误差平衡是

\[
\epsilon_{Hv}\sim O(h^2)+O(\epsilon_g/h),
\]

这里 \(\epsilon_g\) 表示梯度的**绝对**误差尺度；实际系数依赖坐标标度、位移方向、SCF 阈值与计算方法。

**关键后果**：低秩重建即便减少了梯度调用数量，也不能恢复已在 FP32 梯度差分中因抵消而丢失的真实信息。方向位移长度、SCF 容差和差分精度必须一起设计。

---

## 3. 传统 QM Hessian 为什么昂贵？

### 3.1 数值 Hessian

针对 \(n=3N\) 个坐标方向，用中心差分需要 \(2n=6N\) 次梯度评价（不计共享参考和对称性优化）。每次梯度本身可能包含收敛的电子结构计算。

### 3.2 解析 Hessian

对 HF/DFT，除了显式二阶积分和核项，还需要考虑轨道/密度随核扰动的响应。简化表示为

\[
AX^{(a)}=B^{(a)},\qquad a=1,\ldots,3N.
\]

其中 \(A\) 是 CPHF/CPKS 线性响应算子，\(a\) 标记核位移右端项。实际实现可批量处理多个右端项，不应误解为必然执行 \(3N\) 个完全独立的 SCF。

主要成本可能来自：

- 一、二阶积分导数与张量收缩；
- DFT 数值积分及 XC kernel（视泛函而定）；
- Coulomb / exact exchange 响应与迭代求解；
- 数据布局、内存容量、kernel 启动和 Host↔Device 通信。

**应先 profile，不应先假定最后的 `eigh` 最昂贵。**

---

## 4. 数学路线 I：利用 ODLR 构造结构化 Hessian

### 4.1 全局满秩与非对角块低秩不矛盾

将原子按空间相近性分组：

\[
H=\begin{bmatrix}A&B\\B^T&C\end{bmatrix},\qquad
B\approx UV^T,
\]

其中 \(U\in\mathbb R^{n_1\times r}\)、\(V\in\mathbb R^{n_2\times r}\)，并希望
\(r\ll\min(n_1,n_2)\)。

- **近程块**保留高秩、甚至稠密表示；
- **远程块**以低秩因子表示；
- 递归分区形成分层矩阵；
- 不能简单把远程耦合置零。

这种结构适合聚合物、链状分子和具有空间局域性的体系；三维紧凑分子需要空间分区和自适应秩，强离域/金属/小带隙问题尤其需要验证。

### 4.2 可选矩阵格式

| 格式 | 核心思路 | 典型优势与限制 |
|---|---|---|
| HODLR | 递归分区，每层非对角块低秩 | 实现相对直接；若秩有界，存储/MatVec 常见约 \(O(rn\log n)\) |
| HSS | 嵌套的层次半可分基 | 在结构与秩条件满足时，有机会实现接近 \(O(rn)\) 的运算；实现更复杂 |
| \(\mathcal H\)-matrix | 几何可容许性控制的块树 | 对不规则三维几何更灵活 |
| \(\mathcal H^2\)-matrix | 分层块与嵌套基结合 | 更强压缩潜力，但构造及 GPU 调度更困难 |

以上复杂度是**有界数值秩和合适树结构下的代表性量级**，并非对任意 QM Hessian 的保证。

### 4.3 用矩阵-向量查询代替逐列计算

采用 \(k\) 个位移探针：

\[
\Omega=[v_1,\ldots,v_k],\qquad Y=H\Omega.
\]

每个 \(Hv_j\) 可由梯度方向差分或可用的解析 HVP 得到。然后利用随机采样、分层 peeling/压缩，恢复结构化矩阵。

其中有限差分方法的代价是每个方向通常两次梯度评价；对于给定误差和满足 ODLR 结构的体系，所需探针数有可能**不随原子数线性增长**。

**相关已有工作：O1NumHess（2025）**

- 利用核 Hessian 的 ODLR 性质，将半数值 Hessian 所需的梯度调用次数从 \(O(N)\) 降至 \(O(1)\)（渐近分析针对的是**梯度调用次数**）；
- 论文报告大体系通常约百次梯度调用，并检验了振动频率及热力学量；
- 这**不意味着总计算时间为 \(O(1)\)**：一次 QM 梯度的成本仍随体系和基组增长；
- 方法也不直接等于“已有稳定的 FP32 GPU Hessian 求解器”。

---

## 5. 数学路线 II：在结构化矩阵上直接解振动谱

### 5.1 别把“要全部频率”与“要全部本征矢”混为一谈

| 输出目标 | 算法候选 | 需要注意 |
|---|---|---|
| 低频/少数虚频 | block Lanczos、LOBPCG、预条件 Krylov | 需要 Hessian MatVec，可避免完整矩阵 |
| 某个频率窗口 | 谱切片、shift-invert | 依赖高效稳定的线性系统求解 |
| 振动态密度 DOS | stochastic Lanczos、Chebyshev 谱估计 | 近似统计谱，不恢复全部模态 |
| ZPE、谱函数迹 | 随机 trace / 多项式与有理逼近 | 需处理零模和负特征值，并控制函数近似误差 |
| 全部频率（仅特征值） | HSS 结构化分治、低秩 secular updates | 若结构与精度条件成立，可避免通用 \(O(n^3)\) 求解 |
| 全部频率与所有显式本征矢 | 结构化本征分解并选择性展开 | 显式存储 \(n\times n\) 个本征矢仍然需要 \(O(n^2)\) 空间 |

### 5.2 Divide-and-Conquer + 低秩 secular equation

对分层矩阵的一个节点：

\[
H=\begin{bmatrix} A&UV^T\\VU^T&C\end{bmatrix}.
\]

先分解两个对角子块，在其局部本征基中，可把合并步骤化为：

\[
\widetilde H=\Lambda+WSW^T,
\qquad S=\begin{bmatrix}0&I_r\\I_r&0\end{bmatrix},
\]

其中 \(\Lambda\) 为对角矩阵，\(W\) 的列数不超过 \(2r\)。

利用行列式引理，避开极点时的世俗方程为：

\[
\boxed{\det\!\left[I_{2r}-S W^T(\lambda I-\Lambda)^{-1}W\right]=0}.
\]

不能理解为整个 \(n\) 阶特征值问题只剩 \(2r\) 个特征值：**仍然有 \(n\) 个特征值要找**，但在求解过程中可利用低秩更新，减少计算与存储。

注意实现上需要专门处理：

- 特征值聚集、近重复与 deflation；
- secular function 的极点及舍入消去；
- 层间误差积累、低秩更新的秩增长；
- 高精度残差及本征矢正交性。

**SuperDC（Ou & Xia）** 是具有代表性的 HSS 结构化分治本征分解工作：在特定有界离对角秩条件下，能够获得接近线性的复杂度，并对稳定性问题作了专门设计。其公开研究实现以 MATLAB 为主，**不是现成的 FP32 CUDA 量化振动引擎**。

### 5.3 质量加权是否破坏低秩？

令 \(D_M=M^{-1/2}\) 为正对角矩阵，则：

\[
H_{IJ}\approx U_{IJ}V_{IJ}^T
\quad\Longrightarrow\quad
(D_M H D_M)_{IJ}\approx(D_{M,I}U_{IJ})(D_{M,J}V_{IJ})^T.
\]

因此**精确的对角缩放不会增加某个低秩块的代数秩**。不过其数值条件和按容差定义的有效秩可能改变，需要根据质量加权后的矩阵重新衡量误差。

---

## 6. 计算机路线：面向消费级 GPU 的 FP32-first 实现

### 6.1 设计原则

与“先写一个通用 FP64 稠密 Hessian 再 GPU 加速”相反：

1. **先确定数据结构**：原子空间分组与层次块树，近程块独立保留。
2. **尽量 GPU 驻留**：远程块用 \(U,V\) 因子，批量矩阵乘；减少 PCIe 传输。
3. **减少非批量小 kernel**：多个尺寸相同/相近的块合桶后执行 batched GEMM。
4. **主流程 FP32，逐项数值验证**：在可行处用 FP32 构造与运算，必要时局部使用 FP64 或其他补偿算法。
5. **不预设 Tensor Core / TF32 自动准确**：其舍入形式需要独立验证；必要时采用误差补偿或更高精度累加。
6. **分治求根要批量化**：大量彼此依赖的小型 secular 方程是 GPU 上值得正视的工程难点。

### 6.2 数据与操作建议

| 部件 | 推荐起点 | 潜在风险 |
|---|---|---|
| 局部 Hessian 块 | FP32 dense / batched kernels | 局部强耦合与小曲率相减 |
| 远程块 | FP32 \(U,V\) 因子，按层打包 | 对称性丢失、秩增长、块尺度不同 |
| MatVec / MatMat | \(U(V^Tx)\)，批量 GEMM | 大小不均导致 GPU 利用率不足 |
| 低秩压缩 | 随机探针、自适应截断 | 测量到的是有限精度查询值 |
| 结构化求谱 | 分治合并 + batched secular solver | 密集特征值聚集、求根稳定性 |
| 最终校验 | 选择性高精度残差/HVP | 如果原始高精度算子本身不可得，不能作强保证 |

### 6.3 误差控制必须检验原始算子

假设近似质量加权 Hessian 为 \(\widetilde D\)，得到近似本征对 \((\widetilde\lambda_i,q_i)\)。仅检查

\[
\|\widetilde Dq_i-\widetilde\lambda_iq_i\|
\]

只能保证求解了**近似矩阵**，不能证明接近原始 QM Hessian。

如有更可信的高精度定向响应或 HVP，需进一步检查：

\[
r_i=Dq_i-\widetilde\lambda_iq_i,
\qquad\|r_i\|.
\]

对于对称 \(D\)，残差范数可给出到某个真实特征值的距离界；**要保证指定模式的归属及本征矢，还需要间隔或子空间信息**。同时用随机验证方向 \(v\) 检查

\[
\epsilon(v)=\frac{\|Dv-\widetilde Dv\|}
{\max(\|Dv\|,\epsilon_0)}.
\]

再单独评估：

- 对称性 \(\|H-H^T\|\)；
- 在驻点的平移/转动零模；
- 负特征值数目与最小正特征值；
- 频率的绝对和相对误差（cm\(^{-1}\)）；
- 模态重叠或简并子空间主夹角；
- ZPE、振动热容等下游量误差。

---

## 7. 可执行研究路线：先验证结构，再优化 GPU

**阶段 A：从可靠的已知 Hessian 出发验证低秩假设。**

- 数据：链状烷烃、共轭链、三维紧凑分子、弱结合复合物、过渡金属/小带隙困难体系；覆盖不同规模。
- 按几何构造块树，对不同容差测量远程块的奇异值衰减、有效秩 \(r(N,\varepsilon)\)。
- 用 HODLR/HSS 重构并比较所有频率、最低若干频率、虚频数目和质量加权本征空间。
- **Go/No-Go**：在目标误差下，秩增长与压缩率是否使结构化算法真正优于直接稠密处理？

**阶段 B：纯数学/计算机层面的结构化求谱 benchmark。**

- 输入同一个已经构造好的 Hessian，与 FP64 dense `eigh` 对照。
- 比较 CPU/GPU、FP32/FP64、矩阵规模、rank、树深度、耗时与峰值显存。
- 首先实现选定谱/低频求解，再考虑完整谱的 HSS 分治；不要假定全谱算法自然比高度优化的小规模 `eigh` 快。

**阶段 C：接入 QM 梯度/方向二阶响应。**

- 以 O1NumHess 或等价的 ODLR probing 作为基线。
- 比较双侧坐标差分、方向探测与（可用时）解析 HVP。
- 扫描步长、SCF/梯度阈值、FP32/FP64 精度，检查差分信噪比。
- 统计的不只是梯度**次数**，还应包括梯度总耗时、GPU 内存、重构耗时与最终频率误差。

**阶段 D：精度与性能联合自适应。**

- 按块误差决定秩；按谱残差决定是否精化；
- 对近零频率、虚频和近简并子空间启用更高精度；
- 如果局部计算或原始梯度无法通过误差检查，则重新探测，而不是仅对近似矩阵重复 `eigh`。

### 7.1 必须回答的 benchmark 问题

| 指标 | 为什么重要 |
|---|---|
| \(r(N,\varepsilon)\) | 控制分层存储、MatVec 和分治收益 |
| 梯度调用数 × 单次成本 | 避免把“\(O(1)\) 梯度调用”误称为“\(O(1)\) 运行时间” |
| 精度 vs 频率区间 | 低频与虚频远比高频敏感 |
| 构造 vs 求谱耗时占比 | 识别真正瓶颈，避免错优化 |
| FP32 vs FP64 vs 混合精度 | 证明性能收益没有牺牲目标物理量 |
| GPU 峰值显存、kernel 启动、吞吐 | 避免理论 FLOPs 下降但实际运行更慢 |
| 全谱仅特征值 vs 全模态本征矢 | 输出规模不同，最优算法也不同 |

---

## 8. 已知结果、可验证假设与应避免的过度断言

### 已有依据

- 分子 Hessian 在适当空间分组下可呈现 ODLR，O1NumHess 已实证减少构造所需的梯度调用次数。
- HSS/HODLR 结构化矩阵拥有成熟的数学算法，SuperDC 表明某些结构化 Hermitian 矩阵可以近线性复杂度求谱。
- 自动微分在 ML 势能的**模型内 Hessian 计算**上可以改善有限差分误差；这与真实 QM 曲率精度是两件事。
- 混合精度已在其他电子结构计算工作中展示可行性；但不能直接推出所有 QM Hessian 都可放心使用 FP32。

### 目前仍需验证

- 常见分子 QM Hessian 的低秩参数是否在目标精度下真正接近常数；
- 低秩因子与结构化谱求解能否在目标 GPU 上打败成熟 dense 内核；
- FP32 梯度差分能否保留低频所需的微小信号；
- 有无可靠的自适应误差估计，可以尽量减少 FP64 回退。

### 明确不应宣称

- “Hessian 整体低秩”——**通常不对**，更准确的是远程非对角块可低秩。
- “FP32 会自动去掉训练噪声”——**没有一般保证**。
- “O1NumHess 总复杂度为 \(O(1)\)”——**不是**；主要指所需的梯度调用次数。
- “结构化分治等于求一个 \(2r\) 阶矩阵就拿到全部频率”——**不是**。
- “解析 AD 必定不需要电子响应”——**不对**，对自洽 QM 的求导仍要处理轨道/密度响应（显式或隐式）。
- “没人优化 QM Hessian”——**不对**，但仍可能存在针对 GPU/结构化表示的算法改进空间。

---

## 9. 参考文献与代码（已核对链接）

### 分子 Hessian 的 ODLR 结构

1. **Wang, B.; Luo, S.; Wang, Z.; Liu, W.** *O1NumHess: A Fast and Accurate Seminumerical Hessian Algorithm Using Only O(1) Gradients.* **J. Chem. Theory Comput.** 2025, 21, 10893–10909.  
   DOI: <https://doi.org/10.1021/acs.jctc.5c01354>  
   预印本：<https://arxiv.org/abs/2508.07544>  
   代码：<https://github.com/ilcpm/O1NumHess>  
   QM 集成辅助：<https://github.com/ilcpm/O1NumHess_QC>

2. **Wang, Z.** *The off-diagonal low rank property: new opportunities for low-scaling computational chemistry methods.* arXiv, 2026.  
   <https://arxiv.org/abs/2608.26824>

### 结构化特征值求解

3. **Ou, X.; Xia, J.** *SuperDC: Superfast Divide-And-Conquer Eigenvalue Decomposition With Improved Stability for Rank-Structured Matrices.* **SIAM J. Sci. Comput.** 2022.  
   DOI: <https://doi.org/10.1137/21M1438633>  
   预印本：<https://arxiv.org/abs/2108.04209>  
   代码（MATLAB）：<https://github.com/fastsolvers/SuperDC>

### Hessian 数值精度及 GPU/混合精度的参考

4. **Gönnheimer, N.; Reuter, K.; Margraf, J. T.** *Beyond Numerical Hessians: Higher-Order Derivatives for Machine Learning Interatomic Potentials via Automatic Differentiation.* **J. Chem. Theory Comput.** 2025.  
   DOI: <https://doi.org/10.1021/acs.jctc.4c01790>  
   **使用边界**：该工作针对 MACE 势能模型的导数计算；不可将其直接解读为 QM Hessian 的物理精度或全面 FP32 可行性证明。

5. **Steinbach, P.; Bannwarth, C.** *Acceleration of Semiempirical Electronic Structure Theory Calculations on Consumer-Grade GPUs Using Mixed-Precision Density Matrix Purification.* **J. Chem. Theory Comput.** 2025.  
   DOI: <https://doi.org/10.1021/acs.jctc.5c00262>  
   **使用边界**：提供消费级 GPU 混合精度电子结构算法的参照，不是 Hessian 结构化求解的直接实证。

6. **GPU4PySCF** 代码和变更日志：  
   <https://github.com/pyscf/gpu4pyscf>  
   <https://github.com/pyscf/gpu4pyscf/blob/master/CHANGELOG>  
   其中 2026-07-23 v1.8.0 列有密度拟合 Hessian、VV10 Hessian、积分导数及内存相关改进。本文对其算法路线的讨论不意味着其完全没有 Hessian 优化。

---

## 10. 最终研究命题

> **能否利用分子核 Hessian 的离对角低秩结构，通过有限数量的 QM 方向响应，在消费级 GPU 上以 FP32 为主构造层次 Hessian，并使用结构化谱算法或部分谱算法直接求得满足频率误差要求的振动信息？**

可以将其拆为三个互相解耦、可独立发表/实现/benchmark 的问题：

1. **低秩结构是否可预测、可压缩、可认证？**——数学与量化交叉。
2. **结构化谱求解是否真的适合 GPU FP32？**——数值线性代数与 GPU 工程。
3. **有限精度的 QM 梯度/响应如何可靠地向频率误差传播？**——数值分析与电子结构。

**优先级建议**：先完成“高精度已知 Hessian → 分层压缩 → 频率误差/性能”的闭环，明确数值秩与可实现收益；再投入 FP32 QM oracle 和 GPU 分治求根内核的复杂实现。
