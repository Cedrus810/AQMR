# 带电体系 Hessian 标签的 fp32hess 恢复路线(设计稿 v0.1)

日期:2026-11-11。状态:**设计提案**。所有成本数字除注明实测外均为推算;没有任何新计算被执行,没有任何环境改动,git 未动。

分工(用户 2026-11-11 原话):"AQMR/fp32hess 恢复 Hessian, 你负责 fp32 hessian 的 路线"。即:ORCA NumFreq 现有管线(wave1,另一窗口)不在本稿范围;本稿只设计 fp32hess 恢复路线。

需求(用户原话):带电体系,"我要大概打几百到几千个标签。。。。 的 hessian";量级定为 **千级(1k–5k 构型)**(用户 2026-11-11 选择)。

本稿是 [CC_MACE_BRIDGE_PLAN_2026-10-30.md](CC_MACE_BRIDGE_PLAN_2026-10-30.md) P1/P2 在带电线上的具体化 + 生产化;该方案的"少方向恢复只有在 P2 达到同精度且总成本有收益时,才进入批量标签供应"原则原样适用,并升级为本路线的**总闸门**。

## 1. 需求与范围

| 项 | 内容 |
|---|---|
| 目标 | 为 CC-MACE 带电/多电子态线(Q=±1、自由基、中性,固定 M)生产 ωB97M-V/def2-TZVPD 级 Hessian 训练标签,1k–5k 构型 |
| 参考级别 | 与 wave1/OMol 口径一致:ωB97M-V/def2-TZVPD;ORCA 侧协议 = DEFGRID2、TightSCF(与 `experiments/2026-11-08_charged_labels`、`2026-11-10_multistate_labels` 相同) |
| 输入契约 | r2SCAN-3c Opt/OptTS+Freq 驻点、σ=0.04 Å 高斯位移、IRC 帧 —— 几何与构型清单沿用 wave1 §3 协议,由 CC-MACE 侧提供;本路线不设计化学采样 |
| 产出 | 每构型:恢复的未质量加权 Cartesian H + 原始探针 (v,y) + 质量/provenance 记录(无 torch,npz+manifest) |
| 不在本稿 | wave1/NumFreq 管线的改动、中性 HORM 线、模型架构、化学清单拍板、CC-MACE 消费端代码(F3 只定接口) |

## 2. 路线定义

```text
驻点/位移构型(R, Q, M)
  → 方向集:着色探针(fp32hess CPR)+ holdout 随机方向 [+ 刚体方向,见 §4.3]
  → 探针 y(v) = [g(R+h·v) − g(R−h·v)] / (2h),双侧差分,解析梯度
  → fp32hess.recover:局域(r_c 内原子对)+ 低秩修正;可选 H_base 残差恢复
  → 质量门:holdout 残差 / 拟合残差 / 不对称度 / 平移残差 / SCF 与电子态记录
  → 标签导出(npz + manifest,桥接方案 §4 合同 + Q/M 字段)
```

三件套产出(同一组探针,无额外成本):
1. **恢复 H**(用户选定的标签形态)——可供方向选择(λ₁ 模态)、评价、tail 加权;
2. **raw (v,y) 探针**——C 配方训练本就只吃 HVP,(v,y) 是恢复的输入,顺手导出即训练就绪,且不含恢复误差;
3. **诊断记录**——每构型的质量状态,进 manifest。

## 3. 已核实的起点

| 证据 | 内容与边界 |
|---|---|
| `FP32_Hessian/src/fp32hess/recover.py`(123 行) | `coloring_probes`(距离-2 着色)、`LocalPattern`+LSQR 局域拟合、`lowrank_correction`、`recover(..., H_base=)` 残差恢复。单位:bohr、Eh/bohr²。已审代码,未经带电体系运行。 |
| AQMR 接线 | `directions.coloring_directions`、`recovery.FP32HessRecovery`、`response.ResponseDriver`(双侧/单侧/double4 + JSONL 逐调用日志 + g0 共享)、`backends.PySCFBackend`(RKS/UKS、dm 缓存、grid_response 施加)。 |
| stageC1 L0/L1(C8H18,HF/STO-3G 与 B3LYP/def2-SVP,PySCF) | 双侧 h=0.005 可用(fd2 全笛卡尔 vs 解析 H:MAD 0.021/0.30 cm⁻¹);**单侧 h=0.005 不行**(MAD 1.5/1.26,max 9.3/13.3,出现伪负模态);warm-start SCF 偏置必须冷启动或紧判据压制;PySCF 解析梯度与解析 H 有 grid-response 不一致地板(~3.5e-5 Eh/bohr²,相对 ~1e-4),`grid_response=True` 使 FD H 对称但偏离解析 H。 |
| octane 三 run(2026-10-19/20,B3LYP-D3BJ/def2-SVP) | 着色恢复端到端跑通:BASE(着色+fp32hess 恢复,p_fast)110 次梯度、holdout max 1.63e-3、72 模式 0 负频;REF(全笛卡尔 p_ref)164 次、holdout 5.4e-6。**两谱对比(freq_comparison)未做**——恢复谱 vs 参考谱的精度是本路线当前最大的未验收项。 |
| wave1 实测费率(ORCA 6.1.1,<login-node>/183) | EnGrad 约 50 s(原子数口径未注明);NumFreq:8 原子约 140 s、14 原子 995–1329 s、19 原子约 1690 s。 |
| PySCF 源码(pyscf-env 2.14,只读检查) | `grad/rks.py`、`hessian/rks.py` 含 wb97m/VV10(NLC)代码路径,含 grid_response;UKS 侧文件存在。**梯度可用性待冒烟**【未核实】。 |

## 4. 关键设计决定

### 4.1 探针源与协议身份(本路线最大的分叉)

恢复吃的是**梯度探针**,探针源决定标签的协议身份(桥接方案 §3.1 纪律):

| 选项 | 协议身份 | 成本与工程 | 风险 |
|---|---|---|---|
| A. ORCA EnGrad 探针 | 与既有 gold 标签**同协议**(程序/泛函/基组/网格/SCF 全同),恢复 H 可标 "ωB97M-V/def2-TZVPD (ORCA, recovered)" | 需新写 OrcaEnGradBackend(写输入、跑、解析 EnGrad);受 ORCA 队列;独立 EnGrad 费率(~50 s)远高于 NumFreq 内部隐含费率(12–16 s/次,见 §5) | 费率劣势,见 §5 |
| B. PySCF ωB97M-V 探针 | **新协议**(PySCF 网格/判据 ≠ ORCA DEFGRID2/TightSCF),须按 §3.1 立具名协议 + 配对验收后才能与 gold 标签同池 | 后端已有(dm 缓存 warm start 是现成能力);grad wb97m/vv10 待冒烟;不占 ORCA 队列 | 同级性验收不过则只能另档 |

**推荐:双轨起步**——F0 同时冒烟;配对差 ≤ 标签噪声则主产用 B(吞吐与队列优势),否则用 A。最终由用户拍板。

### 4.2 步长与 SCF 协议(候选,由 F0 冻结)

- 双侧差分,h = 0.005 bohr 起步(C1 证据);F0 在带电小体系上扫 h ∈ {0.0025, 0.005, 0.01} × conv_tol ∈ {1e-10, 1e-12} × 冷/暖启动,以 1–2 个有解析 H 参考的构型定案。
- SCF:默认冷启动或"受控 warm"(C1 的 warm-start 系统性偏置教训);每次调用记录 converged、scf_iters、(UKS)⟨S²⟩。
- grid_response:PySCF 探针时开启并记录(对称性),与解析参考的不一致按 C1 1b 口径如实报告;ORCA 探针时该问题归 ORCA,不改其设置。
- ωB97M-V 特有待核实项:PySCF 侧 VV10(NLC)梯度是否默认含在 `mf.nuc_grad_method()` 里【F0 冒烟第 1 项】;ORCA 侧与 wave1 完全同设置,无新核实。
- 电子态:Q/M 逐构型传入并全程携带(带电扩展设计 §5);UKS 自由基的 ⟨S²⟩、RKS→UKS 外部稳定性状态记入 manifest(桥接方案 §3.1:不稳定≠坏标签,分开记录)。

### 4.3 非驻点刚体方向(桥接方案 §3.2 的带电落地)

位移构型不是驻点,刚体方向响应非零:H·(A R) = A·g,不是零。

- v1 **禁用免费零响应**:刚体方向若进方向集,按普通计算方向处理(6×2 = 12 次梯度);着色探针本身不是刚体方向,与着色分解无冲突。默认 v1 不加刚体方向,靠 holdout 随机方向覆盖。
- 恒等式 H·(A R) = A·g 只用作**零成本诊断**:g(0) 已有,右端免费;对比 FD 响应可在线验证差分协议与几何一致性。诊断通过后,再考虑把刚体响应升级为免费探针(省 12 次梯度/构型)。
- 平移方向:残差检查保留(数值网格下的平移残差照桥接方案 §3.2 报告)。

### 4.4 r_c 与 k 标定

- r_c 候选口径:① O1NumHess 式逐原子 r_vdW_i + r_vdW_j + 1 bohr;② 固定 4.0 Å(octane 候选值)。两者在小紧凑分子上着色数差异不大,F0 对 wave1 的 35 个体系几何离线数一遍(纯 numpy,秒级,零电子结构调用)即可定。
- k(低秩修正):默认 k=0(着色探针下局域项已精确决定);holdout 残差超门时对该构型升 k 或加探针,不全局开。

### 4.5 holdout 与升级门

- 每构型 4–6 个独立随机 holdout 方向(不进拟合);残差阈值在 F1 用"参考自身数值不确定度"冻结(桥接方案 P2 原则),此前只记录不判。
- 超门处理:加探针(升 m_hold、补刚体)→ 仍超 → 该构型降级为 raw-only(只导 (v,y),不导恢复 H)或转 NumFreq 重算,manifest 标记。

## 5. 成本模型(诚实版)

### 5.1 每构型成本

梯度数 = 2 × (3·colors(N, r_c) + m_hold [+ 6 若计刚体])。colors 是 3–13 原子 CHNO 在 r_c=4 Å 下的着色数,**量级估计 5–10,精确值 F0 离线数**【未核实】。
> 2026-11-11 Claude 实测（wave1 闭壳层 663 帧，r_c=4/6/8 Å）：**colors = N，全部帧**——此估计不成立，裸着色恢复梯度数 = NumFreq。详见 `HANDOFF_2026-11-11_label_route.md` §8。

费率实测(wave1)与推算:

| 构型 | EnGrad(独立) | NumFreq 实测 | NumFreq 隐含单梯度费率(双侧 6N+1 次反推) | 恢复路线梯度数(colors 取中值估) |
|---|---|---|---|---|
| 8 原子 | ~50 s* | ~140 s | ~2.9 s/次【反推,未核实】 | 2×(18+5)=46 |
| 14 原子 | ~50 s* | 995–1329 s | ~12–16 s/次 | 2×(24+5)=58 |
| 19 原子 | — | ~1690 s | ~14.7 s/次 | 2×(27+5)=64 |

(*EnGrad ~50 s 的原子数口径未注明,标注待核。)

### 5.2 结论(必须直说)

- **裸着色恢复(独立 EnGrad 费率)在小带电体系上对 NumFreq 没有成本优势**:8 原子约 46×50 s ≈ 38 min vs NumFreq 2.3 min(劣 16×);14 原子约 29–48 min vs 17–22 min(劣 ~1.5–2.5×)。NumFreq 的内部梯度因波函数/流程复用远便宜于独立 EnGrad,这是探针路线在 ORCA 级的根本劣势。
- 路线要成立,必须落在这三个杠杆上:
  1. **探针费率工程**:ORCA 侧用 Moread 复用驻点波函数做 warm guess、调 %maxcore、批量位移构型同分子连算——目标把探针费率从 50 s 压向 NumFreq 隐含的 12–16 s/次【F0 实测,成败项】;
  2. **H_base 残差恢复**(bridge plan §3.3 预留的候选):用 CC-MACE 模型 Hessian(EFH v2,GPU 上毫秒级)作 H_base,恢复残差 Δ = H_QM − H_base。模型对带电开发集 H MAE 0.0148 eV/Å²,残差约为 H 的 1e-3 相对量级;若残差可由远少于全着色的探针恢复(m ≈ 10–14),14 原子构型可到 20–28 次梯度 ≈ 5–7 min(费率 15 s/次)≈ NumFreq 的 1/3。**精度上限受同一 FD 噪声地板约束,净收益必须 P2b 配对实测,不许外推**;
  3. **同分子批内共享**:同一体系的驻点 + 16 个位移共享初猜与队列编排,摊薄固定开销。
- 规模换算(供预算参考,均按"费率压到 15 s/次"的乐观口径与"50 s/次"的悲观口径给区间):1k 构型(均值 12 原子)≈ 46k–230k 次梯度 ≈ 190–960 核·40 核·小时;5k 构型 ≈ 5 倍。同规模 NumFreq 基线 ≈ 600 构型/40–45 节点时(wave1 实测)外推 ≈ 75–330 节点时。**两线谁便宜,由 F0/F1 的实测费率与配对精度决定,不由本稿预设。**

## 6. 质量分层与数据合同

- 分层:gold(ORCA NumFreq,wave1 产物)/ recovered(本路线)/ raw-probe(本路线副产品)。字段沿用桥接方案 §4 表,另加带电线字段:`charge`、`multiplicity`、⟨S²⟩、稳定性检查状态、(UKS)分支记录。
- 单位合同照抄桥接方案 §4:a=27.211386245988、b=0.529177210903;H_eV/Å² = H_Ha/bohr² × a/b²;atom-major 展平;PySCF (N,N,3,3) 用 `transpose(0,2,1,3).reshape(3N,3N)`;dtype float64。
- 导出:一帧一 npz + JSON manifest,供应端无 torch;协议身份字段写明(探针源程序、泛函/基组/网格/判据、h、sided、r_c、k、colors、m、恢复 info、holdout 残差)。历史缺 provenance 的标 unknown,不补造。
- CC-MACE 消费端(桥接 loader 保留帧身份与质量门)属 F3,与 CC-MACE 侧协同,本稿只锁接口格式。

## 7. 验收(F1 配对面板)

- **参考 = wave1 的 NumFreq 产物,零新 QM**:在 wave1 已算出的构型上跑恢复,配对比较。面板:覆盖 4 个 (Q,M) 条件 × 3 个尺寸档(约 5/8–11/13–19 原子)× 每档 ≥ 20 构型,驻点与位移都取。
- 指标:逐元素 H MAD 与 max、λ₁(MAD 与符号)、负模态数一致率、Eckart 投影谱特征值 MAE(HIP 口径,与 CC-MACE eval 对齐)、raw (v,y) 对 H_ref·v 的相对残差、平移/转动残差。
- 阈值冻结程序:先测参考自身的数值不确定度(同构型重复 NumFreq 或 gold-vs-gold 交叉),阈值 = 不确定度的约定倍数,由用户确认后冻结。
- **总闸门(桥接方案 §5 原样)**:精度与总成本同时达标才进量产(F2);只达精度不达成本,或反之,都停在 F1 向用户汇报。

## 8. 分阶段施工与出口门

| 阶段 | 任务 | 出口证据 |
|---|---|---|
| F0 协议冒烟 | ① wave1 35 体系离线数 colors(r_c 两口径);② PySCF ωB97M-V RKS/UKS 梯度冒烟(计算节点,含 VV10 核实、与 ORCA EnGrad 在 2–3 个同构型上比对);③ ORCA 探针驱动(OrcaEnGradBackend)冒烟 + 费率工程实测(Moread warm guess);④ h × conv_tol × 冷/暖启动小矩阵(1–2 个有解析 H 的构型) | 协议冻结文档:探针源主轨建议、h/SCF 定案、费率表、colors 表 |
| F1 配对验收 | §7 面板:裸恢复与 H_base 残差恢复同批跑;出精度表 + 成本表;阈值冻结 | 双达标 → 用户批 F2;不达标 → 停,汇报,等用户定 |
| F2 量产 | 新构型扩到 1k–5k(CC-MACE 侧给清单);逐批导出 + 质量报告 + 升级门执行;每批 manifest 对账 | 标签库 + 逐批质量/成本报告 |
| F3 消费端 | CC-MACE loader 适配、受控续训对照(EF/EFH on gold+recovered 混合 vs gold-only) | 训练对照报告(与 CC-MACE 侧共同设计) |

纪律(全程):登录节点零计算/零测试;计算节点作业先报计划再交;生产环境只运行不安装;pyscf-env/openmm_dev/orca 环境不动;git 不动,改动写 `.commit_drafts/`(如需要);用户喊停即全停。

## 9. 待用户拍板

1. **探针源主轨**:双轨 F0 后定 A/B(我的建议:双轨起步,PySCF 过同级验收就主用 B)。
2. **r_c 口径**:O1NumHess 式 vs 固定 4.0 Å(F0 数完 colors 再定,差别可能很小)。
3. **H_base 用哪个 checkpoint**:EFH v2(`experiments/2026-11-09_charged_train/EFH_v2/...ep299.pt`)是否作为默认先验。
4. **F2 的体系/位移扩容清单**:归 CC-MACE 侧;本路线只接几何输入。
5. **F0 第①项(colors 计数)是纯 numpy 秒级离线操作**,按项目纪律仍列为你可执行的一步——你点头我就在登录节点跑。

## 10. 本次完成与未完成

完成:路线定义、引擎与 AQMR 接口核对、C1/octane/wave1 证据盘点、探针源协议分叉分析、诚实成本模型、验收面板与 F0–F3 施工顺序落盘。本稿只写了这一个文档,未改代码、未跑任何计算(含冒烟)、未动环境、未动 git。

未完成:F0 全部(协议冒烟与费率实测)、OrcaEnGradBackend(若选 A)、PySCF ωB97M-V 梯度核实、colors 实数、F1 面板、阈值冻结、H_base 残差恢复验证、octane BASE vs REF 谱对比(遗留验收项,建议并入 F1 一起出)。

## 11. 代码落地(2026-11-11 追加,用户指示"先把代码干一干")

M1 代码包已写完、未运行(静态验证:py_compile 全过、离线测试 6 项可收集、`--list` 冒烟通过):

| 交付 | 内容 |
|---|---|
| `src/aqmr/orca.py` | `.engrad`/`.hess` 解析(与 CC-MACE qmio.py 同约定)、wave1 协议输入模板、输出摘要解析 |
| `src/aqmr/backends.py` | `PySCFBackend` 增 `nlc=` 旋钮(默认 None,旧行为不变);新增 `OrcaEnGradBackend`(ORCA 探针轨,stdin=/dev/null、逐调用文件留存、Moread 可选) |
| `experiments/2026-11-11_fp32hess_charged_f0/run_m1.py` | `--list` / `--smoke`(F0②:单点梯度 vs gold EnGrad)/ 默认 M1 全流程(着色+holdout → 恢复 → 对拍 gold → npz+manifest) |
| `experiments/2026-11-11_fp32hess_charged_f0/README.md` | 运行说明与判读提示 |
| `tests/test_orca_files.py` | 离线测试 ×6 |
| `experiments/2026-11-11_fp32hess_charged_f0/count_colors.py` | F0①:wave1 真实几何 colors 计数(固定 r_c + O1NumHess 双口径,纯 numpy)——§5 成本表的实数来源 |
| `experiments/2026-11-11_fp32hess_charged_f0/step_matrix.py` | F0④:h × conv_tol × 冷/暖 × stencil 矩阵,对拍 gold NumFreq H;log-log 斜率诊断区分截断/噪声/系统偏置(C1 口径);`--plan` 先报价 |
| `experiments/2026-11-11_octane_spectrum_compare/compare_octane_runs.py` | 挂账验收项:BASE/B1 vs REF 谱对拍(`freq_comparison`,离线秒级)——恢复谱 vs 真参考的第一个实测数 |

GPU 说明(用户 2026-11-11:"gpu 操纵 hessian 就可能了"):GPU 对本路线的杠杆在**探针源**(gpu4pyscf)与 **H_base 先验**(模型 Hessian 本来就在 GPU 上);恢复线性代数本身是毫秒级,无需 GPU。`--backend gpu4pyscf` 已接通(经 `to_gpu()`,失败干净报错);已知前科:2080 Ti 上 gpu4pyscf 1.8.1 无 kernel,5090(<gpu-host>)未核实——GPU 轨何时能当主轨,由冒烟实测,不预设。

`--list` 实测(纯读 manifest):**501 个 gold 位移 Hessian 在盘**,510 构型 / 31 体系 / 4 种 (Q,M) 条件(oxocarb_cat 7/16 尾巴)——F1 参考面板现成,零新 QM。
