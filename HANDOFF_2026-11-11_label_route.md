# 交接:fp32hess 标签路线全量 — 2026-11-11(已交付 + 未完成)

窗口(ZCode)本轮的工作总账。**设计与代码全部交付、静态验证通过、零执行**——执行归用户,后续代码队列见 §4,等你拍板的见 §5。
细分执行文档(命令、期望值、红线)不在本文重复,以各专项文档为准。

## 必读(开工前读完)

| 文件 | 为什么 |
|---|---|
| 全局规则(`~/.zcode/AGENTS.md`) | git 未经当次允许不动(含只读);环境禁改;喊停即全停;作用域字面执行 |
| `AQMR/CLAUDE.md` | 本仓约定:pyscf-env 生产环境只运行;FP32_Hessian 只读;分工(ZCode 写代码文档,计算/测试归用户) |
| `FP32HESS_CHARGED_LABEL_ROUTE_2026-11-11.md` | **主设计稿**:带电/多态标签路线(1k–5k),§5 成本、§7 验收、§8 阶段门、§11 代码落地表 |
| `CC_MACE_BRIDGE_PLAN_2026-10-30.md` | 桥接总方案(P0–P4、§3.1 协议纪律、§4 数据合同);已有 2026-11-11 两条指针 |
| `CC-MACE/docs/HANDOFF_2026-11-11_charged.md` §3A | CC-MACE 侧标签库权威清单 + ωB97M-V 供应协议;**更正:jsonl level 字符串机器名不准** |
| `experiments/2026-11-11_p0_relabel_bridge/HANDOFF_2026-11-11.md` | P0 执行细则(本交接的 §3.1 展开) |

## 1. 一句话现状

fp32hess 带电标签路线:设计稿 + 全部 F0/M1/P0 代码 + 两份专项 handoff 已落盘;wave1 gold 参考面板(501 构型)与中性解析 H 真值库(192 帧)都已在盘;**没有任何计算被执行**——所有下游都被"你跑一把"这一个动作挡着。

## 2. 已交付(全部写完、py_compile/collect/导入冒烟全绿)

### 2.1 文档

| 文档 | 内容 |
|---|---|
| `FP32HESS_CHARGED_LABEL_ROUTE_2026-11-11.md` | 路线设计稿;诚实成本模型(裸恢复在小分子上贵于 NumFreq,三杠杆:费率工程/H_base/批内共享);F0–F3 阶段门 |
| `experiments/2026-11-11_p0_relabel_bridge/README.md` + `HANDOFF_2026-11-11.md` | P0 计划 + 执行 handoff(五门对账、判读细则、异常总则) |
| `experiments/2026-11-11_fp32hess_charged_f0/README.md` | M1/F0 运行说明与判读 |
| `experiments/2026-11-11_octane_spectrum_compare/README.md` | 挂账对拍说明 |

### 2.2 库代码(src/aqmr/)

| 模块 | 内容 | 测试 |
|---|---|---|
| `orca.py`(新) | ORCA `.engrad`/`.hess` 解析(与 CC-MACE qmio 同约定)、wave1 协议输入模板、输出摘要解析 | 6 项 |
| `backends.py`(改) | `PySCFBackend` +`nlc=` 旋钮(默认 None,旧行为不变);`OrcaEnGradBackend`(ORCA 探针轨,stdin=/dev/null、Moread 可选、逐调用留档) | 失败路径测试 |
| `relabel_bridge.py`(新) | 中性两源读取/拼接、逐帧检查(finite/维度/原始不对称/ASR/转动残差)、轴序哨兵、npz+manifest 导出;level 机器名按 §3A 更正记 unknown | 7 项 |

### 2.3 实验代码

| 脚本 | 干什么 | 成本 |
|---|---|---|
| `experiments/2026-11-11_p0_relabel_bridge/convert_p0.py` | P0 五门转换(171+21 帧 → npz+manifest) | 秒级 |
| `experiments/2026-11-11_p0_relabel_bridge/validate_recovery_sim.py` | 解析 H 当真值,模拟探针 σ∈{0…1e-6} 扫描 → colors 实数 + 恢复误差-噪声曲线(§4.6 证据) | 全量分钟级 |
| `experiments/2026-11-11_fp32hess_charged_f0/run_m1.py` | `--list` 清点 / `--smoke` PySCF ωB97M-V 梯度 vs gold / 默认 M1 全流程(着色探针→恢复→对拍→导出) | 冒烟分钟级 |
| `experiments/2026-11-11_fp32hess_charged_f0/count_colors.py` | wave1 真实几何 colors 计数(固定 r_c + O1NumHess 双口径) | 秒级 |
| `experiments/2026-11-11_fp32hess_charged_f0/step_matrix.py` | F0④:h × 判据 × 冷/暖 × stencil 矩阵;斜率判读(截断/噪声/系统偏置);`--plan` 先报价 | 默认 108 梯度 ≈ 2.2 h |
| `experiments/2026-11-11_octane_spectrum_compare/compare_octane_runs.py` | 挂账:BASE/B1(恢复)vs REF(真参考)谱对拍 | 秒级 |

### 2.4 已核实的实数(后续判读的锚)

- wave1 gold 位移 NumFreq Hessian **501 构型**在盘(31 体系、Q=+1/−1/0、自由基);`--list` 实测。
- 中性解析 H 真值库:171(163+8)+ 21 帧,ωB97X/6-31G(d),写侧常数与桥接合同**逐位相同**,H 写出轴序一致;行 0 实测对角 81.1 eV/Å²、非对称 3.9e-4 eV/Å²。
- octane 三 run(2026-10-19/20):BASE 110 grads/holdout 1.63e-3;B1 506/max_rounds 未冻结/1.64e-3;REF 164/5.4e-6;**谱对比从未做**(脚本已备)。
- C1(stageC1):双侧 h=0.005 可用、单侧不行、warm-start 系统偏置、grid_response 地板 ~1e-4 相对。
- PySCF 源码含 wb97m/VV10 梯度路径【未冒烟】。

## 3. 待执行(按序;详细命令/期望/红线在各专项文档)

| # | 事项 | 文档 | 解锁 |
|---|---|---|---|
| 1 | 离线测试 13 项 | P0 handoff §0 | — |
| 2 | octane 谱对拍 | 其 README | 恢复谱 vs 真参考第一实测 → 回填设计稿 §10 |
| 3 | colors 计数 | F0 README | §5 成本表实数 |
| 4 | P0 convert(冒烟→全量) | P0 handoff §1–2 | P0 门定稿;out/ 路径写回 CC-MACE §3A |
| 5 | P0 validate(冒烟→全量) | P0 handoff §3–4 | σ 曲线 → §4.6;F1 阈值参照 |
| 6 | M1 `--list`/`--smoke`(PySCF 轨) | F0 README | F0 最大未核实项:PySCF 探针轨可用性 |
| 7 | `step_matrix --plan` → 确认 → 正跑 | F0 README | F0④ 协议冻结 |
| 8 | (授权后)M1 默认模式 | F0 README | **首枚带 provenance 的恢复标签** |

## 4. 未完成的代码业务(队列 + 挡板)

### 4.1 数据回来即做(窗口)

- 回填设计稿:§5(colors)、§4.6(σ 曲线)、§10(octane 行)、P0 门状态 — 等 §3.2/3.4/3.5
- `out/` 路径写回 CC-MACE HANDOFF §3A — 等 §3.4(那边明确等着)
- **F1 面板批跑器**(40–80 构型批量恢复 + 复用 CC-MACE `hip_aligned_metrics` 出对照表)— 等 M1 冒烟 verdict
- `run_m1 --h-base npz` 接口 + H_base 生成脚本(<gpu-host>,EFH v2 torch)— 等你授权 checkpoint
- octane B1 max_rounds 复盘所需的对拍数据已在 §3.2 产物里

### 4.2 等决策/等数据的代码(不预写)

| 业务 | 挡板 |
|---|---|
| F1 阈值冻结 | 参考自身不确定度实测 |
| F2 量产编排(批队列/逐批 manifest/升级门) | 总闸门:精度+成本双达标 |
| 探针源主轨侧重(PySCF vs ORCA) | 两轨冒烟 |
| r_c 口径定稿 | colors 实数 |
| **fp32-first 恢复层**(recover.py 混合精度、ASR/转动约束进拟合、阻尼) | σ 曲线指路(§4.6) |

### 4.3 并行队列(优先级你定;多为小件)

- AQMR 闭环遗留(HANDOVER §8):谱误差预算 Δ 驱动闭环、5 点斜率扫描、PriorLS 伪负频、strict-mode 测试无效、grid_like 注入核实、频段边界 200/1000 vs 200/1700
- 热化学 ORCA 对拍(HANDOVER §4,一行命令级)
- CC-MACE 侧(**另一窗口的线,本窗口不碰**):泛化测试对照分析、multistate wave 收尾、commit 草稿

## 5. 等你拍板

1. **探针源主轨**:双轨 F0 后定;我的建议:PySCF 过同级验收就主用(吞吐、不占 ORCA 队列),否则 ORCA+费率工程。
2. **r_c 口径**:O1NumHess 式 vs 固定 4.0 Å(colors 实数后定,差别可能很小)。
3. **H_base checkpoint**:EFH v2 ep299 是否作默认先验。
4. **F2 扩容清单**(体系/位移比例):CC-MACE 侧出,本路线只接几何输入。
5. **离线秒级脚本(测试/octane/colors/convert)跑哪个节点**:纪律上归你裁量。

## 6. 纪律与边界(执行期间全程有效)

- 登录节点不跑计算/测试;计算节点作业先报计划再交。
- pyscf-env / openmm_dev / ORCA 环境**只运行,不安装**;本套代码无新依赖。
- git 不动;改动不写 commit 草稿(用户点头再写);`out/` 是否进仓由用户定。
- **协议不混池**:本批中性 = ωB97X/6-31G(d);带电 = ωB97M-V/def2-TZVPD;两边标签、面板、文档各走各的。
- CC-MACE 仓只读(消费端 loader 属 F3 时才动,且另行确认)。
- 用户喊停 = 全停,不做顺手补救。

## 7. 未确认(Claude 推断,逐条)

- 21 帧 tail_diag 与 171 帧 jsonl 零重叠【converter 程序化复核】
- tail_diag 协议 = jsonl 协议(同写侧推断)【manifest 记 inferred】
- jsonl F 符号 = audit_pyscf.py 的 `-g`(读码确认,未数值复核)
- σ=0 时 LSQR 在真实 Hessian 上的条件数表现【--limit 10 先探】
- 全量 validate 时长、colors 真实分布【估计 5–10】
- PySCF wb97m_v 梯度的 VV10/NLC 是否默认含【M1 --smoke 第一问】
- gpu4pyscf 在 5090(<gpu-host>)的 kernel 可用性【2080 Ti 1.8.1 无 kernel 前科在案】

## 8. 2026-11-11 Claude 验证结果（接手后实测，181 本机，纯 numpy，零 QM）

用户决定（2026-11-11 原话）："对的 不做 自由基"；"你应该现在这边验证 这边 的 hessian 能不能 works 反正有对照的"。

| 对照 | 比较的量 | 结果 |
|---|---|---|
| octane BASE（着色恢复，真实梯度探针，110 grads）vs REF（全笛卡尔双侧，164 grads），B3LYP-D3BJ/def2-SVP | 谐振频率 cm⁻¹ | MAD 1.64，max 20.6（<200 段 MAD 5.7）；200–1000 段 MAD 2.3；>1000 段 MAD 0.9；ZPE 差 −13.7 cm⁻¹。B1（506 grads）没有更好：<200 段 MAD 6.8 |
| wave1 gold ωB97M-V NumFreq H（闭壳层 663 帧，4–19 原子），模拟探针 | 逐元素 H 误差 eV/Å²（\|H\| 均值中位数 4.07） | **所有 663 帧在 r_c=4/6/8 Å 下 colors = N**：恢复所需梯度数 = 6N = NumFreq，零节省。σ=0 时 r_c≥6 精确（1e-15）；r_c=4 有截断（MAD p95 6.9e-3，worst max 2.14）。噪声传播：σ=1e-8 → MAD 7.9e-5；1e-7 → 7.9e-4；1e-6 → 7.9e-3（λ₁ 误差约 1e-2） |
| P0 中性解析 H（192 帧，N 中位数 14、max 21），模拟探针 | 同上 | σ=0：r_c=4 MAD 5.5e-3 → 6 Å 5.9e-4 → 8 Å 1.4e-4 → 100 Å 1.0e-6（截断误差随 r_c 单调下降，r_c 覆盖全部原子对时精确，说明数据与管线正确）。r_c=4 时 colors 中位数 14 = N |

结论：恢复管线数值上正确；但在 ≤ ~20 原子的分子上，距离-2 着色退化为逐原子着色，**裸着色恢复与 NumFreq 梯度数相同、没有成本收益**（路线稿 §5.1 "colors 5–10" 的估计不成立）。只有 octane（26 原子）出现了节省（110 vs 164）。

修的 bug（ZCode 代码，修 bug 不改设计）：
- `experiments/2026-11-11_octane_spectrum_compare/compare_octane_runs.py`：`RUNS` 路径 `parents[1]` → `parents[2]`（原来指向不存在的 `experiments/runs`）。
- `experiments/2026-11-11_p0_relabel_bridge/validate_recovery_sim.py`：`n_neg_true` 原来是 0/1 标记而非计数。修后 `nneg mism` 列仍不宜作判据：未投影 Cartesian H 的 6 个近零刚体本征值在 −1e-6 阈值附近随噪声翻号。
- P0 handoff §3 的期望"σ=0 MAD 明显小于 1e-3"在默认 r_c=4 下不成立（5.5e-3，是截断不是 bug）。

新增：`experiments/2026-11-11_fp32hess_charged_f0/validate_recovery_gold.py`（gold H 当真值的恢复标定）。产物：`experiments/2026-11-11_fp32hess_charged_f0/recovery_gold/`、`experiments/2026-11-11_p0_relabel_bridge/recovery_sim_rc{4,6,8,100}/`、`experiments/2026-11-11_octane_spectrum_compare/comparison.json`。

未做：真实探针（PySCF/ORCA 梯度）在 wave1 上的恢复（M1）；H_base 残差恢复。

### 未确认（Claude 推断）
- 小分子上路线要有成本收益，只剩 H_base 残差恢复（探针数 m < 3N）这一条杠杆；它能否在 m ≪ 3N 下达到 gold 精度没测过。
- σ≈1e-6 Eh/bohr 对应 fp32 梯度地板是外推，未实测。

### 8.1 加速方向：O1NumHess 对 gold（2026-11-11 Claude，183 上 36 进程，126 s）

用户 2026-11-11："我们这个项目主要是 加速 hessian计算"；"你能不能 不要全挤在 181"；"183空的"。

- 再修一个 bug：`count_colors.py` 的 o1nh 口径单位写反（bohr→Å 除成了 0.529，"+1 bohr" 写成 1.89 Å），距离被放大约 3.6 倍，得出的"12–15 探针"是假象；修后 o1nh 口径也是 3N。
- 新脚本 `experiments/2026-11-11_fp32hess_charged_f0/o1nh_gold.py`：gold H 当线性 oracle（g0 = gold EnGrad），跑仓内未改动的 O1NumHess（`FP32_Hessian/scripts/c0_scan.run_o1nh`），比较投影后频率（cm⁻¹）。O1NumHess 的逐梯度任务文件必须放本地盘（`--workdir`），放 NFS 上多进程会卡住。产物 `o1nh_gold/`，日志 `o1nh_gold_183.log`。
- 结果（闭壳层 663 帧，NumFreq 记 6N−6 次梯度）：

| 配置 | 梯度数 / NumFreq | 频率 MAD 中位数 / p95 | max\|Δν\| 中位数 / 最差 |
|---|---|---|---|
| 论文默认（单侧，呼吸模式双侧） | 0.47（0.44–0.49） | 0.18 / 0.77 cm⁻¹ | 1.07 / 69.1 cm⁻¹ |
| 全双侧 | 0.86（0.72–0.95） | 同上 | 同上 |
| σ=1e-7 Eh/bohr | 同上 | 0.21 / 0.75 | 1.17 / 67.1 |

- 解读（实测）：dmax 1 与 2 结果相同；小分子上省下的约一半**全部来自单侧差分**，方向数没减少。线性 oracle 下单侧差分没有截断误差，所以 0.47 这一档的精度是乐观上界。已有真实梯度证据（FP32_Hessian `docs/STATUS.md`，C8 B3LYP）：单侧 h=0.005 相对双侧 MAD 1.2、max 13.6 cm⁻¹；h=0.001 0.55 / 6.4。
- 最差帧都是位移构型、误差集中在 <200 cm⁻¹ 段（ethyl⁺ TS 附近 69 cm⁻¹、enolate⁻ 63 cm⁻¹）；6.9% 的帧 max>5 cm⁻¹，2.7% >10 cm⁻¹。σ=0 时误差的来源**未确定**（候选：转动免费方向用的 H(AR)=Ag 与 gold H 不严格一致；O1NumHess 拟合本身），没有做区分性检验。

### 8.2 真实 ORCA 梯度冒烟（2026-11-11 Claude，183，用户："做起来"）

脚本 `experiments/2026-11-11_fp32hess_charged_f0/o1nh_real_orca.py`；产物 `o1nh_real/oxocarb_cat_opt_03/`（`result.json`、`calls.jsonl` 37 个梯度可续用、`calls/*.out`、`run.log`；首次失败日志 `run_fail1.log`：相对路径 bug，已修）。帧 `w1_config:oxocarb_cat_opt_03`（CH₃OCH₂⁺，8 原子，Q=+1），同协议同 183 ORCA build。

- g0 与 gold EnGrad 最大差 1.6e-7 Eh/bohr（梯度可复现）。
- 对 gold NumFreq H 的投影频率误差：

| 方案 | 梯度数（NumFreq 42） | MAD | max |
|---|---|---|---|
| 线性 oracle（方法本身） | 20 | 0.19 | 1.08 cm⁻¹ |
| 真实梯度，单侧（论文默认） | 20 | 4.07 | 30.5 cm⁻¹ |
| 真实梯度，全双侧 | 37 | 0.91 | 3.73 cm⁻¹ |

- 耗时：gold NumFreq 整个 118 s（32 rank）；gold 单独 EnGrad 13 s（32 rank）；本次单独 EnGrad 22 s（10 rank，单跑），4 个并发 × 10 rank 时 77–125 s/个，并发没有提高吞吐；全程 1012 s。
- 实测结论：在 8 原子带电体系上，O1NumHess 唯一的节省来自单侧差分，而真实梯度下单侧误差 max 30 cm⁻¹；全双侧精度可以但梯度数 0.88× NumFreq，且单独 EnGrad 的单价约是 NumFreq 内部梯度（118 s / 42 ≈ 2.8 s）的 5 倍——**用单独 ORCA 梯度做方向差分，在小分子上比 NumFreq 慢，不是加速**。

#### 未确认（Claude 推断）
- 小分子上要加速，得降低单个梯度/二阶导的单价（例如 GPU 上的 PySCF 梯度或解析 Hessian），而不是减少方向数；gpu4pyscf 在 <gpu-host> 5090 上能否跑 ωB97M-V、多快，都没测过；PySCF 与 ORCA 是不同协议，须配对验收。
- real_ds 比 lin 多出的 MAD 0.7 cm⁻¹ 来自哪里（真实梯度噪声 vs gold NumFreq 自身噪声）未区分。

### 8.3 同赛道：ORCA EnGrad vs pyscf_wb97mv（2026-11-11 Claude，183）

用户 2026-11-11："ωB97M-V 我们有网格加速的 另外一个项目"；"是的 他俩如果跑就十分公平的 赛道一起 跑"。

脚本 `experiments/2026-11-11_fp32hess_charged_f0/race_orca_vs_wb97mvfast.py`；产物 `race/oxocarb_cat_opt_03/`（`race.json`、`run.log`、ORCA `.out`）。183 上同一帧、同一几何、同一随机方向 v、h=0.005 bohr、40 核，两个引擎先后独占跑。fast = pyscf_wb97mv 生产配置（分阶段 GPU SCF，GPU K，fp64_final，fp64_conv_tol 1e-7）+ 原版 `sgx.grad`（sgx_grid_response=False），def2-TZVPD（nao 159），183 本地 micromamba 环境。

| 引擎 | 每个梯度墙钟 | g0 − gold EnGrad（max） | 差分 Hv 对 gold H·v 相对误差 |
|---|---|---|---|
| ORCA 40 rank | 21.2–21.3 s | 1.6e-7 Eh/bohr | 2.06e-3 |
| pyscf_wb97mv（2080 Ti + 40 线程） | 首个 94 s（含预热），之后 22.1 / 21.0 s（SCF 17 s + 梯度 2.6 s，15 轮） | 1.07e-4 Eh/bohr | 2.28e-3 |

- 183 上两者单梯度耗时打平；2080 Ti 不是 pyscf_wb97mv 的目标卡，这个耗时不代表 5090/4090/5080。
- 差分 Hv 精度两者同级（ORCA 自身对 gold 也只有 2e-3，这是单方向差分对 NumFreq 对称化 H 的地板）。
- g0 有 1.07e-4 Eh/bohr 的系统差（PySCF 与 ORCA 不是同一协议；具体来源未查，候选：XC/COSX 网格、基组定义、关掉的 SGX 格点响应）。在差分里抵消，但 E/F 标签不能与 gold 混池。
- PySCF 有 `df_jk` 病态警告（rcond ~1e-23，def2-TZVPD 的弥散函数），影响未查。

### 8.4 pyscf_wb97mv 在 <gpu-host> 5090 上（2026-11-11 Claude；用户："直接 5090上 fulda上试试啊"）

同一脚本 `--engines fast`，<gpu-host>（24 核 + RTX 5090，跑前负载 0、GPU 空），产物 `race/oxocarb_cat_opt_03_fulda/`。<gpu-host> 没有量化 ORCA，所以这是单边，和 183 的 ORCA 不是同一赛道。

- 首个梯度 321 s（新架构 sm_120 第一次 CuPy 编译，一次性）；之后 **8.8 / 8.7 s/梯度**（SCF 5.8 s，15 轮；梯度 1.55 s）。
- 精度与 183 那次一致：g0 − gold 1.07e-4 Eh/bohr，Hv 相对误差 2.28e-3；能量与 183 差 ~1e-9 Ha。
- 对比（不同机器，仅供量级）：ORCA 单独 EnGrad 21.3 s（183，40 rank）/ 13 s（gold，32 rank）；gold NumFreq 整个 118 s ≈ 2.8 s/内部梯度。按 8.7 s/梯度，全双侧 FD（6N−6=42 个）约 6 min，仍比该帧 NumFreq 慢约 3 倍。
- 进程收尾：结果写完后 python 卡在退出（D 状态，占 3.2 GB 显存），已按 PID 516092 结束，GPU 已释放。

### 8.5 热启动冒烟（2026-11-11 Claude，<gpu-host> 5090；用户："可以"）

`race_orca_vs_wb97mvfast.py --engines fast,fast_warm --ndir 3`（新增 `--ndir`、`fast_warm`：位移几何的 SCF 以 x0 收敛密度为初猜；结尾 `os._exit` 防 GPU 退出卡死），产物 `race/oxocarb_cat_opt_03_fulda_warm/`。跑前 <gpu-host> 负载 0、GPU 无进程；跑完进程正常退出、GPU 已释放。

| | SCF 轮数 | 每个位移梯度 | Hv 相对误差 vs gold（3 个方向） |
|---|---|---|---|
| 冷启动 | 15 | 8.9 s（SCF ~5.7 + 梯度 1.6） | 2.28e-3, 2.11e-3, 1.86e-3 |
| 热启动 | 11 | 8.0 s（SCF ~5.1 + 梯度 1.6） | 2.15e-3, 2.07e-3, 1.78e-3 |

- 冷/热两套差分 Hv 互差 1.8–3.4e-4（相对），比对 gold 的 ~2e-3 小一个量级，没看到 C1 那种热启动系统偏差。
- 热启动只省约 10%：轮数 15→11，但 SCF 时间只降 ~0.6 s；每个梯度还有约 1.3 s 花在 SCF 与梯度之外（`observables` 里重建 mf / SGX 网格 / get_veff）——这是读日志的推算，没做 profile。
- 按 8.0 s/梯度，全双侧 FD（42 个）≈ 5.6 min，仍比该帧 NumFreq（118 s）慢约 3 倍。

### 8.6 profile：一个 pyscf_wb97mv 梯度的时间去向（2026-11-11 Claude，<gpu-host>；用户："可以"）

`experiments/2026-11-11_fp32hess_charged_f0/profile_fast_grad.py`，产物 `profile_fulda/profile_{cold,warm}.txt`（cProfile，带 profiler 开销：冷 9.9 s / 热 9.5 s，不带时约 8–9 s）。热启动那次的拆分：

| 段 | 时间 | 主要内容 |
|---|---|---|
| SCF（11 轮，12 次 get_veff） | 6.6 s | GPU XC 线程 5.9 s，其中 **GPU AO 求值 4.6 s**（`ao_eval._eval_shell_chunk` 1096 次调用、约 4 万次 cupy `einsum`；每轮重算 AO），GPU VV10 3.5 s（与 AO 求值重叠计）；GPU/CPU K 约 1.3 s（与 XC 线程并行） |
| `observables` 里的初始化 | ~1.3 s | 新建 mf、SGX 网格、再做一次 `get_veff`（含 CPU VV10 0.56 s） |
| 梯度 `sgx.grad` | 1.6 s | CPU VV10 梯度 `get_nlc_vxc` 0.92 s |

实测结论：在 nao=159 的小分子上，GPU 路径主要花在 Python/kernel 启动开销上（每个梯度数万次小 cupy 调用），不是算力。

#### 未确认（Claude 推断）
- 同一几何、同一阶段网格内 AO 值不随 SCF 轮次变化，缓存 AO 可省掉大部分 4.6 s；`observables` 复用收敛后的 mf 可省约 1.3 s。两者都要改 pyscf_wb97mv（本仓约定为只读依托），未动。

### 8.7 pyscf_wb97mv 加 AO 缓存（2026-11-11 Claude；用户："可以  同意 就是本质上 吧俩 项目叠到一起的 新玩意儿是吧"）

- 改动在 pyscf_wb97mv（`gpu/install.py`、`xc.py`、`vv10.py`），开关 `install_gpu(cache_ao=False)`，默认关闭、默认路径不变；与其 spec §7（AO 流式不存）不同，所以只对小分子打开。记录见 `pyscf_wb97mv/STATUS.md` 末节；补丁脚本与原文件备份 `experiments/2026-11-11_fp32hess_charged_f0/wb97mv_aocache/`。
- 183 回归（默认路径）79 passed / 14 skipped / 0 failed。
- <gpu-host> 实跑（`race/oxocarb_cat_opt_03_fulda_aocache/`，同一帧、3 个方向）：

| 配置 | SCF | 每个位移梯度 | Hv 相对误差 vs gold |
|---|---|---|---|
| 热启动，无缓存 | 5.2 s（11 轮） | 8.0 s | 2.16e-3, 2.07e-3, 1.78e-3 |
| 热启动 + 缓存 | 2.6 s（11 轮） | **5.5 s** | 2.16e-3, 2.08e-3, 1.79e-3 |
| 冷启动 + 缓存 | 2.9 s（15 轮） | 5.7 s | 2.28e-3, 2.11e-3, 1.85e-3 |

- 开/关缓存的差分 Hv 相对差 5–10e-6、能量差 ≤ 7.5e-10 Ha（在 fp64_conv_tol 1e-7 的收敛容差内；不逐位相同的原因未查）。
- 剩下的 5.5 s：SCF 2.6 + 梯度 1.6 + `observables` 初始化约 1.3 s。全双侧 FD（42 个）≈ 3.9 min，该帧 NumFreq 118 s，仍慢约 2 倍。

### 8.8 同分子先验（驻点 H 作 H_base）零 QM 检验（2026-11-11 Claude，183；用户："可以试"）

脚本 `experiments/2026-11-11_fp32hess_charged_f0/prior_gold.py`，产物 `prior_gold/`（`frames.jsonl`、`summary.json`）、日志 `prior_gold.log`；546 个闭壳层位移构型全部配到驻点，36 进程 17 s。真值 = 位移构型 gold H；先验 = 同体系驻点 gold H；m 个双侧探针（随机 / H_base 低频本征向量）+ 可选的免费平移/转动关系（H t = 0、H(AR) = A g）；最小范数对称更新（fp32hess.recover，稠密模式，k=0）。比较投影频率（cm⁻¹）。

- 脚本自检：随机方向取满 3N、σ=0 → 误差 0.00 cm⁻¹。
- **位移构型的 H 和驻点 H 差很多**：|H − H_base|/|H| 中位数 0.29（位移 rms 中位数 0.069 Å）。只用驻点 H：频率 MAD 中位数 166–174 cm⁻¹，max 中位数约 700 cm⁻¹。
- 少数方向补不回来（tr=1，σ=0，MAD 中位数）：m=3 → 135–140，m=6 → 108–117，m=12 → 50–69 cm⁻¹；要接近 3N 个方向才收敛。Δ 是满秩的，最小范数更新在 m ≪ 3N 时没有用。
- 唯一实打实的节省是免费转动：低频本征方向取满 3N−6 + 免费平移/转动 → MAD 0.19、max 中位数 1.0 cm⁻¹，梯度数为 NumFreq 的 0.83 倍（中位数；N 越大比例越接近 1）。
- σ=1e-7 Eh/bohr 的模拟噪声几乎不改变以上数字。

结论（实测）：wave1 这种 σ=0.04 Å 的位移，驻点 H 不是可用的先验。

#### 未确认（Claude 推断）
- 先验必须随几何变化才可能有用，例如 ML 模型 Hessian（EFH v2 在训练邻域 H MAE 0.015 eV/Å²，约为 |H| 的 0.4%；但在新分子上 0.1–0.9 eV/Å²，见 CC-MACE 11-11 交接 §2）。是否能把方向数压到 m ≪ 3N 未测。

### 8.9 求快：并行 FD vs 解析 Hessian（2026-11-11 Claude，<gpu-host> 5090；用户："我们就要 解决 快速做hessian 的 任务 现在它不快"）

同一帧 CH₃OCH₂⁺（8 原子，def2-TZVPD，nao 159）；对照 = 该帧 gold NumFreq（ORCA，32 rank，118 s，另一台机器——跨机器，只看量级）。

| 做法 | 端到端 | 频率 vs gold（MAD / max） | 产物 |
|---|---|---|---|
| 并行 FD，pyscf_wb97mv（AO 缓存 + 热启动），3N−6 方向双侧 + 免费平移/转动，36 个梯度，4 个进程同卡 | 125 s（吞吐 3.2 s/梯度） | 0.93 / 3.56 cm⁻¹ | `parfd/oxocarb_cat_opt_03_w4b/` |
| 同上，8 个进程 | 210 s（5.6 s/梯度，CPU 24 核被分薄） | 0.93 / 3.56 | `parfd/..._w8/` |
| **解析 Hessian，gpu4pyscf 1.8.1，密度拟合（def2-universal-jkfit）** | **16.1 s**（SCF 4.0 + Hessian 12.2） | **0.83 / 3.13** | `analytic/oxocarb_cat_opt_03/` |
| 解析 Hessian，gpu4pyscf，不做 DF（第二次运行） | 88.3 s（SCF 18.6 + 69.8） | 0.75 / 2.87 | 同上 |

- 脚本：`parallel_fd_hessian.py`、`analytic_hessian.py`。gpu4pyscf 第一次在 5090 上运行 138 s（含首次编译），之后见上表。
- 并行 FD 仍有 1–3 次 `CUBLAS_STATUS_ALLOC_FAILED` 退回 CPU（每进程显存预算已设 0.8/(P+1)，未根治）。
- 协议身份：解析路线是 gpu4pyscf 的 ωB97M-V，不走 COSX；DF 版和非 DF 版能量差 9e-5 Ha；与 ORCA RIJCOSX gold 不是同一协议，E/F 不混池。网格：XC level 3，**VV10（nlcgrids）level 1 是我脚本里的设定**，未与其他设定比较。
- 实测结论：在这一帧上，gpu4pyscf DF 解析 Hessian 比并行 FD 快约 8 倍，比 gold NumFreq 的 118 s 快约 7 倍，频率误差与 ORCA 自己的双侧 FD 对 gold（0.91 / 3.73）同级。只测了 1 帧。

### 8.10 解析 Hessian 面板：33 个体系各 1 帧（2026-11-11 Claude，<gpu-host> 5090；用户："可以。。。"）

`analytic_batch.py`（每体系取 1 个闭壳层位移构型，优先无 flag、wave1；每帧一个子进程；可续跑）→ `analytic/panel_df/`（每帧 `run.log`、`H_gpu4pyscf.npy`、`result_gpu4pyscf_df.json`；`summary.json`；`summary_vs_numfreq.json` 加上了每帧 gold NumFreq 的 ORCA 墙钟）。设置：gpu4pyscf 1.8.1 RKS ωB97M-V/def2-TZVPD，DF def2-universal-jkfit，XC grids 3，nlcgrids 1，conv_tol 1e-10。33/33 成功，全程约 13 min。

- 耗时：4 原子 3.5–5.6 s，8 原子 7.5–11 s，13 原子 28–29 s，18–19 原子 90–93 s。该帧 gold NumFreq（ORCA，32–48 rank，CPU 节点）：32–1523 s。**加速比中位数 11.9×（9.0–27×）**——跨机器（一张 5090 vs 32–48 核 CPU 节点），只看量级。
- 精度（投影频率 vs gold）：MAD 中位数 1.74 cm⁻¹（0.80–3.51，acetaldehyde 例外 7.17），max 中位数 7.4 cm⁻¹；负模数一致 32/33。偏差较大的：阴离子（methyl⁻ 3.35/13.4、enolate⁻ 3.51/22.9、cyanomethyl⁻ 3.02/8.9）、allyl⁺ 3.07/28.0、acetaldehyde（around_saddle 帧）7.17/89.3 且负模数不一致。
- 误差来源未区分：协议差（PySCF DF + Becke 网格 vs ORCA RIJCOSX + DEFGRID2）、nlcgrids 1、DF 辅助基对弥散函数是否够、gold NumFreq 自身噪声，都可能；没有做区分性检验。参考自身噪声只在 1 帧上有数（ORCA 真实双侧 FD vs gold：0.91 / 3.73 cm⁻¹）。

### 8.11 误差来源区分（2026-11-11 Claude，<gpu-host>；用户："可以。。。"）

`analytic_discrim.sh` → `analytic/discrim/{nlc3,grids4,nodf}/<frame>/`，日志 `analytic/discrim.log`。面板最差 5 帧 + 对照 methylamine，每次只改一项（基线：DF、XC grids 3、nlcgrids 1）。频率 vs gold，MAD / max cm⁻¹：

| 帧 | 基线 | nlcgrids 3 | 不做 DF | **XC grids 4** |
|---|---|---|---|---|
| methyl⁻ | 3.35 / 13.4 | 3.31 / 13.2 | 2.80 / 11.4 | **2.09 / 5.5** |
| enolate⁻ | 3.51 / 22.9 | 3.38 / 21.8 | 3.37 / 22.4 | 3.43 / 20.7 |
| cyanomethyl⁻ | 3.02 / 8.9 | 3.15 / 9.2 | 3.10 / 9.0 | **1.94 / 5.4** |
| allyl⁺ | 3.07 / 28.0 | 3.13 / 28.2 | 3.26 / 29.0 | 2.69 / 23.9 |
| acetaldehyde（around_saddle） | 7.17 / 89.3，负模 2/1 | 6.66 / 81.8，2/1 | 6.49 / 80.9，2/1 | **4.38 / 46.2，2/2** |
| methylamine（对照） | 0.91 / 2.8 | 0.93 / 2.7 | 0.87 / 2.3 | 0.81 / 3.5 |

- 实测：VV10 网格和 DF 都不是主要来源；XC 积分网格是其中一个来源（level 3→4 在 3 帧上明显变好，耗时不增加：3–11 s）。enolate⁻、allyl⁺ 的 20–24 cm⁻¹ 在网格 4 下仍在，来源未定（候选：网格还不够、gold 自身网格/差分误差、COSX vs DF 的协议差）。
- 用户 2026-11-11 提供 `AQMR/HANDOFF_ORCA611.md`：ORCA 对 HF/DFT 有解析 Hessian（只有 VV10 一项数值差分），gold 用的是 NumFreq（位移点间复用上一点波函数作初猜、可按点群约化位移）。因此 §8.10 的"比 NumFreq 快 12×"不是对 ORCA 最快路线的比较；公平基线应加上 ORCA 解析 `Freq`，未测。

### 8.12 ORCA 解析 Freq 基线（2026-11-11 Claude，183；用户："可以"）

`orca_anfreq.py`（`! wB97M-V def2-TZVPD DEFGRID2 TightSCF Freq`，40 rank）→ `orca_anfreq/`。3 帧全部在输入检查阶段被 ORCA 6.1.1 拒绝（rc=25，0 s），`.out` 原文：

> WARNING: DFT-NL dispersion correction analytic Hessian not yet implemented: Please use !NUMFREQ instead!  ===> Skipping actual calculation

- 实测结论：ORCA 6.1.1 对 ωB97M-V（含 VV10）没有可用的解析 Hessian，只能 NumFreq；gold 用 NumFreq 是唯一选项。所以 §8.10 对 NumFreq 的加速比就是对 ORCA 在该泛函上最快路线的比较（仍是跨机器：一张 5090 vs 32–48 核 CPU 节点）。
- `HANDOFF_ORCA611.md` 第 7 条（"VV10 是解析里唯一的数值项"）与 6.1.1 的实际行为不符：6.1.1 直接拒绝，不做数值 VV10 混合。§8.11 末条"公平基线应加 ORCA 解析 Freq"据此作废。
