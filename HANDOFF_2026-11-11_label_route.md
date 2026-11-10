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
- `run_m1 --h-base npz` 接口 + H_base 生成脚本(fulda,EFH v2 torch)— 等你授权 checkpoint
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
- gpu4pyscf 在 5090(fulda)的 kernel 可用性【2080 Ti 1.8.1 无 kernel 前科在案】
