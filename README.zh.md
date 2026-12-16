# AQMR — 自适应量子化学分子响应

[English](README.md) | [简体中文](README.zh.md)

AQMR 做面向振动精度的自适应量子化学响应计算:给定几何、方法和谐振动精度目标,自动决定**在哪些方向、以什么差分步长、什么计算配置**做梯度响应,并对每一步的误差来源(截断 / 求解 / 系统 / 分支)在线归因。

本仓库合并了这条研究线的两层:

- **根目录 — `aqmr`**:自适应控制层(探测、诊断、决策表、预算、闭环)。设计稿:[DESIGN_DRAFT.md](DESIGN_DRAFT.md)(v0.2)。
- **`fp32hess/`** — 引擎层:FP32-first、FP64-on-demand 的结构化 QM Hessian 与振动求解器(ODLR/HODLR/HSS 结构、matrix-free HVP 探测、局部模式迭代求解)。

## 当前主线(2026-11-11/12):带电体系 Hessian 标签生产

研究重心已落到**为 CC-MACE 带电/多电子态线生产 ωB97M-V/def2-TZVPD 级 Hessian 训练标签**(1k–5k 构型):

- 路线设计:[FP32HESS 带电标签恢复路线](FP32HESS_CHARGED_LABEL_ROUTE_2026-11-11.md)(v0.1,着色探针 + holdout + 刚体方向);上游衔接:[CC-MACE 桥方案](CC_MACE_BRIDGE_PLAN_2026-10-30.md)(P1/P2 总闸门:少方向恢复只有在同精度且总成本有收益时才进入批量供应)。
- **关键实测**(详见 [HANDOFF_2026-11-11_label_route.md](HANDOFF_2026-11-11_label_route.md)、`experiments/2026-11-11_*`、`experiments/2026-11-12_hessian_algorithm_study/`):
  - `pyscf_wb97mv` 加 AO 缓存(默认关):每位移梯度 8.0 → **5.5 s**(热启动);183 回归 79 passed。
  - **驻点 H 先验:实测不可用**(负结果)。σ=0.04 Å 位移构型与驻点的 H 差异太大(|H−H_base|/|H| 中位 0.29),最小范数更新要 m ≈ 3N 个方向;唯一实打实的节省是免费平移/转动(梯度数 0.83×)。
  - **单帧速度赛**(CH₃OCH₂⁺,8 原子):gpu4pyscf 1.8.1 密度拟合**解析 Hessian 16.1 s**(频率对 gold MAD 0.83 cm⁻¹),并行 FD 125 s,ORCA NumFreq 118 s(跨机器,只看量级);33 体系面板 33/33 约 13 min。
  - 成本模型修正(11-12):ORCA NumFreq 的 3.7 s/梯度是吞吐折算,单梯度延迟需另测;同机整任务 ORCA NumFreq 159 s、AQMR×pyscf_wb97mv 771 s、PySCF CPU 解析 1278 s。
- **算法研究结论(11-12,[RESEARCH.md](experiments/2026-11-12_hessian_algorithm_study/RESEARCH.md))**:近期做"位移点直接进最终算子 + SCF/梯度共享已建数据 + 固定资源位移并发";后续主线是"一次参考 SCF + 共享算子的批量电子线性响应";**少探针恢复暂不优先**(着色数中位 = 原子数,先验与稀疏假设没有数量级优势)。

## 闭环(自适应层)

每轮:探测 → 诊断(五个估计子:截断 T̂、配置差 Ê、能量–梯度一致性、对称性、斜率检验)→ 中间重拟合 + 留出残差触发 ADD_PROBE + 负曲率本征矢跟进(O1NumHess 协议)→ 决策表(§7.4)。`static = true` 的 runspec 走冻结配置基线(F3 配对实验的对照腿)。

## 布局

```
src/aqmr/           units、config(PrecisionMode p_ref/p_strict/p_fast)、systems(xyz + fp32hess.geom 适配)、
                    synth(合成基真 + 误差注入)、backends(PySCF/GPU4PySCF/合成/回放)、
                    response(y(v;h,p) 双侧/单侧/四点,逐调用 JSONL 日志)、directions(刚体/呼吸/随机/
                    廉价 Hessian 子空间)、state(电子态一致性)、diagnostics、recovery(全笛卡尔/
                    先验最小二乘/fp32hess 适配)、vib(质量加权、投影频率)、metrics(分频段 MAD/Max、
                    ZPE、RRHO/qRRHO、成本账本)、controller、runner(CLI、manifest)
fp32hess/           引擎子树(src、tests、scripts、docs、experiments)
tests/              离线测试(纯 numpy/scipy;估计子验证 + 闭环端到端)
tests_integration/  集成测试(需 pyscf + 计算节点,用户执行)
data/xyz/           优化几何输入;data/runspecs/ 运行规格模板(B1 自适应 / BASE 冻结基线)
scripts/            thermo_check.py 等对拍打印脚本
experiments/        带日期实验记录(标签路线的全部实测出处)
```

`aqmr` 经守卫适配器使用 `fp32hess`(环境变量 `FP32HESS_SRC`);从本合并仓工作时指到仓内副本:`export FP32HESS_SRC=/path/to/AQMR/fp32hess/src`。

## 快速开始

```bash
# 离线套件(纯 numpy;任何机器;先跑这个)
python -m pytest tests/ -q

# 集成套件(计算节点)
python -m pytest tests_integration/ -q

# 干跑(登录节点安全:零梯度调用,只写 manifest)
python -m aqmr.runner --spec data/runspecs/example_b1_c8.toml --dry-run
```

不装包也能跑(tests/conftest.py 把 `src/` 挂进 `sys.path`);要装就 `pip install -e .`。

## 批量 Hessian 打标(P0–P2,2026-12-16)

新增独立的批量管线,不改变原有 `aqmr.runner` 单帧自适应链路:

```bash
# 干跑:只解析身份/协议并写计划,零 QM、零 GPU
PYTHONPATH=src python -m aqmr.batch_runner \
  --config data/runspecs/batch_native_example.toml --dry-run

# 计算节点执行(示例协议,生产前须先做原生/ORCA 与 FD 配对验收)
PYTHONPATH=src python -m aqmr.batch_runner \
  --config data/runspecs/batch_native_example.toml

# A2g 批量有限差分
PYTHONPATH=src python -m aqmr.batch_runner \
  --config data/runspecs/batch_fd_example.toml
```

- P0:`batch_schema/store/budget` — 完整协议与 frame/reference/point 身份、内容校验、点缓存、单写者原子提交、冲突拒绝、故障恢复、调用/成本账本。
- P1:`batch_native/batch_quality` — GPU4PySCF/PySCF RKS 同帧 E/F/H、ORCA EnGrad+NumFreq 导入、原始非对称与逐轴平移/转动/方向质检。
- P2:`batch_fd/planner/executor/runner` — A2g/staged、双侧/单侧/四点模板、刚体补列、成对持久预算、spawn 多进程/多 GPU 配额、失败隔离与断点续跑。
- 产物在 `runs/<batch>/store/`:逐点 NPZ、Hessian 数组、label NPZ、manifest、attempt 与 ledger。只有 `status=committed` 的 label 进入训练清单;`quarantined` 保留用于复核。
- P3 共享电子响应与 P4 UKS/r2scan_jax **未在本轮实现**;当前后端遇到 UKS 会明确拒绝。

详细边界与验证记录见 `HANDOFF_2026-12-16_batch_p0_p2.md`。

## 共享电子响应研究(P3)与多后端准入(P4,2026-12-16)

```bash
# P3:零计算 dry-run;实跑在计算节点,输出 prepare/solve/contract、真实残差、
# 原生 H 与 FD HVP 对照。它不发布训练 label,也不预设共享响应更快。
PYTHONPATH=src python -m aqmr.response_study \
  --config data/runspecs/response_study_example.toml --dry-run

# P4:r2scan_jax phase-1 只做能量/UKS 状态证据,不产梯度/Hessian
PYTHONPATH=src python -m aqmr.batch_runner \
  --config data/runspecs/batch_energy_r2scan_example.toml --dry-run
```

- `batch_response.py`：一次参考 SCF、共享 `gen_vind`、显式二阶项/H1 缓存、RKS/UKS RHS、分块 CPSCF、逐列虚拟空间真实残差、HV 收缩与完整 H 构造标记。
- `response_study.py`：块宽 1/2/4/8、算子调用数、prepare/solve/contract 计时、原生 H/FD HVP 对照和互易性检查。
- `batch_capabilities.py`：每个后端按 `unsupported / experimental / verified` 声明能量、梯度、原生 H、直接 HVP、响应算子、状态证据、重启、UKS；严格策略只允许 verified。
- `state_evidence.py`：占据模式、S2、轨道/密度证据与 UKS 位移点序列检查；跨几何轨道重叠不可验证时明确标记，不伪造通过。
- `r2scan_adapter.py`：外部 r2scan_jax 能量适配器;其第一阶段明确无梯度/Hessian,因此只能进入 `energy_only`。
- UKS 原生/通用 FD 路径已扩为实验性;真实数值验收前不得标为生产就绪。

详细边界见 `HANDOFF_2026-12-16_response_p4.md`。

## 状态与纪律

- 自适应层代码与测试于 2026-10-18 全量写完(登录节点仅静态验证);10 月末起实跑与验收全部在标签主线下进行,逐项记录见各 HANDOFF 与 `experiments/`。验收清单:[HANDOVER.md](HANDOVER.md);历史状态:[STATUS.md](STATUS.md)。
- 登录节点不跑任何计算与测试。
- 所有阈值/预设均为候选(设计稿 §13 决策点 ★D1–★D8);`p_fast` 是占位档。
- 后端关系(只读接入):默认 CPU PySCF;`pyscf_wb97mv` / `r2scan_jax` 的梯度接口核实(A0)后再接。

## 许可证

MIT——见 [LICENSE](LICENSE)。
