# AQMR 共享电子响应 P3 与多后端准入 P4 交接

日期：2026-12-16。范围：P3 研究原型与 P4 能力/状态/外部适配层；不把实验性能力标为生产就绪。

## 1. P3 交付

| 文件 | 内容 |
|---|---|
| `src/aqmr/batch_response.py` | 一次参考 SCF 的共享响应上下文 |
| `src/aqmr/response_study.py` | 分块 CPSCF 研究驱动与原生/FD 对照 |
| `data/runspecs/response_study_example.toml` | 零计算 dry-run 与计算节点研究示例 |
| `tests/test_batch_response.py` | RKS 收缩公式、残差公式、study dry-run 离线回归 |

实现要点：

- 共享收敛参考态、`gen_vind`、显式二阶项 `de2`、H1 缓存和重叠导数。
- RKS/UKS 的 RHS 构造；UKS 仍为实验性。
- 按块调用 `cphf.solve` / `ucphf.solve`，记录算子调用数。
- 每列重算虚拟空间真实残差，不用块平均掩盖坏列。
- 按 PySCF `gen_hop` 公式收缩 `HV`；完整 H 明确标记为“constructed full Hessian”。
- 研究驱动支持块宽 1/2/4/8、原生 H 对照、FD HVP 对照、互易性检查。
- 单独报告 `partial_hessian / h1_and_operator / rhs / solve / contract` 时间。

**边界**：显式二阶项仍然构建，因此不能宣称“零 Hessian 成本”或“直接免费 HVP”。P3 是研究接口，不进入批量生产路径。

## 2. P4 交付

| 文件 | 内容 |
|---|---|
| `src/aqmr/batch_capabilities.py` | 后端能力分级与准入 |
| `src/aqmr/state_evidence.py` | RKS/UKS 电子态证据与序列检查 |
| `src/aqmr/r2scan_adapter.py` | r2scan_jax phase-1 能量/状态外部适配 |
| `data/runspecs/batch_energy_r2scan_example.toml` | energy-only 示例 |
| `tests/test_batch_capabilities_state.py` | 能力策略、UKS 态漂移、energy-only 回归 |

能力状态：

- `unsupported`：明确不支持，任何策略都拒绝。
- `experimental`：有代码路径，但未完成独立数值验收；开发策略可放行，严格策略拒绝。
- `verified`：在声明范围内已有验证证据。

当前边界：

- `pyscf_wb97mv`：RKS-only；UKS 明确拒绝。
- `r2scan_jax`：第一阶段 energy-only；梯度、原生 H、直接 HVP、响应算子全部 `unsupported`。
- `gpu4pyscf`：设备/方法相关能力保持 experimental；2080 Ti kernel 失败记录不外推。
- PySCF/GPU4PySCF UKS 原生与通用 FD 代码已扩为 experimental，真实验收前不得标生产。

UKS 状态证据包括：占据模式、S2、占据轨道、AO overlap、密度、能量、收敛与几何身份。跨几何轨道重叠不可验证时明确标记；默认不把不同几何的能量变化误判为翻态。

## 3. 运行

```bash
cd <repo>
export PYTHONPATH=src

# P3 dry-run：零 QM
python -m aqmr.response_study \
  --config data/runspecs/response_study_example.toml --dry-run

# P3 计算节点研究
python -m aqmr.response_study \
  --config data/runspecs/response_study_example.toml

# P4 r2scan energy-only dry-run：零 QM
python -m aqmr.batch_runner \
  --config data/runspecs/batch_energy_r2scan_example.toml --dry-run

# 计算节点离线回归
python -m pytest tests/test_batch_response.py \
  tests/test_batch_capabilities_state.py -q
```

## 4. 本轮验证

已执行：

- `py_compile`：P3/P4 新增与修改模块通过。
- import smoke：能力、状态、r2scan 适配、原生/FD、batch runner、response study 均通过。
- `PYTHONPATH=src python -m pytest tests/ --collect-only -q`：全库 133/133 收集成功。
- `response_study_example.toml --dry-run`：通过，H2O 计划 3 个随机方向、块宽 1/2/4/8。
- `batch_energy_r2scan_example.toml --dry-run`：通过，0 个点调用、0 个 Hessian label。
- `git diff --check`：通过。

未执行：

- 未运行 pytest。
- 未运行真实 CPSCF、UKS、r2scan_jax、GPU 或 ORCA。
- 未验证共享响应相对原生解析 H 的性能收益。

## 5. 下一步

1. 计算节点先跑离线回归。
2. P3 在小体系 RKS 上对比 `H_response @ V`、原生 `H @ V` 与 FD HVP；先看残差和正确性，再看块宽性能。
3. 只有同协议正确且固定资源总成本优于最快合格路径，才考虑进入生产。
4. UKS 单独做占据/S2/轨道一致性面板；不能把闭壳层 RKS 结果外推开壳层。
5. r2scan_jax 继续服务能量/态跟踪；梯度与 Hessian 必须等上游阶段验收后再开能力。

## 6. 2026-12-16 Claude 在 181 上的运行记录

用户原话："你跑吧"。日志在 `experiments/2026-12-16_response_p4/`，环境是 pyscf-env，`OMP_NUM_THREADS=16`。

| 运行 | 结果 |
|---|---|
| `pytest tests/test_batch_response.py tests/test_batch_capabilities_state.py -q` | 3 failed / 5 passed（`pytest_p3p4.log`） |
| `response_study_example.toml --dry-run` | 通过 |
| `response_study_example.toml` 真实运行 | 帧失败：`Electron number 3 and spin 0 are not consistent`（`example_h3.jsonl` 是 H3 单重态，3 个电子，不能当闭壳层算） |
| 同一协议换成 H2O（`response_study_h2o.toml` + `h2o.jsonl`，只改帧和输出目录） | 108 s 跑完（`study_h2o.log`） |

H2O 结果（B3LYP-D3BJ/def2-SVP，3 个随机方向）：

- `vs_native` 相对 L2 4.87e-5，maxabs 2.43e-5；块宽 1/2/4/8 一致。互易性 ≤2e-9。
- 算子调用：块宽 1/2/4/8 依次 32/21/9/9。solve 用时 0.28/0.24/0.19/0.18 s；prepare（含 partial Hessian）1.16 s；原生完整 H 1.96 s。
- 所有列都是 `residual_rel ≈ 1.0`、`converged: false`，与块宽无关。

发现的问题（当时都没改，修复见 §7）：

1. `batch_response._residual` 少了 (e_a−e_i)·x 对角项。PySCF `cphf.solve_withs1` 解的虚-占块方程是 (e_a−e_i)x + fvind(x) + (h1 − s1·e_i) = 0，代码只算了 fvind(x) + (h1 − s1·e_i)，所以残差恒约等于 |rhs|。`test_residual_uses_virtual_block_equation` 断言的也是这个漏项的公式。
2. `tests/test_batch_response.py:17-18` 夹具写了 `np.arange(9).reshape(3,3,3)`，形状不可能成立，有 2 个测试因此出错。
3. `batch_schema.py:110` 的多重度检查用 `mult−1 > 2·natm`，把 Fe²⁺ 五重态（单原子）判成非法，`test_energy_only_batch_dry_run_never_imports_r2scan` 因此失败。它也查不出 H3 单重态这种电子数奇偶不符的帧。
4. `data/frames/example_h3.jsonl` 的电子数和多重度不相容。
5. 与原生 H 差 2.4e-5 的来源没查（色散、CPSCF 容差或别的原因都有可能）。

## 7. 2026-12-16 修复记录

用户确认按上述方案修复。已改：

1. **残差公式**：`_residual` 在 RKS/UKS 虚-占块补回 `(e_a−e_i)x` 对角项，与 `cphf.solve_withs1` 的方程一致；测试断言同步改为完整方程。
2. **测试夹具**：`np.arange(9).reshape(3,3,3)` 改为 `np.arange(27)`。
3. **frame 校验**：改为 `n_e = ΣZ − Q`，要求 `mult≥1`、`mult−1≤n_e`、`n_e−(mult−1)` 为偶数；Fe²⁺ 五重态合法，H3 单重态在构造时拒绝。
4. **示例帧**：`data/frames/example_h3.jsonl` 替换为 `data/frames/example_h2o.jsonl`，所有示例配置改用 H2O。
5. **原生/共享差异归因**：PySCF `Hessian.kernel()` 在 `partial_hess_elec + hess_nuc` 后还会加 `get_dispersion()`；共享响应上下文漏了这一步。现通过 `build_explicit_hessian()` 同步加入色散 Hessian，并在 provenance 记录 `dispersion_hessian_included`。这与 H2O/B3LYP-D3BJ 上约 `2.4e-5` 的差异量级一致。

新增回归：

- 完整 CPSCF 虚-占块残差公式。
- 显式 Hessian 包含色散项。
- 电子数/多重度校验（H3 拒绝、H2O/Fe²⁺ 接受）。

验证状态：

- 登录节点只做静态编译、导入冒烟、测试收集和 dry-run。
- 本轮静态验证：`py_compile`/import smoke 通过；全库 133/133 收集成功；response study、native、FD、r2scan energy-only 四个示例 dry-run 均通过；`git diff --check` 通过。
- 真实 `pytest tests/test_batch_response.py tests/test_batch_capabilities_state.py -q` 与 H2O `response_study` 需在 181 重跑；重跑后应重点看残差 `converged` 是否恢复为 true，以及 `vs_native` 是否下降到 CPSCF 容差对应量级。

### 6.1 修复后在 181 上重跑（2026-12-16）

日志：`pytest_p3p4_rerun.log`、`study_rerun.log`。配置文件已换成 `data/frames/example_h2o.jsonl`。

- pytest：2 failed / 8 passed。
  - `test_residual_uses_virtual_block_equation`：`tests/test_batch_response.py:47` 写了 `np.arange(9).reshape(1,3,1)`，形状不成立，报 ValueError。
  - `test_residual_is_zero_for_an_exact_virtual_block_solution`：夹具用 `object.__new__` 建对象，没有设 `viridx`，`batch_response.py:176` 报 `AttributeError`。
  - 两个都是测试夹具的问题，真实运行路径会设 `viridx`。
- study（H2O，wall 9.5 s）：
  - 所有列 `converged: true`，`residual_rel` 在 1.1e-8 到 1.6e-7 之间。
  - `vs_native` 相对 L2 从 4.87e-5 降到 2.08e-5，maxabs 从 2.43e-5 降到 8.76e-6，块宽 1/2/4/8 一致。没有降到 CPSCF 容差（1e-9）的量级，剩下的差异来源没查。
  - 当前代码的 `de2` 已加上色散 Hessian（`dispersion_hessian_included`）。
  - 互易性 ≤2e-9。算子调用依次 32/21/9/9。

### 6.2 第二次修复与剩余差异归因（2026-12-16）

用户报告：残差已与 CPSCF 容差 1e-9 相符，但 `vs_native` 仍为相对 L2 2.08e-5、maxabs 8.76e-6；pytest 还有 2 个夹具失败。

已修：

- `test_residual_uses_virtual_block_equation`：`np.arange(9).reshape(1,3,1)` 改为 `np.arange(3)`。
- `_rks_contract_context`：补 `ctx.viridx = ctx.mo_occ == 0`。
- 新增 `native_hessian` 容差记录/设置回归，确认原生 H 与共享响应使用显式记录的 `conv_tol_cpscf`。

剩余差异的代码层归因：

- 色散项贡献可从两次日志定量：相对 L2 从 4.87e-5 降到 2.08e-5，maxabs 从 2.43e-5 降到 8.76e-6。即色散 Hessian 解释了约 2.79e-5 的相对 L2 差和 1.55e-5 的 maxabs 差。
- 剩余差异的首要嫌疑是 **CPSCF 有效容差不一致**：PySCF 原生 `solve_mo1` 默认 `mf.conv_tol_cpscf=1e-8`，且按原子块数放大为 `tol = conv_tol_cpscf × n_atoms_in_block`；共享响应此前显式使用 `1e-9`。H2O 单块下原生有效容差约为 `3e-8`。
- 另一个可能是原生原始 H 的非对称分量；共享 HVP 的互易性为 ≤2e-9，不能直接与原生原始 H 的反对称部分等同。

为直接判定，`response_study` 新增：

- `native_cpscf_tols` 原生容差扫描；
- `cpscf_tol_times_atoms` 有效容差记录；
- 原生 H `asym_max`；
- `vs_native_sym` 与 `vs_native_by_tol`；
- 显式二阶项 `max_memory` 口径，默认与原生 `Hessian.kernel()` 一致为 4000。

归因运行配置：

```bash
PYTHONPATH=src python -m aqmr.response_study \
  --config experiments/2026-12-16_response_p4/response_study_h2o_tol_sweep.toml
```

判定顺序：

1. 若 `vs_native_by_tol` 随原生容差收紧而下降，则剩余差异主要是原生 CPSCF 容差。
2. 若 `vs_native_sym` 明显小于 `vs_native`，则原始 H 反对称分量是主因。
3. 若两者都不解释，需再比较显式项分量和响应收缩，不应直接放宽验收阈值。

本轮静态验证：

- `py_compile` 与 import smoke 通过。
- 全库 `pytest --collect-only` 134/134 成功。
- `response_study_example.toml --dry-run` 通过。
- `response_study_h2o_tol_sweep.toml --dry-run` 通过，计划原生容差 1e-8/1e-9/1e-10。
- `git diff --check` 通过。
- 真实 pytest 与容差扫描 study 仍需在 181 重跑。

### 6.2 夹具修复后重跑 pytest（2026-12-16，181）

`pytest tests/test_batch_response.py tests/test_batch_capabilities_state.py -q` → 11 passed（`pytest_p3p4_rerun2.log`）。还没解决的：`vs_native` 相对 L2 2.08e-5 的来源。

### 6.3 剩余 2.08e-5 差异归因完成（2026-12-16，Claude，181）

用户原话："好了 你接手继续干"。文件都在 `experiments/2026-12-16_response_p4/`。

1. **容差扫描**（`response_study_h2o_tol_sweep.toml` → `study_tol_sweep.log`）：原生 CPSCF 容差 1e-8/1e-9/1e-10 下，`vs_native` 相对 L2 都是 2.0798e-5，只在 1e-12 量级上变化；`vs_native_sym` 是 2.11e-5；原生 `asym_max` 2.8e-6。§6.2 的判定 1、2 都不成立。
2. **PySCF 自己就不一致**（`decompose_gap.py` → `decompose_gap.log`）：同一个 mf，CPSCF 1e-10，PySCF `rhf.gen_hop` 与 `Hessian.kernel()` 相差相对 L2 2.37e-5、maxabs 1.40e-5；`kernel` 与 `hess_elec+hess_nuc+disp` 相差 1.6e-12。本仓 `contract` 与 `gen_hop` 逐行一致，所以差异出在 PySCF 两种收缩公式之间，不在 AQMR。差异矩阵满足平移不变、平滑，不是噪声。
3. **来源是 DFT 格点积分**（`decompose_gap_grid.py` → `decompose_gap_grid.log`，H2O def2-SVP，无色散）：

| 体系 | gen_hop−kernel 相对 L2 | maxabs | kernel 非对称 |
|---|---|---|---|
| RHF（无格点） | 1.1e-7 | 5.7e-8 | 5.9e-9 |
| B3LYP grid 3 | 2.37e-5 | 1.40e-5 | 2.8e-6 |
| B3LYP grid 5 | 5.2e-6 | 3.2e-6 | 9.6e-7 |
| B3LYP grid 7 | 8.8e-9 | 4.7e-9 | 3.5e-9 |
| B3LYP grid 9 | 9.1e-9 | 4.8e-9 | 4.1e-9 |

   不开 grid_response 时，`hess_elec`（只算下三角块再复制）与 `gen_hop`（对称化的 dme1）在有限格点上不等价，差异随格点加密消失。这一项小于设计稿 §4.3 记的解析 Hessian 格点权重不确定度（相对 ~1e-4）。
4. **AQMR 路径在 grid 7 上复核**（`response_study_h2o_grid7_fd.toml` → `study_grid7_fd.log`）：块宽 1/2/4/8 的 `vs_native` 相对 L2 是 0.8–2.0e-8，maxabs ≤9e-9，全部列收敛，互易性 ≤2e-9。**共享响应正确性确认。**
5. **与 FD HVP 对照**（grid 7，暖启动，conv_tol 1e-10/grad 1e-8）：h=0.005 时 `vs_fd` 相对 L2 2.58e-5，h=0.0025 时 8.45e-6（`study_grid7_fd_h0025.log`），比值 3.06，接近截断的 4。FD 侧截断主导，另有一个小底，没有定量（原始 FD 响应没落盘）。

结论：vs_native 对照应在同一个格点级别下解读；grid 3 下约 2e-5 的差是 PySCF 两种公式本身的格点不一致，不是 AQMR 的缺陷。没有设新阈值。

下一步（§5 第 3 条）：性能对比要换更大的体系，并且需要用户定方法和资源（见本节之后的计划）。

### 6.4 辛烷性能作业（2026-12-16 20:18 JST 在 183 上启动）

用户原话："跑"。按与 wcraft 商定的分配，用 183 的 24 核（OMP/MKL=24），GPU 归 wcraft。配置 `experiments/2026-12-16_response_p4/response_study_octane_perf.toml`：辛烷 B3LYP-D3BJ/def2-SVP grid 3，原生完整 H 对比共享响应 78 个随机方向，块宽 4/8/16。

- PID 记在 `experiments/2026-12-16_response_p4/pids.txt`：187077（bash 启动器）和 187078（python）。
- 20:21 时 187078 还在从 NFS 导入 PySCF（状态 `D`，RSS 在增长），没开始计算。
- `study_octane_perf.log` 只在结束时一次性写出 JSON，中途为空；报错看 `study_octane_perf.err`。
- 判断是否跑完：187078 已退出且 `.log` 非空。读结果时看原生 `total_s` 与各块宽的 prepare + solve 用时、`operator_calls`、`vs_native`。

### 6.5 辛烷性能结果（12-16 21:14 跑完，2026-12-22 Claude 读出）

183，24 线程，B3LYP-D3BJ/def2-SVP grid 3，78 个随机方向（= 3N）。`runs_octane_perf/study_report.json`。报告里各块宽的 `total_s` 不含 prepare，下表已加上。

| 路径 | prepare（显式二阶项 + H1） | 求解及其余（含残差复算） | 合计 | 算子调用 | vs_native 相对 L2 |
|---|---|---|---|---|---|
| 原生完整 H | — | — | **473 s** | — | — |
| 共享响应，块宽 4 | 277 s | 439 s | 716 s | 259 | 1.19e-6 |
| 共享响应，块宽 8 | 219 s | 317 s | 536 s | 111 | 1.19e-6 |
| 共享响应，块宽 16 | 223 s | 271 s | 494 s | 46 | 1.19e-6 |

- 正确性成立，但最快的一档仍比原生慢 4%。显式二阶项 + H1 就占约 220 s，这部分与方向数无关。
- 按 §5 第 3 条和 12-12 设计稿 P3 的退出条件：**保留原生实现，P3 不进生产。** 单次运行，没有重复计时。

## 8. 2026-12-22 Claude：P0–P2 首次真跑测试 + 四帧辨别实验准备

用户原话："好了 我们这个项目是时候继续往下推了"。目录 `experiments/2026-12-22_native_fd_discrim/`。

全库 pytest 首次执行：9 failed / 125 passed（`pytest_full.log`）→ 修复后 134 passed（`pytest_full_fixed.log`）。源码 bug：

| 文件 | 问题 |
|---|---|
| `batch_schema.py` | 坐标 −0.0 与 0.0 得到不同身份 |
| `batch_store.py` | 提交点 / H 时 `attempts/` 目录可能不存在 |
| `batch_executor.py` | 没建 attempt 目录，每个 FD 点都写盘失败；求解器构造失败时 `t0` 未定义 |
| `batch_planner.py` | 方向记录缺 `y`，质检 `KeyError` |
| `batch_runner.py` | 留出记录含 ndarray，发布时 JSON 序列化失败 |
| `batch_native.py` | `compute()` 引用未定义的 `actual_version`；版本检测只查 `gpu4pyscf`，实际包名是 `gpu4pyscf-cuda13x`，会拒绝运行；`grid_response` 只给了梯度，没给 Hessian |

测试夹具：ndarray 直接进 JSON、弹簧方向不沿键轴、没关留出点，共 3 处。

读码发现：gpu4pyscf 1.8.1 的解析 Hessian 支持 XC 格点响应（含 DF），默认关；11-11 的 33 帧面板没有开。CPU 版 PySCF 的 DF Hessian 忽略此开关（H2O 冒烟：开关两次的 H 只差 3.9e-10）。

四帧实验脚本 `discrim.py`（设计稿 12-12 §7）：每帧原生 H 开 / 关格点响应各一次，3 个方向 × 2 个步长 × 双侧共 12 个位移 SCF，每点各取开 / 关响应的梯度。181 上 H2O/def2-SVP CPU 冒烟通过（`smoke_181.log`）。正式四帧结果见 §8.1。

### 8.1 四帧辨别实验结果（2026-12-22，<gpu-host> 5090；用户："可以 给你 你跑"）

`run_5090/`（每帧 `result.json`、`arrays.npz`）、日志 `run_5090.log`、离线分析 `analyze.py` → `analyze.log`。4/4 成功，513 s。期间同卡有 GROMACS 作业，**耗时不可用作性能数据**。设置：gpu4pyscf 1.8.1，ωB97M-V/def2-TZVPD，DF，XC 3，NLC 1，conv_tol 1e-10 / grad 1e-8。

| 帧 | 原生 H·v vs 同协议 FD，最大偏差（Eh/bohr²），响应关 → 开 | vs ORCA gold 频率 MAD / max（cm⁻¹），关 → 开 | 负模数 gold / 关 / 开 |
|---|---|---|---|
| methylamine | 6.8e-4 → 7.8e-6 | 0.91 / 2.8 → 0.75 / 3.9 | 1 / 1 / 1 |
| enolate⁻ | 2.7e-3 → 1.1e-5 | 3.51 / 22.9 → 3.12 / 18.1 | 2 / 2 / 2 |
| allyl⁺ | 7.0e-4 → 5.6e-6 | 3.07 / 28.0 → 2.66 / 24.3 | 1 / 1 / 1 |
| acetaldehyde | 2.5e-3 → 6.1e-6 | 7.17 / 89.3 → 3.65 / 35.7 | 2 / 1 / 2 |

- **原生 DF Hessian（开 XC 格点响应）是自己梯度的正确导数**：四帧三方向两步长全部 ≤1.1e-5，低于开发筛查线 1e-4；h 减半偏差基本不变。平移残差 1e-3 量级 → ≤7e-10。VV10 响应因此也无需自研（设计稿 12-12 §5 的首要辨别项）。
- 11-11 面板（§8.10–8.11）关着格点响应；acetaldehyde 的负模数不一致由此而来，打开后一致。原生路径今后 `grid_response = true`（示例配置本来就这么写，但修复前没传给 Hessian）。
- （仅这四帧；33 帧面板不普遍成立，见 §8.2）剩余的 gold 差异几乎全在最软的 1–2 个模上（\|ν\| < 400 cm⁻¹）；其余模 MAD 0.53–1.76、max ≤5.7 cm⁻¹。
- gold 自身的转动恒等式残差 1.2e-3–2.7e-3，是原生（开）1.4e-4–3.1e-4 的约 4–19 倍。

未确认（Claude 推断）：剩余差异来自协议不同（网格、DF vs COSX）还是 gold 自身数值误差，没有区分；上面的转动残差只说明 gold 的数值自洽性较差，不能证明差异都归它。

### 8.2 33 帧面板，格点响应开（2026-12-22，<gpu-host> 5090；用户："开干"）

批量原生管线首次真实产出：33/33 `committed`，墙钟 712 s（计算 664 s）。`experiments/2026-12-22_panel33_gridresp/`：`panel33.toml`、`run/store/labels/`（33 份）、`analyze.py` → `analyze.log`、`summary.json`。协议同 §8.1（响应开）。没有设质量阈值，`committed` 只表示有限且收敛。对照 = 11-11 `panel_df`（响应关），同一批帧、同一质量与投影；与 ORCA gold 比频率：

| | 响应关（11-11） | 响应开 |
|---|---|---|
| MAD 中位 / 最差（cm⁻¹） | 1.74 / 7.17 | 1.32 / 3.65 |
| 最大误差 中位 / 最差 | 7.38 / 89.3 | 6.13 / 35.7 |
| \|ν\|≥400 的模：最大误差 中位 / 最差 | 4.59 / 15.8 | 4.13 / 15.2 |
| 负模数一致 | 32/33 | 33/33 |
| MAD≤1 且 max≤5 且负模一致（开发筛查，未定稿） | 2/33 | 4/33 |

- MAD 变好 29/33 帧，最大误差变好 26/33 帧；变差最明显的是 vinyl⁺（1.19/3.26 → 1.73/9.38）。
- 平移残差全部 ≤1.9e-9，转动残差 ≤2.4e-3。
- 开响应后仍偏大的：acetaldehyde 35.7、allyl⁺ 24.3、enolate⁻ 18.1、ethyl⁺ 15.2、tbu_min 13.6。硬模也有大误差的帧（ethyl⁺ 15.2、benzyl⁺ 10.1、methylamide⁻ 9.2、acetate⁻ 8.2），所以差异不只在最软模。
- 结论：响应开是正确设置，但与 ORCA gold 仍不等价，两套标签不能混用。剩余差异来源（协议 vs gold 数值误差）未区分。

过程中另修：`orca.py::read_engrad` 不认真实 ORCA 的 `Z x y z` 坐标行（夹具用了假格式），首次启动 33 帧全部在参考导入处失败、零计算（`run_fail1.log`）；已加回归，全库 135 passed。181 上读 `run/store` 会看到过期 NFS 视图，分析请在 <gpu-host> 上跑。

### 8.3 标签协议决定（2026-12-22）

选项原文："A. 单独发布一套 DF 标签" / "B. 必须复现 ORCA NumFreq"。用户原话："A"。对应设计稿 12-12 §7"需要定稿的三个选择"第 1 条。扩量准备在 `experiments/2026-12-22_df_labels_wave1/`（`prepare.py`、`make_configs.sh`）。

### 8.4 网格收敛（2026-12-22，<gpu-host> 5090；用户："1 你先跑一下  现在应该全空"）

6 帧（vinyl⁺、enolate⁻、acetaldehyde、ethyl⁺、methylamine、allyl⁺），`run_grid.sh`、`analyze_grid.py` → `analyze_grid.log`。18/18 成功。取 6 帧中的最差值：

| 对比 | 频率 MAD / max（cm⁻¹） | 梯度最大差（Eh/bohr） | 转动残差 |
|---|---|---|---|
| XC 3 vs XC 5（NLC 1） | 0.38 / 3.57 | 1.2e-5 | 3.1e-4（XC 3） |
| XC 4 vs XC 5（NLC 1） | 0.07 / 0.58 | 1.6e-6 | 5.6e-5（XC 4） |
| NLC 3 vs NLC 1（XC 3） | 0.03 / 0.26 | 1.4e-6 | 几乎不变 |

- 单帧计算时间（不含首帧 vinyl⁺ 的预热）合计：XC 3 42.1 s，XC 4 46.2 s（+10%），XC 5 51.5 s（+22%）；NLC 3 156 s（约 3.7 倍）。
- **选定 XC 4 / NLC 1**（Claude 按上表选，用户未单独批）。
- 与 ORCA gold 的差随我方网格几乎不动（XC 5：enolate⁻ 19.4、allyl⁺ 23.7、acetaldehyde 39.3、ethyl⁺ 15.4 cm⁻¹）→ 不是我方 XC / NLC 网格造成的。剩余候选：COSX、ORCA 网格、NumFreq 数值误差、两边实现差异，未区分。
- 全量配置 `all.toml`（663 帧，XC 4 / NLC 1）已干跑通过，**未启动**。

### 8.5 原生 Hessian 的 GPU 优化调查（2026-12-23，Claude；用户："我们研究研究可以 是不是再hessian 矩阵时候gpu计算优化优化"）

只读了代码和已有计时，**没改算法、没跑新计算**。对象：gpu4pyscf 1.8.1 原生 DF Hessian，协议同 `all.toml`。

- 33 帧面板计时：Hessian 549.5 s / 总 664.2 s = 83%，SCF 13%，梯度 4%。
- 663 帧按面板（XC 3）各尺寸均值外推约 4.1 h，其中 14 / 18 / 19 原子的 106 帧占 61%；XC 4 另加约 10%（§8.4）。
- 读码发现（`gpu4pyscf/hessian/rks.py`），CPSCF 每次算子调用：
  1. `get_veff_resp_mo` 重算零阶 `cache_xc_kernel`（rho、fxc）；`nr_rks_fnlc_mo` 重算零阶 rho、omega 导数和 O(N²) 的 `UWABCE`。都只依赖参考态，可缓存，不改数值定义。
  2. XC 与 VV10 响应逐方向建 nao×nao 矩阵再投到 MO；VV10 的一阶密度也用整块 nao×nao 密度矩阵，没用低秩 `mo1`。可直接在占据轨道上收缩。
  3. VV10 响应核 `VXC_vv10nlc_hess_eval_f_t` 输入输出都是 FP64，每次 3N 个方向 × 格点对。`pyscf_wb97mv` 的 FP32 核只有基态，响应核要新写。
- 由 NLC 1 / NLC 3 计时反推，5–8 原子的 VV10 格点对部分至少占 Hessian 的约 26–33%（nwchem 剪裁、假设纯平方增长）；大分子占比未测。
- 分项计时脚本 `experiments/2026-12-23_hessian_gpu_profile/profile_hess.py`。181 的 2080 Ti 冒烟失败（`no kernel image is available`，`smoke_181.log`），脚本的 Hessian 部分还没有真跑过。
- 下一步：在 5090 上跑分项计时，按占比决定先改哪项。改动放 `src/aqmr`，不动 `pyscf-env`。

#### 8.5.1 GEMM 部分（2026-12-23，Claude；用户："主要是啊  一个问题叫做 矩阵gemm 的哪些大家可以优化优化是吧 啥的"）

文件在 `experiments/2026-12-23_hessian_gpu_profile/`：`gemm_count.py`（计算量）、`gemm_bench.py`（181 2080 Ti，只用 CuPy，benzyl⁺ 维度，随机数据）。

CPSCF 每次算子调用的 FP64 GEMM 计算量（不计 AO 筛选，是上限；benzyl⁺：nao 322、nocc 24、42 个方向）与单块实测：

| GEMM | 占比 | 占据轨道收缩后计算量 | 单块 ms：现状 FP64 → 改写 FP64 → 改写 FP32 |
|---|---|---|---|
| XC 建 V（1 次 GGA + 3 次 tau，nao×nao） | 47% | 1/13.4 | 572 → 39 → 2.4 |
| VV10 响应密度（`eval_rho(hermi=0)`，D·ao 与 Dᵀ·ao 各一次） | 21% | 1/6.7 | 214 → 27 → 2.5 |
| VV10 建 V（2 次 nao×nao） | 21% | 1/6.7 | 未测 |
| DF-K（SR + LR） | 7.5% | 不变 | 58 → 53 → 2.8（半变换） |
| XC 响应密度（已用 mo1） | 3.5% | 不变 | 未测 |

- 三个体系合计计算量降 4.8–5.4 倍。改写与原式一致到 1e-15；FP32 与 FP64 差 5–7e-7。
- `pyscf-env` 装了 cuTENSOR 2.8.1，但加载器找不到 `libcutensor.so.2`，gpu4pyscf 退回 `cupy.einsum`。设 `LD_LIBRARY_PATH=<site-packages>/cutensor/lib` 即可加载，不改环境；这组测试里只快 0–12%。
- 未测：GEMM 占 Hessian 墙钟的比例、5090 上的倍数、真实 AO 筛选下的倍数。O(N²) 的 VV10 格点对核不是 GEMM，不在此表。

#### 8.5.2 GEMM 改写对拍与 FP32 核（2026-12-23，Claude；用户："好了 他们空了吧 开干"、"aqmr 开干"（后者由另一窗口转述））

代码 `src/aqmr/gpu_response.py`（不动 `pyscf-env`）：`install(hobj)` 换掉原生 DF Hessian 的 `gen_vind`，零阶量缓存 + 占据轨道收缩 + 方向批量 GEMM。只支持 RKS 杂化、单卡，其余情况返回 False、走库里原实现。批量打标的开关已备好：协议里写 `fast_response = "fp64"` 或 `"fp32"`（`batch_native.py`），不写就是库里原路径、协议身份不变；写了会得到新的协议身份，与原标签分开存。实际用的是哪条记在 provenance。全库 135 passed；开关本身还没在 GPU 上经批量管线跑过。是否切换由用户定。

<gpu-host> 5090 独占，协议同 `all.toml`，`profile_hess.py` → `profile_5090.log` / `.json`，每版单次计时，含分项同步开销：

| 帧 | Hessian 旧 → 新（s） | 加速 | CPSCF 旧 → 新（s） | H 最大差（Eh/bohr²） |
|---|---|---|---|---|
| acetaldehyde（7） | 8.15 → 6.03 | 1.35 | 3.86 → 1.74 | 2.8e-12 |
| benzyl⁺（14） | 52.78 → 35.16 | 1.50 | 31.20 → 13.57 | 1.1e-11 |
| dmb⁺（19） | 86.51 → 51.93 | 1.67 | 56.50 → 21.91 | 6.0e-12 |

- 三帧的 CPSCF 迭代向量数新旧相同。新版 dmb⁺ 里 VV10 核 `f_t` 占 42%（21.64 s，其中 CPSCF 之外的 H1 和显式二阶项各调用一次）；partial 17.8 s、H1 12.2 s 没动。
- FP32 核：`install(hobj, nlc_fp32=True)`，只把 CPSCF 里 VV10 的格点对求和换成 FP32（块内 FP32、块间 FP64），逐点部分仍 FP64。181 上 `check_ft.py`：FP64 版与 PySCF CPU `_vv10nlc` 中心差分差 4.3e-6 / 1.1e-6（步长减半降到 1/4），FP32 与 FP64 差 1.2e-8。
- 2080 Ti 核速度：FP32 每次 4 个方向 6.8e10 对·方向/s，8 个 4.4e10，16 个 2.5e10（寄存器 70 / 114 / 196）；FP64 8 个方向 1.05e10。
- 5090 上早先一次微基准 110 s 没输出：没有直接证据；`fp32_5090.py` 启动时导入用了 94 s，进程停在 `rpc_wait_bit_killable`（等 NFS），很可能是同一原因。

#### 8.5.3 FP32 的 5090 对拍（2026-12-23 12:16–12:21，Claude；用户："开干"）

`fp32_5090.py` → `fp32_5090.log`、`fp32_5090/`（`result.json`、每帧 FP64 / FP32 的 H）。GEMM 新版 FP64 对 FP32，单次计时，独占：

| 帧 | Hessian FP64 → FP32（s） | CPSCF 内 `f_t`（s） | H 最大差（Eh/bohr²） | 对最旧原版（§8.5.2，另一次运行） |
|---|---|---|---|---|
| acetaldehyde（7） | 6.05 → 4.93 | 1.28 → 0.18 | 5.6e-12 | 8.15 s，1.65 倍 |
| benzyl⁺（14） | 35.14 → 26.95 | 9.56 → 1.39 | 6.6e-12 | 52.78 s，1.96 倍 |
| dmb⁺（19） | 51.91 → 38.84 | 15.52 → 2.46 | 1.4e-11 | 86.51 s，2.23 倍 |

- 四个体系（含 H2O，差 1.0e-11）的 CPSCF 迭代向量数 FP64 / FP32 完全相同，不需要另加 FP64 收尾。
- 5090 核速度：FP32 每次 4 个方向 4.35e11 对·方向/s，8 个 3.06e11；默认 4。
- H2O 上 FP32 反而慢（1.45 → 1.66 s），含首次编译。
- 剩余大头：dmb⁺ 的显式二阶项约 17.8 s、H1 约 12.2 s（§8.5.2 分项，这次没动）。
- 没做：`fast_response` 经批量管线在 GPU 上跑一次；663 帧是否打开由用户定。


#### 8.5.4 显式项 / H1 加速、多卡、热启动（2026-12-23，Claude；用户："你只 负责 干代码 别他妈跑 nfs 炸了"、"整体 补一补  代码补好了 再说"）

2026-12-23 19:26 装入，19:30–19:37 在 <gpu-host>（5090）对拍通过（用户："<gpu-host>开测"）。`check_explicit.py`，日志 `check_explicit.log`，数据 `check_explicit.json`，协议同 `all.toml`，各跑一次：

| 帧 | 版本 | Hessian 总 | partial | h1 | cpscf | 对库里 | H 最大差（Eh/bohr²） |
|---|---|---|---|---|---|---|---|
| benzyl⁺（14 原子） | 库里 | 52.78 s | 13.73 | 7.82 | 31.21 | 1 | — |
| | FP64 | 27.92 s | 12.86 | 1.61 | 13.44 | 1.89x | 9.4e-12 |
| | FP32 | 16.85 s | 9.98 | 1.61 | 5.25 | 3.13x | 6.9e-12 |
| dmb⁺（19 原子） | 库里 | 86.35 s | 17.77 | 12.20 | 56.37 | 1 | — |
| | FP64 | 39.87 s | 16.35 | 1.75 | 21.75 | 2.17x | 4.1e-12 |
| | FP32 | 22.29 s | 11.83 | 1.76 | 8.70 | 3.87x | 7.1e-12 |

比上一版 FP32（当天上午：26.95 / 38.84 s）再快 1.60 / 1.74 倍。h1 里的 XC、VV10 已挪到 partial 里一起算，两列要合起来看。多卡、热启动、`--shard` 还没在真实批量里跑过。

| 文件 | 改动 |
|---|---|
| `gpu_response.py` | `install()` 现在还替换 `partial_hess_elec` 和 `make_h1` 的 XC、VV10 部分（只在 `grid_response=True` 时；DF-JK 仍是库里的）。partial 和 h1 输入相同的量只算一次，h1 直接取 partial 里算好的结果。f_t 与 EUW_with_weight1 合并为一次格点对求和（库里共 4 次），`nlc_fp32=True` 时用 FP32。固定势的二阶项和 H1 都用占据轨道写，不建 nao×nao 矩阵。CPSCF 的 ao、C^T·ao 跨迭代缓存（≤ 可用显存 1/4） |
| `batch_executor.py` | `NativePool`：每个 worker 进程绑一张卡，大帧先发；store / ledger 只由主进程写 |
| `batch_native.py` | `warm_start`：同系列（帧名去掉末尾数字，且原子、电荷、自旋相同）上一帧的占据轨道，在新重叠矩阵下正交归一后作初猜；不收敛则用默认初猜重来；来源记在 provenance `init_guess` |
| `batch_runner.py` | `[resources] max_workers > 1`（配 `gpu_ids`）开多卡；`[path] warm_start = true` 开热启动；`--shard I/N` 多节点分片，各写 `<root>/shard_IofN`（不读未分片目录里已有的标签，没有合并工具）。都不写则行为不变 |
| `check_explicit.py`（实验目录） | 库里 / 新 FP64 / 新 FP32 整个 Hessian 对拍，分 partial、h1、cpscf 计时；`--h2o` 冒烟 |

- 本地核对（numpy 代替 cupy，3 原子玩具体系，FP64）：显式二阶项与能量有限差分差 7e-8（XC，最大元 5.3）、3.5e-10（VV10，最大元 0.01）；H1 差 1.7e-9、1.3e-11。CPSCF 缓存版与旧版逐位相同。进程池、热启动投影用桩模块核对过。
- 显式项用 FP32 的误差直接进 H，不像 CPSCF 那样只影响响应；上表 fp32 行已覆盖这一项。
