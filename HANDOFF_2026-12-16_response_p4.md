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
cd /home/ruigengji/AQMR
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
