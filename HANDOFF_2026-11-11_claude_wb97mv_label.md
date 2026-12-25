# 交接：AQMR × pyscf_wb97mv 打 Hessian 标签 —— 2026-11-11（Claude）

## 必读（开工前全部读完）

| 文件 | 为什么要读 |
|---|---|
| `AQMR/DESIGN_DRAFT.md` | **项目目的地**。方法 M（含全部算子近似）固定，AQMR 只做方向/步长/配置/恢复的调度与诊断，加速要和同一 M 的常规双侧差分比。本会话前半段没读它，导致大量跑偏 |
| `AQMR/CLAUDE.md` | 环境（pyscf-env 按生产环境对待）、pyscf_wb97mv 改动授权与"已有文件在 183 上改" |
| 本文件 §1–§4 | 现状、用户原话、改了什么、没做什么 |
| `pyscf_wb97mv/HANDOVER.md` + `STATUS.md` 末节 | 梯度引擎（方法 M 的实现）：分阶段 GPU SCF、sgx_grid_response 必须关、本会话加的 `cache_ao` |
| `AQMR/HANDOFF_ORCA611.md` | 用户写的 ORCA Hessian 做法（注意 §8.12：6.1.1 对 ωB97M-V 拒绝解析 Freq） |
| `CC-MACE/docs/HANDOFF_2026-11-11_charged.md` §3A | gold 标签库（ORCA ωB97M-V NumFreq）在哪、协议、总索引 `gold_index.json` |
| `AQMR/HANDOFF_2026-11-11_label_route.md` §8–§8.12 | 本会话全部实测数据的明细；其中 §8.9–§8.11（gpu4pyscf DF 解析 Hessian）**换了方法，不在目标内，不要接着做** |

## 1. 目标（用户原话，2026-11-11，逐字）

- "我们这个项目主要是 加速 hessian计算"
- "就是前面的 ωB97M-V 基本上被我 opt完了 。。。  就剩下hessian 叫你这个项目处理"
- "ωB97M-V  这个 我们不变的。。。  因为 对面 dataset 是 固定的 啊 我们只要算 hessian"
- "可以  同意 就是本质上 吧俩 项目叠到一起的 新玩意儿是吧"（同时批准在 pyscf_wb97mv 里加 AO 缓存）
- "错  我说了 用 两个 项目 配合打出来的合并东西   现在你甚至没比较 传统orca 或者是 pyscf  是吧"
- "我现在就要 打一个 标的 他妈方法"
- 范围："对的 不做 自由基"（只做闭壳层单重态）
- 机器："你们 能不能 不要全挤在 181.。。"；"他妈的 183空的"

## 2. 现状（实测）

**AQMR 已能用 pyscf_wb97mv 打出 Hessian 标签（1 帧）。**

- 命令（<gpu-host>，24 核 + 5090）：`cd AQMR && PYTHONPATH=src OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1 <home>/miniforge3/envs/pyscf-env/bin/python -m aqmr.runner --spec data/runspecs/label_oxocarb_wb97mv.toml --out-root experiments/2026-11-11_label_wb97mv`
- 配置：静态全笛卡尔双侧（`initial_set=cartesian`、`recovery=full_cartesian`、`static=true`），h=0.005 bohr，工作模式 p_fast = pyscf_wb97mv 生产配置（分阶段 GPU SCF + FP64 收尾 + GPU K + cache_ao + 热启动）。
- 产物：`experiments/2026-11-11_label_wb97mv/aqmr-LABEL-charged-oxocarb_cat_opt_03-20261111-0/`（`H.npy`、`calls.jsonl`、`cost.json`、`report.json`、`manifest.json`）。
- 结果（帧 CH₃OCH₂⁺，wave1 `w1_config:oxocarb_cat_opt_03`）：
  - 48 个梯度，单进程顺序，**总墙钟 309 s**（gold ORCA NumFreq 118 s，32 rank，另一台机器）。
  - 对 gold NumFreq：投影频率 MAD 0.81 / max 3.60 cm⁻¹，负模数 1/1；逐元素 MAD 0.0104 / max 0.113 eV/Å²，相对 Frobenius 1.9e-3。对照：同帧 ORCA 自身真实双侧 FD 对 gold 为 0.91 / 3.73 cm⁻¹。
- 结论：这一帧标签正确（与 gold 的差在 gold 自身 FD 噪声量级）；**还不快**（309 s vs 118 s）。

## 3. 本会话改动（文件清单）

AQMR（commit 草稿未写，等用户说）：
- `src/aqmr/backends.py`：末尾新增 `PyscfWb97mvBackend`（RKS only；float_path `staged-fp32` → pyscf_wb97mv StagedSCF，`fp64` → 原版 CPU；梯度照 pyscf_wb97mv `dm_grad_common.observables`，sgx_grid_response=False）。
- `src/aqmr/runner.py`：`make_backend` 加 `"wb97mv"`。
- `src/aqmr/systems.py`：REGISTRY 加 `oxocarb_cat_opt_03`（Q=+1）；`data/xyz/oxocarb_cat_opt_03.xyz`（取自 gold `.hess` 的 `$atoms`）。
- `data/runspecs/label_oxocarb_wb97mv.toml`：上面那次运行的配置。
- 修 ZCode 脚本的 bug：`experiments/2026-11-11_octane_spectrum_compare/compare_octane_runs.py`（runs 路径）、`experiments/2026-11-11_p0_relabel_bridge/validate_recovery_sim.py`（n_neg_true）、`experiments/2026-11-11_fp32hess_charged_f0/count_colors.py`（o1nh 单位）。
- `experiments/2026-11-11_fp32hess_charged_f0/` 下一批探索脚本与产物（明细见 label_route §8）。
- `AQMR/CLAUDE.md`：pyscf_wb97mv 改动授权一行。

pyscf_wb97mv（用户批准）：`gpu/install.py`、`gpu/xc.py`、`gpu/vv10.py` 加可选 `cache_ao`（默认关）；原文件备份与补丁脚本在 `AQMR/experiments/2026-11-11_fp32hess_charged_f0/wb97mv_aocache/`；记录在 `pyscf_wb97mv/STATUS.md` 末节。183 回归 79 passed / 14 skipped / 0 failed（默认路径）。

memory：`<home>/.claude/projects/-home-<user>-AQMR/memory/read-design-before-handoff-work.md`（未经用户要求写的，用户问过"你为什么动memory"，是否删除未定）。

机器：2026-11-11 本交接写成时，183、<gpu-host> 上没有本会话的进程，<gpu-host> GPU 空闲。

## 4. 没做的（下一步按这个顺序）

1. **同赛道三方比较**（用户要求，未做）：同一台机器、同几帧，比 墙钟 + 频率：
   (a) AQMR × pyscf_wb97mv（本方案）；(b) ORCA NumFreq（gold 协议；ORCA 只在 181/183/PBS，<gpu-host> 没有量化 ORCA）；(c) 原版 PySCF（同方法 CPU）。
2. **让它快**：309 s 是 48 个梯度单进程顺序跑。已测的同方法加速手段（见 label_route §8.5–§8.7、§8.9 并行 FD 行）：热启动、cache_ao、免费平移/转动（3N−6 方向）、4 进程同卡并发（同帧 125 s）。这些还没接进 AQMR 后端/runner（runner 目前单进程顺序）。
3. 更多帧（wave1 闭壳层 33 体系）；把 frame 注册改成从 gold_index 直接读，不再一帧一条 REGISTRY。
4. 后端 p_ref 路径（CPU FP64 + XC grid_response=True 与 sgx 梯度同用）**没跑过**；本次 runspec 关了 holdout（n_holdout=0）所以没走到 p_ref。
5. commit 草稿（`.commit_drafts/`）等用户说再写。

## 未确认（Claude 推断）

- 用 4 进程并发 + 3N−6 方向，AQMR 这条路单帧能到 ~125 s（依据：§8.9 同帧脚本实测，不是 AQMR runner 实测）。
- pyscf_wb97mv 的 g0 与 gold EnGrad 差 1.07e-4 Eh/bohr（实测）；来源（网格/COSX/格点响应）未查；它在差分里抵消，但 E/F 不能当 gold 同协议标签混用。

## 5. 同机三方计时（2026-11-11 Claude，183；用户："我说了 叫你 用不同方法 比较时间"）

183（40 核 + 2080 Ti），同一帧 `w1_config:oxocarb_cat_opt_03`（CH₃OCH₂⁺，8 原子，nao 159），三种方法依次独占运行（`experiments/2026-11-11_label_wb97mv/compare_183/run_compare.sh`，日志 `chain.log` 与各方法 `.log`）：

| 方法 | 墙钟 | 频率 vs gold（MAD / max） | 负模数 |
|---|---|---|---|
| ORCA NumFreq（gold 协议，40 rank） | **159 s** | 0.03 / 0.15 cm⁻¹ | 1/1 |
| 原版 PySCF 解析 Hessian（`dft.RKS(...,'wb97m-v').Hessian()`，无 COSX，CPU 40 线程，网格为代码默认） | 1278 s（SCF 21 + Hessian 1255） | 0.73 / 2.84 cm⁻¹ | 1/1 |
| AQMR × pyscf_wb97mv（`label_oxocarb_wb97mv.toml`，48 个梯度单进程顺序） | 771 s | 0.81 / 3.60 cm⁻¹ | 1/1 |

- 同一 AQMR 方案在 <gpu-host>（5090 + 24 核）上 309 s。
- 单梯度成本：ORCA 159 s / (42 位移 + 1) ≈ 3.7 s；AQMR × pyscf_wb97mv 771 s / 48 ≈ 16 s（183），309 / 48 ≈ 6.4 s（<gpu-host>）。差距在单梯度成本，不在梯度个数。
- `orca_anfreq.py` 加了 `--job`（这次用 NumFreq）；日志里的 "AnFreq" 字样是脚本打印文字，实际跑的是 NumFreq。

用户 2026-11-11："那基本上算法问题可以救"。

### 未确认（Claude 推断）
- 单梯度 16 s 的构成按 <gpu-host> profile（§8.6）推：每个位移点都把分阶段 SCF（粗网格→细网格→CPU FP64 收尾）从头走一遍、梯度在 CPU（VV10 梯度约 0.9 s）、每次重建 mol/网格/SGX（约 1.3 s）；183 上未单独 profile。
- ORCA 单梯度便宜的原因（上一位移点波函数作初猜等）出自 `HANDOFF_ORCA611.md`，本次未核实：NumFreq 子作业输出随临时目录删除，主 `.out` 只有参考点 1 次 SCF（11 轮）。
- 可救的方向（未测）：位移点之间跳过分阶段、直接从参考点密度在最终网格上收敛；复用网格/SGX/PJS 等几何无关或近似无关的准备；梯度上 GPU；多位移并发。
