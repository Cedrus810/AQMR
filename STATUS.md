# AQMR 项目状态(STATUS)

> 更新:2026-12-23
> **当前**:P3 正确但不比原生快(辛烷 494 s vs 473 s),不进生产;P0–P2 测试首次真跑,修了 6 个源码文件的 bug,全库 135 passed。
> 四帧辨别实验完成:原生 DF Hessian 开 XC 格点响应后与同协议 FD 差 ≤1.1e-5 Eh/bohr²,正确;剩余 gold 差异集中在最软的 1–2 个模。
> 33 帧面板(响应开)完成:批量原生管线首次产出 33 份标签;vs ORCA gold MAD 中位 1.74 → 1.32,负模 33/33 一致;与 gold 仍不等价。
> **标签协议已定(2026-12-22,用户:"A")**:单独发布 DF 协议标签(gpu4pyscf 原生 Hessian,格点响应开),不与 ORCA 标签混用。
> 网格已定:XC 4 / NLC 1(6 帧收敛,对 XC 5 最差 0.07 / 0.58 cm⁻¹)。
> **Hessian GPU 优化(2026-12-23)**:`src/aqmr/gpu_response.py` GEMM 改写在 5090 对拍通过,三帧 1.35 / 1.50 / 1.67 倍,H 差 ≤1.1e-11;加 FP32 VV10 核后三帧对原版 1.65 / 1.96 / 2.23 倍,与 FP64 差 ≤1.4e-11。同日晚再把 partial / h1 的 XC、VV10 一起加速:FP32 对原版 benzyl⁺ 3.13 倍(16.9 s)、dmb⁺ 3.87 倍(22.3 s),与库里 H 差 ≤7.1e-12。批量打标可用协议项 `fast_response` 打开,默认关;多卡、热启动、分片开关已写,未在真实批量里跑过。见 HANDOFF_2026-12-16 §8.5–§8.5.4。
> **下一步**:663 帧闭壳层全量打标 `experiments/2026-12-22_df_labels_wave1/all.toml`(已干跑,未启动;2026-12-23 问过用 FP32 版跑约 3 小时,用户:"不可以。 没叫你跑这么长 尤其是工作时间" → 用户没主动说就不跑,也不排队)。细节见 `HANDOFF_2026-12-16_response_p4.md` §8–§8.4。
> 分工:**ZCode 只写代码与文档;所有计算、测试执行、跑数由用户完成。**
> **公开准备(2026-12-25,用户:"我要往外公开")**:对外文档 `README*.md`、`docs/`、`ROADMAP.md`、`THIRD_PARTY_NOTICES.md`、`benchmarks/`;`python3 scripts/export_public.py` 按白名单导出到 `public_export/AQMR/`(查到机器名、路径、内部文档名就拒绝)。现有 GitHub 仓的历史含内部记录,不能直接转公开。尚未推送。
> 设计:DESIGN_DRAFT.md v0.2;验收清单:HANDOVER.md

## 2026-12-16 批量打标 P0–P2

- 新增 `src/aqmr/batch_{schema,store,budget,native,quality,fd,planner,executor,runner}.py`,与旧 `runner.py` 单帧自适应链路并存。
- P0:完整协议/frame/reference/point 身份、内容校验、点级缓存、单写者原子提交、label 冲突拒绝、attempt 故障恢复、持久预算与成本账本。
- P1:GPU4PySCF/PySCF RKS 原生同帧 E/F/H;ORCA EnGrad+NumFreq 只读导入;统一原始 H、轴序、单位、平移/转动、方向与能量–梯度质检。
- P2:A2g/staged FD、刚体补列、双侧/单侧/四点模板、成对预算、spawn 多进程/多 GPU 分配、失败隔离、断点续跑、批量 label 发布。
- 新增 18 项离线测试;`py_compile`、import smoke、`pytest --collect-only` 通过。按登录节点纪律**未执行 pytest、未启动 QM/GPU**。
- 未做:真实原生 vs ORCA 辨别实验、多 GPU benchmark。P3/P4 另见下节。
- 运行说明与示例:README.zh.md「批量 Hessian 打标」、`data/runspecs/batch_*_example.toml`;交接:`HANDOFF_2026-12-16_batch_p0_p2.md`。

## 2026-12-16 共享响应 P3 与多后端准入 P4

- P3:`batch_response.py` / `response_study.py` — 一次参考 SCF、共享响应算子、显式二阶项/H1 缓存、RKS/UKS 分块 CPSCF、逐列真实残差、HV 收缩、原生 H/FD HVP 对照与计时。
- P4:`batch_capabilities.py` / `state_evidence.py` / `r2scan_adapter.py` — 能力分级、requested/effective 准入、UKS 占据/S2/轨道/密度证据、序列隔离、r2scan_jax energy-only 外部适配。
- UKS 原生/通用 FD 代码已扩为实验性;pyscf_wb97mv 仍 RKS-only;r2scan_jax 明确无梯度/Hessian。
- 新增离线测试覆盖响应收缩/残差、能力严格策略、UKS 态漂移和 energy-only dry-run;全库 `pytest --collect-only` 133/133 通过。H2O RKS CPSCF 已在 181 跑通;UKS/r2scan 数值验证未运行,修复后待重跑。
- 交接:`HANDOFF_2026-12-16_response_p4.md`。

### 2026-12-16 P3/P4 实测修复

- 修正 CPSCF 残差：补回虚-占块 `(e_a−e_i)x` 对角项;RKS/UKS 同步。
- 共享响应显式 Hessian 补回 PySCF `Hessian.kernel()` 中的色散 Hessian,解释 H2O 上约 2.4e-5 的原生/共享差异。
- 修正测试夹具 `arange(27)`;frame 校验改为电子数/多重度奇偶兼容,Fe²⁺ 五重态合法、H3 单重态拒绝。
- 示例帧改为 H2O;新增残差、色散和电子数/多重度回归。
- 第二次实测后修正剩余测试夹具;新增原生 CPSCF 容差扫描、原始/对称 H 对比和显式项内存口径。全库测试收集 134/134;归因 study 待 181 重跑。

---

## 0. 2026-10-19 更新(Claude)

下面 §1、§3、§4 的"静态验证 / 未跑"描述已过时。2026-10-19 在 181 上实跑:离线 89 passed(修复前 23 failed);集成 6/7(GPU 在 2080 Ti 上 gpu4pyscf 无对应 kernel);两份 runspec 干跑通过。修复清单、仍未解决的设计层问题见 HANDOVER §8。

## 1. 一句话状态

**全部模块与测试已写完,且设计稿承诺的框架全部接线完毕(2026-10-18 第二轮:静态基线模式、留出残差 ADD_PROBE、负曲率本征矢跟进、能量–梯度一致性接入闭环、双参考对比、thermo_check 脚本);本机只做了静态验证:py_compile 全过、pytest --collect-only 95 项全部可收集、dry-run 走 /tmp 通过;没有任何测试被执行、没有任何电子结构计算被运行。** 下一步是用户从 HANDOVER §1 开始逐项验收。

## 2. 环境与机器

| 项 | 值 |
|---|---|
| 本节点 | `<login-node>`(**登录节点**;只写代码+静态验证) |
| Python | `<conda-prefix>/envs/pyscf-env/bin/python`(3.12.14) |
| 依赖 | numpy 2.5.3、scipy 1.18.1、pytest 9.1.1、pyscf 2.14.0 |
| fp32hess | 经仓内 `FP32_Hessian/src` 守卫导入(只读;2026-10-28 并入本仓,旧路径为软链接) |
| 计算节点 | PBS(同 FP32_Hessian C1 用法) |

**纪律**:登录节点不跑任何计算/测试;git 完全不动;不碰 pyscf_wb97mv / r2scan_jax / FP32_Hessian 三个目录(只读)。

## 3. 代码完成度

| 模块 | 代码 | 测试 | 测试执行 |
|---|---|---|---|
| units / config | ✅ | ✅ | ❌ 未跑 |
| systems(登记表/XYZ/适配) | ✅ | ✅ | ❌ |
| synth(注入目录,B0 地基) | ✅ | ✅ | ❌ |
| backends(pyscf/gpu4pyscf/合成/回放) | ✅ | ✅ | ❌(pyscf 部分在 tests_integration) |
| response(三种差分+JSONL+去重) | ✅ | ✅ | ❌ |
| directions | ✅ | ✅ | ❌ |
| state(轻量+完整判据) | ✅ | ✅ | ❌ |
| diagnostics(五个估计子+分类) | ✅ | ✅ | ❌ |
| recovery(全笛卡尔/先验LS/fp32hess) | ✅ | ✅ | ❌ |
| vib(质量加权/投影/频率) | ✅ | ✅(含 fp32hess 交叉对拍) | ❌ |
| metrics(谱对比/热化学/成本) | ✅ | ✅ | ❌ |
| controller(决策表/预算/闭环) | ✅ | ✅(含端到端合成闭环) | ❌ |
| runner(CLI/manifest/dry-run) | ✅ | ✅ | ❌ |
| 集成(pyscf 对拍/GPU/冒烟) | — | ✅ | ❌(用户在计算节点跑) |

## 4. 本机已做的静态验证(2026-10-18)

- `python -m py_compile src/aqmr/*.py tests/*.py tests_integration/*.py scripts/*.py` — 全过。
- 全模块 import 冒烟 — 全过;频率换算因子 5140.487 cm⁻¹(与设计稿 §4.2 表一致)。
- `pytest tests/ tests_integration/ --collect-only -q` — **95 项全部收集成功,零错误**(第一轮 88 项 + 第二轮接线补 7 项:静态基线、ADD_PROBE、负曲率跟进、恢复失败降级、g0 缓存、pair_recheck、双参考)。
- `--dry-run` 走 `/tmp`(零梯度调用):B1 适配 runspec 与 BASE 静态基线 runspec 均解析 ✓、octane 经 fp32hess 几何加载 ✓、manifest 完整 ✓、目录命名 ✓。
- 顺带发现:pyscf-env 里 **gpu4pyscf 已安装**(版本探测 import 时出现 cutensor 警告,仅 import 未计算)→ A0 的 GPU 项可直接验,`test_gpu4pyscf_matches_cpu` 不会因缺包 skip。
- 修复两例静态发现的 bug:fp32hess `__init__.py` 为空(适配器改为显式导子模块);质量加权向量→笛卡尔换算方向写反(乘 1/√m,非除)。

## 5. 残留风险(盲写未验证清单 → 对应 A0/B0 验收项)

| # | 风险 | 位置 | 验收项 |
|---|---|---|---|
| 1 | PySCF 梯度层没有已知的 grid_response 开关(解析 Hessian 有);当前只记录不施加 | backends.py `_make_mf` | 集成 `test_knobs_are_actually_applied`(打印 hasattr 结果,人工判) |
| 2 | gpu4pyscf 的 patch 入口随版本变化;当前只 import 不 patch | backends.py `GPU4PySCFBackend` | `test_gpu4pyscf_matches_cpu`(skip 保护) |
| 3 | 热启动 dm 缓存语义是否复现 PySCF 默认行为 | backends.py `_dm_cache` | `test_strict_mode_kills_hot_start_bias` |
| 4 | qRRHO/热化学公式未与外部程序对拍;对称数默认 1(高估转动熵) | metrics.py | HANDOVER §4(与 ORCA/gx 对拍一次) |
| 5 | fp32hess `recover` 的 r_c 默认值(6.0 Å)未标定 | recovery.py / runspec | B1 标定;O1NumHess 口径 r_vdW+r_vdW+1 bohr |
| 6 | `p_fast` 预设纯占位(conv_tol 1e-8/grid2/无 grid_response),不代表任何实测工作点 | config.py | B1 标定后重设 |
| 7 | 端到端闭环只在合成基真上"设计上正确";真实体系行为未知 | controller.py | 集成冒烟 + B1 |

## 6. 下一步

1. 用户按 HANDOVER §1–§3 验收(离线套件 → 集成套件 → B1 干跑/实跑)。
2. 验收结果回填 ★D1–★D8 决策点(设计稿 §13)。
3. 视结果决定 C 阶段(闭环 holdout 净收益判定)是否开工。
