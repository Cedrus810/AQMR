# AQMR 项目状态(STATUS)

> 更新:2026-10-18(全量代码+测试写完,无视阶段门提前写——用户指示)
> 分工:**ZCode 只写代码与文档;所有计算、测试执行、跑数由用户完成。**
> 设计:DESIGN_DRAFT.md v0.2;验收清单:HANDOVER.md

---

## 0. 2026-10-19 更新(Claude)

下面 §1、§3、§4 的"静态验证 / 未跑"描述已过时。2026-10-19 在 181 上实跑:离线 89 passed(修复前 23 failed);集成 6/7(GPU 在 2080 Ti 上 gpu4pyscf 无对应 kernel);两份 runspec 干跑通过。修复清单、仍未解决的设计层问题见 HANDOVER §8。

## 1. 一句话状态

**全部模块与测试已写完,且设计稿承诺的框架全部接线完毕(2026-10-18 第二轮:静态基线模式、留出残差 ADD_PROBE、负曲率本征矢跟进、能量–梯度一致性接入闭环、双参考对比、thermo_check 脚本);本机只做了静态验证:py_compile 全过、pytest --collect-only 95 项全部可收集、dry-run 走 /tmp 通过;没有任何测试被执行、没有任何电子结构计算被运行。** 下一步是用户从 HANDOVER §1 开始逐项验收。

## 2. 环境与机器

| 项 | 值 |
|---|---|
| 本节点 | yayoi.cluster.local(**登录节点**;只写代码+静态验证) |
| Python | `/home/ruigengji/miniforge3/envs/pyscf-env/bin/python`(3.12.14) |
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
