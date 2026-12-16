# HANDOVER — AQMR 验收清单(用户执行)

> 每一项都给出:命令、期望、判断标准。建议按顺序、逐项跑(你的习惯:一个一个来)。
> 本机登录节点也请遵守:离线套件虽是纯 numpy,但按既定纪律,测试执行一律归你、归计算节点/你指定的机器。
> 所有"期望"里带 **候选** 字样的数值不是验收标准,是观测点。

## 0. 前置

```bash
cd /home/ruigengji/AQMR
PY=/home/ruigengji/miniforge3/envs/pyscf-env/bin/python
```

无需安装(tests 的 conftest 自动挂 `src/`)。**runner 不经 conftest:不装包时必须 `export PYTHONPATH=src`**(2026-10-19 更正;pyscf-env 生产属性未确认,不往里 pip install)。

## 1. 离线套件(阶段 B0 的机器可验证部分)

```bash
$PY -m pytest tests/ -q
```

- **期望**:全绿(约 60 项;含 5 项依赖 fp32hess 导入,不可导入时自动 skip 属正常,本机应当可导入)。
- 判断标准:零失败。(2026-10-19 实跑:修复前 23 失败;修复后 89 passed。原"该测试失败先怀疑 r_c"一句作废——当时的失败原因是适配器把子模块当函数调用。)

## 2. 集成套件(A0/A2 核实 + 冒烟;计算节点)

```bash
$PY -m pytest tests_integration/ -q
```

| 测试 | 验证什么 | 期望 |
|---|---|---|
| `test_knobs_are_actually_applied` | conv_tol/conv_tol_grad/grids/disp 真的挂上;打印梯度对象有无 `grid_response` 属性(残留风险 #1 的裁决点) | 断言全过;打印结果人工记录 |
| `test_analytic_gradient_matches_energy_differences` | 后端解析梯度 = 同后端能量导数(算子/单位正确) | abs 差 < 2e-5 Eh/bohr |
| `test_strict_mode_kills_hot_start_bias` | C1 结论在玩具尺度复现:严判据 vs 宽判据热启动 | 打印 delta;< 5e-3 |
| `test_dispersion_changes_the_energy` | D3(BJ) 真的开了 | 能量差 > 1e-5 Eh |
| `test_statesnapshot_has_orbitals_for_overlap` | 占据轨道系数可导出(occ-occ 重叠的地基) | 形状一致 |
| `test_gpu4pyscf_matches_cpu` | GPU 路径(装了才跑) | atol 1e-5 |
| `test_pipeline_smoke_water` | 真实梯度端到端:后端→驱动→闭环→恢复→频率→报告 | 3 个振动模式、无虚频、弯曲 ~1400–1900、OH ~3300–4200(**候选**,小网格宽松界) |

## 3. B1 实跑(C8 单方向诊断,第一份真实数据)

```bash
# 干跑(任意节点安全,零梯度调用):
$PY -m aqmr.runner --spec data/runspecs/example_b1_c8.toml --dry-run
# 实跑(计算节点):
$PY -m aqmr.runner --spec data/runspecs/example_b1_c8.toml
```

- 输出在 `runs/aqmr-B1-alkane-octane-<date>-0/`:`manifest.json`、`calls.jsonl`(逐调用)、`actions.jsonl`(调度理由)、`report.json`(谱+成本+留出)、`cost.json`、`H.npy`。
- **看什么**:① `report.json` 的 status 与 holdout.max;② `cost.json` 的 by_mode 分布(p_ref 占比就是"补算比例");③ `actions.jsonl` 里每个 tighten/shrink/**add_probe**(留出残差触发/负曲率跟进)的理由行。
- **候选观测点**(不是验收):诊断开销占比 ≤ 20%;梯度总数显著低于全笛卡尔的 3N×2=156。
- 注意:octane 用的是 fp32hess.geom 程序化**未优化**几何;正式 B1 数据前先过你的优化流程(或提供优化 XYZ 到 `data/xyz/octane.xyz`,会自动优先)。

## 3b. F3 配对基线(与 B1/C 同体系同种子)

```bash
# 冻结配置基线(相同恢复算法 + 固定 p_fast,无自适应):
$PY -m aqmr.runner --spec data/runspecs/example_baseline_c8_static.toml
```

- `static = true`:一轮探测、零诊断循环、零动作日志;同种子同初始集,`cost.json` 直接可与自适应 run 对比总墙钟与梯度数。
- 常规双侧数值 Hessian 基线 = 同文件改 `recovery = "full_cartesian"` + `initial_set = "cartesian"`(文件尾注释有现成配方)。

## 3c. 热化学对拍(HANDOVER §4 的一行命令版)

```bash
$PY scripts/thermo_check.py --system water --freqs 1648,3811,3939 --symmetry 2
```

RRHO 与 qRRHO 两列并排输出;拿外部程序(ORCA/gx/xtb)同设置数字对上即为过。qRRHO = Grimme 2012 熵插值(ω₀=100 cm⁻¹, α=4, B_av=1e-44 kg m²,能量项保持谐振子);权重 w=1/(1+(ω₀/ν)⁴),ν=200 时 w=0.94,所以差异主要但不只在 <100 cm⁻¹。

## 4. 一次性人工核对(残留风险 #4)

任选一个已有可靠热化学的小分子(如水),把 `aqmr.metrics.thermochemistry` 的 H/G/S 与 ORCA/gx/xtb 的 RRHO 输出对拍一次;对称数记得设对(水 σ=2)。qRRHO 与纯 RRHO 两个都出,差异应只出现在 <100 cm⁻¹ 频段。

## 5. 体系几何补充(data/xyz/)

见 `data/xyz/README.md` 登记表:金刚烷/立方烷/水六棱晶/苯二聚体/丙二醛 TS/[Fe(H₂O)₆]²⁺ 待你提供;烷烃/聚烯系列可先用程序化几何走通管线。adamantane 若用 `fp32hess.geom.diamondoid(r)` 生成,A0 时用其 `check()` 定 r(C10H16)。

## 6. 已知边界(不要当成 bug)

- 梯度层 grid_response 开关未确认存在 → PySCF 后端当前**不施加**该旋钮,只记录;C1 的不对称性检验走对称性估计子(集成测试打印项)。
- `p_fast`/`p_strict` 是占位档,B1 标定后重设;在那之前任何跑出的"自适应收益"都不算数。
- 热化学对称数默认 1(登记表可按体系设置);绝对熵在没设对称数时**高估**。
- 虚频漏报在线判定需要留出方向覆盖目标子空间;`k_subspace` 太小时 `report.json` 的 holdout 覆盖不了低频,结论会自动落在 `unverified_claims` 里,这是设计行为。

## 7. 反馈回路

验收中发现问题 → 直接把失败的测试名/输出贴回来;修完代码不动 git,推不推、何时推由你定。

## 8. 2026-10-19 Claude 修复记录(用户指示"顺着验收清单修")

日志与产物:`experiments/2026-10-19_review_fix/`(`offline_before.log` / `offline_after3.log` / `integration_2.log` / `time_octane_gradient.log` / `dryruns/`)。

### 代码修复(src/)

| 文件 | 修了什么 |
|---|---|
| controller.py | `_diagnose` 里 `dd` 先用后赋值(所有非 static 闭环必崩);探测在 p_ref 时 Ê 定义为 0(原来永远 INSUFFICIENT、永不冻结);holdout 用下标取 DirectionSet 报错;中途重拟合排除 BRANCH_SUSPECT 数据;`_finalize` 补算受预算约束(超预算的探测排除并写入 unverified_claims);动作日志 reason/label 参数对调;探测 id 唯一化;报告同时给 RRHO 与 qRRHO |
| response.py | double4 实际位移 ±4h → ±2h;单侧差分共享 g(0)(原来每方向重算);新增 `is_cached` |
| backends.py | **grid_response 真正施加到梯度对象**(PySCF 2.14 `grad.rks.Gradients.grid_response` 存在);坐标 (N,3)+(3N,) 广播错误与梯度未展平(真实后端此前一次都算不出);knob 记录每次重置;UKS 占据/⟨S²⟩;**GPU4PySCF 真正 `to_gpu()`**,非 GPU 对象直接报错 |
| recovery.py | fp32hess 适配器调用 `fp.recover.recover`(原来调用模块);PriorLS 改为残差修正式(数学等价,λ 很小时数值稳定) |
| directions.py | 刚体方向改为笛卡尔平移/转动(原为质量加权生成元);低频子空间方向做 M^-1/2 换算 |
| diagnostics.py | 截断估计子按实际步长比 r 用 1/(1−r⁻²)(r=2 时即 4/3) |
| metrics.py | 转动惯量张量(原为二阶矩张量,平面分子被判成线性,水 S_rot 19.4→43.7 J/mol/K);qRRHO 改为 Grimme 熵插值(原为改所有频率的替换公式) |
| systems.py | 化学式省略计数 1(H2O1→H2O) |
| runner.py | manifest 写入后端真实 unverified 与真实的 fp32hess 导入结果;target 子空间基正交化 |
| scripts/thermo_check.py | `load_geometry` 解包错误 |

### 测试修正(断言本身写错的)

比值写反(opposite_bias、plus_bias)、单侧阶数测试改用含偶次项的模型、AMU2ME 重复、维度错(negative_curve)、传 GradientResult 而非 state、未设 config_diff、call_key 扰动过大、设计表 2 位有效数字的容差、两项闭环测试改用全笛卡尔集(无先验 PriorLS + 6 随机方向必然有伪负频,循环不收敛)、集成测试解析梯度改为与 ±h 平均比较、GPU 测试断言确实跑在 GPU 上。

### 验证结果

- §1 离线:**89 passed**(修复前 23 failed / 65 passed)。
- §2 集成:6/7 通过。水冒烟 2 轮收敛,ν = 1596 / 3914 / 4020 cm⁻¹(几何未优化),92 次梯度(诊断 54 次 = 59%)。
- **GPU:181 的 2080 Ti 上 gpu4pyscf 1.8.1 报 `no kernel image is available`**(该构建不含 sm_75);A0 的 GPU 项在 181 上 = 不可用,未在其他卡上试。
- §3/§3b 干跑通过(需 `PYTHONPATH=src`)。
- §3c:水 S_total = 188.6 J/(mol K)(NIST 188.84);ORCA 对拍(§4)未做。
- octane 单次梯度(16 线程,181):p_fast 14.3 s,p_ref 29.8 s。

### 仍未解决(没修,设计层面或需要你定)

- 设计稿核心"谱误差预算 Δ 驱动闭环"未实现;阈值是绝对量,未由 §4.2 推导。
- 斜率检验在闭环里只有 2 个 h 点,永不生效;§7.2 的 5 点扫描未实现;"B1 实跑"跑的是 C 阶段闭环,不是 B1 的 h×p 扫描。
- 冻结不要求留出预测符合(§7.4 第 4 行)。
- 无先验 PriorLS + 少量方向 → 伪负频 → 负曲率跟进追伪影。
- `test_strict_mode_kills_hot_start_bias` 沿水的对称方向取差分,两边都是 0,什么也没测。
- 合成 `grid_like` 注入是否代表 C1 的格点不对称【未核实】。
- 频段边界 200/1000(代码)vs 200/1700(设计稿 §8)。

### 2026-10-19 实跑:octane BASE 静态基线(181,16 线程)

- `runs/aqmr-BASE-alkane-octane-20261019-0/`:26 次梯度(p_fast 18、p_ref 8),墙钟 543 s,status static_baseline。
- **谱不可用**:72 个振动模式里 40 个负频(最低 −2377 cm⁻¹,最高 2902 cm⁻¹);留出残差 max 0.54 / mean 0.43 Hartree/bohr²。
- 与"严重欠定"一致(未做区分性实验):9 个方向 × 78 = 702 个方程,fp32hess 在 r_c=6 Å 下有 2388 个未知数(4 Å:1632,3 Å:1299)。几何也未优化。
- B1 自适应 run(PID 2623697)同期在跑;它最多新增约 12 个方向,方程数仍少于未知数。

### 2026-10-19 改代码:着色选向 + 刚体免算(用户选定)

- B1 run(PID 2623697)按用户指示杀掉:41 次梯度,无报告。
- `directions.py` 新增 `coloring_directions`(调用 `fp32hess.recover.coloring_probes`,kind="coloring");`runner.py` 新增 `initial_set = "coloring"`(需要 r_c_ang)。
- `controller.py` 新增 `free_probes`:刚体方向以零响应进每一次拟合,不调用梯度(设计稿 §7.2)。`full_cartesian` 恢复不用它(只接受正则轴)。前提:几何是驻点;非驻点处转动方向不是严格零响应。
- 两份 runspec 改为 `initial_set = "coloring"`、`r_c_ang = 4.0`(原 6.0:octane 在 6 Å 下着色要 78 个方向,与全笛卡尔相同;4.0 ≈ O1NumHess C–C 截断 3.93 Å,51 个方向。候选值)。
- 新测试:着色方向在局部模式上恢复精确(相对误差 < 1e-8);刚体免算让 ‖H·Q_rigid‖ 降到 O(λ‖H‖),且不增加梯度调用。离线 91 passed。
- 几何优化:`experiments/2026-10-19_octane_opt/`(B3LYP-D3BJ/def2-SVP,grid 3,grid_response,GAU_TIGHT);收敛后写入 `data/xyz/octane.xyz`(runner 自动优先使用)。
- 几何优化收敛:6 步,240 s;最后一步梯度 rms/max = 1.2e-6 / 2.6e-6 Eh/bohr,E = −315.5181941610 Eh。已写入 `data/xyz/octane.xyz`。

### 2026-10-19 21:00 在 183 上启动的三个 run(用户:"183 有空就丢 183")

| run | 183 PID | 线程 | 梯度数 | 实测速率(21:06) | 预计 |
|---|---|---|---|---|---|
| BASE `example_baseline_c8_static` | 1005567 | 12 | ~110 | ~18 s/次 | ~35 min |
| B1 `example_b1_c8` | 1005892 | 14 | ≤600(预算) | ~19 s/次 | 不知道,上限约 3–5 h |
| REF `ref_c8_fullcart_pref` | 1005899 | 14 | ~164 | ~45 s/次(p_ref 冷启动) | ~2 h |

- 输出:`runs/aqmr-{BASE,B1,REF}-alkane-octane-20261019-0/`;PID 在 `runs/pids.txt`。均不可续跑。
- **从 181 看 NFS 有延迟**(21:06 时 181 上看不到 B1/REF 的文件,183 上能看到并在增长)。核对进度请在 183 上看。
- 旧的欠定结果在 `runs/superseded_20261019_underdetermined/`。
- 看结果:`report.json` 的 wavenumbers / holdout;把 BASE、B1 的谱和 REF 对比(`aqmr.metrics.freq_comparison`)。

### 2026-10-28 FP32_Hessian 并入本仓(用户:"是的我们要 合并俩本地项目到一个整库")

- 移动前在 180/181/183/5090 上核对过:没有进程的命令行或工作目录用到 FP32_Hessian。
- `mv /home/ruigengji/FP32_Hessian → AQMR/FP32_Hessian`(同一个 NFS,只改名,不拷数据);`/home/ruigengji/FP32_Hessian` 留了软链接指向新位置。
- `src/aqmr/systems.py` `load_fp32hess`:`FP32HESS_SRC` 默认值从写死的绝对路径改成仓内 `FP32_Hessian/src`(相对包位置算出)。
- 冒烟:不设 env 时导入成功,解析到 `AQMR/FP32_Hessian/src`;走旧路径(软链接)导入成功;`example_b1_c8.toml --dry-run` 通过,输出在 `experiments/2026-10-28_repo_merge_smoke/`。
- 撤回:`rm /home/ruigengji/FP32_Hessian`(只删软链接),再 `mv AQMR/FP32_Hessian /home/ruigengji/`,`systems.py` 改回原来的默认值。
- git 还没接远端:原来的 /tmp 组装仓已经没了,远端 URL 和布局我都不知道。命令草稿在 `.commit_drafts/`,由用户执行。

### 2026-12-16 批量 Hessian 打标 P0–P2

- 新管线与旧 `aqmr.runner` 并存;接口、存储、预算、原生 E/F/H、统一质检、A2g FD、多进程/多 GPU 调度与恢复已落地。
- 运行说明与示例见 README.zh.md「批量 Hessian 打标」;完整交接见 `HANDOFF_2026-12-16_batch_p0_p2.md`。
- 本轮只做静态编译、导入冒烟和测试收集;真实 QM/GPU、ORCA 对照与 pytest 执行留在计算节点。

### 2026-12-16 共享响应 P3 与多后端准入 P4

- P3 新增共享参考 SCF、分块 CPSCF、逐列真实残差、HV 收缩和原生/FD 研究对照;不进入生产路径。
- P4 新增能力分级/准入、UKS 状态证据与序列检查、r2scan_jax energy-only 适配;未验证能力保持 experimental/unsupported。
- 运行说明见 README.zh.md;交接见 `HANDOFF_2026-12-16_response_p4.md`。
- 181 实测后已修复残差漏项、测试夹具、电子数/多重度校验、非法示例帧,并补回共享响应缺失的色散 Hessian;真实重跑结果待回填。
