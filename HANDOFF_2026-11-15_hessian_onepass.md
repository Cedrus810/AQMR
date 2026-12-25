# AQMR Hessian「一帧只算一次」改动清单（施工单）

日期：2026-11-15。配套：`HANDOFF_2026-11-15_hessian_accel.md`（内部文档
证据与长线 C 线设计）。本稿只处理一件事：**同一个 Hessian 被算了不止
一次**。定位分三层，逐层给改法，钉到代码行。所有性能数字引 AQMR 侧实测，
无新外推。

先说一个同向结论：**省次数的空间全在"重复"，不在"减方向"**。
prior_gold 546 帧已证驻点 H 先验 + 少方向补不回来（§8.8），ORCA 的同构
机器（部分/近似 Hessian）也只在初猜层用、不产出完整谱——别再往"少探针"
投入。要省，省下面的。

## 0. 三层重复（病根）

| 层 | 事实 | 代价 |
|---|---|---|
| **层1 位移点内** | `backends.py:508` 每个梯度调用都从 S0 走全套 StagedSCF（粗网格→细网格→FP64 收尾，DIIS 清零、网格重建），≈ 每点 **3–4 轮求解**；一帧 42 点 + 参考点 ≈ **150+ 轮 SCF**。ORCA NumFreq 每位移点只 **1 轮 SCF**（上一点波函数链式初猜，%moinp+GBW，内部文档实证） | 单梯度 5.5 s 中 SCF 占 2.6 s；staged 多余阶段全在层1 |
| **层2 同帧多路线** | 同一帧 Hessian 在 gold NumFreq / race / parfd / analytic 面板各算一遍（实验期成本）；量产计划里 gold 线仍在整线跑 | gold 32–1523 s/帧，其中大部分帧本可一次算对 |
| **层3 同分子帧间** | 510 构型 / 31 体系：每体系 = 驻点 + 16 个 σ=0.04 Å 位移帧，互不共享波函数，每帧冷启 | warm vs cold = 11 vs 15 轮（实测），量小但白扔 |

## 1. 改动清单

### C1（主刀，层1）位移点单 SCF：参考点一次，位移点直进最终算子
`backends.py:508-543`。RESEARCH.md A1 已列此方向，这里钉死做法 + 内部文档佐证：

1. **参考点（sign=0）一次**：保留 staged（全帧唯一需要 staged 的地方），
   收敛后存 D0（密度）、轨道、最终网格（XC/NLC/SGX = 3/3/2）。
2. **位移点**：不再构造 `StagedSCF`，直接最终算子 + `dm0 = D0`（注意
   `backends.py:524` 现在的链是"上一个调用"——换成参考点 D0，顺序无关，
   并发安全）。精度 = 现行收尾配置（fp64_conv_tol 1e-7），不另立标准。
   语义对齐 ORCA 的链式 moinp——ORCA 产线选"上一点"（更近），我们先选
   参考点（顺序无关），预测子见下。
3. **可选再省一半**（§5 已设计，内部文档立场：ORCA 链式收益真实，值得测）：
   `D(−h) ≈ 2·D0 − D(+h)` 预测子，初猜误差 O(h)→O(h²)。代价是方向内
   顺序依赖，与并发吞吐权衡，第一版不含。

### C2（层1）梯度阶段共享同一几何对象
`backends.py:548-557`：现在梯度要 fresh `gmf` + `with_df.build()` +
`get_veff` 重来一遍。C1 之后 SCF 对象本身就是最终协议，直接复用，
省掉第二套准备（RESEARCH.md A2，照做即可；警告已自知：不要把 staged
退出的 mf 直接传梯度，网格属性会回退）。

### C3（层1 附带，但堵住带电线）UKS 分支 + 占据锁
`backends.py:505-506`：`PyscfWb97mvBackend` RKS-only，而标签量主体是
Q=±1/自由基。**改法**：开 UKS 分支（`PySCFBackend:242` 已有 UKS 先例），
位移点间加 `pyscf.scf.addons.mom_occ_` 占据锁 + ⟨S²⟩ 记录（state.py 已有
判据）。内部文档佐证：ORCA 产线对开壳层位移点就是 DOMOM 最大重叠锁
占据 + FINALMS——翻态废片 = 又一次重算，这是"只算一次"的质量前提。

### C4（层1 附带）±h 对冻结格点
同方向 +h/−h 两点用**同一套格点**（参考几何生成、剪裁一致；位移只进
基函数值）。内部文档佐证：ORCA 解析 Hessian 的格点机制（GridMapping/
WeightsGrad）——格点根本不随原子动，权重响应走解析映射。作用：打掉
δg/h×100 放大的格点抖动（C1 实测 ~3.5e-5 Eh/bohr² 对称性地板），让小 h
差分干净，对称性估计子不再误报、不再触发重算/加方向。

### C5（层2）一帧一算路由表（量产纪律）
| 帧类型 | 生产路线 | 依据 |
|---|---|---|
| 闭壳层帧 | **gpu4pyscf 解析 + DF，一次**（同机同帧实测 16.1 s vs 并行 FD 125 s vs gold 118 s） | §8.9/8.10 面板 MAD 1.74 cm⁻¹ |
| UKS/翻态风险帧 | C1–C4 改好的 FD 路线，一次 | 解析面板未覆盖 UKS |
| gold NumFreq | **只抽检**（每批抽 1 帧对拍），不整线跑 | gold 慢 7–27×，且 6.1.1 对 wB97M-V 无解析可用（§8.12），它没有"更快自己"可挖 |

协议身份按 §3.1 纪律：DF 解析线立具名协议，配对验收过阈值才与 gold
同池——这条已写，这里只是把"gold 整线"从计划里拿掉。

**新增已验证选项（协作方 2026-11-15 实测，ORCA 6.1.1）**：
`! ORCAEXT NumFreq` + `EXTOPTEXE=<GPU 引擎壳>` —— ORCA 自己出位移集
（平移不变约减后每位移点调一次工具，H2O 实测 14 次调用）、自己装配 H、
自己出 ZPE/熵/Gibbs，化学全部来自引擎。如果要"gold NumFreq 的**方法学**
身份（位移集/差分格式/对称化/热化逐位同源）+ GPU 经济性"，这是现成
通道；化学协议身份仍随引擎（RIJCOSX≠PySCF），与自建 FD 环路一样要过
§3.1 配对验收。落地壳：把 `PyscfWb97mvBackend` 包成读
`<基名>_EXT.extinp.tmp` / 写 `<基名>_EXT.engrad` 的可执行，协议规格见
附录 A。

### C6（层3 + 全局）已算的不重算
1. **同分子 17 帧共享 D0**：按离驻点距离排序，首帧 staged 收敛后存 D0，
   其余帧 warm 起步（实测 11 vs 15 轮，收益小、零风险）。
2. **任何再分析走回放**：恢复/诊断/重拟合只吃 `calls.jsonl`
   （ReplayBackend 已在）+ 在盘 501 个 gold Hessian（F1 面板已是零新
   QM 设计）——纪律：触发 QM 前先查在盘 H / 回放缓存，查不到才花钱。
3. **波函数跨程序搬运暂缓**：GBW→PySCF 需基序重排，8 原子收益 ~0.3 s，
   19 原子/UKS 帧成瓶颈再启用（详见配套文档 L6）。

## 2. 预期收益（全部引 AQMR 侧自己的数）

- C5 一条就把闭壳层量产从 125 s/帧 → 16 s/帧（同机同帧实测对，8 原子；
  13 原子 28 s、18–19 原子 90 s 量级随尺寸走）。
- C1+C2 对 FD 线（UKS 帧）的作用挂 Amdahl 上限：SCF 全消 1.93×、准备
  全消 1.28×（<gpu-host> 实测口径），单 SCF 落在两者之间；A 线第一关的 20%
  收益门槛不因此改。
- C3/C4 不直接提速，但消灭两类"废片重算"：UKS 翻态、对称性误报加探针。

## 3. 验收（挂现有关，不另立）

- 全部进 RESEARCH.md §8 第一关（32 梯度 / 20 min 上限即停；A2 vs A1
  梯度差 ≤1e-7 Eh/bohr；候选 vs Strict 响应差 ≤1e-4 Eh/bohr²）。
- C4 单独一列对称性指标（asymmetricity 估计子）前后对比。
- C5 不需要新验收——16.1 s 与面板已是实测，只改路由不改方法。

## 4. 修改意见与代码级改法

> 代码为**示意级**（对过仓内现行 `backends.py` 实现与 `pyscf_wb97mv_fast`
> 真实 API：`install_gpu` 签名、`StagedSCF` 用法），未经运行；行号以
> 2026-11-15 仓内状态为准。所有改动先在实验驱动里对照，过了第一关
> 再进 `src/`。

### 4.0 修改意见汇总（对着代码说）

| # | 位置 | 意见 |
|---|---|---|
| R1 | `backends.py:529-536` | 位移点每次全套 StagedSCF（S0→S1→S2→FP64，DIIS 清零、网格重建）——一帧 42 点 ≈ 150+ 轮 SCF，"一帧内反复算"的主件 |
| R2 | `backends.py:524` | dm 链 = "同 mode 上一个调用"：方向间顺序依赖（RESEARCH.md 已点名），且 g0 与位移点混同一条链 |
| R3 | `backends.py:548-557` | 梯度阶段 fresh `gmf` + `with_df.build()` + `get_veff` 整套重来——每点第二遍准备 |
| R4 | `backends.py:505-506` | `PyscfWb97mvBackend` RKS-only 直接 raise，带电线（标签主体 Q=±1/自由基）过不去；且无占据锁，UKS 位移点翻态 = 整帧废片重算 |
| R5 | 每次调用 `gto.M` 隐式重建格点 | ±h 两点格点各自重建 → δg/h×100 放大的抖动（C1 实测 ~3.5e-5 地板），对称性估计子误报 → 加探针 → 又算 |
| R6 | 量产计划 | gold NumFreq 整线在跑；同一帧 Hessian 多路线各算一遍；同分子 17 帧互不共享 |
| R7 | `backends.py:546-547` | SCF 不收敛直接 raise 废整帧；UKS 翻态同样废整帧——都应走降级路径（raw-only/换初猜），不是重算 |

### 4.1 C1：参考点一次、位移点一轮 SCF（治 R1/R2）

```python
# backends.py — PyscfWb97mvBackend 改造（RKS 线）
from dataclasses import dataclass

@dataclass
class _RefState:
    dm: np.ndarray            # 参考点收敛密度（最终协议）
    mo_coeff: np.ndarray
    mo_occ: np.ndarray
    grids: object = None      # 最终格点，C4 冻结用
    nlcgrids: object = None

class PyscfWb97mvBackend(GradientBackend):
    def __init__(self, ...):
        ...
        self._ref: dict[str, _RefState] = {}   # 新增；_dm_cache 保留只作跨帧播种(4.6)

    def gradient(self, vec, h, sign, mode) -> GradientResult:
        mode = get_mode(mode)
        if sign != 0 and mode.label not in self._ref:      # 保证参考点先算
            self.gradient(np.zeros(self._n_dof), 0.0, 0, mode)
        ref = self._ref.get(mode.label)
        ...  # mol 构造同现行
        mf = dft.RKS(mol, xc=self.xc).COSX(pjs=True)
        mf.conv_tol = mode.conv_tol; mf.max_cycle = mode.max_cycle
        sgx_apply()
        try:
            if sign == 0:
                # —— 参考点：全帧唯一走 StagedSCF 的地方 ——
                staged = StagedSCF(mf, gpu_stages=(0, 1, 2), fp64_final=True,
                                   gpu_kwargs={"k": True, "k_tile_tol": 1e-11,
                                               "cache_ao": True},
                                   fp64_conv_tol=1e-7)
                with staged:
                    mf.kernel(dm0=self._dm_cache.get(mode.label))  # 4.6 跨帧暖启
                    staged.add_nonscf_vv10()
                self._ref[mode.label] = _RefState(
                    mf.make_rdm1(), mf.mo_coeff, mf.mo_occ,
                    mf.grids, mf.nlcgrids)
            else:
                # —— 位移点：最终算子一轮 SCF，dm0 = D0（顺序无关）——
                from pyscf_wb97mv_fast.gpu import install
                hooks = install.install_gpu(mf, semilocal=False, k=False,
                                            cache_ao=True)   # = 收尾算子组合
                mf.grids, mf.nlcgrids = ref.grids, ref.nlcgrids   # C4 冻结格点
                try:
                    mf.kernel(dm0=ref.dm)
                finally:
                    hooks.restore_all()
            ...  # 梯度见 4.2
        finally:
            sgx_revert()
```

要点：
- `install_gpu(mf, semilocal=False, k=False, cache_ao=True)` 就是
  RESEARCH.md A1 点名的"收尾配置"（CPU FP64 半局域 XC/K + GPU FP32 VV10）
  ——位移点与参考点的最终精度同一算子，协议记录按 A1 的要求进 `applied`。
- 可选加速（第一版**不含**）：`D(−h) ≈ 2·D0 − D(+h)` 预测子（§5）；
  ORCA 产线链式收益是实的，值得第二关再测。

### 4.2 C2：梯度复用同一对象（治 R3）

```python
# 删掉 backends.py:548-557 的 fresh gmf 段，位移点路径直接：
gobj = mf.nuc_grad_method()
gobj.sgx_grid_response = False
gobj.grid_response = bool(mode.grid_response)
g = np.asarray(gobj.kernel(), float).ravel()
```

- 位移点路径没有 StagedSCF 退场陷阱（`restore()` 恢复网格属性那坑只在
  参考点存在）；参考点保留现行 fresh-gmf 舞步，每帧一次无所谓。
- 一致性前提按 A2 清单（最终网格、DF-J、PJS、`_rsh_df`）；验收 =
  同几何梯度 max 分量差 ≤1e-7 Eh/bohr（第一关判据）。

### 4.3 C3：UKS 分支 + 占据锁（治 R4）

- wb97mv GPU 钩子只挂 `nr_rks`（`install.py` 文档串），UKS 第一版别硬接：
  走 `GPU4PySCFBackend`（UKS 全支持，`backends.py:242/314` 已有）或 CPU，
  把 4.1 的 `_RefState` 结构平移过去。
- 占据锁 = ORCA DOMOM 的 PySCF 对应物，接在位移点 SCF 前：

```python
from pyscf.scf import addons
if self._spec.spin:                      # UKS 位移点
    mf = addons.mom_occ_(mf, ref.mo_occ) # 参考点占据，最大重叠锁占据
```

- 翻态不废帧：⟨S²⟩ 已在 snapshot（314-318 行），把"翻态 → 该构型降级
  raw-only"挂进 §4.5 已有的升级门（治 R7 的一半）。
- 不收敛同理：降级/换初猜重试一次，仍败才 raw-only，不 raise 废整帧。

### 4.4 C4：±h 冻结格点（治 R5）

代码已并入 4.1（`mf.grids, mf.nlcgrids = ref.grids, ref.nlcgrids`——
赋已构建对象，PySCF 不会重建；COSX/DF 网格仍按几何走，第一版不动）。

- 与 `grid_response=False` 自洽：权重固定 = 同一平滑泛函，差分里不再有
  格点跳变项；被丢掉的权重导数项就是 ORCA 权重导数机制解析补的那项——
  用 §4.3 的 H(AR)=A·g 零成本诊断在线监控偏差。
- 第一关加一列"冻结 vs 重建"对照（同方向、同 h），对称性估计子前后比。

### 4.5 C5：一帧一算路由（治 R6 之层2）

```python
# relabel_bridge / 量产 runner 层
def hessian_label_once(frame, out_root):
    p = out_root / frame.key / "H.npy"
    if p.exists():
        return np.load(p), {"source": "disk"}                  # 先查在盘（C6）
    if frame.closed_shell:
        H = analytic_h_df(frame)     # gpu4pyscf DF 解析；§8.9 analytic_hessian.py 已在
    else:
        H = fd_hessian(frame, backend=fixed_final_backend())   # 4.1-4.4 改造后的 FD
    np.save(p, H)
    return H, {"source": "compute"}
```

- 两个分支都是把**已存在的实验脚本**提为生产路径，不是新方法。
- gold NumFreq 从"每帧生产行"降级为"每批抽检 1 帧对拍"；F1 配对面板本来
  就是零新 QM 设计（501 个在盘 gold），别再给 gold 整线预算。
- ORCAEXT×NumFreq 替代路线见 C5 与附录 A。

### 4.6 C6：帧间共享与"先查再算"（治 R6 之层3 + 全局）

```python
# 同体系帧批（驻点排第一，按离驻点 RMSD 排序）
frames = sorted(frames, key=lambda f: rmsd(f.coords, stationary.coords))
D_prev = None
for fr in frames:
    backend.prepare(spec, fr.geometry)
    if D_prev is not None:
        backend._dm_cache[mode.label] = D_prev    # 或加个 seed_dm() 小接口
    run(fr)
    D_prev = backend._ref[mode.label].dm
```

- 收益实测口径 11 vs 15 轮，小但零风险；更大的作用是让"驻点帧"成为
  同体系所有位移帧的免费初猜源。
- 全局纪律：任何触发 QM 的代码路径前先查在盘 H / `calls.jsonl` 回放
  （ReplayBackend 已在），查不到才花钱——这条是纪律不是代码。

## 5. 交付说明

- 本稿与配套 `HANDOFF_2026-11-15_hessian_accel.md` 自包含，可独立流转。
- C1/C2 与 RESEARCH.md A 线同向——两边证据链各自标了出处（内部文档 =
  协作方持有；实测 = §2/§8 编号）。
- §4 代码示意对过仓内现行 `backends.py` 与 `pyscf_wb97mv_fast` 的真实
  API（`install_gpu` 签名、`StagedSCF` 用法、`nr_rks` 钩子范围），但未
  运行——落地前按纪律先在实验驱动里对照。

## 附录 A：ORCAEXT（外部能量/梯度程序）协议规格

> 来源：内部技术文档 + 协作方 2026-11-15 动态实测（ORCA 6.1.1）。

- **触发**：输入关键字 `! ORCAEXT`（等价变体 `! EXTOPT`）；与 `NumFreq`
  组合实测通过（H2O/C1：参考点 2 次 + 位移点 12 次 = 14 次调用，位移集
  与差分装配、ZPE/熵/Gibbs 全部由 ORCA 给出，Hessian 完全来自外部梯度）。
- **工具解析顺序**：① 环境变量 `EXTOPTEXE`（实测路径）；② ORCA 可执行
  同目录下的 `otool_external`；③ 输入文件内指定。
- **调用约定**：cwd = 作业目录；argv 仅一项：`<基名>_EXT.extinp.tmp`
  （NumFreq 的位移子作业为 `<基名>_D%03d_EXT.extinp.tmp`）；退出码必须
  为 0，非 0 报 `external program failed with exit code %d`。
- **输入（ORCA→工具）**：`<基名>_EXT.xyz`（普通 xyz，Å，第二行标题
  `Coordinates from ORCA-job <基名>_EXT`）；`extinp.tmp` 五行：
  xyz 文件名 / 电荷 / 自旋多重度 / 可用核数 / do gradient(0|1)。
- **输出（工具→ORCA）**：`<基名>_EXT.engrad`，退出前写好，`#` 开头为
  注释行：原子数 → 总能量(Eh) → 3N 个梯度(Eh/bohr)，逐行一数；尾部
  "原子序数+Bohr 坐标"段可省略（实测）。解析侧 `aqmr/orca.py` 已有
  engrad/hess 解析约定，写侧对称照抄即可。
