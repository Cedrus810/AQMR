# P0:中性重算标签入库 + 解析 Hessian 恢复标定(计划与 handoff)

日期:2026-11-11。状态:代码完成、**未运行**(登陆节点纪律;执行归用户)。零新 QM。

来源(用户 2026-11-11,两处文件内容已核对):中性重算标签写进了交接 §3A,与带电 ORCA 标签**分开列,因为协议不同**。

## 1. 输入(只读,CC-MACE 仓)

| 批次 | 位置 | 帧数 | 内容 |
|---|---|---|---|
| 更新标签库 | `2026-10-29_label_audit/relabel/horm_pyscf_relabel.jsonl` | 171(train 163、val 8) | `{split, idx, role, Z, R(Å), E/F/H(eV 家族), level, scf/稳定性, source_file, compare_to_label}` |
| 尾部诊断 | `2026-11-01_tail_diag/pyscf/`:`frames.json` + `pyscf_full_train_<idx>.json` | 21,**不在上库** | 几何在 frames.json;PySCF 值在逐 idx json(`E_eV/F_eV_A/H_eV_A2`、`E_label_eV` 对照);**无 level 字符串** |

已核实的写侧事实(`relabel_wave1/audit_pyscf.py`):常数 `27.211386245988 / 0.529177210903` 与桥接方案 §4 合同逐位相同;H 写出用 `transpose(0,2,1,3).reshape(3N,3N)`(原子主序)。jsonl 行 0 实测:H 对角 max 81.1 eV/Å²、**非对称 3.9e-4 eV/Å²**(保留上报,不做对称化掩盖)。

**协议纪律**:PySCF RKS ωB97X/6-31G(d) = HORM 同级,**不是**带电线的 ωB97M-V/def2-TZVPD,绝不与带电批次混成同一套标签(桥接方案 §3.1)。

## 2. 为什么这批对 fp32hess 路线关键

这批是**解析 Hessian,零差分噪声** = 现成真值。把它当真值算子,用模拟探针 `Y = H·U + N(0, σ_g/(√2 h))` 扫噪声水平(从 fp64 紧判据 ~1e-9 到 fp32 地板 ~1e-7–1e-6 Eh/bohr),直接量出:

1. **colors 实数**(真实 CHNO 几何、r_c 两口径)——设计稿 §5 成本模型缺的核心数;
2. **恢复误差 vs 噪声曲线**——fp32-first 算法设计(设计稿 §4.6)需要"结构+过定在每个噪声水平买回多少"的证据;
3. 过定比、LSQR 迭代数、holdout 残差基线——F1 阈值冻结的参照。

全部纯 numpy,零电子结构调用。

## 3. 交付

| 文件 | 内容 |
|---|---|
| `src/aqmr/relabel_bridge.py` | 库:两源读取与拼接、`RelabelFrame`、逐帧检查(finite/维度/原始不对称/平移 ASR/转动残差——转动用 F:非驻点上 `H(ΩR) = −ΩF` 成立,可查)、轴序哨兵自测、npz+manifest 导出(合同 §4:一帧一 npz,无 torch,原始 H 保留) |
| `convert_p0.py` | P0 转换器,五个出口门逐条打印判定(见下) |
| `validate_recovery_sim.py` | 恢复标定 harness(模拟探针 × σ 扫描;着色探针来自 `fp32hess.recover.coloring_probes`,恢复走 `fp32hess.recover.recover`) |
| `tests/test_relabel_bridge.py` | 离线测试(合成小样本:读取/拼接/检查/导出/round-trip/哨兵) |

### P0 出口门 ↔ 实现(桥接方案 §5)

| 门 | 实现 |
|---|---|
| 数量/唯一身份对账 | 171=163+8 断言 + tail 21 断言;(split,idx) 组内去重;**跨源重叠单独报告**(预期 0,若非 0 逐条列出) |
| E/F/H round-trip | 逐帧重载 npz 与内存数组逐字节比对;单位回路 `E_eh×EH == E_eV`(1e-9 相对) |
| 单位与符号 | 常数与写侧逐位相同(库内单点定义);F 符号约定与 \|E\|/\|F\| 量级入 manifest |
| 非对称哨兵阵验证轴序 | `axis_order_selftest()`:刻意非对称阵过 transpose(0,2,1,3) 管线,错位即 raise |
| 几何/协议/来源缺项 | tail_diag 无 level → protocol 记 `inferred from writer script`,不补造;source_file/geometry_from 逐帧留档 |

## 4. Handoff:你要跑的(按序)

> **权威执行文档:[HANDOFF_2026-11-11.md](HANDOFF_2026-11-11.md)**(必读清单、逐门期望值与红线、异常处理总则、未确认清单)。下节是其摘要。

```bash
cd /home/ruigengji/AQMR
PY=/home/ruigengji/miniforge3/envs/pyscf-env/bin/python
EXP=experiments/2026-11-11_p0_relabel_bridge

# 0) 离线测试(计算节点,或按你对登录节点的裁量——纯 numpy,秒级)
PYTHONPATH=src $PY -m pytest tests/test_relabel_bridge.py -q

# 1) 冒烟:每源前 5 帧,输出到一次性目录
PYTHONPATH=src $PY $EXP/convert_p0.py --limit 5 --out /tmp/p0_smoke
#    看:五条 [gate] 全 PASS、P0 overall PASS

# 2) 全量转换(输出到本目录 out/,约 8 MB)
PYTHONPATH=src $PY $EXP/convert_p0.py
#    看:report.json 的 quality_summary——asym/ASR/转动残差的 med/max,
#    转动残差应与 HORM 探针测得的 DFT 求和规则残差(~0.1 eV/Å² 量级)同观感;
#    scf_converged_all 应为 true;protocol_inferred_frames 应 = 21

# 3) 恢复标定(先小样再全量;纯 numpy,全量 192 帧 × 5σ 约几分钟)
PYTHONPATH=src $PY $EXP/validate_recovery_sim.py --limit 10
PYTHONPATH=src $PY $EXP/validate_recovery_sim.py
#    看:summary.json —— ① colors 实数(回填设计稿 §5);
#    ② by_sigma 表:MAD/λ₁ 误差随 σ 的退化斜率(回填 §4.6);
#    ③ σ=0 行 = 算法自身精度地板(无噪声时恢复应该很准,
#       若 MAD 不随 σ→0 而掉下去,先查 r_c/着色是否欠定)
```

## 5. 判读与去向

- **σ=0 全准、σ 增大缓慢退化** → fp32hess 恢复结构确实在吸噪声,fp32 探针轨有戏,按曲线定探针协议;
- **σ=0 就不准** → 恢复算法/轴序/单位有 bug,或 r_c 下欠定——convert 的 round-trip 与哨兵门会先排除数据侧;
- **colors 中位数**直接替换设计稿 §5 成本表的估计值;两口径 r_c 各跑一遍即可定 §4.4。
- 本目录产物(转换后的 npz 库)就是桥接方案 P0 的交付物;带电线 F1 面板继续走 wave1 gold,**两边不混协议**。
