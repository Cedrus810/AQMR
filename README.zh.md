# AQMR — 自适应量子化学分子响应

[English](README.md) | [简体中文](README.zh.md)

AQMR 做面向振动精度的自适应量子化学响应计算:给定几何、方法和谐振动精度目标,自动决定**在哪些方向、以什么差分步长、什么计算配置**做梯度响应,并对每一步的误差来源(截断 / 求解 / 系统 / 分支)在线归因。

本仓库合并了这条研究线的两层:

- **根目录 — `aqmr`**:自适应控制层(探测、诊断、决策表、预算、闭环)。设计稿:[DESIGN_DRAFT.md](DESIGN_DRAFT.md)(v0.2)。
- **`fp32hess/`** — 引擎层:FP32-first、FP64-on-demand 的结构化 QM Hessian 与振动求解器(ODLR/HODLR/HSS 结构、matrix-free HVP 探测、局部模式迭代求解)。设计备忘:`fp32hess/QM_Hessian_FP32.md`。

`aqmr` 通过守卫适配器使用 `fp32hess`(环境变量 `FP32HESS_SRC`,原工作站上默认 `/home/ruigengji/FP32_Hessian/src`)。从本合并仓工作时,指到仓内副本:

```bash
export FP32HESS_SRC=/path/to/AQMR/fp32hess/src
```

## 闭环

与 CC-MACE 的参考数据衔接见 [FP32_Hessian / AQMR → CC-MACE 施工提案](CC_MACE_BRIDGE_PLAN_2026-10-30.md)：先复用已有复算 E/F/H，统一参考协议与单位，再验收非驻点响应和少方向恢复；目前尚未实现数据桥。

每轮:探测 → 诊断(五个估计子:截断 T̂、配置差 Ê、能量–梯度一致性、对称性、斜率检验)→ 中间重拟合 + 留出残差触发 ADD_PROBE + 负曲率本征矢跟进(O1NumHess 协议)→ 决策表(§7.4)。`static = true` 的 runspec 走冻结配置基线(F3 配对实验的对照腿)。

## 布局

```
src/aqmr/           units、config(PrecisionMode p_ref/p_strict/p_fast)、systems(xyz + fp32hess.geom 适配)、
                    synth(合成基真 + 误差注入)、backends(PySCF/GPU4PySCF/合成/回放)、
                    response(y(v;h,p) 双侧/单侧/四点,逐调用 JSONL 日志)、directions(刚体/呼吸/随机/
                    廉价 Hessian 子空间)、state(电子态一致性)、diagnostics、recovery(全笛卡尔/
                    先验最小二乘/fp32hess 适配)、vib(质量加权、投影频率,与 fp32hess 交叉对拍)、
                    metrics(分频段 MAD/Max、ZPE、RRHO/qRRHO、成本账本)、controller、runner(CLI、manifest)
tests/              离线测试(纯 numpy/scipy;估计子验证 + 闭环端到端)
tests_integration/  集成测试(需 pyscf + 计算节点,用户执行)
data/xyz/           优化几何输入(用户提供,见其 README)
data/runspecs/      运行规格模板(B1 自适应 / BASE 冻结基线)
scripts/            thermo_check.py(热化学 RRHO/qRRHO 对拍打印)
fp32hess/           引擎子树(src、tests、scripts、docs、experiments)
```

## 快速开始

```bash
# 离线套件(纯 numpy;任何机器;先跑这个)
python -m pytest tests/ -q

# 集成套件(计算节点)
python -m pytest tests_integration/ -q

# 干跑(登录节点安全:零梯度调用,只写 manifest)
python -m aqmr.runner --spec data/runspecs/example_b1_c8.toml --dry-run
# 实跑(计算节点)
python -m aqmr.runner --spec data/runspecs/example_b1_c8.toml
```

不装包也能跑(tests/conftest.py 把 `src/` 挂进 `sys.path`);要装就 `pip install -e .`。

## 状态与纪律

状态(2026-10-18):代码与测试全量写完;本机(登录节点)只做了静态验证(编译 + 收集)——没有任何测试被执行、没有任何电子结构计算被运行。验收清单:[HANDOVER.md](HANDOVER.md);当前状态:[STATUS.md](STATUS.md)。

- 登录节点不跑任何计算与测试。
- 所有阈值/预设均为候选(设计稿 §13 决策点 ★D1–★D8);`p_fast` 是占位档,B1 标定前不代表实测工作点。
- 后端关系(只读接入):默认 CPU PySCF;`pyscf_wb97mv` / `r2scan_jax` 的梯度接口核实(A0)后再接。

## 许可证

MIT——见 [LICENSE](LICENSE)。
