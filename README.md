# AQMR — Adaptive Quantum Molecular Response

面向振动精度的自适应量子化学响应计算:给定几何、方法和谐振动精度目标,自动决定**在哪些方向、以什么差分步长、什么计算配置**做梯度响应,并对每一步的误差来源(截断 / 求解 / 系统 / 分支)在线归因。设计见 [DESIGN_DRAFT.md](DESIGN_DRAFT.md)(v0.2)。

**状态(2026-10-18)**:代码与测试全量写完(用户指示:无视阶段门提前写),本机(登录节点)只做了静态验证(编译 + 收集);**没有任何测试被执行、没有任何电子结构计算被运行**。一切运行归用户,验收清单见 [HANDOVER.md](HANDOVER.md)。

## 布局

```
src/aqmr/
  units.py        单位与常数(Hartree/bohr²、amu、bohr、带符号 cm⁻¹;与 fp32hess 同约定)
  config.py       PrecisionMode(p_ref/p_strict/p_fast,C1 锚定)+ Budget + 阈值 + RunSpec(TOML)
  systems.py      体系登记表(§9 候选分子)、XYZ 读取、fp32hess.geom 适配
  synth.py        合成基真 + 误差注入目录(阶段 B0 的验证地基)
  backends.py     梯度后端:PySCF(CPU 参考)/ GPU4PySCF(守卫)/ 合成 / 回放(JSONL)
  response.py     y(v;h,p) 双侧/单侧/四点,逐调用 JSONL 日志与去重
  directions.py   刚体模(免算)/ 呼吸 / 随机(种子)/ 廉价 Hessian 低频子空间
  state.py        电子态一致性:轻量(闭壳层)与完整(开壳层 D 阶段)两套判据
  diagnostics.py  估计子(截断 T̂、配置差 Ê、能量–梯度一致性、对称性、斜率检验)+ 分类
  recovery.py     恢复:全笛卡尔(精确)/ 先验最小二乘(闭式)/ fp32hess 适配(生产基线)
  vib.py          质量加权、平转投影、频率(与 fp32hess 交叉对拍)
  metrics.py      谱对比(分频段 MAD/Max、虚模匹配)、ZPE、RRHO/qRRHO 热化学、成本账本
  controller.py   决策表(§7.4)、预算、动作日志、AqmrLoop 闭环
  runner.py       CLI、manifest、输出目录规范(aqmr-<stage>-<family>-<sys>-<date>-<seed>)
tests/            离线测试(纯 numpy/scipy,含 B0 估计子验证与闭环端到端)
tests_integration/ 集成测试(需 pyscf + 计算节点,用户执行)
data/xyz/         优化几何输入(用户提供,见其 README)
data/runspecs/    运行规格模板(B1 自适应 / BASE 冻结基线)
scripts/          thermo_check.py(热化学 RRHO/qRRHO 对拍打印)
```

闭环要点:每轮 探测 → 诊断(五个估计子)→ **中间重拟合 + 留出残差触发 ADD_PROBE + 负曲率本征矢跟进(O1NumHess 协议)** → 决策表;`static = true` 的 runspec 走冻结配置基线(F3 配对实验的对照腿)。

## 快速开始(用户)

```bash
cd /home/ruigengji/AQMR
PY=/home/ruigengji/miniforge3/envs/pyscf-env/bin/python

# 离线套件(纯 numpy;任何机器;先跑这个)
$PY -m pytest tests/ -q

# 集成套件(计算节点)
$PY -m pytest tests_integration/ -q

# 干跑(登录节点安全:零梯度调用,只写 manifest)
$PY -m aqmr.runner --spec data/runspecs/example_b1_c8.toml --dry-run
# 实跑(计算节点)
$PY -m aqmr.runner --spec data/runspecs/example_b1_c8.toml
```

不装包也能跑(tests/conftest.py 把 `src/` 挂进 `sys.path`);要装就 `pip install -e .`。

## 与依托项目的关系(只读接入)

与 CC-MACE 的参考数据衔接见 [FP32_Hessian / AQMR → CC-MACE 施工提案](CC_MACE_BRIDGE_PLAN_2026-10-30.md)：先复用已有复算 E/F/H，统一参考协议与单位，再验收非驻点响应和少方向恢复；目前尚未实现数据桥。

- **FP32_Hessian**:`fp32hess` 恢复/振动/几何程序经 `FP32HESS_SRC`(默认仓内 `FP32_Hessian/src`,2026-10-28 并入)守卫导入;AQMR 不改它一行。
- **pyscf_wb97mv / r2scan_jax**:A0 核实其梯度接口后再接;当前默认后端是 CPU PySCF。

## 纪律

- 登录节点不跑任何计算与测试;git 完全不动(未 init、未提交、连 .gitignore 都没建)。
- 所有阈值/预设均为候选(设计稿 §13 决策点 ★D1–★D8 待裁);`p_fast` 是占位档,B1 标定前不代表任何实测工作点。
