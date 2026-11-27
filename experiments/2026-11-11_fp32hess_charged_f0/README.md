# fp32hess 带电标签路线 — F0/M1 代码与运行记录

> 全量总账见 [`../../HANDOFF_2026-11-11_label_route.md`](../../HANDOFF_2026-11-11_label_route.md)。

设计稿:[../../FP32HESS_CHARGED_LABEL_ROUTE_2026-11-11.md](../../FP32HESS_CHARGED_LABEL_ROUTE_2026-11-11.md)(§4 协议、§5 成本、§7 验收、§8 阶段门)。

## 状态(2026-11-11)

代码写完,**未运行**(按分工:ZCode 只写代码与文档,计算/测试执行归用户、归计算节点)。已做:py_compile 全过、6 项离线测试可收集、`--list` 导入级冒烟通过(纯读 manifest)。

**wave1 面板现状**(`--list` 实测):501 个 gold 位移 NumFreq Hessian 已在盘,510 构型 / 31 体系,覆盖 Q=+1/−1/0(M=1)与自由基(M=2)。F1 的参考面板现成,零新 QM。

## 文件

| 文件 | 内容 |
|---|---|
| `run_m1.py` | M1 驱动:`--list` 清点;`--smoke` 单点梯度 vs gold EnGrad(F0 核心核实);默认 = 单构型全流程(着色+holdout 探针 → fp32hess 恢复 → 对拍 gold H → npz+manifest 导出) |
| `count_colors.py` | F0①:wave1 全部真实几何的 colors 计数(固定 r_c 与 O1NumHess 双口径;纯 numpy 秒级)→ 回填设计稿 §5 |
| `step_matrix.py` | F0④:h × conv_tol × 冷/暖 × stencil(double/double4)矩阵,对拍 gold H(`--plan` 先报价再跑;斜率诊断区分截断/噪声/系统偏置,C1 口径)→ 协议冻结证据 |
| `m1_<id>_<backend>/` | 运行输出(run_m1.py 创建):`calls.jsonl` 逐梯度、`label.npz`、`manifest.json`、ORCA 轨另有 `orca_calls/call_*/` 逐调用输入输出 |
| `../../src/aqmr/orca.py` | ORCA 文件 IO(`.engrad`/`.hess` 解析,wave1 协议输入模板)+ 常数(与 CC-MACE qmio.py 同约定同数值) |
| `../../src/aqmr/backends.py` | `PySCFBackend` 新增 `nlc=` 旋钮(默认 None,旧行为不变);新增 `OrcaEnGradBackend`(ORCA 探针轨,stdin=/dev/null,逐调用文件留存,Moread 可选) |
| `../../tests/test_orca_files.py` | 离线测试 ×6(解析器 round-trip、输入模板、ORCA 缺二进制失败路径) |

## 运行(计算节点;先报计划,用户执行)

```bash
cd /home/ruigengji/AQMR
PY=/home/ruigengji/miniforge3/envs/pyscf-env/bin/python

# 0) 清点(任意节点安全,纯读 manifest)
PYTHONPATH=src $PY experiments/2026-11-11_fp32hess_charged_f0/run_m1.py --list

# 1) PySCF 轨冒烟(F0 第②项;183 建议 40 核)
#    核实:wb97m_v 梯度能否算、VV10(nlc)是否真进梯度、与 ORCA gold 差多少
PYTHONPATH=src $PY experiments/2026-11-11_fp32hess_charged_f0/run_m1.py \
    --id acetaldehyde_opt_01 --backend pyscf --smoke
#    看什么:max|dg| 与 ||dg||/||g||。差到 1e-5–1e-4 Eh/bohr 量级 = 网格/判据差异,
#    属新协议身份,交 F1 配对验收裁决;差到 1e-2 量级 = 功能性错误(VV10 缺失等),先修。

# 2) PySCF 轨全 M1(单构型,约 2×(3·colors+5)+1 次梯度)
PYTHONPATH=src $PY experiments/2026-11-11_fp32hess_charged_f0/run_m1.py \
    --id acetaldehyde_opt_01 --backend pyscf
#    看什么:① holdout 残差;② rec vs gold 的 MAD/max 与 λ₁/负模态;③ 转动恒等式
#    ||H(ΩR)−Ωg||(gold 值 = 恒等式自身地板,rec 超它太多 = 恢复或差分有问题)

# 3) ORCA 轨冒烟(181:ORCA_CMD=/home/ruigengji/ORCA611/orca;PBS:module load orca/6.1.1)
ORCA_CMD=/home/ruigengji/ORCA611/orca CCM_ORCA_NPROCS=36 \
PYTHONPATH=src $PY experiments/2026-11-11_fp32hess_charged_f0/run_m1.py \
    --id acetaldehyde_opt_01 --backend orca --smoke
#    自检:ORCA 探针应与 gold 精确一致(同协议同程序),除 FD 截断外应 ≈ 0

# 4) GPU 尝试(gpu4pyscf;2080 Ti 上 1.8.1 无 kernel 的前科在案,5090 未核实;
#    失败会干净地报错,不影响其他轨)
PYTHONPATH=src $PY experiments/2026-11-11_fp32hess_charged_f0/run_m1.py \
    --id acetaldehyde_opt_01 --backend gpu4pyscf --smoke
```

离线测试(计算节点,与既有套件一起):

```bash
PYTHONPATH=src $PY -m pytest tests/test_orca_files.py -q
```

## 看结果时的判读提示

- PySCF 轨的梯度差**不会**是零:PySCF 网格 ≠ ORCA DEFGRID2,这正是设计稿 §4.1 的协议身份分叉。冒烟只回答"功能对不对"(VV10 在不在、量级正不正常),"同级性够不够"由 F1 配对验收(恢复 H vs gold H 的 MAD/λ₁)裁决。
- 恢复 H 的对拍基线是 wave1 gold NumFreq(同几何,`$atoms` 块读出,与 disp xyz 的偏差会写进 manifest 的 `geometry_match_max_A`)。
- 首个构型的 wall/梯度数直接回填设计稿 §5 成本模型的空格(colors 实数、探针费率实数)。

## 边界与纪律

- 未核实项都写在 `manifest.json` 的 `backend_unverified` / `unverified_notes` 字段,不口头转正。
- ORCA 轨需要机器上已配置好的 ORCA 环境(module load 或现成路径);本代码不装任何东西。
- p0 模式(conv_tol 1e-12 / conv_tol_grad 1e-8 / grid 4 / grid_response / 冷启动)是 C1 教训的锚定候选,冻结要过 F0④ 的 h×判据小矩阵。
- git 不动;环境只运行不安装;用户喊停即全停。
