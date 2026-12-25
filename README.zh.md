[English](README.md) | **中文**

# AQMR — 自适应量子化学分子响应

**面向机器学习势（MLP）的分子 Hessian（E/F/H）打标工具链。**

训练和评测带二阶导数监督的机器学习势（Hessian-informed MLP、振动谱预测、带电/柔性体系及过渡态建模）需要大规模、可复现的**能量 / 力 / Hessian（E/F/H）**量子化学标签。AQMR 围绕这一目标由两大块组成：

- **核心 AQMR（`src/aqmr/`）**：面向 `gpu4pyscf` 的解析 DF Hessian GPU 加速路径、支持断点续跑与质检的批量 E/F/H 打标管线，以及自适应有限差分研究层。
- **`FP32_Hessian/`（`fp32hess`）**：结构化 Hessian 恢复（局部+低秩、HODLR）与 FP32/JAX 振动谱求解器。

**状态：研究代码，alpha（0.1.0）。** GPU 解析 Hessian 已与原版 `gpu4pyscf` 对拍通过；批量打标管线已跑通小规模验证面板；自适应层可端到端运行，但尚未胜过普通有限差分。详见[性能与现状](#性能与现状)。

## 性能与现状

| 模块 | 性能与精度表现 | 依据 |
|---|---|---|
| gpu4pyscf DF Hessian 提速（`aqmr.gpu_response`） | RTX 5090（ωB97M-V/def2-TZVPD）上，14/19 原子阳离子分别提速 **3.1× / 3.9×**，与原版 `gpu4pyscf 1.8.1` 最大差 **< 7.1e-12 Eh/bohr²** | [结果 §1](docs/results.md#1-gpu-hessian) |
| 批量 E/F/H 打标，解析路径（`aqmr.batch_runner`） | 验证面板 **33/33** 全部完成；开启格点响应后与有限差分一致到 **1.1e-5 Eh/bohr²** | [结果 §2](docs/results.md#2-native-df-hessian-against-finite-differences-and-orca) |
| 批量打标的多卡、热启动、`--shard` | 已实现，目前仅通过桩模块验证 | [ROADMAP](ROADMAP.md) |
| 有限差分批量打标（ωB97M-V/COSX） | 接入 [pyscf-wb97mv-fast](https://github.com/Cedrus810/pyscf-wb97mv-fast)；较朴素 PySCF 有限差分快 3.1×，单分子对比 ORCA NumFreq 慢 1.6× | [结果 §4](docs/results.md#4-finite-difference-labels) |
| 多方向共享 CPSCF 响应（`aqmr.response_study`） | 数值正确，辛烷上比原生 Hessian 慢 4%，留作研究 | [结果 §3](docs/results.md#3-shared-cpscf-response) |
| 自适应有限差分（`aqmr.runner`） | 可端到端跑通；目前辛烷上梯度调用数高于参考有限差分 | [结果 §5](docs/results.md#5-adaptive-finite-differences) |
| 结构化 Hessian 恢复与求谱（`FP32_Hessian/`） | 26/50 原子烷烃上 FP32 LOBPCG 求解误差 **< 0.01 cm⁻¹**；已在模型 Hessian 与真实辛烷上验证 | [FP32_Hessian](FP32_Hessian/README.md) |

## 配套项目：`pyscf-wb97mv-fast`

本项目的有限差分打标路线中，有一部分能力来自配套项目 **[pyscf-wb97mv-fast](https://github.com/Cedrus810/pyscf-wb97mv-fast)**——这是一个面向 PySCF 的 ωB97M-V / COSX 高速能量与解析梯度计算引擎。在 AQMR 中，它作为可选的高速梯度后端用于有限差分 Hessian 打标（`batch_fd` / `wb97mv` 路线）；而基于 `gpu4pyscf` 的 GPU 解析 DF Hessian 路径（`aqmr.gpu_response`）可独立运行，不依赖该项目。

## gpu4pyscf 解析 Hessian 提速

适用于单卡上的 gpu4pyscf 密度拟合 RKS 对象，泛函为 GGA 或 meta-GGA 杂化。对拍只用过 ωB97M-V，其他杂化泛函走同一套代码，但没跑过：

```python
from pyscf import gto
from gpu4pyscf.dft import rks
from aqmr.gpu_response import install

mol = gto.M(atom="O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", basis="def2-tzvpd")
mf = rks.RKS(mol, xc="wb97m-v").density_fit(auxbasis="def2-universal-jkfit")
mf.kernel()

hess = mf.Hessian()
hess.grid_response = True          # 开格点响应时才会替换显式项和 H1
install(hess, nlc_fp32=True)       # 不支持的情况返回 False，不做任何改动
H = hess.kernel()                  # (natm, natm, 3, 3)，Hartree/bohr^2
```

RTX 5090，ωB97M-V/def2-TZVPD，各跑一次：

| 分子 | gpu4pyscf 1.8.1 | AQMR，FP64 | AQMR，VV10 求和用 FP32 | H 最大差 |
|---|---|---|---|---|
| C₇H₇⁺（14 原子） | 52.8 s | 27.9 s | **16.9 s** | 6.9e-12 Eh/bohr² |
| C₆H₁₃⁺（19 原子） | 86.4 s | 39.9 s | **22.3 s** | 7.1e-12 Eh/bohr² |

代码依赖 gpu4pyscf **1.8.1** 的内部接口，其他版本没测过。原理见 [docs/gpu-hessian.md](docs/gpu-hessian.md)（英文）。

## 安装

需要 Python ≥ 3.11。请保留源码目录：`FP32_Hessian/` 和示例数据要从里面读。

```bash
git clone https://github.com/Cedrus810/AQMR.git && cd AQMR
pip install -e .                 # numpy、scipy
pip install -e ".[pyscf,test]"   # 再加 PySCF 和 pytest
```

GPU 部分需要与 CUDA 版本对应的 [gpu4pyscf](https://github.com/pyscf/gpu4pyscf)，例如
`pip install gpu4pyscf-cuda12x==1.8.1`。我们用的安装包不含 RTX 2080 Ti 的核。

## 快速开始

```bash
python -m pytest tests -q                              # 离线测试，几秒，不用 GPU

# 只解析批次、写出计划，不做计算
python -m aqmr.batch_runner --config data/runspecs/batch_native_example.toml --dry-run

# 计算配置里各帧的能量、力和 Hessian（需要 GPU）
python -m aqmr.batch_runner --config data/runspecs/batch_native_example.toml

# 在自己的分子上对比原版和 AQMR 的 Hessian
python benchmarks/hessian_gpu.py molecule.xyz --charge 1
```

输入格式、选项、输出文件和断点续跑见 [docs/batch-labelling.md](docs/batch-labelling.md)（英文）。

## 适用范围

- GPU Hessian 只支持闭壳层杂化泛函、单卡，其余情况走 gpu4pyscf 原实现。
- 计时都是单机单次。
- 密度拟合标签**不能**和 ORCA NumFreq 标签混用：33 个小分子上频率平均绝对偏差的中位数是 1.3 cm⁻¹，单个模式最差 36 cm⁻¹。
- UKS 路径有代码，没有验证。
- 自适应层的阈值和预设是未标定的默认值。

## 待办

| 优先级 | 内容 |
|---|---|
| 高 | 多卡、热启动、`--shard` 在真实批次上跑一遍 |
| 高 | 分片结果的合并工具 |
| 中 | 显式项里的 DF-JK（现在是 benzyl⁺ 上最大的一块） |
| 中 | 更多分子、更多次重复的 GPU Hessian 计时 |
| 中 | 自适应层用谱误差预算驱动，而不是固定阈值 |
| 低 | UKS 验证；GitHub 上的自动测试 |

完整清单见 [ROADMAP.md](ROADMAP.md)（英文）。做过什么、什么时候做的、哪些失败了，见
[DEVELOPMENT.md](DEVELOPMENT.md)（英文）。

## 许可证

MIT，见 [LICENSE](LICENSE)。例外：`src/aqmr/gpu_response.py` 改自 GPU4PySCF，沿用 Apache License 2.0。
随仓的第三方代码列在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
