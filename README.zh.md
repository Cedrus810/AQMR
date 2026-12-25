[English](README.md) | **中文**

# AQMR — 自适应量子化学分子响应

用量子化学算分子的 Hessian 和谐振频率。包含三部分：给 gpu4pyscf 解析 Hessian 提速的 GPU 实现；把一批几何
算成 E/F/H 标签、可断点续跑的管线；以及自动选择差分方向、步长和计算设置的研究代码。

**状态：研究代码，alpha（0.1.0）。** GPU Hessian 已和原版 gpu4pyscf 对拍。打标管线跑过小批量。自适应层能跑通，
但还没有胜过普通的有限差分 Hessian。

## 现状

| 部分 | 状态 | 依据 |
|---|---|---|
| gpu4pyscf DF Hessian 提速（`aqmr.gpu_response`） | 14、19 原子阳离子上快 3.1、3.9 倍，Hessian 相差不到 1e-11 Eh/bohr² | [结果 §1](docs/results.md#1-gpu-hessian) |
| 批量 E/F/H 打标，解析路径（`aqmr.batch_runner`） | 33 个分子全部完成 | [结果 §2](docs/results.md#2-native-df-hessian-against-finite-differences-and-orca) |
| 批量打标的多卡、热启动、`--shard` | 已写，只用桩模块核对过 | [ROADMAP](ROADMAP.md) |
| 有限差分批量打标（ωB97M-V/COSX） | 可用；唯一对比过的分子上比 ORCA NumFreq 慢 1.6 倍 | [结果 §4](docs/results.md#4-finite-difference-labels) |
| 多方向共享 CPSCF 响应（`aqmr.response_study`） | 结果正确，辛烷上比原生 Hessian 慢 4%，留作研究 | [结果 §3](docs/results.md#3-shared-cpscf-response) |
| 自适应有限差分（`aqmr.runner`） | 能端到端跑通；辛烷上用的梯度比参考还多 | [结果 §5](docs/results.md#5-adaptive-finite-differences) |
| 结构化 Hessian 恢复与求谱（`FP32_Hessian/`） | 在模型 Hessian 和一个真实烷烃上测过 | [FP32_Hessian](FP32_Hessian/README.md) |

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
