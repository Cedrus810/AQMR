# AQMR 批量 Hessian 打标 P0–P2 施工交接

日期：2026-12-16。范围：落实 `HESSIAN_LABEL_DESIGN_2026-12-12.md` 的 P0–P2；P3 保持独立算法研究，P4 仅保留明确拒绝/准入边界。

## 1. 本轮交付

新增批量管线，与旧 `aqmr.runner` 单帧自适应链路并存，不改旧 runspec 行为。

| 文件 | 职责 |
|---|---|
| `src/aqmr/batch_schema.py` | 规范化 frame、protocol、reference、point、Hessian 身份；内容散列；原子 JSON 写；label 状态 |
| `src/aqmr/batch_store.py` | 单协调者内容寻址存储；点/参考/H/label 提交；校验；重复提交；来源映射；attempt 恢复 |
| `src/aqmr/batch_budget.py` | 总核数/GPU/worker 资源信封；持久化调用预留；全局、分帧、墙钟预算；成本账本 |
| `src/aqmr/batch_native.py` | GPU4PySCF/PySCF RKS 原生同帧 E/F/H；ORCA EnGrad+NumFreq 只读导入 |
| `src/aqmr/batch_quality.py` | 原始 H 非对称、逐轴平移、非驻点转动、方向导数、能量–梯度、holdout、参考谱质检 |
| `src/aqmr/batch_fd.py` | 通用 PySCF/GPU4PySCF FD 点求解；pyscf_wb97mv A2g/staged 参考与位移动点 |
| `src/aqmr/batch_planner.py` | 刚体秩与补列、内部方向、双侧/单侧/四点任务、holdout、原始/对称 H 组装 |
| `src/aqmr/batch_executor.py` | 点级去重、成组预留、spawn worker、多 GPU 分配、失败隔离、恢复执行 |
| `src/aqmr/batch_runner.py` | TOML + JSONL 批量 CLI、dry-run、帧级状态、ORCA 对照、label 发布 |
| `tests/test_batch_store.py` | P0 身份、缓存、冲突、预算、恢复回归 |
| `tests/test_batch_native_quality.py` | P1 轴序、原始 H、平移/转动、ORCA 导入回归 |
| `tests/test_batch_fd.py` | P2 合成二次型端到端、模板共享、预算、失败重试、原生/FD 发布回归 |
| `data/runspecs/batch_native_example.toml` | 原生路径示例协议 |
| `data/runspecs/batch_fd_example.toml` | A2g FD 路径示例协议 |
| `data/frames/example_h2o.jsonl` | 批量输入格式示例 |

## 2. 关键实现口径

### P0 身份与恢复

- frame 身份使用有序原子序数、规范化 float64 bohr 坐标、电荷、多重度、目标态和约束；不用近似舍入命中。
- protocol 必须包含 `engine/engine_version/method/basis/spin_form`，其余实际设置全部进入散列。
- point 身份 = reference + 实际坐标 + 点策略 + replicate；`role` 只是元数据，不阻止同一点跨模板命中。
- worker 只写自己的 attempt 目录；协调者校验 point id、形状、有限性后原子安装，再更新索引。
- 崩溃可能留下 orphan artifact 或 interrupted attempt，但不会产生半个可见点或两份有效 label。
- label 唯一键包含数据集版本、frame、protocol、质量/生成规则；同键不同 H 直接报错。
- 预算预留先写 ledger，再派发；重启不会把已预留额度重新当成未使用。

### P1 原生与质检

- 原生路径只允许 RKS；UKS 在 P4 前明确拒绝。
- 请求的 `engine_version` 与安装版本不一致时，在计算前拒绝，避免静默换协议。
- E、g、H 来自同一收敛 mean-field 对象；H 保持原始非对称，另存显式对称视图。
- ORCA `.hess` 读取器会对称化，因此 provenance 明确标记原始非对称不可观察。
- 平移检查按三个轴分别检查 `H t`，不用行总和掩盖轴置换。
- 转动检查使用非驻点恒等式 `H(ΩR)=Ωg=-ΩF`，不把非驻点转响应置零。

### P2 FD 与并发

- A2g：参考点 staged seed → 固定最终 XC/NLC/SGX 算子；位移动点从参考密度出发，梯度复用同一 SCF 对象。
- staged：保留旧 staged 路径作为对照。
- 双侧、单侧、四点模板共享 ±h 点；double4 额外请求 ±2h。
- 非线性体系刚体秩通常为 6，线性为 5；秩由几何 SVD 判定。
- 正负点按组预留预算；余额不足不派发半组。
- holdout 在全部 fit 组获得预算后才预留，不能挤占完整 H 所需点。
- `spawn` worker 在导入 QM/CUDA 前设置 `CUDA_VISIBLE_DEVICES`；BLAS/OpenMP 不超过总核数。
- 单点失败只隔离该组；已成功点保留，重试复用。

## 3. 运行

```bash
cd /home/ruigengji/AQMR
export PYTHONPATH=src

# 干跑：零 QM、零 GPU
python -m aqmr.batch_runner \
  --config data/runspecs/batch_native_example.toml --dry-run

# 计算节点：原生路径
python -m aqmr.batch_runner \
  --config data/runspecs/batch_native_example.toml

# 计算节点：A2g FD
python -m aqmr.batch_runner \
  --config data/runspecs/batch_fd_example.toml

# 计算节点：离线回归
python -m pytest tests/test_batch_store.py \
  tests/test_batch_native_quality.py tests/test_batch_fd.py -q
```

输出根目录下：

```text
batch_manifest.json
batch_report.json
ledger.json
store/
  index.json
  sources/
  references/<ref_id>/{reference.json,reference.npz,density.npy}
  points/<point_id>/{point.json,point.npz}
  hessians/<hessian_id>/{manifest.json,arrays.npz}
  labels/<label_id>/{manifest.json,label.npz}
  attempts/
```

`arrays.npz/label.npz` 含 `Z、R_bohr、E_eh、F_eh_bohr、H_raw、H_sym、gradient`。训练只读取 `status=committed`；`quarantined` 保留供复核，不进入训练清单。

## 4. 本轮验证结果

已执行：

- `python -m py_compile src/aqmr/batch_*.py tests/test_batch_*.py`：通过。
- `PYTHONPATH=src python -c "import aqmr.batch_...`：9 个批量模块导入通过，未导入 QM 后端。
- `PYTHONPATH=src python -m pytest tests/test_batch_store.py tests/test_batch_native_quality.py tests/test_batch_fd.py --collect-only -q`：18/18 收集成功。
- `PYTHONPATH=src python -m pytest tests/ --collect-only -q`：全库 122/122 收集成功。
- 两个示例配置 `--dry-run` 均通过：原生路径计划 0 个点调用；H3 FD 路径计划 14 个点调用（6 个 fit + 8 个 holdout），均零 QM/GPU。

未执行：

- 未运行上述 pytest（项目登录节点纪律）。
- 未运行任何真实 QM、GPU、ORCA 或多 GPU benchmark。
- 未做原生 vs ORCA 同协议辨别实验。
- 未实现 P3 共享电子响应或 P4 UKS/r2scan_jax。

## 5. 下一步建议

1. 在计算节点先跑 18 项离线回归；失败不要绕过。
2. 按 12-12 设计稿做四帧原生/FD/ORCA 辨别实验，先决定标签协议，再扩批量。
3. 原生路径通过后再做多 GPU 吞吐；FD 以同机 ORCA NumFreq 完整墙钟为对照。
4. P3 单独开局：先测原生解析 H 的 SCF/Hessian 成本分解与共享响应收益空间，不把现有 FD 缓存包装成 CPSCF。
5. P4 独立准入：UKS 需要占据/自旋/态跟踪；r2scan_jax 先确认 Stateweaver 接口与验证范围。
