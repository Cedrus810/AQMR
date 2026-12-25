- **2026-10-18 补齐缺的代码(用户指示),未跑任何 QM 计算**。DESIGN 升 v0.5(§4 阶段 B、§5 阶段 D、§2b.4)。
  - 阶段 B:`src/fp32hess/spec.py`(全空间 P=M⁻¹ᐟ²ĤM⁻¹ᐟ²、TR 解析基压缩投影、对角预条件 LOBPCG,不构造 internal_basis)+ `jaxspec.py`(同算法 jax 后端,选型定为 jax)+ `scripts/b_spec.py`。测试 `test_hodlr.py`/`test_spec.py`。
  - 阶段 D:`src/fp32hess/refine.py`(真算子残差证书 + 随机方向 ε(v) + 标记 + 子空间 Rayleigh–Ritz 精化)+ `scripts/d_adapt.py`。测试 `test_refine.py`。pytest 11/11。
  - `c1_real.py` 补 `--conv-grad`/`--o1conv-grad`(STATUS 上一条挂着的"h=0.001 收紧轨道梯度判据"实验现在有入口;缓存 tag 按 conv_grad 区分)。
  - 网关 <login-node> 上 CPU 冒烟(C8 L0 n=78 / C16 L0 n=150,输出在 /tmp):
    - b_spec:lobpcg(numpy/jax、fp64/fp32)在 ε=1e-4/1e-5 的 max|Δν| = 1.64/0.14 cm⁻¹,与阶段 A 全 HODLR 重构的值逐一相同(两条谱路径互相验证)。**求解侧 FP32 的额外误差 <0.01 cm⁻¹**(λ 的绝对尺度 ~2e-4 Hartree,eps32·‖D‖ 折到波数就是 1e-7 量级)——FP32 的风险在构造侧(梯度差分),不在求谱侧,与构想 §2.3 一致。
    - d_adapt:证书上界覆盖 100% 可比模式但保守(典型高估 3–5×);ε(v) 均值 1.8e-4 ≈ ‖H−Ĥ‖₂/‖H‖₂ 1.3e-4。标记 137/144(tol_dnu=1 cm⁻¹)时一轮精化 144 次真 HVP 把 max|Δν| 5.34→0.125;少标记则 HVP 按比例省。
  - GPU 运行(2080 Ti)照规矩等用户说跑;网关上 jax 需 `JAX_PLATFORMS=cpu`(CUDA 插件在无 GPU 节点直接抛错)。

- L1（B3LYP/def2-SVP）烷烃 C8，用户 10-11 批准"跑"，在 181 上用 24 个进程（15:46–17:16）。结果在 `experiments/2026-10-11_stageC1/summary_alkC8L1.txt`。
  - 坑：第一次启动时，工作进程继承了 `OPENBLAS/MKL/OMP_NUM_THREADS=24`（`lib.num_threads(1)` 只管 OpenMP），变成 24 × 24 个线程，每个梯度 256 s。按 PID 停掉重跑，`c1_real.main` 改成在建进程池前把这三个变量临时设为 1，并且收到 SIGTERM 时一起结束工作进程。重跑后每个梯度：格点 3 约 125 s，格点 5 约 171 s。
  - 噪声扫描里没有任何一项按 1/h 变化，全是系统误差，可以分成两部分：
    a) **热启动 SCF 偏差**：PySCF 默认的轨道梯度判据是 √conv_tol，conv_tol 1e-10 时只有 1e-5。用 conv_tol 1e-12 加轨道梯度 1e-8，或者冷启动，就能消掉。
    b) **格点权重响应**：PySCF 的 DFT 梯度和解析 Hessian 都不含这一项，所以差分 Hessian 不对称：不开时不对称度 2.7e-4，开 `grid_response=True` 后降到 9.4e-8。**解析参考 Hessian 本身也带这一项误差，相对大小约 1e-4**；常规双侧差分和它比，MAD 0.30、最大 2.6 cm⁻¹。
  - 以同一批梯度做出的常规双侧差分为参考，O1NumHess 的结果：
    - 单侧 h = 0.005：MAD 1.22、最大 13.6；
    - 单侧 h = 0.001：MAD 0.61、最大 7.6；
    - 全部双侧：MAD 0.42、最大 4.0。
    - 单侧差分仍然是主要问题。缩小步长在 L1 上只修好一半（L0 上几乎全修好）。h = 0.001 那组用的是默认的轨道梯度判据，把它收紧能不能更好还没测。
  - 另外：两个 O1NumHess 同时在项目根目录下建临时目录，有一次在 NFS 上删目录时报 FileNotFoundError。单独重跑就好了；以后同时跑多个时，各自用不同的工作目录。

## 2026-10-25
- PBS <login-node>（48 核，作业 18978，14:53–15:25，用户提供节点）：L1 烷烃 C8 的 O1NumHess 用 SCF conv_tol 1e-12 重跑（轨道梯度判据用 PySCF 默认值 √conv_tol = 1e-6），新算 303 个梯度，每个 150 s。结果写在 `experiments/2026-10-11_stageC1/summary_alkC8L1.txt` 第 3 节。
  - 以同一批梯度的常规双侧差分为参考：单侧 h = 0.001 从 MAD 0.61 / 最大 7.6 降到 0.55 / 6.4；全部双侧 0.39 / 4.1；单侧 h = 0.005 不变（1.19 / 13.5）。常规双侧差分的不对称度从 3.1e-4 降到 1.7e-4。
  - 收紧 SCF 只带来一点改进。L1 上单侧 h = 0.001 仍比全部双侧差约 40%，L0 上只差约 20%。剩下这部分来自哪里还没确定；格点权重响应没有纳入，也没测过。
  - `scripts/c1_real.py` 在 10-18 被改过（不是本窗口）：加了 `conv_grad` / `--o1conv-grad` 等选项。这次没有用这些选项，结果和改动之前的代码路径一致：1e-10 那组从缓存重算，数字完全相同。
- 冒烟（181，23:47–23:56，`experiments/2026-10-25_stageC1_cg/smoke/`）：别的窗口加的 `--o1conv-grad` 选项能跑通。conv_tol 1e-12 下，轨道梯度判据从默认的 1e-6 收到 1e-8：
  - 同一批几何点上梯度相差中位数 5.6e-9、最大 5.6e-8；除以 h = 0.001，相当于 Hessian 上 5.6e-5，和 SCF 偏差同一量级；
  - 单个梯度约 270 s，是默认判据的两倍多。
  - 25 个梯度已拷进 `alkC8L1/gcache_o1_ct1e-12_cg1e-08.npz`，正式作业接着用。
  - 正式作业的 PBS 脚本已写好：`experiments/2026-10-11_stageC1/pbs_alkC8L1_cg8.zsh`，`host=HOST` 等有空节点时再填。
- 修 bug：`c1_real.py` 收到 SIGTERM 后会挂住，冒烟时 timeout 停不掉它，只好按 PID `kill -9`。原因是处理函数用了 `sys.exit`：主线程一直等 O1NumHess 的线程，而这些线程卡在已经结束的进程池上。现在改成 `os._exit(143)`。**改动没有在真实运行中验证过。**
