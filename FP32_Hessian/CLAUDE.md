# FP32_Hessian 项目

> 2026-10-28 起物理位置是 `/home/ruigengji/AQMR/FP32_Hessian/`（并入 AQMR 整库，用户决定）；`/home/ruigengji/FP32_Hessian` 是软链接，旧路径照常可用。

## 角色
- 用户 2026-10-11 把项目**全权交给 Claude**（设计、施工、实跑、验收都由 Claude 负责）。
- 计算任务照全局规则执行：超过 5 分钟、远程、GPU 或生产作业，都要先报计划，等用户说"跑"；冒烟不需要批准。

## 设计稿
- 研究构想：`QM_Hessian_FP32.md`。**还没定稿**（用户 10-11 说的），是构想备忘录，不是施工依据。
- 工程设计（施工依据）：`docs/DESIGN.md`，由 Claude 编写，逐阶段补充。
- 当前状态：`docs/STATUS.md`。

## 环境
- 激活方式：
  ```bash
  export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
  export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
  source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
  mamba activate pyscf-env      # 注意是连字符，不是 pyscf_env
  ```
- **`pyscf-env` 是生产环境**（用户 10-11 确认）：禁止在里面 pip/conda/mamba 安装、卸载或升级，也不许拷贝或新建环境。缺包先问用户。
- 10-11 实测已有的包：python 3.12.14、numpy 2.5.3、scipy 1.18.1、pyscf 2.14.0、gpu4pyscf 1.8.1、cupy 14.2.0、jax 0.11.2（能看到 CUDA）、geometric 1.1.1、h5py 3.16.0。
  没有：torch、rdkit、xtb/tblite、dftd3/4、matplotlib、numba、ase。
- 181 和 180 上都有这个环境。

## 目录约定
- `src/fp32hess/`：库代码
- `scripts/`：驱动脚本
- `experiments/<日期>_<主题>/`：每次计算的输入、日志和结果（不放到 /tmp）
- `data/`：参考 Hessian（HDF5 格式）
