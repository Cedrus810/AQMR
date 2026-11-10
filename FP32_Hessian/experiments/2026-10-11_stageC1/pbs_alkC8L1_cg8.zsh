#!/bin/zsh
# PBS 模板。只改标了 ← 的几处，其余不动。来源：/home/ruigengji/E3D/learn_thermal.zsh 头部（跑通过）。
# 不加 set -u（mamba activate 遇到未定义变量会退出）；不夹带冒烟/测试步骤。
# 提交：qsub job.zsh
# #PBS 行末尾不能带注释（qsub 报 directive error，2026-10-23 实测），要改的项说明写在上一行：
# ← -q：walltime > 72h 改成 week
#PBS -q default
# ← select：host 填空节点；ncpus/ngpus/mem 按节点改（纯 CPU 节点去掉 ngpus）
#PBS -l select=1:ncpus=48:mem=180gb:host=HOST
# ← walltime：default 最多 72h；week 最多 144h
#PBS -l walltime=03:00:00
#PBS -j oe
# ← -N：作业名
#PBS -N c1_C8L1_cg8
test $PBS_O_WORKDIR && cd $PBS_O_WORKDIR
. /home/apps/Modules/init/profile.sh
export MODULEPATH=/home/ruigengji/modulefiles:$MODULEPATH
# module load CUDA                                         # ← 只有 pyscf-env 需要（用户印象，未核实），其他环境别加

export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba
export MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate pyscf-env                                   # ← 环境名

cd /home/ruigengji/FP32_Hessian                            # ← 项目目录
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48               # ← 等于 ncpus
P=/home/ruigengji/miniforge3/envs/pyscf-env/bin/python     # ← 和环境名一起改
echo "=== $(date '+%F %T')  host $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$P -u scripts/c1_real.py alkane 8 L1 experiments/2026-10-11_stageC1/alkC8L1 --stages o1nh --o1conv 1e-12 --o1conv-grad 1e-8 --o1deltas 0.001 --o1ds --fd2 --nwork 47 --max-memory 20000 2>&1 | grep --line-buffered -v "Detect OpenMP" > experiments/2026-10-11_stageC1/alkC8L1_cg8_pbs.log   # ← 运行命令
echo "=== done $(date '+%F %T') ==="
