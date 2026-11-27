# AQMR 项目约定

## 设计稿

- `DESIGN_DRAFT.md`（v0.2，2026-10-18）。用户自述对该稿"拿不准"：稿内所有 ★D 决策点与候选阈值均未批；与用户最新口头决定冲突时以用户为准。

## 环境

| 环境 | 路径 | 生产环境？ |
|---|---|---|
| pyscf-env | `/home/ruigengji/miniforge3/envs/pyscf-env/bin/python`（numpy 2.5.3 / pyscf 2.14 / gpu4pyscf 已装） | **未确认**（2026-10-19 问过未答）→ 按生产环境对待：只用不改，不 pip/conda 安装卸载升级 |

## 协作

- 代码与 STATUS/HANDOVER/README 最初由 ZCode 写成（2026-10-18）。Claude 2026-10-19 按用户指示"顺着验收清单修"，修改记录见 `HANDOVER.md` 末尾"2026-10-19 Claude 修复记录"。
- 依托项目 `r2scan_jax` 只读。`pyscf_wb97mv` 原为只读；2026-11-11 用户同意在其中加 AO 缓存（原话："可以  同意"），改动记录见 `pyscf_wb97mv/STATUS.md` 末节与 `HANDOFF_2026-11-11_label_route.md` §8.7。改它的已有文件要在 183 上做（181 的 NFS 视图会过期）。
- **FP32_Hessian 已并入本仓**（2026-10-28，用户原话："是的我们要 合并俩本地项目到一个整库"）：物理位置 `AQMR/FP32_Hessian/`，旧路径 `/home/ruigengji/FP32_Hessian` 是指向它的软链接（别的窗口/旧文档照常可用，勿删）。FP32_Hessian 自己的规则见 `FP32_Hessian/CLAUDE.md`。`aqmr.systems.load_fp32hess` 默认从仓内 `FP32_Hessian/src` 导入。
- 本仓尚未接远端：git 由用户执行，方案见 `.commit_drafts/`。
