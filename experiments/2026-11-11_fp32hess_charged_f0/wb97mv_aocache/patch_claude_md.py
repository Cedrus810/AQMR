from pathlib import Path
p = Path("/home/ruigengji/AQMR/CLAUDE.md"); s = p.read_text()
old = "- 依托项目 `pyscf_wb97mv`、`r2scan_jax` 只读。"
new = ("- 依托项目 `r2scan_jax` 只读。`pyscf_wb97mv` 原为只读；2026-11-11 用户同意在其中加 AO 缓存（原话：\"可以  同意\"），"
       "改动记录见 `pyscf_wb97mv/STATUS.md` 末节与 `HANDOFF_2026-11-11_label_route.md` §8.7。改它的已有文件要在 183 上做（181 的 NFS 视图会过期）。")
assert s.count(old) == 1; p.write_text(s.replace(old, new)); print("CLAUDE.md updated")
