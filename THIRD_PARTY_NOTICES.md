# Third-party code

| Where | Origin | License | Changes |
|---|---|---|---|
| `src/aqmr/gpu_response.py` | [GPU4PySCF](https://github.com/pyscf/gpu4pyscf) 1.8.1: `gpu4pyscf/hessian/rks.py`, `gpu4pyscf/df/hessian/rks.py`, `gpu4pyscf/lib/gdft/vv10.cu`. Copyright 2021-2026 The PySCF Developers | Apache-2.0, [text](LICENSES/Apache-2.0.txt) | equations and C-kernel calls kept; algorithm rewritten, see the file header |
| `FP32_Hessian/third_party/O1NumHess` | [O1NumHess](https://arxiv.org/abs/2508.07544). Copyright 2025 Luo Shaohang; Wang Zikuan (Shandong University) | MIT, `LICENSE` in the directory | none intended; used by the comparison scripts only |
| `FP32_Hessian/third_party/O1NumHess_QC` | O1NumHess_QC, same authors | MIT, `LICENSE` in the directory | none intended; used by the comparison scripts only |

Everything else is under the MIT license in [LICENSE](LICENSE).
