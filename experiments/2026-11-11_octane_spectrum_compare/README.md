# octane 三 run 谱对拍(挂账验收项)

日期:2026-11-11。状态:脚本就绪,**未运行**(执行归用户;任何节点,秒级,纯离线 numpy)。

 closes:HANDOVER 2026-10-19 遗留——"把 BASE、B1 的谱和 REF 对比(freq_comparison)"从未做过;这也是恢复路线第一次与真参考对谱。

## 运行

```bash
cd /home/ruigengji/AQMR
PYTHONPATH=src /home/ruigengji/miniforge3/envs/pyscf-env/bin/python \
    experiments/2026-11-11_octane_spectrum_compare/compare_octane_runs.py
```

## 看什么

- `BASE vs REF`(着色+fp32hess 恢复,110 grads vs 全笛卡尔 p_ref 164 grads):MAD/max dnu、分频段((−∞,200)/(200,1000)/(1000,∞) cm⁻¹)、负模态数、ZPE 差——**恢复谱精度的第一个实测数**;
- `B1 vs REF`(自适应,506 grads,status=max_rounds 未冻结):同口径,外加成本对比(5.5× BASE 的墙钟买到了什么);
- `BASE vs B1`:自适应相对冻结基线是否至少没变差;
- holdout.max 对照(BASE 1.63e-3 / B1 1.64e-3 / REF 5.4e-6 Eh/bohr²)与谱误差是否同向。

结果:`comparison.json`(含逐对 freq_comparison 全字段)。判读后回填 HANDOVER/带电路线稿 §10 的遗留清单。
