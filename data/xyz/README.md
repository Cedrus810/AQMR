# data/xyz — 体系几何输入

这里放**优化后**的笛卡尔坐标(XYZ 格式,单位 Å)。AQMR 第一阶段全部在优化极小值上做谐振动(设计稿 v0.2 §7.1);非驻点几何请勿放进正式 run。

## 登记表(aqmr/systems.py REGISTRY 必须能找到同名文件)

| 文件名 | 体系 | 状态 | 说明 |
|---|---|---|---|
| `adamantane.xyz` | 金刚烷 C10H16 | 待提供 | 也可用 fp32hess.geom.diamondoid(r) 生成,A0 定 r |
| `cubane.xyz` | 立方烷 C8H8 | 待提供 | |
| `water_hexamer_prism.xyz` | 水六棱晶 | 待提供 | 低频/软模校准体系 |
| `benzene_dimer.xyz` | 苯二聚体 | 待提供 | 备选非共价体系 |
| `malonaldehyde_ts.xyz` | 丙二醛质子转移 TS | 待提供 | 过渡态单列;须是 TS 优化几何 |
| `fe_hexaaqua.xyz` | [Fe(H₂O)₆]²⁺ | 待提供 | D 阶段;charge=+2, spin=4(高旋,候选) |

格式:

```
<原子数>
<注释行>
<元素> <x> <y> <z>
...
```

烷烃/聚烯系列不需要 XYZ:REGISTRY 直接调 `fp32hess.geom.alkane / polyene`(程序化几何,未优化——正式 B1/C 阶段建议先经你的优化流程,或提供优化后的 XYZ 覆盖:同体系名放 XYZ 优先于 builder)。
