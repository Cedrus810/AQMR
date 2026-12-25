# Geometries

Optimized geometries in XYZ format, Å. The adaptive layer assumes a stationary point.

`octane.xyz` is optimized with B3LYP-D3(BJ)/def2-SVP. The registry in `src/aqmr/systems.py` also names
the systems below; they cannot be run until their file is added here.

| File | System |
|---|---|
| `adamantane.xyz` | adamantane, C10H16 |
| `cubane.xyz` | cubane, C8H8 |
| `water_hexamer_prism.xyz` | water hexamer, prism |
| `benzene_dimer.xyz` | benzene dimer |
| `malonaldehyde_ts.xyz` | proton-transfer transition state of malonaldehyde |
| `fe_hexaaqua.xyz` | [Fe(H2O)6]2+, charge +2, high spin |
| `oxocarb_cat_opt_03.xyz` | C2H5O+ |

Alkanes and polyenes without a file are built in an idealized, unoptimized geometry.
