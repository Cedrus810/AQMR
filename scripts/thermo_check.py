#!/usr/bin/env python
"""thermo_check — thermochemistry cross-check helper.

Prints RRHO and qRRHO thermochemistry side by side for a frequency list, so
the numbers can be cross-checked against an external program (ORCA / gx /
xtb).  Run anywhere; no electronic structure involved.

Usage:
    python scripts/thermo_check.py --system water \
        --freqs 1648,3811,3939 --symmetry 2
    python scripts/thermo_check.py --geometry my.xyz --freqs-file freqs.txt \
        --symmetry 1 --T 298.15
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from aqmr.metrics import thermochemistry
from aqmr.systems import REGISTRY, load_geometry, read_xyz


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--system", help=f"registry name: {sorted(REGISTRY)}")
    src.add_argument("--geometry", help="xyz file path")
    ap.add_argument("--freqs", help="comma-separated wavenumbers, cm^-1")
    ap.add_argument("--freqs-file", help="one wavenumber per line, cm^-1")
    ap.add_argument("--symmetry", type=int, default=1,
                    help="rotational symmetry number (water: 2)")
    ap.add_argument("--T", type=float, default=298.15)
    args = ap.parse_args(argv)

    if args.freqs:
        nu = np.array([float(x) for x in args.freqs.split(",")])
    elif args.freqs_file:
        nu = np.array([float(x) for x in
                       Path(args.freqs_file).read_text().split()])
    else:
        ap.error("need --freqs or --freqs-file")

    if args.system:
        g = load_geometry(args.system)
    else:
        g = read_xyz(args.geometry)

    m = g.masses
    for quasi in (False, True):
        th = thermochemistry(nu, g.coords_ang, m, float(m.sum()),
                             symmetry_number=args.symmetry, T=args.T,
                             quasi=quasi)
        tag = "qRRHO(Grimme S, w0=100)" if quasi else "RRHO(harmonic)"
        print(f"== {tag} ==")
        for k in ("ZPE_kj", "E_vib_kj", "E_rot_kj", "E_trans_kj", "E_total_kj",
                  "H_kj", "S_vib_kj", "S_rot_kj", "S_trans_kj", "S_total_kj",
                  "G_kj"):
            print(f"  {k:14s} {th[k]:12.4f}")
    print(f"conventions: ideal gas, 1 bar, T={args.T} K, "
          f"sigma={args.symmetry}, linear-rotor flag follows geometry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
