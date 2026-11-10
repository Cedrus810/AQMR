"""ORCA file IO for the fp32hess charged-label route (2026-11-11).

Readers mirror the conventions validated in CC-MACE
(`experiments/2026-11-09_charged_generalization/qmio.py`, whose geometry
check against disp_geoms passed at 7e-9 A): .engrad = Eh / Eh/bohr,
.hess $hessian = Eh/bohr^2 with $atoms coordinates in bohr.  This module
keeps AQMR's internal units (Eh, Eh/bohr, Eh/bohr^2, Angstrom coordinates);
unit conversion to eV happens only at export/report time.

Constants are the bridge-plan contract values (a, b in §4), identical to
qmio's EH / BOHR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .systems import Geometry

EH = 27.211386245988          # Hartree -> eV
BOHR = 0.529177210903         # bohr -> Angstrom
EH_BOHR2_TO_EV_A2 = EH / BOHR**2


@dataclass(frozen=True)
class EngradRecord:
    energy_eh: float
    gradient: np.ndarray            # flat (3N,), Eh/bohr
    coords_ang: np.ndarray | None   # (N, 3), from the trailing Bohr block if present


@dataclass(frozen=True)
class HessRecord:
    h_eh_bohr2: np.ndarray          # (3N, 3N), symmetrised
    geometry: Geometry
    multiplicity: int | None
    act_energy_eh: float | None


def read_engrad(path: str | Path) -> EngradRecord:
    lines = [l.strip() for l in Path(path).read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    n = int(lines[0])
    energy = float(lines[1])
    g = np.array([float(x) for x in lines[2:2 + 3 * n]])
    if g.size != 3 * n:
        raise ValueError(f"{path}: expected {3 * n} gradient values, got {g.size}")
    coords = None
    rest = lines[2 + 3 * n:]
    if len(rest) >= 3 * n:
        try:
            coords = np.array([float(x) for x in rest[:3 * n]]).reshape(n, 3) * BOHR
        except ValueError:
            coords = None
    return EngradRecord(energy_eh=energy, gradient=g, coords_ang=coords)


def read_hess(path: str | Path) -> HessRecord:
    t = Path(path).read_text().split("\n")
    i = t.index("$hessian")
    n = int(t[i + 1].split()[0])
    H = np.zeros((n, n))
    k = i + 2
    while k < len(t) and t[k].strip() and not t[k].startswith("$"):
        cols = [int(c) for c in t[k].split()]
        k += 1
        for r in range(n):
            v = t[k + r].split()
            H[int(v[0]), cols] = [float(x) for x in v[1:]]
        k += n
    a = t.index("$atoms")
    na = int(t[a + 1].split()[0])
    if na != n // 3:
        raise ValueError(f"{path}: $hessian has {n // 3} atoms, $atoms has {na}")
    atoms, xyz = [], []
    for j in range(na):
        parts = t[a + 2 + j].split()
        atoms.append(parts[0])
        xyz.append([float(x) for x in parts[2:5]])   # element, mass, x, y, z (bohr)
    mult = None
    if "$multiplicity" in t:
        mult = int(t[t.index("$multiplicity") + 1].split()[0])
    act_e = None
    if "$act_energy" in t:
        act_e = float(t[t.index("$act_energy") + 1].split()[0])
    H = 0.5 * (H + H.T)
    return HessRecord(h_eh_bohr2=H,
                      geometry=Geometry(tuple(atoms), np.array(xyz) * BOHR),
                      multiplicity=mult, act_energy_eh=act_e)


def grad_input_text(geometry: Geometry, charge: int, mult: int,
                    job: str = "EnGrad", nprocs: int | None = None,
                    maxcore: int | None = None, moread: str | None = None) -> str:
    """ORCA input with the wave1 charged protocol keywords (2026-11-10
    multistate wave: `! wB97M-V def2-TZVPD DEFGRID2 TightSCF`).  `job` is
    EnGrad for probe gradients; `moread` feeds a converged .gbw as the SCF
    guess (rate lever only - the converged solution identity is unchanged to
    convergence tolerance, and the flag is recorded in run manifests)."""
    lines = [f"! wB97M-V def2-TZVPD DEFGRID2 TightSCF {job}"]
    if nprocs:
        lines.append(f"%pal nprocs {int(nprocs)} end")
    if maxcore:
        lines.append(f"%maxcore {int(maxcore)}")
    if moread:
        lines += ["%scf", f'  guess Moread "{moread}"', "end"]
    lines.append(f"* xyz {int(charge)} {int(mult)}")
    for sym, (x, y, z) in zip(geometry.atoms, geometry.coords_ang):
        lines.append(f"  {sym} {x:.8f} {y:.8f} {z:.8f}")
    lines.append("*")
    return "\n".join(lines) + "\n"


def parse_out_summary(out_text: str) -> dict:
    """Termination / final energy / <S^2> (UKS) from one ORCA output."""
    terminated = "TERMINATED NORMALLY" in out_text
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", out_text)
    s2 = re.findall(r"Expectation value of <S\*\*2>\s*:\s*([\d.]+)", out_text)
    return {
        "terminated_normally": terminated,
        "final_energy_eh": float(e[-1]) if e else None,
        "s2": float(s2[-1]) if s2 else None,   # last block (UKS prints per cycle)
    }
