"""Molecule registry, geometry loading and programmatic builders.

Real-run geometries come from XYZ files under data/xyz/ (user-supplied
optimised structures) or from fp32hess.geom programmatic builders (unoptimised
starting geometries; per fp32hess.geom docstring these are not stationary
points and are meant to be optimised first).  Offline tests use the
deliberately unphysical :func:`synthetic_geometry`.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .units import ANG2BOHR

# standard atomic weights (amu), elements 1-36
MASS = {
    "H": 1.008, "He": 4.003, "Li": 6.94, "Be": 9.012, "B": 11.01,
    "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180,
    "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974,
    "S": 32.06, "Cl": 35.45, "Ar": 39.948, "K": 39.098, "Ca": 40.078,
    "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938,
    "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Se": 78.971, "Br": 79.904,
    "Kr": 83.798,
}

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
XYZ_DIR = DATA_DIR / "xyz"


@dataclass(frozen=True)
class Geometry:
    """Atoms + Cartesian coordinates in Angstrom."""

    atoms: tuple[str, ...]
    coords_ang: np.ndarray

    @property
    def coords_bohr(self) -> np.ndarray:
        return self.coords_ang * ANG2BOHR

    @property
    def masses(self) -> np.ndarray:
        try:
            return np.array([MASS[a] for a in self.atoms])
        except KeyError as e:
            raise KeyError(f"no mass tabulated for element {e}") from None

    @property
    def n_dof(self) -> int:
        return 3 * len(self.atoms)

    def formula(self) -> str:
        from collections import Counter
        c = Counter(self.atoms)
        return "".join(f"{s}{c[s] if c[s] > 1 else ''}" for s in sorted(c))


# ---------------------------------------------------------------------------
# loaders


def read_xyz(path: str | Path) -> Geometry:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; optimised geometries are user-supplied "
            f"(see data/xyz/README.md)"
        )
    lines = path.read_text().splitlines()
    n = int(lines[0].split()[0])
    atoms, xyz = [], []
    for ln in lines[2:2 + n]:
        parts = ln.split()
        atoms.append(parts[0])
        xyz.append([float(x) for x in parts[1:4]])
    return Geometry(tuple(atoms), np.array(xyz))


@dataclass(frozen=True)
class MoleculeSpec:
    name: str
    family: str
    formula: str
    role: str = "candidate"          # calib | test | ts | open-shell | smoke
    charge: int = 0
    spin: int = 0                    # 2S
    xyz: str | None = None           # file name under data/xyz/
    builder: str | None = None       # "fp32hess:alkane:8" or "builtin:water"
    symmetry_number: int = 1         # for rotational entropy (candidate)


# design-doc v0.2 section 9 candidate table (D7 pending).  Entries without
# xyz/builder are registry placeholders and cannot be loaded yet.
REGISTRY: dict[str, MoleculeSpec] = {s.name: s for s in [
    MoleculeSpec("butane", "alkane", "C4H10", "calib", builder="fp32hess:alkane:4"),
    MoleculeSpec("octane", "alkane", "C8H18", "calib", builder="fp32hess:alkane:8"),
    MoleculeSpec("dodecane", "alkane", "C12H26", "test", builder="fp32hess:alkane:12"),
    MoleculeSpec("butadiene", "polyene", "C4H6", "calib", builder="fp32hess:polyene:4"),
    MoleculeSpec("hexatriene", "polyene", "C6H8", "calib", builder="fp32hess:polyene:6"),
    MoleculeSpec("octatetraene", "polyene", "C8H10", "test", builder="fp32hess:polyene:8"),
    MoleculeSpec("adamantane", "compact", "C10H16", "test", xyz="adamantane.xyz"),
    MoleculeSpec("cubane", "compact", "C8H8", "test", xyz="cubane.xyz"),
    MoleculeSpec("water_hexamer_prism", "noncov", "(H2O)6", "calib",
                 xyz="water_hexamer_prism.xyz"),
    MoleculeSpec("benzene_dimer", "noncov", "(C6H6)2", "test", xyz="benzene_dimer.xyz"),
    MoleculeSpec("malonaldehyde_ts", "ts", "C3H4O2", "ts", xyz="malonaldehyde_ts.xyz"),
    MoleculeSpec("fe_hexaaqua", "metals", "[Fe(H2O)6]2+", "open-shell",
                 charge=2, spin=4, xyz="fe_hexaaqua.xyz"),   # high-spin S=2, candidate
    MoleculeSpec("water", "smoke", "H2O", "smoke", builder="builtin:water"),
    # wave1 charged label frames (gold ORCA NumFreq exists; xyz written from the gold .hess $atoms)
    MoleculeSpec("oxocarb_cat_opt_03", "charged", "C2H5O+", "smoke", charge=1,
                 xyz="oxocarb_cat_opt_03.xyz"),
]}


def _builtin_water() -> Geometry:
    # standard geometry (r = 0.9572 A, angle 104.52 deg); pipeline smoke only,
    # not a B3LYP/def2-SVP stationary point
    r, th = 0.9572, np.deg2rad(104.52)
    x = r * np.sin(th / 2)
    y = r * np.cos(th / 2)
    return Geometry(("O", "H", "H"), np.array([[0.0, 0.0, 0.0],
                                               [x, y, 0.0],
                                               [-x, y, 0.0]]))


def load_fp32hess():
    """Import fp32hess read-only (never writes to that project).

    fp32hess/__init__.py is empty, so submodules must be imported explicitly.
    Default source is the in-repo FP32_Hessian/src (merged 2026-10-28).
    """
    try:
        import fp32hess  # noqa
    except ImportError:
        src = os.environ.get(
            "FP32HESS_SRC",
            str(Path(__file__).resolve().parents[2] / "FP32_Hessian" / "src"))
        if Path(src, "fp32hess").is_dir():
            if src not in sys.path:
                sys.path.insert(0, src)
            import fp32hess  # noqa
        else:
            raise ImportError(
                "fp32hess not importable; set FP32HESS_SRC to FP32_Hessian/src"
            )
    import fp32hess.geom
    import fp32hess.recover
    import fp32hess.vib
    return fp32hess


def _from_fp32hess(builder: str, arg) -> Geometry:
    fp = load_fp32hess()
    fn = {"alkane": fp.geom.alkane, "polyene": fp.geom.polyene,
          "diamondoid": fp.geom.diamondoid}[builder]
    atoms = fn(arg)
    syms = tuple(s for s, _ in atoms)
    coords = np.array([x for _, x in atoms])
    return Geometry(syms, coords)


def load_geometry(name: str) -> Geometry:
    spec = REGISTRY[name]
    # a file data/xyz/<name>.xyz always wins (allows supplying optimised
    # geometries for builder-backed systems too)
    override = XYZ_DIR / f"{name}.xyz"
    if override.exists():
        return read_xyz(override)
    if spec.xyz is not None:
        raise FileNotFoundError(
            f"{spec.xyz} not found under data/xyz/; optimised geometries are "
            f"user-supplied (see data/xyz/README.md)"
        )
    if spec.builder:
        kind, _, rest = spec.builder.partition(":")
        if kind == "builtin":
            if rest == "water":
                return _builtin_water()
            raise KeyError(f"unknown builtin {rest!r}")
        if kind == "fp32hess":
            b, _, arg = rest.partition(":")
            return _from_fp32hess(b, int(arg))
    raise FileNotFoundError(
        f"system {name!r} has no geometry yet "
        f"(xyz={spec.xyz}, builder={spec.builder}); see data/xyz/README.md"
    )


def load_system(name: str) -> tuple[MoleculeSpec, Geometry]:
    return REGISTRY[name], load_geometry(name)


def synthetic_geometry(n_atoms: int, seed: int = 0) -> Geometry:
    """Deterministic non-linear coordinate cloud, alternating C/H masses.

    Offline tests only: the shape is unphysical, chosen so the rigid-mode
    subspace is 6-dimensional and everything is reproducible.
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(-1.5, 1.5, size=(n_atoms, 3))
    if n_atoms >= 3:  # break accidental collinearity deterministically
        coords[1, 1] += 1.0
        coords[2, 2] += 0.7
    atoms = tuple("C" if i % 3 == 0 else "H" for i in range(n_atoms))
    return Geometry(atoms, coords)
