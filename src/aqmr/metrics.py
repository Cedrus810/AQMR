"""Spectral comparison, vibrational thermochemistry and cost accounting.

Frequency metrics follow fp32hess.metrics semantics (sorted-order pairing,
for which Weyl's bound holds; bands assigned by the reference wavenumber)
plus per-band MAD, virtual-mode matching with eigenvector overlap, ZPE and
two thermochemistry conventions (pure RRHO and Grimme's quasi-RRHO entropy,
Chem. Eur. J. 2012, 18, 9955: omega_0 = 100 cm^-1, alpha = 4,
B_av = 1e-44 kg m^2; energies stay harmonic) as required by design doc v0.2
section 8.

Thermochemistry conventions (candidate, must travel with every report):
ideal gas, 1 bar, 298.15 K, rigid rotor, harmonic (or qRRHO) vibrations,
electronic ground state as zero, symmetry number from the registry
(default 1 = no symmetry assumed; this OVERestimates rotational entropy
and must be set per molecule for absolute numbers).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .units import CM1_2_KJ

# fp32hess-compatible default bands (signed: negative wavenumbers land in the
# first band)
BANDS = ((-np.inf, 200.0), (200.0, 1000.0), (1000.0, np.inf))

R_KJ = 8.31446261815324e-3   # kJ/(mol K)
T_REF = 298.15
P_REF = 1.0e5                # Pa
K_B = 1.380649e-23           # J/K
N_A = 6.02214076e23
H_PLANCK = 6.62607015e-34    # J s
C_LIGHT_CM = 2.99792458e10   # cm/s
AMU_KG = 1.66053906660e-27


# ---------------------------------------------------------------------------
# frequency comparison


def freq_comparison(nu_ref: np.ndarray, nu_apx: np.ndarray,
                    bands=BANDS, low_freq_cut: float = 200.0) -> dict:
    """Sorted-order pairing (Weyl); per-band MAD/max/n; absolute low-frequency
    error; negative-curve counts."""
    nu_ref = np.asarray(nu_ref, float)
    nu_apx = np.asarray(nu_apx, float)
    if nu_ref.shape != nu_apx.shape:
        raise ValueError("spectra length mismatch")
    d = nu_apx - nu_ref
    low = nu_ref < low_freq_cut
    out = {
        "n_vib": len(nu_ref),
        "mad_dnu": float(np.abs(d).mean()),
        "max_abs_dnu": float(np.abs(d).max()),
        "n_neg_ref": int((nu_ref < 0).sum()),
        "n_neg_apx": int((nu_apx < 0).sum()),
        "low_abs_max": float(np.abs(d[low]).max()) if low.any() else None,
        "low_abs_mean": float(np.abs(d[low]).mean()) if low.any() else None,
    }
    for lo, hi in bands:
        m = (nu_ref >= lo) & (nu_ref < hi)
        out[f"band_{_band_key(lo, hi)}"] = {
            "n": int(m.sum()),
            "mad": float(np.abs(d[m]).mean()) if m.any() else None,
            "max": float(np.abs(d[m]).max()) if m.any() else None,
        }
    return out


def _band_key(lo, hi) -> str:
    return f"{'m' if lo == -np.inf else int(lo)}_{'inf' if hi == np.inf else int(hi)}"


def virtual_mode_check(nu_ref, C_ref, nu_apx, C_apx,
                       cos_min: float = 0.9) -> dict:
    """Negative-curve mode matching by eigenvector overlap (mass-weighted
    internal eigenvectors in full 3N space).  missed > 0 is a fatal failure
    per design doc section 8."""
    neg_r = np.flatnonzero(np.asarray(nu_ref) < 0)
    neg_a = np.flatnonzero(np.asarray(nu_apx) < 0)
    matched = []
    for i in neg_r:
        best_j, best_c = None, -1.0
        for j in neg_a:
            c = abs(float(np.asarray(C_ref)[:, i] @ np.asarray(C_apx)[:, j]))
            if c > best_c:
                best_j, best_c = j, c
        if best_j is not None and best_c >= cos_min:
            matched.append((int(i), int(best_j), float(best_c)))
    return {
        "n_neg_ref": len(neg_r), "n_neg_apx": len(neg_a),
        "matched": matched,
        "missed": len(neg_r) - len(matched),
        "spurious": len(neg_a) - len(matched),
    }


def zpe_cm1(nu: np.ndarray) -> float:
    """ZPE over |nu| in cm^-1 (imaginary modes contribute their magnitude;
    convention must be reported alongside)."""
    return float(0.5 * np.abs(np.asarray(nu, float)).sum())


def dual_reference_report(nu_ref_a: np.ndarray, nu_ref_b: np.ndarray,
                          tol: float = 5.0, bands=BANDS) -> dict:
    """Compare two reference spectra (design doc section 4.3): e.g. analytic
    Hessian (no grid-weight response) vs grid_response double-sided
    differences.  Bands whose max divergence exceeds `tol` cm^-1 are flagged
    and must be excluded from acceptance statistics."""
    cmp_ = freq_comparison(nu_ref_a, nu_ref_b, bands=bands)
    flagged = []
    for lo, hi in bands:
        key = f"band_{_band_key(lo, hi)}"
        if cmp_[key]["max"] is not None and cmp_[key]["max"] > tol:
            flagged.append(key)
    return {
        "max_abs_dnu": cmp_["max_abs_dnu"],
        "mad_dnu": cmp_["mad_dnu"],
        "bands": {k: v for k, v in cmp_.items() if k.startswith("band_")},
        "flagged_bands": flagged,
        "reference_ceiling": cmp_["max_abs_dnu"],
    }


# ---------------------------------------------------------------------------
# vibrational thermochemistry (candidate conventions, integration-checked)


def _x_temp(nu_cm1: np.ndarray, T: float) -> np.ndarray:
    """h c nu_tilde / (k_B T), dimensionless vibrational temperature."""
    return H_PLANCK * C_LIGHT_CM * np.abs(np.asarray(nu_cm1, float)) / (K_B * T)


QRRHO_OMEGA0 = 100.0     # cm^-1
QRRHO_ALPHA = 4
QRRHO_BAV = 1.0e-44      # kg m^2


def _harmonic_entropy(nu: np.ndarray, T: float) -> np.ndarray:
    """Per-mode S_V, kJ/(mol K); modes with x <= 1e-12 contribute 0."""
    x = _x_temp(nu, T)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        s = R_KJ * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
    return np.where(x > 1e-12, s, 0.0)


def _free_rotor_entropy(nu: np.ndarray, T: float) -> np.ndarray:
    """Grimme's free-rotor entropy S_R per mode, kJ/(mol K):
    mu = h / (8 pi^2 c nu), mu' = mu B_av / (mu + B_av),
    S_R = R [1/2 + ln sqrt(8 pi^3 mu' k T / h^2)]."""
    a = np.abs(np.asarray(nu, float))
    mu = H_PLANCK / (8 * np.pi ** 2 * C_LIGHT_CM * a)
    mu_eff = mu * QRRHO_BAV / (mu + QRRHO_BAV)
    return R_KJ * (0.5 + 0.5 * np.log(8 * np.pi ** 3 * mu_eff * K_B * T
                                      / H_PLANCK ** 2))


def vib_entropy_kj(nu: np.ndarray, T: float = T_REF,
                   quasi: bool = False) -> float:
    """Vibrational entropy, kJ/(mol K).

    Harmonic: S_V/R = x/(e^x - 1) - ln(1 - e^{-x}), x = h c nu / k_B T.
    quasi=True: Grimme qRRHO, S = w S_V + (1 - w) S_R with
    w = 1 / (1 + (omega_0/nu)^alpha).  |nu| is used for negative entries.
    """
    a = np.abs(np.asarray(nu, float))
    a = a[a > 0]
    s_v = _harmonic_entropy(a, T)
    if not quasi:
        return float(np.nansum(s_v))
    w = 1.0 / (1.0 + (QRRHO_OMEGA0 / a) ** QRRHO_ALPHA)
    return float(np.nansum(w * s_v + (1.0 - w) * _free_rotor_entropy(a, T)))


def vib_internal_energy_kj(nu: np.ndarray, T: float = T_REF) -> float:
    """Vibrational thermal energy (relative to ZPE), kJ/mol, harmonic."""
    x = _x_temp(nu, T)
    with np.errstate(over="ignore", invalid="ignore"):
        e = R_KJ * T * x / np.expm1(x)
    e = np.where(x > 1e-12, e, 0.0)
    return float(np.nansum(e))


def rotor_info(coords_ang: np.ndarray, masses: np.ndarray,
               linear: bool | None = None) -> dict:
    """Principal moments of inertia (amu A^2, ascending) and linearity flag.

    I = sum_i m_i (|r_i|^2 1 - r_i r_i^T) about the centre of mass."""
    m = np.asarray(masses, float)
    X = np.asarray(coords_ang, float)
    com = (m[:, None] * X).sum(0) / m.sum()
    R = X - com
    r2 = np.einsum("i,ij,ij->", m, R, R)
    I = r2 * np.eye(3) - np.einsum("i,ij,ik->jk", m, R, R)
    w = np.linalg.eigvalsh(I)
    if linear is None:
        linear = bool(w[0] < 1e-4 * w[2]) if w[2] > 1e-12 else True
    return {"moments": w.tolist(), "linear": linear}


def thermochemistry(nu: np.ndarray, coords_ang: np.ndarray,
                    masses: np.ndarray, total_mass_amu: float,
                    symmetry_number: int = 1, T: float = T_REF,
                    quasi: bool = False) -> dict:
    """Ideal-gas RRHO (or qRRHO) thermochemistry, kJ/mol, 1 bar.

    q_rot(nonlinear) = sqrt(pi)/sigma (8 pi^2 kT/h^2)^{3/2} sqrt(I_A I_B I_C);
    Sackur-Tetrode translation.  Candidate convention: acceptance must
    cross-check against an external program (scripts/thermo_check.py).
    """
    nu = np.asarray(nu, float)
    rot = rotor_info(coords_ang, masses)
    E_vib = vib_internal_energy_kj(nu, T)
    S_vib = vib_entropy_kj(nu, T, quasi=quasi)
    m_kg = total_mass_amu * AMU_KG
    S_tr = R_KJ * (math.log(((2 * np.pi * m_kg * K_B * T / H_PLANCK ** 2) ** 1.5)
                            * (K_B * T / P_REF)) + 2.5)
    if rot["linear"]:
        I_si = rot["moments"][1] * AMU_KG * 1e-20
        S_rot = R_KJ * (1.0 + math.log(8 * np.pi ** 2 * K_B * T * I_si
                                       / (H_PLANCK ** 2 * symmetry_number)))
        E_rot = R_KJ * T
    else:
        IABC_si = float(np.prod(rot["moments"])) * (AMU_KG * 1e-20) ** 3
        ln_q = (0.5 * math.log(np.pi) + 1.5 * math.log(8 * np.pi ** 2 * K_B * T
                                                       / H_PLANCK ** 2)
                + 0.5 * math.log(IABC_si) - math.log(symmetry_number))
        S_rot = R_KJ * (1.5 + ln_q)
        E_rot = 1.5 * R_KJ * T
    E_tr = 1.5 * R_KJ * T
    ZPE = zpe_cm1(nu) * CM1_2_KJ
    E_total = ZPE + E_vib + E_rot + E_tr
    S_total = S_vib + S_rot + S_tr
    return {
        "T": T, "quasi": quasi, "symmetry_number": symmetry_number,
        "linear": rot["linear"],
        "ZPE_kj": ZPE, "E_vib_kj": E_vib, "E_rot_kj": E_rot,
        "E_trans_kj": E_tr, "E_total_kj": E_total,
        "S_vib_kj": S_vib, "S_rot_kj": S_rot, "S_trans_kj": S_tr,
        "S_total_kj": S_total,
        "H_kj": E_total + R_KJ * T,
        "G_kj": E_total + R_KJ * T - T * S_total,
    }


# ---------------------------------------------------------------------------
# cost ledger


@dataclass
class CostLedger:
    """Per-call accounting; phases: probe | diagnostic | recompute | statecheck."""

    calls: list = field(default_factory=list)
    t_start: float = field(default_factory=time.perf_counter)

    def charge(self, mode_label: str, wall_s: float, scf_iters: int = 0,
               phase: str = "probe") -> None:
        self.calls.append({"mode": mode_label, "wall_s": wall_s,
                           "scf_iters": scf_iters, "phase": phase})

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def total_wall(self) -> float:
        return sum(c["wall_s"] for c in self.calls)

    def by_mode(self) -> dict:
        out: dict[str, dict] = {}
        for c in self.calls:
            d = out.setdefault(c["mode"], {"n": 0, "wall_s": 0.0,
                                           "scf_iters": 0})
            d["n"] += 1
            d["wall_s"] += c["wall_s"]
            d["scf_iters"] += c["scf_iters"]
        return out

    def by_phase(self) -> dict:
        out: dict[str, dict] = {}
        for c in self.calls:
            d = out.setdefault(c["phase"], {"n": 0, "wall_s": 0.0})
            d["n"] += 1
            d["wall_s"] += c["wall_s"]
        return out

    @property
    def recompute_fraction(self) -> float:
        n = self.n_calls
        if n == 0:
            return 0.0
        return sum(1 for c in self.calls if c["phase"] == "recompute") / n

    @property
    def diagnostics_fraction(self) -> float:
        w = self.total_wall
        if w == 0:
            return 0.0
        return self.by_phase().get("diagnostic", {"wall_s": 0.0})["wall_s"] / w

    def summary(self) -> dict:
        return {
            "n_calls": self.n_calls,
            "total_wall_s": self.total_wall,
            "wall_clock_s": time.perf_counter() - self.t_start,
            "by_mode": self.by_mode(),
            "by_phase": self.by_phase(),
            "recompute_fraction": self.recompute_fraction,
            "diagnostics_fraction": self.diagnostics_fraction,
            "scf_iters_total": sum(c["scf_iters"] for c in self.calls),
        }

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.summary(), indent=2))
