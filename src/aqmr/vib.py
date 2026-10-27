"""Vibrational analysis: mass weighting, TR projection, wavenumbers.

Self-contained reimplementation with the exact conventions of
fp32hess.vib (units, electron-mass weighting, signed wavenumbers, SVD-based
TR basis) so both can be cross-checked against each other; tests assert
agreement when fp32hess is importable.
"""

from __future__ import annotations

import numpy as np

from .units import AMU2ME, CM1_PER_SQRT_LAMBDA, HARTREE2CM


def mass_weight(H: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """H in Hartree/bohr^2, masses in amu -> mass-weighted matrix
    (electron-mass convention, as in fp32hess)."""
    w = 1.0 / np.sqrt(np.repeat(np.asarray(masses, float) * AMU2ME, 3))
    return H * w[:, None] * w[None, :]


def demass_weight(D: np.ndarray, masses: np.ndarray) -> np.ndarray:
    w = np.sqrt(np.repeat(np.asarray(masses, float) * AMU2ME, 3))
    return D * w[:, None] * w[None, :]


def mw_vector_to_cartesian(u: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Mass-weighted displacement vector -> (unnormalised) Cartesian vector.

    vib_analysis eigenvectors live in mass-weighted coordinates; the
    follow-up probe direction for a negative mode needs Cartesian units.
    x = M^{-1/2} u with the same w as mass_weight (w = 1/sqrt(m amu)).
    """
    w = 1.0 / np.sqrt(np.repeat(np.asarray(masses, float) * AMU2ME, 3))
    return u * w


def tr_basis(X_bohr: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Orthonormal rigid-mode basis (3N, k), k = 6 (nonlinear) or 5 (linear)."""
    m = np.asarray(masses, float)
    sm = np.sqrt(m)
    com = (m[:, None] * X_bohr).sum(0) / m.sum()
    R = X_bohr - com
    vecs = []
    for k in range(3):
        t = np.zeros((len(m), 3))
        t[:, k] = sm
        vecs.append(t.ravel())
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        vecs.append(np.cross(np.broadcast_to(e, R.shape), R * sm[:, None]).ravel())
    A = np.array(vecs).T
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > 1e-6 * s[0]]


def internal_basis(X_bohr: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Orthonormal complement of the TR space (3N, 3N-k)."""
    Q = tr_basis(X_bohr, masses)
    n = Q.shape[0]
    U = np.linalg.svd(np.eye(n) - Q @ Q.T)[0]
    return U[:, : n - Q.shape[1]]


def wavenumbers(lam: np.ndarray) -> np.ndarray:
    """Signed wavenumbers (cm^-1): negative eigenvalue -> negative wavenumber."""
    lam = np.asarray(lam, float)
    return np.sign(lam) * np.sqrt(np.abs(lam)) * HARTREE2CM


def vib_analysis(H: np.ndarray, X_bohr: np.ndarray, masses: np.ndarray,
                 B: np.ndarray | None = None):
    """Return (signed wavenumbers ascending, internal eigenvectors in full 3N
    space, internal basis B).  Identical semantics to fp32hess.vib.vib_analysis."""
    if B is None:
        B = internal_basis(X_bohr, masses)
    D = mass_weight(H, masses)
    Dint = B.T @ D @ B
    lam, C = np.linalg.eigh(0.5 * (Dint + Dint.T))
    return wavenumbers(lam), B @ C, B


# ---------------------------------------------------------------------------
# budget-chain helpers (design doc v0.2 section 4.2)


def freq_to_lambda(nu_cm1: float) -> float:
    """lambda [Hartree/(bohr^2 amu)] corresponding to nu [cm^-1]."""
    return (nu_cm1 / CM1_PER_SQRT_LAMBDA) ** 2


def lambda_tol(nu_cm1: float, dnu_cm1: float) -> float:
    """Absolute |dlambda| implied by a frequency tolerance dnu at frequency nu.

    From nu = F sqrt(lambda):  dlambda = 2 sqrt(lambda) dnu / F = 2 nu dnu / F^2.
    """
    return 2.0 * nu_cm1 * dnu_cm1 / CM1_PER_SQRT_LAMBDA ** 2


def weyl_bound(H_ref: np.ndarray, H_apx: np.ndarray) -> float:
    """Worst-case eigenvalue perturbation ||E||_2 (offline evaluation only)."""
    E = 0.5 * (H_ref + H_ref.T) - H_apx
    return float(np.linalg.norm(E, 2))
