"""Mass weighting, translation/rotation projection, wavenumbers.

Units: H in Hartree/Bohr^2, masses in amu, coordinates in Bohr.
In atomic units hbar = 1, so sqrt(lambda) of the mass-weighted Hessian
(masses in electron masses) is an energy in Hartree -> cm^-1.
"""
import numpy as np

AMU2ME = 1822.888486209
HARTREE2CM = 219474.6313705


def tr_basis(X, masses):
    """Orthonormal basis (3N, k) of mass-weighted translations/rotations (k = 6, or 5 if linear)."""
    m = np.asarray(masses, float)
    sm = np.sqrt(m)
    com = (m[:, None] * X).sum(0) / m.sum()
    R = X - com
    N = len(m)
    vecs = []
    for k in range(3):
        t = np.zeros((N, 3)); t[:, k] = sm
        vecs.append(t.ravel())
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        vecs.append((np.cross(e, R) * sm[:, None]).ravel())
    A = np.array(vecs).T
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > 1e-6 * s[0]]


def internal_basis(X, masses):
    """Orthonormal complement (3N, 3N-k) of the TR space in mass-weighted coordinates."""
    Q = tr_basis(X, masses)
    n = Q.shape[0]
    U = np.linalg.svd(np.eye(n) - Q @ Q.T)[0]
    return U[:, : n - Q.shape[1]]


def mass_weight(H, masses):
    w = 1.0 / np.sqrt(np.repeat(np.asarray(masses, float) * AMU2ME, 3))
    return H * w[:, None] * w[None, :]


def wavenumbers(lam):
    """Signed wavenumbers (cm^-1): negative eigenvalue -> negative wavenumber."""
    lam = np.asarray(lam)
    return np.sign(lam) * np.sqrt(np.abs(lam)) * HARTREE2CM


def vib_analysis(H, X, masses, B=None):
    """Return (wavenumbers ascending, mass-weighted internal eigvecs in full 3N space, B)."""
    if B is None:
        B = internal_basis(X, masses)
    D = mass_weight(H, masses)
    Dint = B.T @ D @ B
    lam, C = np.linalg.eigh(0.5 * (Dint + Dint.T))
    return wavenumbers(lam), B @ C, B
