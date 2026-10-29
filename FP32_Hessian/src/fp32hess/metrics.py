"""Compare a compressed Hessian with its reference."""
import numpy as np

from .vib import vib_analysis

BANDS = ((-np.inf, 200.0), (200.0, 1000.0), (1000.0, np.inf))


def compare(H_ref, H_apx, X, masses, ref_vib=None, n_low=10):
    """Frequency/eigenspace errors of H_apx relative to H_ref (both in original ordering).

    Spectra are matched by sorted order (the pairing for which Weyl's bound holds).
    Bands are assigned by the reference wavenumber (signed; negative ones fall in the first band).
    """
    if ref_vib is None:
        ref_vib = vib_analysis(H_ref, X, masses)
    nu_r, C_r, B = ref_vib
    nu_a, C_a, _ = vib_analysis(H_apx, X, masses, B)
    d = nu_a - nu_r
    out = {
        "n_vib": len(nu_r),
        "nu_min_ref": nu_r[0], "nu_min_apx": nu_a[0],
        "n_neg_ref": int((nu_r < 0).sum()), "n_neg_apx": int((nu_a < 0).sum()),
        "max_abs_dnu": np.abs(d).max(),
        "mad_dnu": np.abs(d).mean(),
    }
    for lo, hi in BANDS:
        m = (nu_r >= lo) & (nu_r < hi)
        key = f"max_abs_dnu_{'lt' if lo == -np.inf else int(lo)}_{'inf' if hi == np.inf else int(hi)}"
        out[key] = np.abs(d[m]).max() if m.any() else np.nan
        out["n_" + key[len("max_abs_dnu_"):]] = int(m.sum())
    k = min(n_low, len(nu_r))
    cos = np.linalg.svd(C_r[:, :k].T @ C_a[:, :k], compute_uv=False)
    out[f"max_angle_low{k}_deg"] = np.degrees(np.arccos(np.clip(cos.min(), -1, 1)))
    diff = 0.5 * (H_ref + H_ref.T) - H_apx
    out["rel_err_2"] = np.linalg.norm(diff, 2) / np.linalg.norm(H_ref, 2)
    return out
