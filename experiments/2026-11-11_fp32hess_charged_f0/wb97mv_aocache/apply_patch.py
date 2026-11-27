"""Add an opt-in per-block AO cache to pyscf_wb97mv_fast (user 2026-11-11: "可以 同意").

Run ON 183 (fresh NFS view).  Backs up the three originals next to this script (orig/), then applies
exact-match replacements; every replacement must match exactly once or nothing is written.
Default behaviour unchanged: cache_ao=False -> GpuContext.ao() is the old `evaluator.eval(...)` call.
"""
import hashlib
import shutil
import sys
from pathlib import Path

PKG = Path("/home/ruigengji/pyscf_wb97mv/pyscf_wb97mv_fast/gpu")
HERE = Path(__file__).resolve().parent
EVAL_OLD_COMMENT = "# FP64: see AoEvaluator.eval"

EDITS = {
    "install.py": [
        # GpuContext: new field + shared on clone + ao() accessor
        ("""                 gemm_dtype='float32', tile_tol=0.0):
        self.evaluator = evaluator""",
         """                 gemm_dtype='float32', tile_tol=0.0, ao_cache=None):
        self.evaluator = evaluator
        self.ao_cache = ao_cache         # AoCache or None (spec section 7: streamed)"""),
        ("""                           self.dtype, self.gemm_dtype, self.tile_tol)
        return clone
""",
         """                           self.dtype, self.gemm_dtype, self.tile_tol,
                           self.ao_cache)
        return clone

    def ao(self, grids, coords64, i0, i1, shells):
        \"\"\"AO values (deriv=1) of block [i0, i1) of `grids`; coords64 =
        grids.coords - origin (host FP64).  Served from ao_cache when enabled.\"\"\"
        if self.ao_cache is not None:
            return self.ao_cache.get(self, grids, coords64, i0, i1, shells)
        coords = self.xp.asarray(coords64[i0:i1], dtype=self.xp.float64)
        return self.evaluator.eval(coords, shells, deriv=1)


class AoCache:
    \"\"\"Opt-in device cache of per-block AO values (deriv=1), added 2026-11-11 for
    many small molecules (AQMR Hessian probes): at nao ~160 the per-cycle AO
    re-evaluation is launch-overhead bound (fulda 5090 profile: 4.6 of ~8 s per
    gradient).  Deviates from spec section 7 (AO streamed, never stored), so it
    is off by default.

    Key: the grids object's coords array (a reference is held and compared
    with `is`, so a rebuilt grid -- new array -- never hits; one GpuContext
    belongs to one mol, so the geometry is fixed) and the block (i0, i1,
    shells).  The flows only read the returned array.  Once max_bytes is
    reached further blocks are evaluated as before and not stored.\"\"\"

    def __init__(self, max_bytes):
        self.max_bytes = int(max_bytes)
        self.nbytes = 0
        self.hits = 0
        self.misses = 0
        self._slots = {}          # id(grids) -> [coords array, {block key: ao}]

    def get(self, ctx, grids, coords64, i0, i1, shells):
        ref = grids.coords
        slot = self._slots.get(id(grids))
        if slot is None or slot[0] is not ref:
            if slot is not None:
                self.nbytes -= sum(int(a.nbytes) for a in slot[1].values())
            slot = [ref, {}]
            self._slots[id(grids)] = slot
        key = (int(i0), int(i1), tuple(int(s) for s in shells))
        ao = slot[1].get(key)
        if ao is not None:
            self.hits += 1
            return ao
        self.misses += 1
        coords = ctx.xp.asarray(coords64[i0:i1], dtype=ctx.xp.float64)
        ao = ctx.evaluator.eval(coords, shells, deriv=1)
        if self.nbytes + int(ao.nbytes) <= self.max_bytes:
            slot[1][key] = ao
            self.nbytes += int(ao.nbytes)
        return ao
"""),
        # build_context: opt-in
        ("""                  verify_ao=True, gemm_dtype='float32', dtype='float32'):
    xp = backends.get_xp(backend)""",
         """                  verify_ao=True, gemm_dtype='float32', dtype='float32',
                  cache_ao=False, ao_cache_fraction=0.25):
    xp = backends.get_xp(backend)"""),
        ("""                      blksize=blksize, origin=origin, dtype=dtype,
                      gemm_dtype=gemm_dtype, tile_tol=vv10_tile_tol)""",
         """                      blksize=blksize, origin=origin, dtype=dtype,
                      gemm_dtype=gemm_dtype, tile_tol=vv10_tile_tol,
                      ao_cache=(AoCache(state.mem_budget * ao_cache_fraction)
                                if cache_ao else None))"""),
        # install_gpu: pass-through + expose
        ("""                semilocal=True, k=False, k_tile_tol=1e-11, openblas_threads=1):""",
         """                semilocal=True, k=False, k_tile_tol=1e-11, openblas_threads=1,
                cache_ao=False):"""),
        ("""                        mem_fraction=mem_fraction, verify_ao=verify_ao,
                        gemm_dtype=gemm_dtype, dtype=dtype)
    hooks = HookSet()""",
         """                        mem_fraction=mem_fraction, verify_ao=verify_ao,
                        gemm_dtype=gemm_dtype, dtype=dtype, cache_ao=cache_ao)
    hooks = HookSet()
    hooks.ao_cache = ctx.ao_cache     # None unless cache_ao=True (hits/misses/nbytes)"""),
    ],
    "xc.py": [
        ("""        coords = xp.asarray(coords64[i0:i1], dtype=xp.float64)   # FP64: see AoEvaluator.eval
        ao = ctx.evaluator.eval(coords, shells, deriv=1)         # (4,P,M) FP32""",
         """        ao = ctx.ao(grids, coords64, i0, i1, shells)             # (4,P,M) FP32; FP64 coords, see AoEvaluator.eval"""),
    ],
    "vv10.py": [
        ("""        coords = xp.asarray(coords64[i0:i1], dtype=xp.float64)   # FP64: see AoEvaluator.eval
        ao = ctx.evaluator.eval(coords, shells, deriv=1)
        gd = ctx.gemm_dtype
        ao_g = ao if ao.dtype == gd else ao.astype(gd)
        dm_g = xp.asarray(device.gather_dm(dm, idx), dtype=gd)""",
         """        ao = ctx.ao(grids, coords64, i0, i1, shells)   # FP64 coords: see AoEvaluator.eval
        gd = ctx.gemm_dtype
        ao_g = ao if ao.dtype == gd else ao.astype(gd)
        dm_g = xp.asarray(device.gather_dm(dm, idx), dtype=gd)"""),
        ("""        coords = xp.asarray(coords64[i0:i1], dtype=xp.float64)   # FP64: see AoEvaluator.eval
        ao = ctx.evaluator.eval(coords, shells, deriv=1)
        gd = ctx.gemm_dtype
        ao_g = ao if ao.dtype == gd else ao.astype(gd)
        w = weights_d[i0:i1]""",
         """        ao = ctx.ao(grids, coords64, i0, i1, shells)   # FP64 coords: see AoEvaluator.eval
        gd = ctx.gemm_dtype
        ao_g = ao if ao.dtype == gd else ao.astype(gd)
        w = weights_d[i0:i1]"""),
    ],
}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    new = {}
    for name, edits in EDITS.items():
        s = (PKG / name).read_text()
        for old, rep in edits:
            n = s.count(old)
            if n != 1:
                sys.exit(f"ABORT {name}: pattern matched {n}x (need 1):\n{old[:120]}")
            s = s.replace(old, rep)
        new[name] = s
    bdir = HERE / "orig"
    bdir.mkdir(exist_ok=True)
    for name, s in new.items():
        src = PKG / name
        if not (bdir / name).exists():
            shutil.copy2(src, bdir / name)
        print(f"{name}: before md5 {md5(src)}  (backup {bdir / name})")
        src.write_text(s)
        print(f"{name}: after  md5 {md5(src)}")


if __name__ == "__main__":
    main()
