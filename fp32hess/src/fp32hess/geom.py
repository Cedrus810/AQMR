"""Programmatic starting geometries (Angstrom). Not optimized; feed to geomeTRIC if a stationary point is needed."""
import numpy as np

_TET = np.deg2rad(109.47 / 2)  # half tetrahedral angle


def alkane(n_c):
    """All-trans n-alkane C_nH_{2n+2}, backbone zigzag in the xy plane."""
    cc, ch = 1.54, 1.09
    dx, dy = cc * np.sin(_TET), cc * np.cos(_TET) / 2
    sign = lambda i: 1.0 if i % 2 == 0 else -1.0
    C = np.array([[i * dx, sign(i) * dy, 0.0] for i in range(n_c)])
    atoms = [("C", c) for c in C]
    for i, c in enumerate(C):
        s = sign(i)
        # two H out of plane, pointing away from the backbone in y
        for z in (+1, -1):
            v = np.array([0.0, s * np.cos(_TET), z * np.sin(_TET)])
            atoms.append(("H", c + ch * v))
        # terminal CH3: third H where the next backbone carbon would be
        for end, nb in ((0, -1), (n_c - 1, n_c)):
            if i == end:
                virt = np.array([nb * dx, sign(nb) * dy, 0.0])
                v = (virt - c) / np.linalg.norm(virt - c)
                atoms.append(("H", c + ch * v))
    return atoms


def to_pyscf(atoms):
    return [(s, tuple(map(float, x))) for s, x in atoms]


def polyene(n_c):
    """All-trans polyene C_nH_{n+2} (n even), planar, alternating 1.34/1.46 A, 120 deg angles."""
    assert n_c % 2 == 0
    ch = 1.08
    C = [np.zeros(3)]
    for i in range(1, n_c):
        bl = 1.34 if i % 2 == 1 else 1.46
        ang = np.deg2rad(30.0 if i % 2 == 1 else -30.0)
        C.append(C[-1] + bl * np.array([np.cos(ang), np.sin(ang), 0.0]))
    C = np.array(C)
    atoms = [("C", c) for c in C]
    for i, c in enumerate(C):
        nbs = [C[j] for j in (i - 1, i + 1) if 0 <= j < n_c]
        us = [(nb - c) / np.linalg.norm(nb - c) for nb in nbs]
        if len(us) == 2:
            d = -(us[0] + us[1]); atoms.append(("H", c + ch * d / np.linalg.norm(d)))
        else:  # terminal CH2: two H at +-120 deg from the single bond
            u = us[0]
            for sgn in (+1, -1):
                t = np.deg2rad(sgn * 120.0)
                R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
                atoms.append(("H", c + ch * R @ u))
    return atoms


def diamondoid(radius):
    """H-capped diamond-lattice cluster: all C within `radius` (A) of a bond centre, C with <2 C neighbours pruned."""
    a, cc, ch = 3.567, 1.5445, 1.09
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    bonds_A = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 4.0  # sublattice A -> B
    m = int(np.ceil(radius / a)) + 1
    pts, sub = [], []
    for i in range(-m, m + 1):
        for j in range(-m, m + 1):
            for k in range(-m, m + 1):
                for f in fcc:
                    pts.append((np.array([i, j, k]) + f) * a); sub.append(0)
                    pts.append((np.array([i, j, k]) + f + 0.25) * a); sub.append(1)
    pts, sub = np.array(pts), np.array(sub)
    centre = np.array([0.125, 0.125, 0.125]) * a  # midpoint of a C-C bond
    r_c = np.linalg.norm(pts - centre, axis=1)
    keep = r_c <= radius
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    NB = (D > 0.1) & (D < cc * 1.1)  # lattice nearest-neighbour graph
    while True:
        nnb = NB[:, keep].sum(1)
        bad = keep & (nnb < 2)
        if bad.any():
            keep[bad] = False
            continue
        # a missing site bonded to >=2 kept C would get two colliding H caps (H-H ~0.74 A):
        # drop the outermost kept C around each such site, then re-prune
        clash = ~keep & (nnb >= 2)
        if not clash.any():
            break
        for q in np.where(clash)[0]:
            nbs = np.where(NB[q] & keep)[0]
            if len(nbs) >= 2:
                keep[nbs[np.argmax(r_c[nbs])]] = False
    P, S = pts[keep], sub[keep]
    atoms = [("C", p) for p in P]
    for p, s in zip(P, S):
        for b in bonds_A * (1 if s == 0 else -1):
            q = p + b * a
            if np.min(np.linalg.norm(P - q, axis=1)) > 0.1:
                atoms.append(("H", p + ch * b / np.linalg.norm(b)))
    return atoms


def check(atoms):
    """Return (formula, min heavy-heavy, min X-H, min nonbonded H-H) distances in A for a sanity check."""
    sym = np.array([s for s, _ in atoms]); X = np.array([x for _, x in atoms])
    d = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(len(X)) * 99
    isH = sym == "H"
    form = f"C{(~isH).sum()}H{isH.sum()}"
    return form, d[~isH][:, ~isH].min(), d[~isH][:, isH].min(), d[isH][:, isH].min()
