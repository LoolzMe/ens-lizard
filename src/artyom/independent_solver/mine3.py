"""Python side of rd3.c: my integrator with the better coarse grid. Same interface as mine2.simulate."""
import ctypes
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import tableau
from mine import P, averages, constants

LIB = ctypes.CDLL(str(Path(__file__).parent / "rd3.so"))


def hats(n, m):
    """Linear interpolation from every m-th of n nodes (first and last included): (n, coarse)."""
    knots = np.unique(np.r_[np.arange(0, n - 1, m), n - 1]).astype(float)
    if len(knots) > 2 and knots[-1] - knots[-2] < m / 2:
        knots = np.delete(knots, -2)
    x = np.arange(n)
    return sp.csr_matrix(np.stack([np.interp(x, knots, e) for e in np.eye(len(knots))], 1))


def simulate(K, M, nz, start, t0=None, t1=None, tolerance=1e-5, first=1e-4, longest=4.0, steps=0, linear=1e-9, coarse=3, plan=None, maxsteps=10 ** 7, info=None, par=None, uvcoarse=1e300, depth=2):
    assert tableau.check() < 1e-12
    n, cols = len(M), len(M) // nz
    ny, nx = plan
    order = np.arange(n).reshape(cols, nz).T.ravel()                          # layer by layer
    coo = K.tocoo()
    rank = np.empty(n, int); rank[order] = np.arange(n)
    r, c_ = rank[coo.row], rank[coo.col]
    offsets, place = np.unique(c_ - r, return_inverse=True)
    val = np.zeros((len(offsets), n)); val[place, r] = coo.data if len(coo.data) == len(np.unique(place.astype(np.int64) * n + r)) else 1 / 0
    M_ = np.asarray(M)[order]
    K_ = sp.csr_matrix((coo.data, (r, c_)), shape=(n, n))
    diagonal, off = val[np.nonzero(offsets == 0)[0][0]], val[np.nonzero(offsets == -cols)[0][0]]
    hx, hy = hats(nx, coarse), hats(ny, coarse)
    flat = sp.kron(hy, hx).tocsc() if hx.shape[1] <= hy.shape[1] else sp.kron(hy, hx).tocsc()[:, np.arange(hx.shape[1] * hy.shape[1]).reshape(hy.shape[1], hx.shape[1]).T.ravel()]
    zeta = np.linspace(-1, 1, nz)
    vertical = np.stack([zeta ** k for k in range(depth)], 1)                    # constant, linear in depth
    Pr = sp.kron(sp.csr_matrix(vertical), flat).tocsc()                          # columns: depth function first, then plan function
    m = flat.shape[1]
    Pr = Pr[:, np.arange(depth * m).reshape(depth, m).T.ravel()].tocsr()         # interleave, small band
    Kc, Mc = (Pr.T @ K_ @ Pr).tocoo(), (Pr.T @ sp.diags(M_) @ Pr).tocoo()
    nc, bw = Pr.shape[1], int(abs(Kc.row - Kc.col).max())
    def band(A):
        b = np.zeros((nc, bw + 1)); low = A.row >= A.col
        b[A.row[low], bw - (A.row - A.col)[low]] = A.data[low]
        return b
    R = Pr.T.tocsr()
    c = np.ascontiguousarray(np.array(start, float)[:, order]).copy()
    stats = np.zeros(8)
    F = lambda x: np.ascontiguousarray(x, np.float64)
    N = lambda x: np.ascontiguousarray(x, np.int32)
    keep = [F(x) for x in (val, M_, diagonal, off, Pr.data, R.data, band(Mc), band(Kc), constants() if par is None else par, tableau.E, tableau.I, tableau.b, tableau.bh, tableau.c)]
    ints = [N(x) for x in ([len(offsets)], offsets, Pr.indptr, Pr.indices, R.indptr, R.indices)]
    d = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    q = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    f = ctypes.c_double
    code = LIB.integrate(n, nz, q(ints[0]), q(ints[1]), d(keep[0]), d(keep[1]), d(keep[2]), d(keep[3]), nc, bw, q(ints[2]), q(ints[3]), d(keep[4]), q(ints[4]), q(ints[5]), d(keep[5]), d(keep[6]), d(keep[7]),
                         *(d(k) for k in keep[8:]), f(P["initTime"] if t0 is None else t0), f(P["finalTime"] if t1 is None else t1), d(c), f(tolerance), f(first), f(longest), int(steps), f(linear), d(stats),
                         int(maxsteps), f(uvcoarse))
    assert code == 0 and np.isfinite(c).all(), stats
    if info is not None:
        solves = 5 * max(stats[0] + stats[1], 1)
        info.update(steps=int(stats[0]), rejected=int(stats[1]), iterations_w=round(stats[2] / solves, 1), iterations_uv=round(stats[3] / 2 / solves, 1), coarse=nc, band=bw)
    out = np.empty_like(c); out[:, order] = c
    return out
