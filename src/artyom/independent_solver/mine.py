"""Python side of my integrator (rd.c). simulate(K, M, nz, start (3, n), t0, t1, ...) -> (3, n)."""
import ctypes
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import piece as pc
import tableau

LIB = ctypes.CDLL(str(Path(__file__).parent / "rd.so"))
P = pc.read_constants()
SIGMA = 0.727


def constants():
    unit = P["maxSide"] / P["voronoiSide"]
    return np.array([P["gdt"], P["gParam0"], P["gParam1"], P["gParam2"], P["finalTime"], P["cu"], P["cv"], P["cw"], *(P[f"c{i}"] for i in range(1, 10)),
                     P["maxF"], P["maxG"], P["maxH"], *(SIGMA * P[k] / unit ** 2 for k in ("Du", "Dv", "Dw"))])


def simulate(K, M, nz, start, t0=None, t1=None, tolerance=1e-5, first=1e-4, longest=4.0, steps=0, linear=1e-10, coarse=0, plan=None, maxsteps=10 ** 7, info=None, par=None):
    """coarse: side of the squares of columns of the coarse grid (0: none), plan = (ny, nx)."""
    assert tableau.check() < 1e-12
    n = len(M)
    K = K.tocsr(); K.sort_indices()
    diagonal, off = K.diagonal(), np.zeros(n)
    off[1:] = K.diagonal(-1)
    off[::nz] = 0
    if coarse:
        ny, nx = plan
        cy, cx = -(-ny // coarse), -(-nx // coarse)
        j, i = np.divmod(np.arange(nx * ny), nx)
        a = ((i // coarse) * cy + j // coarse if cy < cx else (j // coarse) * cx + i // coarse).astype(np.int32)
        R = sp.csr_matrix((np.ones(n), (np.repeat(a, nz), np.arange(n))), shape=(cx * cy, n))
        Kc = (R @ K @ R.T).tocoo()
        bw = int(abs(Kc.row - Kc.col).max())
        band = np.zeros((cx * cy, bw + 1))
        low = Kc.row >= Kc.col
        band[Kc.row[low], bw - (Kc.row - Kc.col)[low]] = Kc.data[low] / coarse
        Mc, nc = R @ M, cx * cy
    else:
        a, band, Mc, nc, bw = np.zeros(1, np.int32), np.zeros((1, 1)), np.zeros(1), 0, 0
    c = np.array(start, float, order="C").copy()
    stats = np.zeros(8)
    d = lambda x: np.ascontiguousarray(x, np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    q = lambda x: np.ascontiguousarray(x, np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    f = ctypes.c_double
    keep = [np.ascontiguousarray(x, np.float64) for x in (K.data, M, diagonal, off, Mc, band, constants() if par is None else par, tableau.E, tableau.I, tableau.b, tableau.bh, tableau.c)]
    ip, ii, aa = np.ascontiguousarray(K.indptr, np.int32), np.ascontiguousarray(K.indices, np.int32), np.ascontiguousarray(a, np.int32)
    code = LIB.integrate(n, nz, q(ip), q(ii), d(keep[0]), d(keep[1]), d(keep[2]), d(keep[3]), nc, bw, q(aa), d(keep[4]), d(keep[5]), d(keep[6]), d(keep[7]), d(keep[8]), d(keep[9]), d(keep[10]), d(keep[11]),
                         f(P["initTime"] if t0 is None else t0), f(P["finalTime"] if t1 is None else t1), d(c), f(tolerance), f(first), f(longest), int(steps), f(linear), d(stats), int(maxsteps))
    assert code == 0, stats
    if info is not None:
        info.update(steps=int(stats[0]), rejected=int(stats[1]), iterations_w=stats[2] / (5 * max(stats[0] + stats[1], 1)), iterations_uv=stats[3] / (10 * max(stats[0] + stats[1], 1)))
    return c


def averages(c, M, share):
    return ((share * M) @ c.T / (share @ M)[:, None]).T                     # (3, scales)
