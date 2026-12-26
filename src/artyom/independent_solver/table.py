"""Finished runs only: largest difference of a scale average (any of u, v, w) between my solver and the solver under test."""
import numpy as np, piece as pc
p = pc.piece("A"); S = ("juvenile", "coin flip", "nearly uniform"); L = {6: 6, 4: 9, 3: 11}; Z = {6: 5, 4: 8, 3: 10}
T = {d: np.load(pc.HERE / f"theirs_A_{d}_{L[d]}_2_1e-06.npy") for d in L}
one = np.load(pc.HERE / "theirs_A_6_6_1_1e-06.npy"); prod = np.load(pc.HERE / "theirs_A_6_6_2_1e-06_production.npy")
print("scales", p.n_scales, "more than half inside", p.big.sum())
def m(a, b): d = np.abs(a - b).max(0); return "%.3f big / %.3f all" % (d[p.big].max(), d.max())
for w in range(3):
    mine = {}
    for d in L:
        f = pc.HERE / f"mine_A_fv_{d}_{Z[d]}_{w}_0.0001.npz"
        if f.exists(): mine[d] = np.load(f)["a"]
    print("==", S[w], "| my grids finished:", sorted(mine))
    for d in mine: print("   same grid %d: mine - theirs %s, colours that differ %d of %d" % (d, m(mine[d], T[d][w]), ((mine[d][1] > mine[d][0]) != (T[d][w][1] > T[d][w][0])).sum(), p.n_scales))
    if 4 in mine:
        me = (36 * mine[4] - 16 * mine[6]) / 20; th = (36 * T[4][w] - 16 * T[6][w]) / 20
        print("   both extrapolated from 6 and 4: %s;  their production grid against my extrapolation: %s" % (m(me, th), m(T[6][w], me)))
    print("   theirs only: grid 6 against 3: %s;  2-day against 1-day steps: %s;  virtual_lizard grid against my sampling: %s" % (m(T[6][w], T[3][w]), m(T[6][w], one[w]), m(prod[w], T[6][w])))
print("theirs only, grid 6 against 3, other pieces")
for q in "BCD":
    P = pc.piece(q)
    try: a, b = (np.load(pc.HERE / f"theirs_{q}_{d}_{L[d]}_2_1e-06.npy") for d in (6, 3))
    except FileNotFoundError: print("  ", q, "not finished"); continue
    e = np.abs(a - b).max(1); flips = (a[:, 1] > a[:, 0]) != (b[:, 1] > b[:, 0])
    print("  ", q, "big scales", P.big.sum(), "of", P.n_scales, "| largest difference per start, big:", e[:, P.big].max(1).round(3), "all:", np.nanmax(e, 1).round(3), "| colours that differ, big:", flips[:, P.big].sum(1), "all:", flips.sum(1))
import itertools
F = sorted(pc.HERE.glob("full_*.npz"))
for a, b in itertools.combinations(F, 2):
    if a.stem.split("_")[1] == b.stem.split("_")[1]:
        x, y = np.load(a), np.load(b); s = x["scored"]; u, v = x["a"][-1], y["a"][-1]
        print("   whole lizard, nearly uniform:", a.stem, "against", b.stem, "largest difference %.1e, colours that differ %d of %d scored" % (np.abs(u - v)[:, s].max(), ((u[1] > u[0]) != (v[1] > v[0]))[s].sum(), s.sum()))
