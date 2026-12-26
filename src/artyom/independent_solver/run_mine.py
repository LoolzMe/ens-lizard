"""My solver on a piece. Usage: run_mine.py <piece> <fv|tet|hex> <d> <vertical cells> <start 0..2> <tolerance>.  hex = stiffness of fem3d.py with my time integrator."""
import sys, time
import numpy as np
import piece as pc, space, mine, mine2, mine3


def operator(p, kind, d, nz):
    if kind == "fv":
        return space.finite_volumes(p, d, nz) + ((int(p.height / d), int(p.width / d)),)
    plan = (int(p.height / d) + 1, int(p.width / d) + 1)
    if kind == "tet":
        return space.tetrahedra(p, d, nz + 1) + (plan,)
    import fem3d
    points, scale = p.nodes(d, nz + 1)
    K, M = fem3d.assemble(points)
    nl, ny, nx = points.shape[:3]
    order = np.arange(nl * ny * nx).reshape(nl, ny, nx).transpose(1, 2, 0).ravel()
    share = np.zeros((p.n_scales, len(order))); share[np.repeat(scale, nl), np.arange(len(order))] = 1
    return K.tocsr()[order][:, order], np.asarray(M).ravel()[order], share, nl, plan


if __name__ == "__main__":
    name, kind, d, nz, which, tol = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
    p = pc.piece(name)
    t = time.time(); info = {}
    K, M, share, layers, plan = operator(p, kind, d, nz)
    start = p.starts[which] @ share / share.sum(0)
    c = mine3.simulate(K, M, layers, start, tolerance=tol, linear=1e-9, coarse=max(1, int(round((30 if name[0] == 'W' else 18) / d))), plan=plan, info=info)
    a = mine.averages(c, M, share)
    tag = f"mine_{name}_{kind}_{d:g}_{nz}_{which}_{tol:g}"
    np.savez(pc.HERE / (tag + ".npz"), a=a, c=c.astype(np.float32), plan=plan, layers=layers)
    print(tag, "%.0f s" % (time.time() - t), info, "\n  v - u of the big scales", (a[1] - a[0])[p.big].round(3), flush=True)
