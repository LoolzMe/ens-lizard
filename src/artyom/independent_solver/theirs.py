"""The solver under test on a piece, called exactly as random_lizards.run_3d does. Usage: theirs.py <piece> <d> <layers> <days> [tolerance] [production]"""
import sys, time
import numpy as np
import piece as pc


def run(p, points, scale, days, tolerance=1e-6, starts=(0, 1, 2), fields=False, steps=None):
    import fem3d, implicit_rd
    import skin_to_model as sm
    from random_lizards import PARAMETERS
    stiffness, mass = fem3d.assemble(points)
    s = p.starts[list(starts)]
    cells = np.tile(scale, points.shape[0])
    solver = implicit_rd.Layer3D(points, stiffness, mass, len(s))
    c = solver.simulate(s[:, :, cells].transpose(2, 1, 0), PARAMETERS, sm.time_steps(PARAMETERS, days) if steps is None else steps, tolerance=tolerance)
    c, mass = np.asarray(c), np.asarray(mass).ravel()
    volume = np.bincount(cells, weights=mass, minlength=p.n_scales)
    a = np.stack([[np.bincount(cells, weights=mass * c[:, k, m], minlength=p.n_scales) / np.where(volume > 0, volume, np.nan) for k in range(3)] for m in range(len(s))])
    return (a, c) if fields else a


def production(p):
    """The piece cut out of the grid that the project really uses: virtual_lizard(seed, pixel=6, layers=6)."""
    import random_lizards as r
    s = r.virtual_lizard(p.seed)
    a, b = int(p.y0 / 6), int(p.x0 / 6)
    points = s.points[:, a:a + int(p.height / 6) + 1, b:b + int(p.width / 6) + 1].copy()
    return points, p.scale_of(points[0, 0, :, 0], points[0, :, 0, 1]).ravel()


if __name__ == "__main__":
    name, d, layers, days = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    tolerance = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-6
    p = pc.piece(name)
    points, scale = production(p) if "production" in sys.argv else p.nodes(d, layers)
    t = time.time()
    a = run(p, points, scale, days, tolerance)
    tag = f"theirs_{name}_{d:g}_{layers}_{days:g}_{tolerance:g}" + ("_production" if "production" in sys.argv else "")
    np.save(pc.HERE / (tag + ".npy"), a)
    print(tag, "%.0f s" % (time.time() - t), flush=True)
