"""
Numerical consistency of the 3D judge and of the 2D methods (PROTOCOL_08.md, notebook 08). None of these checks needs statistics.

  python check_consistency.py slope       a spot spreads on a tilted plane: does the result depend on the direction of the slope on the pixel grid?   (CPU, 1 min)
  python check_consistency.py pigment     diffusion alone must neither create nor destroy pigment                                                       (GPU, several minutes)
  python check_consistency.py solvers     the 3D judge against a completely different 3D solver, all three kinds of start                               (GPU, 7 min)

Results: runs/random_lizards/check_<part>.npz. The order of accuracy of the reductions is in runs/final/tensor_order.npz (run_tensor_order.py)."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import explicit_rd as er
import fem3d
import implicit_rd
import paper_2022 as p22
import random_lizards as rl8
import skin_to_model as sm

METHODS = ("3D", "Fick-Jacobs", "Bradley", "tensor")
ANGLES, STEEPNESS = np.arange(0, 91, 7.5), 1.0


class Plane:
    """Flat layer of thickness 4 on 81 x 81 pixels, tilted: it rises by `steepness` per pixel in the direction `angle` (degrees)."""

    def __init__(self, steepness, angle, layers=5):
        self.x = self.y = np.arange(-40.0, 41.0)
        grid = np.stack(np.meshgrid(self.x, self.y), axis=-1)
        self.down = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        middle = steepness * grid @ self.down
        self.points = np.stack([np.concatenate([grid, (middle + z)[..., None]], axis=-1) for z in np.linspace(-2, 2, layers)])


def operator_of(plane, method):
    """Matrix A of dc/dt = A c with diffusion constant 1, and the volumes of the nodes."""
    if method == "3D":
        stiffness, volumes = fem3d.assemble(plane.points)
        return -sparse.diags(1 / volumes) @ stiffness, volumes
    operator, volumes = rl8.pixel_operator(plane, method)
    n = operator.n
    exchange = sparse.csr_matrix((operator.rates.ravel(), (np.tile(np.arange(n), operator.width), operator.index.ravel())), shape=(n, n))
    return exchange - sparse.diags(np.asarray(exchange.sum(1)).ravel()), volumes


def slope_job(job):
    """Speed at which a round spot widens down the slope and across it, as a fraction of the speed on a level layer."""
    method, angle = job
    plane = Plane(STEEPNESS, angle)
    matrix, volumes = operator_of(plane, method)
    positions = plane.points[..., :2].reshape(-1, 2)[:len(volumes)]                                   # x and y are the same in all layers
    c, dt, one, spread = np.exp(-(positions ** 2).sum(1) / 50), 0.25, sparse.identity(len(volumes)), []
    solver = sparse_linalg.splu((one - dt / 2 * matrix).tocsc())
    for step in range(1, 121):                                                                        # trapezoidal rule until time 30
        c = solver.solve(c + dt / 2 * (matrix @ c))
        if step in (60, 120):                                                                         # the first 15 units settle the profile across the thickness
            weight = volumes * c / (volumes @ c)
            spread.append(np.einsum("n,na,nb->ab", weight, positions, positions))
    tensor = (spread[1] - spread[0]) / (2 * 15.0)
    across = np.array([-plane.down[1], plane.down[0]])
    return plane.down @ tensor @ plane.down, across @ tensor @ across


def part_slope():
    jobs = [(method, angle) for method in METHODS for angle in ANGLES]
    with ProcessPoolExecutor(12) as pool:
        result = np.array(list(pool.map(slope_job, jobs))).reshape(len(METHODS), len(ANGLES), 2)
    for method, rows in zip(METHODS, result):
        print(f"{method:12s} down the slope, slope at 0 ... 45 degrees to the grid: {np.round(rows[:7, 0], 3)}, across: {np.round(rows[:7, 1], 3)}")
    np.savez(rl8.OUT / "check_slope.npz", methods=METHODS, angles=ANGLES, steepness=STEEPNESS, spreading=result)


def part_pigment(lizards=range(8)):
    """Change of the total amount of pigment after 1,468 days of diffusion without any reaction, in percent, starting from a random colour for every scale."""
    p = rl8.PARAMETERS
    still = dict(p, **dict.fromkeys(er.NAMES, 0.0))                                                    # no production, no decay
    out = {name: [] for name in ("Fick-Jacobs", "Bradley", "tensor", "network 60", "3D")}
    for number in lizards:
        skin = rl8.load_skin("development", number)
        scales = skin.starts[2]                                                                       # first coin-flip start
        for name in out:
            if name == "network 60":
                model = sm.SkinModel(skin.x, skin.y, skin.points[0, ..., 2], skin.points[-1, ..., 2], p, scales=skin.cells, spacing=rl8.SPACINGS[name] * sm.front_width(p))
                start, end = model.network.start(scales).T, sm.simulate(model.network, scales, still, model.sigma, sm.time_steps(p))[1].T
                volumes = np.asarray(model.network.mass.sum(0)).ravel()
            elif name == "3D":
                stiffness, volumes = fem3d.assemble(skin.points)
                start = scales[:, np.tile(skin.cells, len(skin.points))].T
                end = implicit_rd.Layer3D(skin.points, stiffness, volumes).simulate(start, still, sm.time_steps(p, rl8.JUDGE_DAYS))[:, :, 0]
            else:
                operator, volumes = rl8.pixel_operator(skin, name)
                start = scales[:, skin.cells].T
                end = p22.run_pixels(operator, start, still, 4.0)[0]
            out[name].append(100 * (volumes @ end / (volumes @ start) - 1))                           # (u, v, w)
    for name, change in out.items():
        print(f"{name:12s} largest change of the amount of u, v, w: {np.abs(change).max(0)} %")
    np.savez(rl8.OUT / "check_pigment.npz", **{name: np.array(change) for name, change in out.items()})


def part_solvers(number=0):
    """RKL2 (explicit, no linear systems, single run per start) against the implicit judge."""
    skin, begin = rl8.load_skin("development", number), time.time()
    stiffness, mass = fem3d.assemble(skin.points)
    cells, operator = np.tile(skin.cells, len(skin.points)), er.from_stiffness(stiffness, mass)
    states = np.stack([p22.average_over_scales(p22.run_pixels(operator, start[:, cells].T, rl8.PARAMETERS, 4.0)[0], cells, mass, skin.n_scales) for start in skin.starts[::2]])
    judge = np.load(rl8.path_of("development", number, "3D"))
    for i, name in enumerate(rl8.STARTS):
        wrong, colour = 100 * p22.measures(states[i], judge["3D"][2 * i], judge["pairs"], judge["scored"])[:2]
        print(f"{name}: the two 3D solvers differ by {colour:.3f} % in colour, {wrong:.1f} % of the scales have another colour")
    np.savez(rl8.OUT / "check_solvers.npz", states=states, number=number)
    print(f"{time.time() - begin:.0f} s")


if __name__ == "__main__":
    {"slope": part_slope, "pigment": part_pigment, "solvers": part_solvers}[sys.argv[1]]()
