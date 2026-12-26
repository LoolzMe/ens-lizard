"""Numerical checks for notebook 06: consistency, stability, convergence, conservation, rounding. Each part is independent.

  python verify_numerics.py space        manufactured solution: order of convergence in space, our scheme and the authors' 2D scheme      (CPU)
  python verify_numerics.py algebra      symmetry, zero eigenvalue, conservation, von Neumann limit of explicit Euler                      (GPU for the runs)
  python verify_numerics.py time         order of convergence in time of the three time steppers                                            (GPU)
  python verify_numerics.py dispersion   growth of small waves against the exact dispersion relation                                       (GPU)
  python verify_numerics.py cell         diffusion through one bump: 3D against the 2D reductions, thin-layer limit, voxel layer           (CPU)
  python verify_numerics.py grid uniform|random     grid refinement of complete steady patterns, 2D and 3D                                 (GPU, minutes)
  python verify_numerics.py rounding     single/double precision and a ten times stricter stopping rule                                     (GPU)

Results: runs/paper_test/verify_<part>.npz"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.integrate as integrate
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import explicit_rd as er
import fem3d
import paper_2021 as pp
import thin_layer_theory as tl

OUT = Path("runs/paper_test")


def order(h, error):
    """Slope of the straight line through log(error) against log(h)."""
    return np.polyfit(np.log(h), np.log(error), 1)[0]


def scientific(values):
    return " ".join(f"{v:.1e}" for v in values)


# ----------------------------------------------------------------------------------------------------------- space
class Surface:
    """Any height map with a flat bottom, with the attributes the models of paper_2021 need."""

    def __init__(self, x, y, height, fine):
        self.node_x, self.node_y, self.node_height = self.x, self.y, self.height = np.asarray(x), np.asarray(y), height
        self.fine, self.shape = fine, height.shape

    points = pp.Bumps.points


def smooth_height(x, y):
    return 0.5 + 0.2 * np.cos(np.pi * x) * np.cos(np.pi * y)


def smooth_solution(x, y):
    return np.cos(2 * np.pi * x) * np.cos(np.pi * y) + 0.5 * np.cos(np.pi * x)


def spectral_right_side(kind, n=512):
    """f = c - div(z T grad c) / z on [0, 2)^2 by Fourier differentiation: exact to rounding for these smooth periodic functions."""
    x = np.arange(n) * 2 / n
    X, Y = np.meshgrid(x, x)
    wave = 1j * np.pi * np.fft.fftfreq(n, 1 / n)
    dx = lambda f: np.fft.ifft(np.fft.fft(f, axis=1) * wave[None], axis=1).real
    dy = lambda f: np.fft.ifft(np.fft.fft(f, axis=0) * wave[:, None], axis=0).real
    z, c = smooth_height(X, Y), smooth_solution(X, Y)
    top = np.stack([dx(z).ravel(), dy(z).ravel()], axis=1)
    tensor = tl.layer_tensor(top, np.zeros_like(top), kind).reshape(n, n, 2, 2)
    gradient = np.stack([dx(c), dy(c)], axis=-1)
    flux = z[..., None] * np.einsum("yxij,yxj->yxi", tensor, gradient)
    return c - (dx(flux[..., 0]) + dy(flux[..., 1])) / z


def part_space():
    sizes, errors = np.array([8, 16, 32, 64, 128]), {}
    for name, kind, ours in (("our scheme, full tensor", "wedge", True), ("our scheme, Bradley per axis", "bradley_diagonal", True),
                             ("authors' scheme, Bradley", "bradley_diagonal", False), ("authors' scheme, Fick-Jacobs", "fick_jacobs", False)):
        exact, errors[name] = spectral_right_side(kind), []
        for n in sizes:
            offset, count = (0.0, n + 1) if ours else (0.5, n)                      # nodes at the edges / cell centres: that is where copied edge values mean no flux
            x = (np.arange(count) + offset) / n
            X, Y = np.meshgrid(x, x)
            pick = np.round(x * 256).astype(int)
            f = exact[np.ix_(pick, pick)].ravel()
            surface = Surface(x, x, smooth_height(X, Y), n)
            model = pp.Tensor2D(surface, kind) if ours else pp.Authors2D(surface, {"bradley_diagonal": "bradley"}.get(kind, kind))
            op = model.operator
            row = np.tile(np.arange(op.n), op.width)
            exchange = sparse.csr_matrix((op.rates.ravel(), (row, op.index.ravel())), shape=(op.n, op.n))
            matrix = sparse.identity(op.n) - exchange + sparse.diags(op.rates.sum(0))
            solution = sparse_linalg.spsolve(matrix.tocsc(), f)
            errors[name].append(np.abs(solution - smooth_solution(X, Y).ravel()).max())
        errors[name] = np.array(errors[name])
        print(f"{name:32s} largest error {scientific(errors[name])}  order {order(1 / sizes[1:], errors[name][1:]):.2f}")
    np.savez(OUT / "verify_space.npz", sizes=sizes, names=np.array(list(errors)), errors=np.array(list(errors.values())))


# ----------------------------------------------------------------------------------------------------------- algebra
def part_algebra():
    out, small = {}, pp.Bumps(shape=(79, 91))
    print("small Figure 4 domain:", small.n_scales, "scales")
    smooth, tensor = pp.Smooth3D(small, 6), pp.Tensor2D(small)
    for name, k, volume in (("3D finite elements", smooth.stiffness, smooth.mass), ("2D full tensor", tensor.stiffness, tensor.volumes)):
        k = sparse.csr_matrix(k)
        scaled = sparse.diags(1 / np.sqrt(volume)) @ k @ sparse.diags(1 / np.sqrt(volume))
        low = np.sort(sparse_linalg.eigsh(scaled.tocsc() + 0 * sparse.identity(k.shape[0]), 3, sigma=-1e-4, which="LM", return_eigenvectors=False))
        out[f"algebra_{name}"] = np.array([abs(k - k.T).max() / abs(k).max(), np.abs(k.sum(1)).max() / abs(k).max(), *low])
        print(f"{name}: asymmetry {out[f'algebra_{name}'][0]:.1e}, largest row sum {out[f'algebra_{name}'][1]:.1e}, lowest eigenvalues {low.round(8)}")
    # conservation: diffusion only, from the start with random colours, on the domain of Figure 4
    bumps = pp.Bumps()
    start, silent = bumps.start("random", 0), dict(pp.PARAMETERS, maxF=0, maxG=0, maxH=0, cu=0, cv=0, cw=0)
    times = np.array([0, 3, 12, 48, 192, 768])
    for name, model in (("authors' Fick-Jacobs", pp.Authors2D(bumps, "fick_jacobs")), ("authors' Bradley", pp.Authors2D(bumps, "bradley")), ("our full tensor", pp.Tensor2D(bumps))):
        stepper, c, mass = er.Stepper(model.operator, pp.DIFFUSION, silent), start, [model.volumes @ start]
        for a, b in zip(times[:-1], times[1:]):
            c = stepper.run(c, 3.0, float(b), float(a))[0][:, :, 0]
            mass.append(model.volumes @ c)
        out[f"mass_{name}"] = np.array(mass) / mass[0] - 1
        print(f"{name}: relative change of the total amount of u, v, w after {times[-1]} time units: " + " ".join(f"{v:.1e}" for v in out[f"mass_{name}"][-1]))
    out["mass_times"] = times
    # the uniform steady state must stay an exact equilibrium: without start noise nothing may happen
    rest = np.tile(pp.uniform_steady_state(), (small.scale.size, 1))
    for name, model in (("3D voxels", pp.Voxels(small)), ("3D finite elements", smooth), ("authors' Bradley", pp.Authors2D(small, "bradley")), ("our full tensor", tensor)):
        final = er.Stepper(model.operator, pp.DIFFUSION, pp.PARAMETERS).run(model.lift(rest), 5.0, 500.0)[0]
        out[f"rest_{name}"] = np.abs(final[:, :, 0] - rest[0]).max()
    net = pp.network(small, tensor, 6, block=2)
    for name, balanced in (("network, balanced", True), ("network, plain quadrature", False)):
        final = pp.network_steady_state(net, rest, stop_rate=0.0, switch=(400.0, 450.0), t_max=500.0, balanced=balanced)[0]
        out[f"rest_{name}"] = np.abs(final - rest[0]).max()
    print("uniform steady state, largest change after 500 time units:", ", ".join(f"{k[5:]} {v:.1e}" for k, v in out.items() if k.startswith("rest_")))
    # von Neumann limit of the authors' explicit time steps, in units of the paper (epsilon = 3)
    voxels = pp.Voxels(small)
    op = voxels.operator
    matrix = sparse.csr_matrix((op.rates.ravel(), (np.tile(np.arange(op.n), op.width), op.index.ravel())), shape=(op.n, op.n))
    laplacian = sparse.diags(op.rates.sum(0)) - matrix
    largest = float(sparse_linalg.eigsh(laplacian, 1, which="LA", return_eigenvectors=False, tol=1e-8)[0]) * pp.DIFFUSION[2]
    limit, theory = 2 / (largest + pp.PARAMETERS["cw"]), 9 / (6 * 135)
    noisy, runs = voxels.lift(small.start("uniform", 0)) * (1 + 0.01 * np.random.default_rng(0).uniform(-1, 1, (op.n, 3))), []
    for factor in (0.9, 0.98, 0.999, 1.001, 1.02):
        final, rate = er.explicit_euler(op, pp.DIFFUSION, pp.PARAMETERS, noisy, factor * limit, 40000)
        runs.append((factor, float(np.abs(final).max()) if np.isfinite(rate) else np.inf))
    out["euler"], out["euler_limits"] = np.array(runs), np.array([theory, limit])
    print(f"explicit Euler: textbook limit eps^2 / (6 Dw) = {theory:.5f}, from the largest eigenvalue {limit:.5f}, the authors use 0.01 = {0.01 / limit:.0%}")
    print("largest concentration after 40000 steps:", ", ".join(f"{f:.3f} x limit: {v:.3g}" for f, v in runs))
    np.savez(OUT / "verify_algebra.npz", **out)


# ----------------------------------------------------------------------------------------------------------- time
def part_time():
    """Reaction-diffusion on a ring of 60 elements against a stiff solver with relative tolerance 1e-11."""
    n, p, d = 60, pp.PARAMETERS, pp.DIFFUSION
    ring = sparse.diags([1.0, 1.0], [1, -1], (n, n)).tolil()
    ring[0, n - 1] = ring[n - 1, 0] = 1
    op, x = er.Operator(ring), np.arange(n)
    start = pp.uniform_steady_state() + 0.2 * np.stack([np.cos(6 * np.pi * x / n), -np.cos(6 * np.pi * x / n), 0.5 * np.cos(4 * np.pi * x / n)], axis=1)
    produce = lambda c: np.stack([np.clip(p["c1"] * c[:, 1] + p["c2"] * c[:, 2] + p["c3"], 0, 0.5), np.clip(p["c4"] * c[:, 0] + p["c6"], 0, 0.5),
                                  np.clip(p["c7"] * c[:, 0] + p["c8"] * c[:, 1] + p["c9"], 0, 0.5)], axis=1)
    decay = np.array([p["cu"], p["cv"], p["cw"]])

    def rate(t, y):
        c = y.reshape(n, 3)
        return (d * (np.roll(c, 1, 0) + np.roll(c, -1, 0) - 2 * c) + produce(c) - decay * c).ravel()
    end = 48.0
    exact = integrate.solve_ivp(rate, (0, end), start.ravel(), "LSODA", rtol=1e-11, atol=1e-12).y[:, -1].reshape(n, 3)
    laplacian = np.diag(np.full(n, 2.0)) - ring.toarray()
    steps, errors = np.array([6.0, 3.0, 1.5, 0.75, 0.375]), {"RKL2 (used here)": [], "SBDF2 (network)": [], "backward Euler + explicit production (notebooks 03-05)": []}
    for dt in steps:
        errors["RKL2 (used here)"].append(np.abs(er.Stepper(op, d, p).run(start, dt, end)[0][:, :, 0] - exact).max())
        one = [np.linalg.inv((1 + dt * decay[k]) * np.eye(n) + dt * d[k] * laplacian) for k in range(3)]
        two = [np.linalg.inv((1.5 + dt * decay[k]) * np.eye(n) + dt * d[k] * laplacian) for k in range(3)]
        small = [np.linalg.inv((1 + dt / 10 * decay[k]) * np.eye(n) + dt / 10 * d[k] * laplacian) for k in range(3)]
        c, solve = start.copy(), lambda inverse, right: np.stack([inverse[k] @ right[:, k] for k in range(3)], axis=1)
        for _ in range(int(round(end / dt))):
            c = solve(one, c + dt * produce(c))
        errors["backward Euler + explicit production (notebooks 03-05)"].append(np.abs(c - exact).max())
        old, c = start, start.copy()
        for _ in range(10):
            c = solve(small, c + dt / 10 * produce(c))
        for _ in range(int(round(end / dt)) - 1):
            old, c = c, solve(two, 2 * c - 0.5 * old + dt * (2 * produce(c) - produce(old)))
        errors["SBDF2 (network)"].append(np.abs(c - exact).max())
    euler_steps, euler = np.array([0.03, 0.015, 0.0075, 0.00375]), []                               # stable below 0.033 on this ring
    for dt in euler_steps:
        euler.append(np.abs(er.explicit_euler(op, d, p, start, dt, int(round(end / dt)))[0] - exact).max())
    for name, e in errors.items():
        print(f"{name:56s} errors {scientific(e)}  order {order(steps[1:], np.array(e)[1:]):.2f}")
    print(f"{'explicit Euler (authors 2021)':56s} errors {scientific(euler)}  order {order(euler_steps, euler):.2f}")
    np.savez(OUT / "verify_time.npz", steps=steps, names=np.array(list(errors)), errors=np.array(list(errors.values())), euler_steps=euler_steps, euler=np.array(euler))


# ----------------------------------------------------------------------------------------------------------- dispersion
def growth_rates(k):
    """Exact growth rates of a wave with wave number k (per element) around the uniform steady state: largest eigenvalue of J - k^2 D, and its vector."""
    p = pp.PARAMETERS
    jacobian = np.array([[-p["cu"], p["c1"], p["c2"]], [p["c4"], -p["cv"], p["c5"]], [p["c7"], p["c8"], -p["cw"]]])
    values, vectors = np.linalg.eig(jacobian - k ** 2 * np.diag(pp.DIFFUSION))
    best = int(np.argmax(values.real))
    return values[best].real, vectors[:, best].real


def part_dispersion():
    k = np.linspace(0.005, 0.3, 2000)
    curve = np.array([growth_rates(q)[0] for q in k])
    fastest = k[np.argmax(curve)]
    print(f"fastest wave: length {2 * np.pi / fastest:.1f} elements (scale spacing 30), growth rate {curve.max():.4f}")
    length, modes = 120.0, np.array([1, 2, 3, 4, 5, 6])                                               # waves with 1 ... 6 half waves on 120 elements
    duration, out = 60.0, {}
    for name, make in (("2D full tensor", pp.Tensor2D), ("authors' 2D scheme", lambda s: pp.Authors2D(s, "bradley")), ("3D voxels", pp.Voxels), ("3D finite elements", lambda s: pp.Smooth3D(s, 4))):
        measured = []
        for fine in (0.25, 0.5, 1.0):
            centred = name == "authors' 2D scheme" or name == "3D voxels"
            nx = int(length * fine) + (0 if centred else 1)
            x = (np.arange(nx) + (0.5 if centred else 0)) / fine
            y = np.arange(4) / fine
            surface = Surface(x, y, np.full((4, nx), 8.0), fine)
            model = make(surface)
            if name == "3D voxels":                                                                   # voxels have size 1 / fine
                model.operator.rates = model.operator.rates * fine ** 2
                model.operator.largest_rate *= fine ** 2
            rates = []
            for m in modes:
                exact, vector = growth_rates(np.pi * m / length)
                wave = np.cos(np.pi * m * x / length)
                field = pp.uniform_steady_state() + 1e-4 * np.tile(wave, 4)[:, None] * vector
                final = model.column_mean(er.Stepper(model.operator, pp.DIFFUSION, pp.PARAMETERS).run(model.lift(field), 3.0, duration)[0][:, :, 0])
                amplitude = ((final - pp.uniform_steady_state()).reshape(4, nx, 3)[1] @ vector * wave).sum() / ((wave ** 2).sum() * 1e-4 * (vector @ vector))
                rates.append(np.log(amplitude) / duration)
            measured.append(rates)
        out[name] = np.array(measured)
        exact = np.array([growth_rates(np.pi * m / length)[0] for m in modes])
        error = np.abs(out[name] - exact).max(1)
        print(f"{name:22s} largest error of the growth rate at 1/4, 1/2, 1 points per element {scientific(error)}, order {order(1 / np.array([0.25, 0.5, 1.0]), error):.2f}")
    np.savez(OUT / "verify_dispersion.npz", k=k, curve=curve, modes=modes, length=length, exact=exact, names=np.array(list(out)), measured=np.array(list(out.values())))


# ----------------------------------------------------------------------------------------------------------- cell
def through_flow(stiffness, x):
    """Flow through a cell with concentration 0 at the smallest and 1 at the largest x (Dirichlet), no flux elsewhere: energy of the solution.
    Conjugate gradients; the energy is accurate to the square of the relative residual 1e-8."""
    fixed_low, fixed_high = x < x.min() + 1e-9, x > x.max() - 1e-9
    free = ~(fixed_low | fixed_high)
    c = fixed_high.astype(float)
    k = sparse.csr_matrix(stiffness)
    inner, right = k[free][:, free], -(k[free] @ c)
    solution, failed = sparse_linalg.cg(inner, right, x0=(x[free] - x.min()) / (x.max() - x.min()), rtol=1e-8, M=sparse.diags(1 / inner.diagonal()), maxiter=20000)
    if failed:
        raise RuntimeError("conjugate gradients did not converge")
    c[free] = solution
    return c @ (k @ c)


def bump_quarter(fine, squeeze, border=5.0):
    """Quarter of the repeating unit of the bump lattice (mirror planes on all sides); heights multiplied by squeeze."""
    spacing, row = 30.0, 15 * np.sqrt(3)
    x, y = np.linspace(0, 15, int(15 * fine) + 1), np.linspace(0, row, int(26 * fine) + 1)
    X, Y = np.meshgrid(x, y)
    distance = np.minimum(np.hypot(X, Y), np.hypot(X - 15, Y - row))
    amplitude = (16 - border) / (1 - np.exp(-spacing ** 2 / (8 * 64)))
    height = np.maximum(16 - amplitude * (1 - np.exp(-distance ** 2 / 128)), border)
    surface = Surface(x, y, squeeze * height, fine)
    return surface, X


def cell_job(job):
    """One flow through the bump: ('3D', fine, layers, squeeze, border), (tensor kind, fine, 2, squeeze, border) or ('voxels', cells per element, 0, 1, border)."""
    kind, fine, layers, squeeze, border = job
    surface, X = bump_quarter(fine, squeeze, border)
    if kind == "3D":
        return through_flow(fem3d.assemble(surface.points(layers))[0], np.tile(X.ravel(), layers))
    if kind != "voxels":
        return through_flow(tl.thin_layer_operator(surface.points(2), kind)[0], X.ravel())
    voxels = pp.Voxels(Surface(surface.x, surface.y, surface.height * fine, fine))                    # heights counted in small voxels
    op = voxels.operator
    exchange = sparse.csr_matrix((op.rates.ravel(), (np.tile(np.arange(op.n), op.width), op.index.ravel())), shape=(op.n, op.n))
    return through_flow((sparse.diags(op.rates.sum(0)) - exchange) / fine, X.ravel()[voxels.pixel])   # conductance of one voxel face = its size


def part_cell():
    squeezes, kinds, borders = (1, 1 / 2, 1 / 4, 1 / 8), ("fick_jacobs", "bradley_diagonal", "wedge"), tuple(range(1, 10))
    jobs = [("3D", fine, layers, s, 5.0) for s in squeezes for fine, layers in ((1, 5), (2, 9), (3, 13))]
    jobs += [(kind, fine, 2, s, 5.0) for s in squeezes for kind in kinds for fine in (4, 8)]
    jobs += [("3D", fine, layers, 1, float(b)) for b in borders for fine, layers in ((1, 5), (2, 9))]
    jobs += [("voxels", cells, 0, 1, float(b)) for b in borders for cells in (1, 2, 4)]
    with ProcessPoolExecutor(12) as pool:
        flow = dict(zip(jobs, pool.map(cell_job, jobs)))
    errors = np.zeros((len(kinds), len(squeezes)))
    for j, s in enumerate(squeezes):
        grids = [flow["3D", fine, layers, s, 5.0] for fine, layers in ((1, 5), (2, 9), (3, 13))]
        exact = grids[2] + (grids[2] - grids[1]) / ((3 / 2) ** 2 - 1)                                 # Richardson extrapolation, second order
        for i, kind in enumerate(kinds):
            coarse, fine = flow[kind, 4, 2, s, 5.0], flow[kind, 8, 2, s, 5.0]
            errors[i, j] = (fine + (fine - coarse) / 3) / exact - 1
        print(f"heights x {s:5.3f}: 3D flow {exact:.5f} (grids {np.round(grids, 5)}), error of Fick-Jacobs {100 * errors[0, j]:.2f} %, Bradley {100 * errors[1, j]:.2f} %, full tensor {100 * errors[2, j]:.3f} %")
    print("order in the thickness:", ", ".join(f"{kind} {order(np.array(squeezes), np.abs(e)):.1f}" for kind, e in zip(kinds, errors)))
    exact = np.array([flow["3D", 2, 9, 1, float(b)] + (flow["3D", 2, 9, 1, float(b)] - flow["3D", 1, 5, 1, float(b)]) / 3 for b in borders])
    voxel = np.array([[flow["voxels", cells, 0, 1, float(b)] for b in borders] for cells in (1, 2, 4)])
    print("flow through a bump, voxel layer / smooth layer, hp = 1 ... 9:")
    for cells, row in zip((1, 2, 4), voxel):
        print(f"  voxel size 1/{cells}: {np.round(row / exact, 3)}")
    np.savez(OUT / "verify_cell.npz", squeezes=np.array(squeezes), kinds=np.array(kinds), errors=errors, borders=np.array(borders), smooth=exact, voxels=voxel)


# ----------------------------------------------------------------------------------------------------------- grid
def on_elements(values, bumps):
    """Mean over the grid points of every element of the published grid."""
    ny, nx = bumps.elements
    return np.asarray(values).reshape(ny, bumps.fine, nx, bumps.fine).mean(axis=(1, 3))


def part_grid(kind="uniform", members=3):
    """Complete steady patterns on refined grids, the same start on all of them: 39 scales, three starts per kind."""
    greens, base = {}, pp.Bumps(shape=(157, 150))
    cases = [("2D", fine, 0) for fine in (1, 2, 4)] + [("3D", 1, 4), ("3D", 1, 6), ("3D", 2, 11)]
    for dimension, fine, layers in cases:
        bumps = pp.Bumps(shape=(157, 150), fine=fine)
        model = pp.Tensor2D(bumps) if dimension == "2D" else pp.Smooth3D(bumps, layers)
        c, info = pp.steady_state(model, np.stack([bumps.start(kind, seed) for seed in range(members)], axis=2))
        green = model.column_mean(pp.green_intensity(c))
        name = f"{dimension}, {fine} per element" + (f", {layers} layers" if layers else "")
        greens[name] = np.stack([on_elements(green[:, m], bumps).ravel() for m in range(members)])
        print(kind, name, {k: float(f"{v:.3g}") for k, v in info.items()}, flush=True)
    names = list(greens)
    for a, b in ((names[0], names[2]), (names[1], names[2]), (names[3], names[5]), (names[4], names[5]), (names[0], names[4]), (names[2], names[5])):
        scores = np.mean([pp.compare(greens[a][m], greens[b][m], base) for m in range(members)], axis=0)
        print(f"  {kind}: [{a}] against [{b}]: {scores[0]:.1f} % of {members * base.n_scales} scales differ, colour difference {scores[1]:.2f} %")
    np.savez_compressed(OUT / f"verify_grid_{kind}.npz", names=np.array(names), greens=np.stack(list(greens.values())).astype(np.float32))


# ----------------------------------------------------------------------------------------------------------- rounding
def part_rounding():
    bumps, out = pp.Bumps(shape=(209, 226)), {}
    for name, model in (("2D full tensor", pp.Tensor2D(bumps)), ("3D voxels", pp.Voxels(bumps))):
        for kind in ("uniform", "random"):
            start, results = bumps.start(kind, 1), {}
            for label, options in (("mixed", {}), ("double", {"precision": "double"}), ("stricter", {"stop_rate": 1e-6}), ("small steps", {"tolerance": 1e-4})):
                c, info = pp.steady_state(model, start, **options)
                results[label] = model.column_mean(pp.green_intensity(c)).ravel()
                out[f"{name}_{kind}_{label}"] = results[label]
            report = [f"{label}: {pp.compare(results[label], results['mixed'], bumps)[0]:.1f} % of scales, {pp.compare(results[label], results['mixed'], bumps)[1]:.4f} % colour" for label in ("double", "stricter", "small steps")]
            print(f"{name}, {kind} start, {bumps.n_scales} scales, change against the standard run:", "; ".join(report), flush=True)
    np.savez_compressed(OUT / "verify_rounding.npz", **out)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    begin = time.time()
    {"space": part_space, "algebra": part_algebra, "time": part_time, "dispersion": part_dispersion, "cell": part_cell, "grid": part_grid, "rounding": part_rounding}[sys.argv[1]](*sys.argv[2:])
    print(f"part {sys.argv[1]}: {time.time() - begin:.0f} s")
