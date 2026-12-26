"""
Verification of the two 3D solvers on problems with known exact answers (notebook 05, section 2).

Geometry: a slab of constant vertical thickness with slope s in x. Diffusion runs along the slab, so a pattern that varies slowly in x
spreads 1 / (1 + s^2) times as fast as on a flat slab (exact for a long slab).
Test 1: decay rate of the cosine modes 1, 2 and 4, for several slopes and numbers of depth layers.
Test 2: the function c = x + s z has no gradient across the slab, so it satisfies the no-flux condition and is an exact steady state.
        One step of a correct solver must leave it unchanged away from the two ends.

Authors' executable: used as documented (same control file as their example, reactions set to zero, growth pinned to 1).
Our solver: the finite elements of fem3d.py on the same nodes. Needs the GPU for the executable.
Usage: source third_party/env.sh; python run_executable_checks.py       Result: runs/final/executable_checks.npz
"""
import os
import shutil
import tempfile

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import diffusion_probe as probe
import drd_models as drd
import fem3d
import rd3d_reference as rd

TEMPLATE = "runs/A_authors_example/controlFile.txt"
PARAMETERS = drd.read_control_file(TEMPLATE)
LENGTH = drd.rd_length_per_grid_unit(PARAMETERS)
MODES = (1, 2, 4)


def slab(slope, layers, nx=193, ny=5, spacing=6.0, thickness=30.0):
    x, y = np.arange(nx) * spacing, np.arange(ny) * spacing
    x_grid, y_grid = np.meshgrid(x, y)
    return np.stack([np.stack([x_grid, y_grid, slope * x_grid + f * thickness], axis=-1) for f in np.linspace(0, 1, layers)])


def run_executable(points, fields, diffusion, steps, save_every):
    """Returns (steps behind every output, list of fields)."""
    directory = tempfile.mkdtemp(prefix="check_")
    try:
        rd.write_input_grid(os.path.join(directory, "grid_input.vtk"), points, fields)
        overrides = {key: "0" for key in probe.REACTION_KEYS}
        overrides.update(Du=diffusion, Dv=diffusion, Dw=diffusion, gParam1="1", gParam2="-1000", maxIter=steps, saveIter=save_every)
        rd.write_control_file(TEMPLATE, os.path.join(directory, "controlFile.txt"), "grid_input.vtk", "output", overrides)
        rd.run_solver(os.environ["RD_CURVILINEAR_BINARY"], directory, library_path=os.environ["RD_CURVILINEAR_LIBRARY_PATH"])
        outputs = rd.list_outputs(directory)
        return probe.completed_steps(os.path.join(directory, "solver.log"), save_every, len(outputs)), [rd.read_vtk_structured_grid(o)["fields"] for o in outputs]
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def run_ours(points, fields, diffusion, steps):
    stiffness, mass = fem3d.assemble(points)
    factor = sparse_linalg.splu((sparse.diags(mass) + PARAMETERS["gdt"] * diffusion / LENGTH ** 2 * stiffness).tocsc())
    c = np.stack([fields[k].ravel() for k in drd.COMPONENTS], axis=1)
    for _ in range(steps):
        c = factor.solve(mass[:, None] * c)
    return {k: c[:, i].reshape(points.shape[:3]) for i, k in enumerate(drd.COMPONENTS)}


def decay_constant(start, end, points, steps, diffusion):
    """Apparent lateral diffusion constant of modes 1, 2, 4 relative to the nominal one (backward Euler, exact 3-point eigenvalue)."""
    x = points[0, 0, :, 0]
    weight = np.ones_like(x)
    weight[[0, -1]] = 0.5
    result = []
    for name, mode in zip(drd.COMPONENTS, MODES):
        shape = np.cos(mode * np.pi * x / x[-1])
        project = lambda field: ((field.mean(axis=(0, 1)) - np.sum(weight * field.mean(axis=(0, 1))) / weight.sum()) * shape * weight).sum()
        rate = (project(end[name]) / project(start[name])) ** (-1 / steps) - 1
        eigenvalue = 2 * (1 - np.cos(mode * np.pi / (len(x) - 1))) / (x[1] - x[0]) ** 2
        result.append(rate / (PARAMETERS["gdt"] * diffusion / LENGTH ** 2 * eigenvalue))
    return result


def main():
    slopes, layers = (0.0, 0.2, 0.4, 0.6, 0.8), (3, 6, 11, 21)
    diffusion = 1.0
    theirs, ours = np.zeros((len(slopes), len(layers), 3)), np.zeros((len(slopes), len(layers), 3))
    for i, slope in enumerate(slopes):
        for j, n in enumerate(layers):
            points = slab(slope, n)
            x = points[..., 0]
            fields = {name: 1 + 0.5 * np.cos(mode * np.pi * x / x.max()) for name, mode in zip(drd.COMPONENTS, MODES)}
            steps, outputs = run_executable(points, fields, diffusion, 30, 10)
            theirs[i, j] = decay_constant(outputs[0], outputs[-1], points, steps[-1] - steps[0], diffusion)
            ours[i, j] = decay_constant(fields, run_ours(points, fields, diffusion, 30), points, 30, diffusion)
        print(f"slope {slope}: exact {1 / (1 + slope ** 2):.3f} | authors {np.round(theirs[i, :, 1] / theirs[0, :, 1], 3)} | ours {np.round(ours[i, :, 1] / ours[0, :, 1], 3)}", flush=True)
    slope, small = 0.6, 0.01
    change = {}
    for n in layers[1:]:
        points = slab(slope, n, nx=65)
        steady = (points[..., 0] + slope * points[..., 2]) / (1 + slope ** 2)
        fields = {"u": 1 + steady / 100, "v": 1 + points[..., 0] / 100, "w": 1 + points[..., 2] / 100}
        steps, outputs = run_executable(points, fields, small, 1, 1)
        scale = PARAMETERS["gdt"] * small / LENGTH ** 2 * steps[0]
        ours_after = run_ours(points, fields, small, 1)
        middle = (slice(None), 2, 32)
        change[f"steady_authors_{n}"] = (outputs[0]["u"] - fields["u"])[middle] * 100 / scale
        change[f"steady_ours_{n}"] = (ours_after["u"] - fields["u"])[middle] * 100 / (PARAMETERS["gdt"] * small / LENGTH ** 2)
        print(f"steady state, {n} layers, rate of change by depth: authors {np.round(change[f'steady_authors_{n}'], 3)} ours {np.abs(change[f'steady_ours_{n}']).max():.1e}", flush=True)
    os.makedirs("runs/final", exist_ok=True)
    np.savez("runs/final/executable_checks.npz", slopes=slopes, layers=layers, authors=theirs, ours=ours, steady_slope=slope, **change)


if __name__ == "__main__":
    main()
