"""
2D thin-layer reaction-diffusion on the pixel grid of the 3D input (notebook 02c).

Thin-layer (Fick-Jacobs) limit of the 3D model: concentrations uniform across the thickness h(x, y) of the
chromatophore layer, so that
        h dc/dt = h R(c) + div(h D grad c)        (flat)  or the Laplace-Beltrami version along the curved layer.
Unlike the per-scale models, nothing is assumed about the shape of the solution inside a scale. Finite volumes on
the pixel grid (the operators of drd_models) and IMEX time stepping in growth time t:
        (A + dt q s(t) tau D_k L / l^2) c_k^new = A (c_k + dt q R_k(c)),
A = pixel volumes h x area, L = thickness-weighted Laplacian (grid units), l = RD length per grid unit,
q = gdt, s(t) = growth factor, tau = one unit factor (1 = the 3D solver's units as we understand them).
The matrices are refactorised (splu) whenever s(t) has changed by more than `refactor_tolerance`.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import drd_models as drd
import rd3d_reference as rd


def column_mean(fields, name):
    """Thickness average of a 3D field (nodes equally spaced in z: trapezoid rule), shape (ny, nx)."""
    values = fields[name]
    weights = np.ones(values.shape[0]); weights[[0, -1]] = 0.5
    return np.tensordot(weights / weights.sum(), values, axes=1)


def simulate(points, initial_fields, parameters, tau=1.0, dt=1.0, slope_correction=False, refactor_tolerance=0.01,
             save_times=None):
    """Run the thin-layer RD model on one skin. Returns (final fields {u, v, w: (ny, nx)}, {time: fields})."""
    x, y = drd.grid_axes(points)
    ny, nx = len(y), len(x)
    laplacian = drd.surface_laplacian(points) if slope_correction else \
        drd.thickness_weighted_laplacian(drd.thickness_map(points), x, y)
    volumes = (drd.thickness_map(points) * drd.control_volume_areas(x, y)).ravel()
    volume_matrix = sparse.diags(volumes)
    length = drd.rd_length_per_grid_unit(parameters)
    diffusion = drd.diffusion_coefficients(parameters)
    rate_factor = parameters["gdt"]
    states = np.stack([column_mean(initial_fields, name).ravel() for name in drd.COMPONENTS])
    start, end = parameters["initTime"], parameters["finalTime"]
    n_steps = int(round((end - start) / dt)); dt = (end - start) / n_steps
    save_steps = {} if save_times is None else {int(round((time - start) / dt)): time for time in save_times}
    snapshots = {}
    factorised, factorised_growth = {}, None
    for step in range(n_steps):
        time = start + step * dt
        growth = drd.coupling_growth_factor(time + dt, parameters)
        if factorised_growth is None or abs(growth / factorised_growth - 1) > refactor_tolerance:
            factorised = {value: sparse_linalg.splu((volume_matrix + dt * rate_factor * growth * tau * value / length ** 2
                                                     * laplacian).tocsc()) for value in set(diffusion)}
            factorised_growth = growth
        explicit = states + dt * rate_factor * drd.reaction_rates(states, parameters)
        states = np.stack([factorised[diffusion[k]].solve(volumes * explicit[k]) for k in range(3)])
        if step + 1 in save_steps:
            snapshots[save_steps[step + 1]] = {name: states[k].reshape(ny, nx) for k, name in enumerate(drd.COMPONENTS)}
    return {name: states[k].reshape(ny, nx) for k, name in enumerate(drd.COMPONENTS)}, snapshots


def scale_states_2d(points, fields_2d, core_labels, n_scales):
    """Per-scale states of a 2D solution, with the same core average as for the 3D runs."""
    nz = points.shape[0]
    return rd.scale_states(points, {name: np.repeat(value[None], nz, axis=0) for name, value in fields_2d.items()},
                           core_labels, n_scales)


def _job(arguments):
    grid_file, initial_file, parameters, tau, dt, slope_correction, centres = arguments
    points = rd.read_vtk_structured_grid(grid_file)["points"]
    initial_fields = rd.read_vtk_structured_grid(initial_file)["fields"]
    final, _ = simulate(points, initial_fields, parameters, tau, dt, slope_correction)
    core_labels = rd.scale_core_labels(points, centres)
    return scale_states_2d(points, final, core_labels, len(centres)), final


def run_many(jobs, cache_file, workers=None):
    """Run several skins / settings in parallel processes, cached in cache_file (.npz).
    jobs: dict key -> (grid_file, initial_file, parameters, tau, dt, slope_correction, centres).
    Returns dict key -> per-scale final states (n_scales, 3); final 2D fields are stored as key + '_fields'."""
    stored = dict(np.load(cache_file, allow_pickle=True)) if os.path.exists(cache_file) else {}
    missing = [key for key in jobs if key not in stored]
    if missing:
        with ProcessPoolExecutor(max_workers=workers or min(len(missing), os.cpu_count())) as pool:
            for key, (states, fields) in zip(missing, pool.map(_job, [jobs[key] for key in missing])):
                stored[key] = states
                stored[key + "_fields"] = np.stack([fields[name] for name in drd.COMPONENTS])
        np.savez(cache_file, **stored)
    return {key: stored[key] for key in jobs}
