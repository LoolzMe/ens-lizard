"""
Pure-diffusion probes of the 3D solver (notebook 02b): measure how much material the authors' solver moves
between scales, and predict the same quantity with the reduced descriptions of the skin.

Reactions and decay are switched off and Du = Dv = Dw, so u, v and w are three independent tracers. Each starts
at 1 on a set of 'source' scales (whole Voronoi cells, all layers) and 0 elsewhere. Sources of one tracer are
at least 3 neighbour steps apart, so that a neighbour of a source receives material from that source only.

Compared quantity: the fraction of a tracer's total mass found in each scale (Voronoi cell) over time.
"""
import os

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import drd_models as drd
import rd3d_reference as rd

REACTION_KEYS = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "cu", "cv", "cw"]


def choose_sources(centres, inner, n_tracers=3, minimum_steps=3):
    """Greedy choice of source scales among the inner ones: within one tracer, sources are at least
    minimum_steps neighbour steps apart; a scale is a source of at most one tracer."""
    adjacency = drd.neighbour_conductances(centres) > 0
    steps = np.full(adjacency.shape, np.inf)                      # graph distance by breadth-first search
    for start in range(len(centres)):
        frontier, distance = [start], 0
        steps[start, start] = 0
        while frontier:
            distance += 1
            reached = np.nonzero(adjacency[frontier].any(axis=0) & np.isinf(steps[start]))[0]
            steps[start, reached] = distance
            frontier = list(reached)
    used, sources = set(), []
    for tracer in range(n_tracers):
        chosen = []
        for scale in np.nonzero(inner)[0][tracer::1]:
            if scale not in used and all(steps[scale, other] >= minimum_steps for other in chosen):
                chosen.append(scale)
        used.update(chosen)
        sources.append(np.array(chosen))
    return sources, steps


def tracer_fields(points, centres, sources):
    """Initial u, v, w fields (nz, ny, nx): 1 on the Voronoi cells of each tracer's sources."""
    cells = drd.cell_labels(*drd.grid_axes(points), centres)
    nz = points.shape[0]
    return {name: np.repeat(np.isin(cells, source_set).astype(float)[None], nz, axis=0)
            for name, source_set in zip(drd.COMPONENTS, sources)}


def diffusion_control_file(template, output_path, diffusion, n_iterations, save_every):
    """Authors' control file with reactions and decay off, equal diffusion and constant scale size."""
    overrides = {key: "0" for key in REACTION_KEYS}
    overrides.update(Du=diffusion, Dv=diffusion, Dw=diffusion, gParam1="0", maxIter=n_iterations, saveIter=save_every)
    rd.write_control_file(template, output_path, "grid_input.vtk", "output", overrides)


def column_weights(points):
    """Mass weight of every node (nz, ny, nx): column thickness x control-volume area x trapezoid weight in z."""
    nz = points.shape[0]
    layer = np.ones(nz); layer[[0, -1]] = 0.5
    layer /= layer.sum()
    x, y = drd.grid_axes(points)
    return layer[:, None, None] * (drd.thickness_map(points) * drd.control_volume_areas(x, y))[None]


def cell_mass_fractions(points, fields, centres):
    """Fraction of each tracer's total mass in each scale cell, shape (3, n_scales)."""
    cells = drd.cell_labels(*drd.grid_axes(points), centres)
    weights = column_weights(points)
    masses = np.array([np.bincount(cells.ravel(), weights=(weights * fields[name]).sum(axis=0).ravel(),
                                   minlength=len(centres)) for name in drd.COMPONENTS])
    return masses / masses.sum(axis=1, keepdims=True)


def run_probe(binary, library_path, run_directory, points, centres, sources, template, diffusion, n_iterations,
              save_every, keep_vtk=False):
    """Run the 3D solver as a pure-diffusion probe and reduce every output to cell mass fractions.
    Returns (iterations, fractions (n_outputs, 3, n_scales)); cached in run_directory/fractions.npz."""
    cache = os.path.join(run_directory, "fractions.npz")
    if os.path.exists(cache):
        data = np.load(cache)
        return data["iterations"], data["fractions"]
    os.makedirs(run_directory, exist_ok=True)
    fields = tracer_fields(points, centres, sources)
    drd_fields = {name: fields[name] for name in drd.COMPONENTS}
    rd.write_input_grid(os.path.join(run_directory, "grid_input.vtk"), points, drd_fields)
    diffusion_control_file(template, os.path.join(run_directory, "controlFile.txt"), diffusion, n_iterations, save_every)
    rd.run_solver(binary, run_directory, "controlFile.txt", library_path=library_path)
    outputs = rd.list_outputs(run_directory)
    fractions, total_masses = [], []
    for path in outputs:
        result = rd.read_vtk_structured_grid(path)
        fractions.append(cell_mass_fractions(result["points"], result["fields"], centres))
        total_masses.append([(column_weights(result["points"]) * result["fields"][name]).sum() for name in drd.COMPONENTS])
    iterations = completed_steps(os.path.join(run_directory, "solver.log"), save_every, len(outputs))
    initial_mass = [(column_weights(points) * tracer_fields(points, centres, sources)[name]).sum() for name in drd.COMPONENTS]
    np.savez(cache, iterations=iterations, fractions=np.array(fractions),
             mass_change=np.array(total_masses) / np.array(initial_mass) - 1)
    if not keep_vtk:
        for path in outputs + [os.path.join(run_directory, "grid_input.vtk")]:
            os.remove(path)
    return iterations, np.array(fractions)


def completed_steps(log_path, save_every, n_outputs):
    """Number of time steps behind each output of RD-Curvilinear: output k < last is written after
    iteration save_every * k (i.e. after save_every * k + 1 steps), the last output after the last logged iteration."""
    import re
    last_iteration = int(re.findall(r"iteration\s+(\d+)", open(log_path).read())[-1])
    return np.array([save_every * index + 1 for index in range(n_outputs - 1)] + [last_iteration + 1])


def pixel_model_fractions(points, centres, sources, diffusion_rd, rd_time_step, n_steps, length_unit,
                          slope_correction=False):
    """Same probe with the 2D thickness-weighted diffusion on the pixel grid of the 3D input (Fick-Jacobs,
    optionally slope-corrected), backward Euler with the solver's time step. Returns (n_steps + 1, 3, n_scales)."""
    x, y = drd.grid_axes(points)
    cells = drd.cell_labels(x, y, centres).ravel()
    laplacian = drd.surface_laplacian(points) if slope_correction else \
        drd.thickness_weighted_laplacian(drd.thickness_map(points), x, y)
    pixel_volumes = (drd.thickness_map(points) * drd.control_volume_areas(x, y)).ravel()
    # A dC/dt = -D L C in RD units: L ~ length, A ~ length^3 -> rate D L / A / length^2
    step = sparse_linalg.splu((sparse.diags(pixel_volumes) + rd_time_step * diffusion_rd / length_unit ** 2 * laplacian).tocsc())
    concentrations = np.stack([np.isin(cells, source_set).astype(float) for source_set in sources], axis=1)
    fractions = []
    for index in range(n_steps + 1):
        masses = np.array([np.bincount(cells, weights=pixel_volumes * concentrations[:, tracer], minlength=len(centres))
                           for tracer in range(len(sources))])
        fractions.append(masses / masses.sum(axis=1, keepdims=True))
        if index < n_steps:
            concentrations = step.solve(pixel_volumes[:, None] * concentrations)
    return np.array(fractions)


def scale_model_fractions(conductances, volumes, sources, diffusion_rd, rd_time_step, n_steps, scalar=1.0):
    """Same probe with a per-scale model (conductances, volumes in RD units), backward Euler with the solver's
    time step. Returns (n_steps + 1, 3, n_scales)."""
    laplacian = np.diag(conductances.sum(axis=1)) - conductances
    step = np.linalg.inv(np.diag(volumes) + rd_time_step * diffusion_rd * scalar * laplacian) @ np.diag(volumes)
    states = np.stack([np.isin(np.arange(len(volumes)), source_set).astype(float) for source_set in sources])
    fractions = []
    for index in range(n_steps + 1):
        masses = states * volumes[None]
        fractions.append(masses / masses.sum(axis=1, keepdims=True))
        states = states @ step.T
    return np.array(fractions)
