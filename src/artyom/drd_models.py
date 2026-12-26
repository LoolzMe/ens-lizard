"""
Per-scale ("discrete") reaction-diffusion models compared with the 3D reference of notebook 01.

Two models, one state U_i = (u_i, v_i, w_i) per scale:
  * Model U (published, Manukyan 2017 / Current Biology 2022 Eq. 18): one uniform coupling,
        dU_i/dt = R(U_i) + alpha * D * sum_{j neighbour of i} (U_j - U_i)
  * Model G (ours): couplings computed from the skin geometry,
        dU_i/dt = R(U_i) + kappa * (D / V_i) * sum_j G_ij (U_j - U_i)
    V_i = chromatophore volume of scale i, G_ij = steady diffusive conductance between the centres of scales
    i and j through the thickness-weighted (Fick-Jacobs) 2D skin.

Both are written as  dU/dt = R(U) - D * M U  with  M = V^-1 Laplacian(conductances),  so one integrator serves
both (Model U: conductance 1 between neighbours, V = 1).

Time: growth time t (days) from initTime to finalTime; RD time = gdt * t; couplings scaled by (S_ref / S(t))^2
with logistic growth S(t) (Current Biology 2022, Eqs. 19-21).

Units: lengths of the 3D grid are converted to RD lengths with maxSide / voronoiSide (the hexagon side in RD
units over the same side in grid units), so kappa = 1 is the value implied by the 3D solver's own units.
"""
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

import rd3d_reference as rd

COMPONENTS = ("u", "v", "w")


# =============================================================================================
# 1. Parameters, reactions, growth
# =============================================================================================
def read_control_file(path):
    """Control file of RD-Curvilinear ('keyword value' per line, '#' starts a comment) -> dict.
    Numbers become floats, everything else stays a string."""
    parameters = {}
    with open(path) as file:
        for line in file:
            parts = line.split("#")[0].split()
            if len(parts) >= 2:
                try:
                    parameters[parts[0]] = float(parts[1])
                except ValueError:
                    parameters[parts[0]] = parts[1]
    return parameters


def diffusion_coefficients(parameters):
    """D = (Du, Dv, Dw) as an array of shape (3,)."""
    return np.array([parameters["Du"], parameters["Dv"], parameters["Dw"]])


def reaction_rates(states, parameters):
    """Piecewise-linear reactions (Current Biology 2022, Eq. 13) minus linear decay.
    states: array (3, n_scales) holding u, v, w. Returns an array of the same shape."""
    p = parameters
    u, v, w = states
    production_u = np.clip(p["c1"] * v + p["c2"] * w + p["c3"], 0, p["maxF"])
    production_v = np.clip(p["c4"] * u + p["c5"] * w + p["c6"], 0, p["maxG"])
    production_w = np.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"])
    return np.stack([production_u - p["cu"] * u, production_v - p["cv"] * v, production_w - p["cw"] * w])


def reaction_jacobian(parameters):
    """Jacobian of the reactions in the central (unclipped) region, where they are linear."""
    p = parameters
    return np.array([[-p["cu"], p["c1"], p["c2"]],
                     [p["c4"], -p["cv"], p["c5"]],
                     [p["c7"], p["c8"], -p["cw"]]])


def homogeneous_steady_state(parameters):
    """(u*, v*, w*) with R = 0 in the central region (Current Biology 2022, Eqs. 22-23)."""
    p = parameters
    return np.linalg.solve(reaction_jacobian(p), -np.array([p["c3"], p["c6"], p["c9"]]))


def growth_size(time, parameters):
    """Logistic scale size S(t) = gParam0 / (exp(-gParam1 (t - gParam2)) + 1) (Current Biology 2022, Eq. 19).
    The 3D solver prints S(t) / gParam0 as 'growth' in its log (0.494 at t = 225, 0.9996 at t = 1693)."""
    p = parameters
    return p["gParam0"] / (np.exp(-p["gParam1"] * (np.asarray(time) - p["gParam2"])) + 1.0)


def coupling_growth_factor(time, parameters):
    """(S_ref / S(t))^2 with the last time point as reference geometry (Current Biology 2022, Eq. 21)."""
    return (growth_size(parameters["finalTime"], parameters) / growth_size(time, parameters)) ** 2


def rd_length_per_grid_unit(parameters):
    """RD length of one grid unit: hexagon side in RD units (maxSide) / in grid units (voronoiSide)."""
    return parameters["maxSide"] / parameters["voronoiSide"]


# =============================================================================================
# 2. Scales, initial condition, Model U coupling
# =============================================================================================
def flat_points(x, y):
    """Points array (1, ny, nx, 3) of a flat grid, so that rd.* functions expecting 3D points can be reused."""
    x_grid, y_grid = np.meshgrid(x, y)
    return np.stack([x_grid, y_grid, np.zeros_like(x_grid)], axis=-1)[None]


def cell_labels(x, y, centres):
    """Map (ny, nx): index of the nearest scale centre (Voronoi cell) of every column."""
    x_grid, y_grid = np.meshgrid(x, y)
    return cKDTree(centres).query(np.column_stack([x_grid.ravel(), y_grid.ravel()]))[1].reshape(x_grid.shape)


def initial_states(points, fields, core_labels, n_scales):
    """Per-scale initial (u, v, w), shape (3, n_scales): the same central-region average as for 3D outputs."""
    return rd.scale_states(points, fields, core_labels, n_scales).T


def neighbour_conductances(centres):
    """Model U: conductance 1 between neighbouring scales (centres closer than 1.1 S), 0 otherwise."""
    pairs = np.array(rd.neighbour_pairs(centres))
    n_scales = len(centres)
    adjacency = np.zeros((n_scales, n_scales))
    adjacency[pairs[:, 0], pairs[:, 1]] = adjacency[pairs[:, 1], pairs[:, 0]] = 1.0
    return adjacency


# =============================================================================================
# 3. Geometry-derived conductances (Model G)
# =============================================================================================
def thickness_map(points):
    """Chromatophore thickness h(x, y) = top - bottom, shape (ny, nx)."""
    return points[-1, ..., 2] - points[0, ..., 2]


def grid_axes(points):
    """1D x (columns) and y (rows) coordinates of the regular grid of the 3D input."""
    return points[0, 0, :, 0], points[0, :, 0, 1]


def face_mean(first, second, mean):
    """Thickness on a face between two nodes: 'arithmetic' or 'harmonic' mean of the two node values."""
    if mean == "arithmetic":
        return 0.5 * (first + second)
    if mean == "harmonic":
        return 2.0 * first * second / (first + second)
    raise ValueError(mean)


def thickness_weighted_laplacian(thickness, x, y, mean="arithmetic"):
    """Graph Laplacian (positive semi-definite, sparse) of the 2D pixel grid with face weights
    h_face * face length / node distance: the finite-volume form of -div(h grad) (Fick-Jacobs).
    Works for non-uniform x, y spacings."""
    ny, nx = thickness.shape
    index = np.arange(nx * ny).reshape(ny, nx)
    dx, dy = np.diff(x), np.diff(y)
    # control-volume widths: half spacing on each side of a node
    width_x = np.concatenate([[dx[0] / 2], (dx[:-1] + dx[1:]) / 2, [dx[-1] / 2]])
    width_y = np.concatenate([[dy[0] / 2], (dy[:-1] + dy[1:]) / 2, [dy[-1] / 2]])
    weight_x = face_mean(thickness[:, :-1], thickness[:, 1:], mean) * width_y[:, None] / dx[None, :]
    weight_y = face_mean(thickness[:-1], thickness[1:], mean) * width_x[None, :] / dy[:, None]
    first = np.concatenate([index[:, :-1].ravel(), index[:-1].ravel()])
    second = np.concatenate([index[:, 1:].ravel(), index[1:].ravel()])
    weights = np.concatenate([weight_x.ravel(), weight_y.ravel()])
    adjacency = sparse.coo_matrix((weights, (first, second)), shape=(nx * ny, nx * ny))
    adjacency = (adjacency + adjacency.T).tocsr()
    return sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency


def surface_laplacian(points):
    """Slope-corrected version of thickness_weighted_laplacian (diffusion along the curved layer).

    The layer is a thin shell around its mid-surface z_mid = (top + bottom) / 2 with thickness h_n = h cos(theta)
    measured normal to it (h = vertical thickness, theta = slope angle). Diffusion along the shell is the
    Laplace-Beltrami operator weighted by h_n, discretised with linear finite elements on the triangulated
    mid-surface (cotangent weights: edge (b, c) of a triangle gets h_n cot(angle at a) / 2).
    Each grid quad is split into two right triangles, so on a flat skin the diagonal weights are zero and the
    result is the 5-point thickness_weighted_laplacian (with h taken at triangle centres).
    Volumes are unchanged: h_n x surface area = h x projected area."""
    nz, ny, nx, _ = points.shape
    thickness = thickness_map(points)
    surface = np.stack([points[0, ..., 0], points[0, ..., 1], 0.5 * (points[0, ..., 2] + points[-1, ..., 2])], axis=-1)
    index = np.arange(nx * ny).reshape(ny, nx)
    corner_00, corner_01 = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    corner_10, corner_11 = index[1:, :-1].ravel(), index[1:, 1:].ravel()
    triangles = np.concatenate([np.stack([corner_00, corner_01, corner_10], 1), np.stack([corner_01, corner_11, corner_10], 1)])
    positions = surface.reshape(-1, 3)[triangles]                         # (n_triangles, 3 vertices, 3)
    normal = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    cos_slope = np.abs(normal[:, 2]) / np.linalg.norm(normal, axis=1)
    normal_thickness = thickness.ravel()[triangles].mean(axis=1) * cos_slope
    first, second, weights = [], [], []
    for corner in range(3):                                               # angle at `corner`, opposite edge (b, c)
        b, c = (corner + 1) % 3, (corner + 2) % 3
        edge_b, edge_c = positions[:, b] - positions[:, corner], positions[:, c] - positions[:, corner]
        cotangent = np.sum(edge_b * edge_c, axis=1) / np.linalg.norm(np.cross(edge_b, edge_c), axis=1)
        first.append(triangles[:, b]); second.append(triangles[:, c]); weights.append(0.5 * normal_thickness * cotangent)
    adjacency = sparse.coo_matrix((np.concatenate(weights), (np.concatenate(first), np.concatenate(second))),
                                  shape=(nx * ny, nx * ny))
    adjacency = (adjacency + adjacency.T).tocsr()
    adjacency.setdiag(0); adjacency.eliminate_zeros()
    return sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency


def control_volume_areas(x, y):
    """Area (ny, nx) represented by each node (half cells on the border)."""
    dx, dy = np.diff(x), np.diff(y)
    width_x = np.concatenate([[dx[0] / 2], (dx[:-1] + dx[1:]) / 2, [dx[-1] / 2]])
    width_y = np.concatenate([[dy[0] / 2], (dy[:-1] + dy[1:]) / 2, [dy[-1] / 2]])
    return width_y[:, None] * width_x[None, :]


def conductance_matrix(laplacian, core_labels, n_scales, return_basis=False):
    """Effective conductances between cores (sets of nodes held at one value each).

    Steady diffusion with value 1 on core i and 0 on all other cores; G_ij = net flux into core j.
    Done for all i at once as the Schur complement of the free nodes:
        L_eff = P^T (L_cc - L_cf L_ff^-1 L_fc) P,   P = indicator matrix core node -> scale,
    with L_ff factorised once (splu) and back-substituted for the n_scales right-hand sides.
    This is Kron reduction of the pixel network onto the cores; L_eff is symmetric because L is
    (reciprocity: the flux into j with i at 1 equals the flux into i with j at 1).
    Returns (G with zero diagonal, relative asymmetry before symmetrisation, L_eff row-sum check), and with
    return_basis=True also the harmonic basis functions phi (n_nodes, n_scales): phi_i = 1 on core i, 0 on the
    other cores, the steady solution in between (they sum to 1 everywhere)."""
    labels = core_labels.ravel()
    is_core = labels >= 0
    core_nodes, free_nodes = np.nonzero(is_core)[0], np.nonzero(~is_core)[0]
    indicator = sparse.csr_matrix((np.ones(len(core_nodes)), (np.arange(len(core_nodes)), labels[core_nodes])),
                                  shape=(len(core_nodes), n_scales))
    laplacian = laplacian.tocsr()
    free_free = laplacian[free_nodes][:, free_nodes].tocsc()
    free_core = laplacian[free_nodes][:, core_nodes] @ indicator          # (n_free, n_scales)
    core_core = indicator.T @ laplacian[core_nodes][:, core_nodes] @ indicator
    potentials = sparse_linalg.splu(free_free).solve(free_core.toarray())  # one column per source scale
    effective = core_core.toarray() - free_core.T @ potentials
    asymmetry = np.abs(effective - effective.T).max() / np.abs(effective).max()
    row_sum = np.abs(effective.sum(axis=1)).max() / np.abs(effective).max()
    conductances = -(effective + effective.T) / 2
    np.fill_diagonal(conductances, 0.0)
    if not return_basis:
        return conductances, asymmetry, row_sum
    basis = np.zeros((len(labels), n_scales))
    basis[core_nodes, labels[core_nodes]] = 1.0
    basis[free_nodes] = -potentials                     # L_ff phi_f + L_fc P e_i = 0
    return conductances, asymmetry, row_sum, basis


def skin_coupling(points, centres, core_area_fraction=0.3, mean="arithmetic", refinement=1, volume_rule="real",
                  slope_correction=False):
    """Model G ingredients for one skin, in grid units: (conductances G_ij, volumes V_i, details dict).

    points: 3D grid of the skin (grid_input.vtk). refinement > 1 interpolates the bottom and top surfaces linearly
    on a grid `refinement` times finer (grid-convergence test); cores are recomputed on that grid.
    volume_rule: 'real' = volume of the part of the scale inside the domain;
                 'whole' = mean thickness of that part x area of a whole hexagonal scale, i.e. scales cut by
                 the domain border are treated as whole scales (see notebook 02, Section 3);
                 'harmonic' = integral of h times scale i's harmonic basis function (Galerkin, lumped mass).
    slope_correction: False = flat Fick-Jacobs operator (vertical thickness, projected distances);
                      True = diffusion along the curved layer (surface_laplacian)."""
    x, y = grid_axes(points)
    surfaces = points[[0, -1]]                                   # bottom and top layers, (2, ny, nx, 3)
    if refinement > 1:
        fine_x = np.linspace(x[0], x[-1], refinement * (len(x) - 1) + 1)
        fine_y = np.linspace(y[0], y[-1], refinement * (len(y) - 1) + 1)
        fine_y_grid, fine_x_grid = np.meshgrid(fine_y, fine_x, indexing="ij")
        heights = [RegularGridInterpolator((y, x), surface[..., 2])(np.stack([fine_y_grid, fine_x_grid], axis=-1))
                   for surface in surfaces]
        surfaces = np.stack([np.stack([fine_x_grid, fine_y_grid, height], axis=-1) for height in heights])
        x, y = fine_x, fine_y
    thickness = thickness_map(surfaces)
    core_labels = rd.scale_core_labels(flat_points(x, y), centres, core_area_fraction)
    laplacian = surface_laplacian(surfaces) if slope_correction else thickness_weighted_laplacian(thickness, x, y, mean)
    conductances, asymmetry, row_sum, basis = conductance_matrix(laplacian, core_labels, len(centres), return_basis=True)
    cells = cell_labels(x, y, centres).ravel()
    areas = control_volume_areas(x, y).ravel()
    volumes = np.bincount(cells, weights=thickness.ravel() * areas, minlength=len(centres))
    if volume_rule == "harmonic":
        # Galerkin capacity with the harmonic basis (row sums of the consistent mass matrix): V_i = sum_p h_p A_p phi_i(p)
        volumes = basis.T @ (thickness.ravel() * areas)
    elif volume_rule == "whole":
        cell_areas = np.bincount(cells, weights=areas, minlength=len(centres))
        volumes = volumes / cell_areas * (np.sqrt(3) / 2 * rd.SCALE_SPACING ** 2)    # hexagon area
    details = {"asymmetry": asymmetry, "row_sum": row_sum, "thickness": thickness, "x": x, "y": y,
               "core_labels": core_labels}
    return conductances, volumes, details


def to_rd_units(conductances, volumes, parameters):
    """Grid units -> RD units: G has units of length (thickness x width / length), V of length^3."""
    length = rd_length_per_grid_unit(parameters)
    return conductances * length, volumes * length ** 3


def neighbour_share(conductances, centres):
    """Fraction of the total conductance carried by pairs that are not nearest neighbours."""
    is_neighbour = neighbour_conductances(centres) > 0
    return conductances[~is_neighbour].sum() / conductances.sum()


# =============================================================================================
# 4. Coupling operator and time integration
# =============================================================================================
def coupling_operator(conductances, volumes):
    """M = V^-1 (diag(sum_j G_ij) - G)  (sparse). The model reads dU/dt = R(U) - D s(t) M U."""
    laplacian = sparse.diags(conductances.sum(axis=1)) - sparse.csr_matrix(conductances)
    return (sparse.diags(1.0 / volumes) @ laplacian).tocsr()


def coupling_spectrum(conductances, volumes):
    """Eigenvalues lambda_m >= 0 and eigenvectors of M, via the symmetric V^-1/2 L V^-1/2.
    Returns (eigenvalues, vectors_left, vectors_right) with M = vectors_right diag(lambda) vectors_left."""
    laplacian = np.diag(conductances.sum(axis=1)) - conductances
    root = np.sqrt(volumes)
    eigenvalues, orthogonal = np.linalg.eigh(laplacian / np.outer(root, root))
    return np.clip(eigenvalues, 0, None), orthogonal.T * root[None, :], orthogonal / root[:, None]


def integrate(initial_states, conductances, volumes, parameters, dt=1.0, scheme="euler", save_times=None,
              with_reactions=True, with_growth=True):
    """Integrate dU/dt = gdt * [R(U) - s(t) D M U] in growth time t from initTime to finalTime.

    initial_states: (3, n_scales). conductances already multiplied by the fitted scalar (alpha or kappa).
    dt: growth-time step in days. scheme: 'euler' (forward Euler), 'rk4', or 'imex' (coupling implicit,
    reactions explicit; the implicit solve uses the eigen-decomposition of M computed once, which is exact
    for every value of dt * s(t)). save_times: growth times at which to store the state (nearest step).
    Returns (final_states, {time: states})."""
    rate_factor = parameters["gdt"]
    diffusion = diffusion_coefficients(parameters)[:, None]
    operator = coupling_operator(conductances, volumes)
    start, end = parameters["initTime"], parameters["finalTime"]
    n_steps = int(round((end - start) / dt))
    dt = (end - start) / n_steps
    growth = (lambda time: coupling_growth_factor(time, parameters)) if with_growth else (lambda time: 1.0)
    reactions = (lambda states: reaction_rates(states, parameters)) if with_reactions else (lambda states: 0.0)

    def right_hand_side(states, time):
        return rate_factor * (reactions(states) - growth(time) * diffusion * (operator @ states.T).T)

    if scheme == "imex":
        eigenvalues, vectors_left, vectors_right = coupling_spectrum(conductances, volumes)
    save_steps = {} if save_times is None else {int(round((time - start) / dt)): time for time in save_times}
    states = np.array(initial_states, dtype=float)
    snapshots = {save_steps[0]: states.copy()} if 0 in save_steps else {}
    for step in range(n_steps):
        time = start + step * dt
        if scheme == "euler":
            states = states + dt * right_hand_side(states, time)
        elif scheme == "rk4":
            k1 = right_hand_side(states, time)
            k2 = right_hand_side(states + dt / 2 * k1, time + dt / 2)
            k3 = right_hand_side(states + dt / 2 * k2, time + dt / 2)
            k4 = right_hand_side(states + dt * k3, time + dt)
            states = states + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        elif scheme == "imex":
            explicit = states + dt * rate_factor * reactions(states)
            # backward Euler for the coupling: r_new = (I + a M)^-1 r = r - R diag(a lambda / (1 + a lambda)) L r
            # for each row r (M = R diag(lambda) L). Written as r minus a correction so that the lambda = 0 mode
            # (total mass) is untouched exactly and round-off does not accumulate in it.
            decay = dt * rate_factor * growth(time + dt) * diffusion * eigenvalues[None, :]
            states = explicit - ((explicit @ vectors_left.T) * (decay / (1.0 + decay))) @ vectors_right.T
        else:
            raise ValueError(scheme)
        if step + 1 in save_steps:
            snapshots[save_steps[step + 1]] = states.copy()
    return states, snapshots


def forward_euler_limit(conductances, volumes, parameters):
    """Largest stable forward-Euler step (growth days) for the linearised system
    dU/dt = gdt [J U - s D M U] at the largest growth factor s (t = initTime).
    For every coupling eigenvalue lambda_m the 3x3 block gdt (J - s lambda_m D) has eigenvalues mu;
    Euler is stable for a decaying mode when |1 + dt mu| <= 1, i.e. dt <= -2 Re(mu) / |mu|^2.
    Growing (Turing) modes are excluded: they grow for every dt. Returns (dt_max, largest |mu|)."""
    jacobian = reaction_jacobian(parameters)
    diffusion = np.diag(diffusion_coefficients(parameters))
    growth = coupling_growth_factor(parameters["initTime"], parameters)
    eigenvalues = coupling_spectrum(conductances, volumes)[0]
    mu = np.concatenate([np.linalg.eigvals(parameters["gdt"] * (jacobian - growth * value * diffusion))
                         for value in eigenvalues])
    decaying = mu[mu.real < 0]
    return np.min(-2 * decaying.real / np.abs(decaying) ** 2), np.abs(mu).max()


def turing_growth_rates(eigenvalues, parameters, growth_factor=1.0):
    """Largest real part of the eigenvalues of gdt (J - s lambda_m D) for each coupling eigenvalue lambda_m."""
    jacobian = reaction_jacobian(parameters)
    diffusion = np.diag(diffusion_coefficients(parameters))
    return np.array([np.linalg.eigvals(parameters["gdt"] * (jacobian - growth_factor * value * diffusion)).real.max()
                     for value in eigenvalues])


# =============================================================================================
# 5. Fitting and evaluation
# =============================================================================================
def final_scale_states(initial, conductances, volumes, parameters, scalar, dt=1.0, scheme="euler"):
    """Final per-scale states (n_scales, 3) of a model with its single scalar applied to the conductances."""
    final, _ = integrate(initial, scalar * conductances, volumes, parameters, dt, scheme)
    return final.T


def fit_scalar(initial, conductances, volumes, parameters, reference_states, scan, dt=1.0, scheme="euler"):
    """Fit alpha / kappa on one reference run: scan a log grid, then refine around the best value
    (bounded Brent search in log space). Returns (best scalar, scan errors, scan mismatches)."""
    from scipy.optimize import minimize_scalar

    def error(log_scalar):
        states = final_scale_states(initial, conductances, volumes, parameters, np.exp(log_scalar), dt, scheme)
        return rd.scale_by_scale_error(states, reference_states)

    scan_results = np.array([error(np.log(value)) for value in scan])
    best = int(np.argmin(scan_results[:, 0]))
    low, high = np.log(scan[max(best - 1, 0)]), np.log(scan[min(best + 1, len(scan) - 1)])
    refined = minimize_scalar(lambda value: error(value)[0], bounds=(low, high), method="bounded",
                              options={"xatol": 1e-3})
    best_scalar = np.exp(refined.x) if refined.fun <= scan_results[best, 0] else scan[best]
    return best_scalar, scan_results[:, 0], scan_results[:, 1]


def flip_overlap(flipped_reference, flipped_model):
    """Recall, precision and their chance levels for two boolean 'flipped' vectors over the same scales.
    Chance = expected overlap when the model flips the same number of scales chosen at random."""
    n_scales = len(flipped_reference)
    overlap = np.sum(flipped_reference & flipped_model)
    n_reference, n_model = flipped_reference.sum(), flipped_model.sum()
    recall = overlap / n_reference if n_reference else np.nan
    precision = overlap / n_model if n_model else np.nan
    return {"overlap": int(overlap), "n_flipped_3d": int(n_reference), "n_flipped_model": int(n_model),
            "recall": recall, "precision": precision,
            "chance_recall": n_model / n_scales, "chance_precision": n_reference / n_scales}


def evaluate_on_skins(reference_a, references_3d, model_u_a, model_g_a, models_g):
    """Scores of both models on held-out skins.

    reference_a: 3D states on Run A (n_scales, 3); references_3d: list of 3D states, one per skin;
    model_u_a: Model U on Run A (Model U ignores geometry, so this is its prediction on every skin);
    model_g_a: Model G on the Run A geometry; models_g: list of Model G states, one per skin.
    'Flips' are scales whose colour differs from the same model (or the 3D solver) on Run A geometry."""
    green_3d_a, green_u_a, green_g_a = rd.is_green(reference_a), rd.is_green(model_u_a), rd.is_green(model_g_a)
    rows = []
    for reference, model_g in zip(references_3d, models_g):
        error_u, mismatch_u = rd.scale_by_scale_error(model_u_a, reference)
        error_g, mismatch_g = rd.scale_by_scale_error(model_g, reference)
        flipped_3d = rd.is_green(reference) != green_3d_a
        flipped_g = rd.is_green(model_g) != green_g_a
        flipped_u = green_u_a != green_u_a                      # all False: Model U ignores geometry
        rows.append({"error_u": error_u, "mismatch_u": mismatch_u, "error_g": error_g, "mismatch_g": mismatch_g,
                     "flipped_3d": flipped_3d, "flipped_g": flipped_g, "flipped_u": flipped_u,
                     **{f"g_{key}": value for key, value in flip_overlap(flipped_3d, flipped_g).items()}})
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def pattern_fields(points, states, centres):
    """Fields (nz, ny, nx) u, v, w filled with each scale's state, so that rd.plot_pattern can draw a model."""
    labels = cell_labels(*grid_axes(points), centres)
    nz = points.shape[0]
    return {name: np.repeat(states[labels, component][None], nz, axis=0) for component, name in enumerate(COMPONENTS)}
