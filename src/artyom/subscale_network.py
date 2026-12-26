"""
Sub-scale network: from the geometry of a skin to a small, accurate model (notebooks 04 and 05).

Input: a thin-layer operator on pixels (stiffness K, volumes M; thin_layer_theory.py). The network keeps n << n_pixels nodes
on a regular hexagonal lattice and represents every field by linear interpolation between them, c(x) = P a. Projecting the
reaction-diffusion equations on the same functions (Galerkin) gives, without any fitted number,

        M_n da/dt = -q s(t) d  K_n a  +  q [ P^T M  production(P a)  -  decay M_n a ]
        K_n = P^T K P      M_n = P^T M P

The geometry is integrated pixel by pixel, and the reaction is averaged INSIDE the cells (evaluated at the quadrature points
P a, not at the nodes), which is the term a one-value-per-scale model gets wrong.

Variants kept for notebook 04:  reaction='nodes' (reaction evaluated at the nodes, lumped mass), and clamped_network(), the
conductance recipe of notebooks 02 and 03 (one value per scale if the nodes are the scale centres).
"""
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.spatial import Delaunay, cKDTree

import drd_models as drd
import fast_rd


# =============================================================================================
# Nodes and interpolation
# =============================================================================================
def pixel_positions(x, y):
    x_grid, y_grid = np.meshgrid(x, y)
    return np.column_stack([x_grid.ravel(), y_grid.ravel()])


def lattice_nodes(x, y, origin, spacing, margin=None):
    """Hexagonal lattice of nodes with the given spacing covering the box of the pixels plus a margin (default: one spacing)."""
    margin = spacing if margin is None else margin
    low, high = np.array([x[0], y[0]]) - margin, np.array([x[-1], y[-1]]) + margin
    row_height = spacing * np.sqrt(3) / 2
    rows = np.arange(np.floor((low[1] - origin[1]) / row_height), np.ceil((high[1] - origin[1]) / row_height) + 1)
    columns = np.arange(np.floor((low[0] - origin[0]) / spacing) - 1, np.ceil((high[0] - origin[0]) / spacing) + 1)
    grid_columns, grid_rows = np.meshgrid(columns, rows)
    nodes = np.column_stack([(origin[0] + spacing * (grid_columns + 0.5 * np.mod(grid_rows, 2))).ravel(), (origin[1] + row_height * grid_rows).ravel()])
    tolerance = 1e-6 * spacing
    return nodes[((nodes >= low - tolerance) & (nodes <= high + tolerance)).all(axis=1)]


def interpolation(nodes, positions):
    """P1 interpolation matrix (positions, nodes) on the Delaunay triangulation; points outside it use the nearest triangle
    with clamped weights."""
    triangulation = Delaunay(nodes)
    simplex = triangulation.find_simplex(positions, tol=1e-9)
    outside = simplex < 0
    if outside.any():
        centroids = nodes[triangulation.simplices].mean(axis=1)
        simplex[outside] = cKDTree(centroids).query(positions[outside])[1]
    transform = triangulation.transform[simplex]
    partial = np.einsum("nij,nj->ni", transform[:, :2], positions - transform[:, 2])
    weights = np.clip(np.column_stack([partial, 1 - partial.sum(axis=1)]), 0, None)
    weights /= weights.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(len(positions)), 3)
    return sparse.csr_matrix((weights.ravel(), (rows, triangulation.simplices[simplex].ravel())), shape=(len(positions), len(nodes)))


def without_weak_nodes(matrix, volumes, share=0.03):
    """Removes nodes that carry less than `share` of the median node volume (they barely touch the domain) and renormalises."""
    node_volume = matrix.T @ volumes
    keep = node_volume > share * np.median(node_volume[node_volume > 0])
    reduced = matrix[:, keep].tocsr()
    total = np.asarray(reduced.sum(axis=1)).ravel()
    lost = total < 1e-9
    if lost.any():
        raise ValueError("a pixel lost all its nodes; use a smaller share")
    return (sparse.diags(1 / total) @ reduced).tocsr(), keep


# =============================================================================================
# Network
# =============================================================================================
class Network:
    """Reduced model of one skin. Arrays follow the order (species, nodes) or (species, scales)."""

    def __init__(self, stiffness, mass, quadrature, quadrature_volumes, to_scales, start_matrix, nodes, reaction):
        self.stiffness, self.mass = sparse.csr_matrix(stiffness), sparse.csr_matrix(mass)
        self.quadrature, self.quadrature_volumes = quadrature, quadrature_volumes
        self.to_scales, self.start_matrix, self.nodes, self.reaction = to_scales, start_matrix, nodes, reaction
        self.n = self.stiffness.shape[0]

    def start(self, scale_values):
        """Nodal values of a field that is constant on every scale: L2 projection (full Galerkin) or local average (nodal)."""
        right = np.stack([self.start_matrix @ scale_values[k] for k in range(3)])
        if self.reaction == "nodes":
            return right
        factor = sparse_linalg.splu(self.mass.tocsc())
        return np.stack([factor.solve(value) for value in right])

    def simulate(self, scale_values, p, sigma=fast_rd.SIGMA_FLAT, dt=1.0, level_width=0.03, tolerance=1e-7, save_times=()):
        """CPU run with the reference solver's time splitting. sigma: number or (u, v, w) factors of the diffusion constants.
        Every linear system is solved by CG, preconditioned with a sparse LU computed at a neighbouring growth factor.
        Returns (3, scales) averages, nodal fields (3, n), {time: nodal fields}."""
        n_steps, dt, start = fast_rd.time_grid(p, dt)
        q = p["gdt"]
        decay = np.array([p["cu"], p["cv"], p["cw"]])
        diffusion = drd.diffusion_coefficients(p) * np.broadcast_to(sigma, (3,)) / drd.rd_length_per_grid_unit(p) ** 2
        maxima = np.array([p["maxF"], p["maxG"], p["maxH"]])[:, None]
        mass, stiffness = self.mass, self.stiffness
        full = self.reaction == "cells"
        back = (self.quadrature.T @ sparse.diags(self.quadrature_volumes)).tocsr() if full else sparse.diags(mass.diagonal())
        c = self.start(scale_values)
        previous, factors, saved = c.copy(), {}, {}
        save_steps = {int(round((t - start) / dt)): t for t in save_times}
        for step in range(n_steps):
            growth = float(drd.coupling_growth_factor(start + (step + 1) * dt, p))
            u, v, w = (self.quadrature @ c.T).T if full else c
            produced = np.stack([p["c1"] * v + p["c2"] * w + p["c3"], p["c4"] * u + p["c5"] * w + p["c6"], p["c7"] * u + p["c8"] * v + p["c9"]])
            source = (back @ np.clip(produced, 0, maxima).T).T
            old = (mass @ c.T).T
            new = np.empty_like(c)
            for k in range(3):
                damping = 1 + dt * q * decay[k]
                a = dt * q * growth * diffusion[k] / damping
                level = int(round(np.log(a) / level_width))
                if level not in factors:
                    if len(factors) > 8:
                        factors.clear()
                    factors[level] = sparse_linalg.splu((mass + np.exp(level * level_width) * stiffness).tocsc(), permc_spec="MMD_AT_PLUS_A",
                                                        diag_pivot_thresh=0.0, options={"SymmetricMode": True})
                new[k] = conjugate_gradients(lambda z: mass @ z + a * (stiffness @ z), factors[level].solve,
                                             (old[k] + dt * q * source[k]) / damping, 2 * c[k] - previous[k], tolerance)
            previous, c = c, new
            if step + 1 in save_steps:
                saved[save_steps[step + 1]] = c.copy()
        return np.stack([self.to_scales @ c[k] for k in range(3)]), c, saved

    def simulate_batch(self, scale_values, p, sigmas, dt=1.0, tolerance=1e-6):
        """GPU run of many diffusion settings at once: sigmas (batch, 3), factors of (Du, Dv, Dw). scale_values (3, scales) or
        (batch, 3, scales). CG with a Jacobi preconditioner. Returns (batch, 3, scales)."""
        import cupy as cp
        import cupyx.scipy.sparse as gpu_sparse
        sigmas = np.asarray(sigmas, float)
        batch = len(sigmas)
        starts = np.broadcast_to(np.asarray(scale_values, float), (batch, 3, self.to_scales.shape[0]))
        identical = all(np.array_equal(starts[0], s) for s in starts)
        first = [self.start(starts[0])] * batch if identical else [self.start(s) for s in starts]
        c = [cp.asarray(np.stack([f[k] for f in first], axis=1)) for k in range(3)]                  # (n, batch) per species
        mass, stiffness = gpu_sparse.csr_matrix(self.mass), gpu_sparse.csr_matrix(self.stiffness)
        forward = gpu_sparse.csr_matrix(self.quadrature)
        back = gpu_sparse.csr_matrix((self.quadrature.T @ sparse.diags(self.quadrature_volumes)).tocsr())
        mass_diagonal, stiffness_diagonal = cp.asarray(self.mass.diagonal())[:, None], cp.asarray(self.stiffness.diagonal())[:, None]
        n_steps, dt, start = fast_rd.time_grid(p, dt)
        q, decay = p["gdt"], np.array([p["cu"], p["cv"], p["cw"]])
        diffusion = drd.diffusion_coefficients(p)[None] * sigmas / drd.rd_length_per_grid_unit(p) ** 2      # (batch, 3)
        previous = [x.copy() for x in c]
        for step in range(n_steps):
            growth = float(drd.coupling_growth_factor(start + (step + 1) * dt, p))
            u, v, w = (forward @ x for x in c)
            produced = (cp.clip(p["c1"] * v + p["c2"] * w + p["c3"], 0, p["maxF"]), cp.clip(p["c4"] * u + p["c5"] * w + p["c6"], 0, p["maxG"]),
                        cp.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"]))
            del u, v, w
            new = []
            for k in range(3):
                damping = 1 + dt * q * decay[k]
                a = cp.asarray(dt * q * growth * diffusion[:, k] / damping)[None]
                right = (mass @ c[k] + dt * q * (back @ produced[k])) / damping
                new.append(batched_cg(cp, mass, stiffness, a, right, 2 * c[k] - previous[k], mass_diagonal + a * stiffness_diagonal, tolerance))
            previous, c = c, new
        read = gpu_sparse.csr_matrix(self.to_scales)
        return np.stack([cp.asnumpy(read @ x).T for x in c], axis=1)


def conjugate_gradients(apply, precondition, right, x, tolerance, limit=200):
    residual = right - apply(x)
    z = precondition(residual)
    direction, rho = z.copy(), residual @ z
    threshold = tolerance ** 2 * (right @ precondition(right))
    for _ in range(limit):
        if rho <= threshold:
            break
        image = apply(direction)
        step = rho / (direction @ image)
        x = x + step * direction
        residual = residual - step * image
        z = precondition(residual)
        rho_new = residual @ z
        direction = z + rho_new / rho * direction
        rho = rho_new
    return x


def batched_cg(cp, mass, stiffness, a, right, x, diagonal, tolerance, limit=2000):
    apply = lambda z: mass @ z + a * (stiffness @ z)
    residual = right - apply(x)
    z = residual / diagonal
    direction, rho = z.copy(), (residual * z).sum(0)
    threshold = tolerance ** 2 * (right * right / diagonal).sum(0)
    for iteration in range(limit):
        if iteration % 4 == 0 and bool((rho <= threshold).all()):
            break
        image = apply(direction)
        step = rho / cp.maximum((direction * image).sum(0), 1e-300)
        x = x + step * direction
        residual -= step * image
        z = residual / diagonal
        rho_new = (residual * z).sum(0)
        direction = z + (rho_new / cp.maximum(rho, 1e-300)) * direction
        rho = rho_new
    return x


def scale_averages(matrix, volumes, scale_of_pixel, n_scales):
    """(scales, nodes): volume average over every scale of the field P a (pixels with scale -1 are ignored)."""
    valid = np.nonzero(scale_of_pixel >= 0)[0]
    indicator = sparse.csr_matrix((volumes[valid], (scale_of_pixel[valid], valid)), shape=(n_scales, len(volumes)))
    total = np.asarray(indicator.sum(axis=1)).ravel()
    return sparse.diags(1 / np.maximum(total, 1e-300)) @ (indicator @ matrix)


def quadrature_blocks(shape, volumes, positions, active, block):
    """Merges block x block pixels into one quadrature point (volume-weighted position). Returns positions and volumes."""
    ny, nx = shape
    rows, columns = np.divmod(np.arange(ny * nx), nx)
    code = (rows // block) * (nx // block + 1) + columns // block
    code, volume, position = code[active], volumes[active], positions[active]
    unique, index = np.unique(code, return_inverse=True)
    total = np.bincount(index, weights=volume)
    return np.column_stack([np.bincount(index, weights=volume * position[:, axis]) for axis in (0, 1)]) / total[:, None], total


def galerkin_network(stiffness, volumes, x, y, scale_of_pixel, n_scales, node_spacing, reaction="cells", block=1, origin=None):
    """Network with one node per node_spacing (grid units). scale_of_pixel: -1 outside the skin. block: reaction evaluated on
    block x block pixels (1 = every pixel); the geometry itself is always integrated on single pixels."""
    positions = pixel_positions(x, y)
    active = np.nonzero(volumes > 0)[0]
    origin = np.array([x.mean(), y.mean()]) if origin is None else np.asarray(origin)
    nodes = lattice_nodes(x, y, origin, node_spacing)
    raw = interpolation(nodes, positions[active])
    matrix, keep = without_weak_nodes(raw, volumes[active])
    nodes = nodes[keep]
    reduced = (matrix.T @ stiffness[active][:, active] @ matrix).tocsr()
    reduced = (reduced + reduced.T) / 2
    consistent = (matrix.T @ sparse.diags(volumes[active]) @ matrix).tocsr()
    to_scales = scale_averages(matrix, volumes[active], scale_of_pixel[active], n_scales)
    pixels_to_scale = sparse.csr_matrix((volumes[active], (np.arange(len(active)), np.maximum(scale_of_pixel[active], 0))), shape=(len(active), n_scales))
    start_matrix = (matrix.T @ pixels_to_scale).tocsr()
    if reaction == "nodes":
        lumped = np.asarray(consistent.sum(axis=1)).ravel()
        return Network(reduced, sparse.diags(lumped), None, None, to_scales, sparse.diags(1 / lumped) @ start_matrix, nodes, "nodes")
    if block == 1:
        quadrature, quadrature_volumes = matrix, volumes[active]
    else:
        points, quadrature_volumes = quadrature_blocks((len(y), len(x)), volumes, positions, active, block)
        quadrature = interpolation(nodes, points)
    return Network(reduced, consistent, quadrature, quadrature_volumes, to_scales, start_matrix, nodes, "cells")


def clamped_network(stiffness, volumes, x, y, scale_of_pixel, n_scales, nodes, cell_spacing, core_fraction=0.3, keep=1e-5):
    """Recipe of notebooks 02-03 on any node set: one value per node cell, effective conductances between clamped cores (discs
    covering core_fraction of a hexagonal cell). With nodes = scale centres this is the one-value-per-scale model."""
    positions = pixel_positions(x, y)
    n = len(nodes)
    distance, owner = cKDTree(nodes).query(positions)
    radius = cell_spacing * np.sqrt(core_fraction * (np.sqrt(3) / 2) / np.pi)
    labels = np.where(distance < radius, owner, -1)
    nearest = cKDTree(positions).query(nodes)[1]
    missing = np.setdiff1d(np.arange(n), labels[labels >= 0])
    labels[nearest[missing]] = missing
    core, free = np.nonzero(labels >= 0)[0], np.nonzero(labels < 0)[0]
    indicator = sparse.csr_matrix((np.ones(len(core)), (np.arange(len(core)), labels[core])), shape=(len(core), n))
    stiffness = stiffness.tocsr()
    free_core = (stiffness[free][:, core] @ indicator).tocsc()
    factor = sparse_linalg.splu(stiffness[free][:, free].tocsc())
    effective = np.asarray((indicator.T @ stiffness[core][:, core] @ indicator).todense())
    for start in range(0, n, 512):
        block = slice(start, min(start + 512, n))
        effective[:, block] -= free_core.T @ factor.solve(free_core[:, block].toarray())
    conductances = -(effective + effective.T) / 2
    np.fill_diagonal(conductances, 0.0)
    conductances[np.abs(conductances) < keep * np.abs(conductances).max()] = 0.0
    laplacian = sparse.csr_matrix(np.diag(conductances.sum(axis=1)) - conductances)
    ownership = sparse.csr_matrix((np.ones(len(positions)), (np.arange(len(positions)), owner)), shape=(len(positions), n))
    lumped = ownership.T @ volumes
    to_scales = scale_averages(ownership, volumes, scale_of_pixel, n_scales)
    pixels_to_scale = sparse.csr_matrix((volumes, (np.arange(len(positions)), scale_of_pixel)), shape=(len(positions), n_scales))
    return Network(laplacian, sparse.diags(lumped), None, None, to_scales, sparse.diags(1 / lumped) @ (ownership.T @ pixels_to_scale).tocsr(), nodes, "nodes")
