"""
How many values per scale are needed? Two bounds from standard theory (notebook 04, section 7). CPU only.

Lower bound (instability count). Around the uniform steady state a pattern along a diffusion eigenmode with eigenvalue lambda grows at the
rate sigma(lambda) = largest real part of eig(J - s D lambda). The number of modes with sigma > 0 is the number of independent directions in
which the skin can leave the uniform state. A model with fewer unknowns cannot follow them all.

Upper bound (determining averages, Foias-Temam / Jones-Titi argument). Let c, c' be two solutions with the same average on every cell.
For their difference d, with gamma_k in [0, 1] the slope of the clipped production and B its coefficient matrix,
    1/2 d/dt sum_k w_k |d_k|^2 <= q sum over space of  d^T W (diag(gamma) B - C - s mu_1 D) d ,
because a function with zero average on a cell satisfies  integral h T grad d . grad d >= mu_1 integral h d^2  (Poincare; mu_1 = first
non-zero no-flux eigenvalue of the cell). If the matrix is negative definite for all 8 corners of gamma, the two solutions merge: the cell
averages determine everything. This holds when s mu_1 exceeds a threshold that depends on the kinetics only.
"""
import itertools

import numpy as np
import scipy.linalg as dense_linalg
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.optimize import minimize
from scipy.spatial import cKDTree

import drd_models as drd
import fast_rd


def diffusion(p, sigma=fast_rd.SIGMA_FLAT):
    """Diffusion constants in RD units."""
    return drd.diffusion_coefficients(p) * sigma


def growth_rates(eigenvalues, p, growth, sigma=fast_rd.SIGMA_FLAT):
    """Growth rate per day of every diffusion mode (eigenvalues in RD units^-2) at growth factor s."""
    jacobian, d = drd.reaction_jacobian(p), diffusion(p, sigma)
    matrices = jacobian[None] - growth * np.asarray(eigenvalues)[:, None, None] * np.diag(d)[None]
    return p["gdt"] * np.linalg.eigvals(matrices).real.max(axis=1)


def skin_eigenvalues(stiffness, volumes, p, count=700):
    """Smallest diffusion eigenvalues of the resolved skin, RD units^-2."""
    values = sparse_linalg.eigsh(stiffness.tocsc(), k=count, M=sparse.diags(volumes).tocsc(), sigma=-1e-7, which="LM", return_eigenvectors=False)
    return np.sort(values) / drd.rd_length_per_grid_unit(p) ** 2


def network_eigenvalues(stiffness, mass, p):
    """All diffusion eigenvalues of a reduced model."""
    dense = lambda m: np.asarray(m.todense()) if sparse.issparse(m) else np.asarray(m)
    return np.sort(dense_linalg.eigh(dense(stiffness), dense(mass), eigvals_only=True)) / drd.rd_length_per_grid_unit(p) ** 2


def determining_threshold(p, sigma=fast_rd.SIGMA_FLAT):
    """Smallest value of s * mu_1 (RD units^-2) for which cell averages determine the solution, optimised over the weights."""
    coefficients = np.array([[0, p["c1"], p["c2"]], [p["c4"], 0, p["c5"]], [p["c7"], p["c8"], 0]])
    decay, d = np.diag([p["cu"], p["cv"], p["cw"]]), np.diag(diffusion(p, sigma))
    corners = [np.diag(gamma) @ coefficients - decay for gamma in itertools.product((0, 1), repeat=3)]

    def worst(log_weights, mu):
        root = np.exp(np.r_[0.0, log_weights] / 2)
        scaled = [root[:, None] * (matrix - mu * d) / root[None] for matrix in corners]
        return max(np.linalg.eigvalsh((m + m.T) / 2).max() for m in scaled)

    def margin(mu):
        starts = ((0.0, 0.0), (0.0, -2.0), (0.2, -4.0))
        return min(minimize(worst, start, args=(mu,), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9}).fun for start in starts)
    low, high = 0.01, 3.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if margin(middle) < 0 else (middle, high)
    return high


def cell_eigenvalues(stiffness, volumes, owner, cells, p):
    """First non-zero no-flux eigenvalue mu_1 of isolated cells (RD units^-2)."""
    stiffness = stiffness.tocsr()
    result = []
    for cell in cells:
        nodes = np.nonzero(owner == cell)[0]
        block = -stiffness[nodes][:, nodes].toarray()
        np.fill_diagonal(block, 0.0)
        laplacian = np.diag(block.sum(axis=1)) - block
        result.append(dense_linalg.eigh(laplacian, np.diag(volumes[nodes]), eigvals_only=True, subset_by_index=[1, 1])[0])
    return np.array(result) / drd.rd_length_per_grid_unit(p) ** 2


def sub_cells(x, y, origin, spacing, count, rng):
    """Hexagonal cells of the given spacing on the pixel grid: owner of every pixel and `count` random complete cells."""
    import subscale_network as sn
    positions = sn.pixel_positions(x, y)
    nodes = sn.lattice_nodes(x, y, origin, spacing)
    owner = cKDTree(nodes).query(positions)[1]
    size = np.bincount(owner, minlength=len(nodes))
    whole = np.nonzero(size > 0.95 * np.median(size[size > 0]))[0]
    inside = whole[((nodes[whole] > [x[0] + spacing, y[0] + spacing]) & (nodes[whole] < [x[-1] - spacing, y[-1] - spacing])).all(axis=1)]
    return owner, rng.permutation(inside)[:count]
