"""
From a 3D layer to a 2D equation: the diffusion tensor of a thin layer between two arbitrary surfaces (notebook 05).

Layer b(x, y) < z < t(x, y), thickness h = t - b, mid-surface m = (t + b) / 2, no flux through both surfaces.
C = average of c over the thickness. Exact balance (Leibniz rule and the no-flux conditions):

        d(h C)/dt = D div( integral of grad c dz ) + h <R(c)>

Expanding c in the slope of the surfaces gives  integral of grad c dz = h T grad C  with

        T = 1 - grad m grad m^T - (1/12) grad h grad h^T + O(slope^4)                                (second_order)

Reactions do not change T at this order (derivation in notebook 05). Versions offered by layer_tensor():

  fick_jacobs        T = 1
  bradley_diagonal   Fofonjka & Milinkovitch 2021, Eqs. 16-17: diagonal, one 1D Bradley factor per coordinate axis
  second_order       the expansion above
  resummed           (1 + grad m grad m^T + grad h grad h^T / 12)^-1 : same order, positive for every slope
  wedge              exact when both surfaces are planes, for every slope and orientation
"""
import numpy as np
import scipy.sparse as sparse

KINDS = ("fick_jacobs", "bradley_diagonal", "second_order", "resummed", "wedge")


def outer(a, b):
    return a[:, :, None] * b[:, None, :]


def wedge_tensor(grad_top, grad_bottom):
    """Exact tensor between two planes. With n the direction of grad h and e horizontal and perpendicular to n, both planes have the
    same slope mu along e; alpha, beta are their slopes along n. Obtained from the two exact steady fields of a wedge:
    the coordinate along its edge, and the logarithm of the distance to its edge."""
    difference = grad_top - grad_bottom
    size = np.linalg.norm(difference, axis=1)
    mean = 0.5 * (grad_top + grad_bottom)
    fallback = mean / np.maximum(np.linalg.norm(mean, axis=1), 1e-300)[:, None]            # parallel walls: any n works, take grad m
    small = size < 1e-7
    n = np.where(small[:, None], fallback, difference / np.maximum(size, 1e-300)[:, None])
    n[np.linalg.norm(n, axis=1) < 0.5] = (1.0, 0.0)
    e = np.column_stack([-n[:, 1], n[:, 0]])
    alpha, beta, mu = (np.einsum("ij,ij->i", grad_top, n), np.einsum("ij,ij->i", grad_bottom, n), np.einsum("ij,ij->i", mean, e))
    root = np.sqrt(1 + mu ** 2)
    gap = np.where(small, 1.0, alpha - beta)
    middle = 0.5 * (alpha + beta)
    theta = np.where(small, 1 / (1 + middle ** 2 / root ** 2), root * (np.arctan(alpha / root) - np.arctan(beta / root)) / gap)
    logarithm = np.where(small, 2 * middle / (root ** 2 + middle ** 2), np.log((root ** 2 + alpha ** 2) / (root ** 2 + beta ** 2)) / gap)
    nn, en = theta, -0.5 * mu * logarithm
    ne = -mu * middle * nn / root ** 2
    ee = (1 - mu * middle * en) / root ** 2
    cross = 0.5 * (en + ne)                                                                  # symmetric part
    return nn[:, None, None] * outer(n, n) + ee[:, None, None] * outer(e, e) + cross[:, None, None] * (outer(n, e) + outer(e, n))


def layer_tensor(grad_top, grad_bottom, kind="wedge"):
    """(n, 2, 2) tensors for (n, 2) surface gradients."""
    n = len(grad_top)
    identity = np.broadcast_to(np.eye(2), (n, 2, 2))
    m, h = 0.5 * (grad_top + grad_bottom), grad_top - grad_bottom
    if kind == "fick_jacobs":
        return identity.copy()
    if kind == "bradley_diagonal":
        result = np.zeros((n, 2, 2))
        for axis in (0, 1):
            result[:, axis, axis] = 1 / (1 + m[:, axis] ** 2 + h[:, axis] ** 2 / 12)
        return result
    correction = outer(m, m) + outer(h, h) / 12
    if kind == "second_order":
        return identity - correction
    if kind == "resummed":
        return np.linalg.inv(identity + correction)
    if kind == "wedge":
        return wedge_tensor(grad_top, grad_bottom)
    raise ValueError(kind)


def triangles_of_grid(nx, ny, inside=None):
    """Two triangles per grid square (nodes numbered row by row); with inside (ny, nx), only triangles fully inside."""
    index = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel()
    triangles = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    if inside is not None:
        triangles = triangles[np.asarray(inside).ravel()[triangles].all(axis=1)]
    return triangles


def thin_layer_operator(points, kind="wedge", inside=None):
    """Stiffness (csr) and lumped volumes of  div(h T grad C)  on the grid of points (layers, ny, nx, 3); only the bottom and
    top layers are used. Linear triangles; h and T constant per triangle. The volumes are exact for a piecewise linear h."""
    ny, nx = points.shape[1:3]
    triangles = triangles_of_grid(nx, ny, inside)
    xy = points[0, ..., :2].reshape(-1, 2)[triangles]
    edges = np.stack([xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]], axis=1)
    area = np.abs(np.linalg.det(edges)) / 2
    inverse = np.linalg.inv(edges)
    gradients = np.stack([-inverse.sum(axis=2), inverse[..., 0], inverse[..., 1]], axis=1)
    top, bottom = (points[layer, ..., 2].ravel()[triangles] for layer in (-1, 0))
    tensor = layer_tensor(np.einsum("nv,nvx->nx", top, gradients), np.einsum("nv,nvx->nx", bottom, gradients), kind)
    thickness = top - bottom
    local = np.einsum("nax,nxy,nby,n->nab", gradients, tensor, gradients, area * thickness.mean(axis=1))
    n_nodes = nx * ny
    rows, columns = np.repeat(triangles, 3, axis=1).ravel(), np.tile(triangles, (1, 3)).ravel()
    stiffness = sparse.coo_matrix((local.ravel(), (rows, columns)), shape=(n_nodes, n_nodes)).tocsr()
    shares = area[:, None] * (thickness.sum(axis=1, keepdims=True) + thickness) / 12            # integral of h times each hat function
    volumes = np.bincount(triangles.ravel(), weights=shares.ravel(), minlength=n_nodes)
    return (stiffness + stiffness.T) / 2, volumes
