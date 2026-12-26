"""Two own discretisations of div grad on the layer bottom(x,y) < z < top(x,y), no flux through any wall. Both return K (symmetric, >= 0) and M (volumes).

finite_volumes: unknowns at CELL CENTRES of a terrain-following grid z = bottom + zeta * h. With zx = dz/dx at fixed zeta the energy density per unit of
  (x, y, zeta) is  grad^T A grad,  A = [[h, 0, -zx], [0, h, -zy], [-zx, -zy, (1 + zx^2 + zy^2) / h]].  Every cell is cut into 8 corners; the gradient in a
  corner uses the differences to the 3 neighbours on that side. Where a neighbour is missing (wall) that derivative is free and is eliminated: no flux.
tetrahedra: linear elements, every box of the nodal grid cut into 6 tetrahedra, lumped volumes.
Numbering in both: index = k + nz * (i + nx * j), i.e. columns are contiguous."""
import itertools

import numpy as np
import scipy.sparse as sp


def finite_volumes(piece, d, nz):
    nx, ny = int(round(piece.width / d)), int(round(piece.height / d))
    dz = 1.0 / nz
    xv, yv = piece.x0 + np.arange(nx + 1) * d, piece.y0 + np.arange(ny + 1) * d                      # vertices of the plan grid
    b, h = piece.bottom(xv, yv), piece.top(xv, yv) - piece.bottom(xv, yv)
    bx, by = piece.bottom(xv, yv, dx=1), piece.bottom(xv, yv, dy=1)
    hx, hy = piece.top(xv, yv, dx=1) - bx, piece.top(xv, yv, dy=1) - by
    J, I, L = np.meshgrid(np.arange(ny), np.arange(nx), np.arange(nz), indexing="ij")                # row, column, level: ravel() gives the numbering
    J, I, L = J.ravel(), I.ravel(), L.ravel()
    own = L + nz * (I + nx * J)
    n = own.size
    stride, count, delta = (nz, nz * nx, 1), (nx, ny, nz), (d, d, dz)
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r), cols.append(c), vals.append(v)

    for signs in itertools.product((-1, 1), repeat=3):
        iv, jv, lv = I + (signs[0] > 0), J + (signs[1] > 0), L + (signs[2] > 0)
        zeta = lv * dz
        H, zx, zy = h[jv, iv], bx[jv, iv] + zeta * hx[jv, iv], by[jv, iv] + zeta * hy[jv, iv]
        A = np.zeros((n, 3, 3))
        A[:, 0, 0] = A[:, 1, 1] = H
        A[:, 0, 2] = A[:, 2, 0] = -zx
        A[:, 1, 2] = A[:, 2, 1] = -zy
        A[:, 2, 2] = (1 + zx ** 2 + zy ** 2) / H
        present = np.stack([(p + s >= 0) & (p + s < c) for p, s, c in zip((I, J, L), signs, count)], 1)
        for a in range(3):                                                                         # eliminate free derivatives one after the other
            gone = ~present[:, a]
            B = A[gone]
            A[gone] = B - B[:, :, a, None] * B[:, None, a, :] / B[:, a, a, None, None]
        weight = d * d * dz / 8
        for a in range(3):
            for c in range(3):
                ok = present[:, a] & present[:, c]
                v = weight * A[ok, a, c] * signs[a] * signs[c] / (delta[a] * delta[c])
                o, na, nc = own[ok], own[ok] + signs[a] * stride[a], own[ok] + signs[c] * stride[c]
                add(o, o, v), add(o, nc, -v), add(na, o, -v), add(na, nc, v)
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    K.sum_duplicates()
    q = max(int(round(d / 0.5)), 2)                                                                # cell means of the thickness
    xs, ys = piece.x0 + (np.arange(nx * q) + 0.5) * d / q, piece.y0 + (np.arange(ny * q) + 0.5) * d / q
    mean_h = (piece.top(xs, ys) - piece.bottom(xs, ys)).reshape(ny, q, nx, q).mean((1, 3))
    M = np.repeat(mean_h.ravel(), nz) * d * d * dz
    share = piece.fractions(d).reshape(piece.n_scales, -1)                                         # (scales, columns)
    return K, M, np.repeat(share, nz, axis=1), nz


def tetrahedra(piece, d, layers, mirror=False):
    points, scale = piece.nodes(d, layers)
    nl, ny, nx = points.shape[:3]
    P = points.transpose(1, 2, 0, 3).reshape(-1, 3)
    number = np.arange(len(P)).reshape(ny, nx, nl).transpose(2, 0, 1)                              # number[layer, row, column]
    unit = {0: (0, 0, 1), 1: (0, 1, 0), 2: (1, 0, 0)}                                              # axis -> step in (layer, row, column)
    rows, cols, vals, mass = [], [], [], np.zeros(len(P))
    parity = (np.add.outer(np.arange(ny - 1), np.arange(nx - 1)) % 2).astype(bool)
    for flip in ((False, True) if mirror else (False,)):                                           # mirror: diagonals alternate from box to box
        for order in itertools.permutations(range(3)):
            corners, at = [(0, 0, 0)], np.zeros(3, int)
            for axis in order:
                at = at + unit[axis]
                corners.append(tuple(at))
            if flip:
                corners = [(l, r, 1 - c) for l, r, c in corners]
            v = np.stack([number[l:nl - 1 + l, r:ny - 1 + r, c:nx - 1 + c] for l, r, c in corners], -1)
            v = v[:, parity == flip].reshape(-1, 4) if mirror else v.reshape(-1, 4)
            X = P[v]
            E = X[:, 1:] - X[:, :1]
            det = np.linalg.det(E)
            assert abs(det).min() > 0
            G = np.linalg.inv(E).transpose(0, 2, 1)                                                # gradients of the basis functions 1..3
            G = np.concatenate([-G.sum(1, keepdims=True), G], 1)
            volume = np.abs(det) / 6
            local = np.einsum("eia,eja,e->eij", G, G, volume)
            rows.append(np.repeat(v, 4, 1).ravel()), cols.append(np.tile(v, (1, 4)).ravel()), vals.append(local.ravel())
            np.add.at(mass, v.ravel(), np.repeat(volume / 4, 4))
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(P),) * 2).tocsr()
    K.sum_duplicates()
    share = np.zeros((piece.n_scales, len(P)))
    share[np.repeat(scale, nl), np.arange(len(P))] = 1.0                                           # a node belongs to one scale, as in the solver under test
    return K, mass, share, nl
