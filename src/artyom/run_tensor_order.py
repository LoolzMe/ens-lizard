"""Order of accuracy of the 3D -> 2D reductions (notebook 05, section 3). CPU, a few minutes. Result: runs/final/tensor_order.npz

A closed layer on the unit square between two smooth, non-parallel surfaces whose slopes run in all directions. All heights are multiplied by
eps. The five lowest non-zero diffusion eigenvalues of the 3D layer are compared with those of the reduced 2D equations. Both are extrapolated
from three grids (Romberg), so that the remaining difference is the error of the reduction itself."""
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg

import fem3d
import thin_layer_theory as tl


def layer(cells, layers, eps):
    x = np.linspace(0, 1, cells + 1)
    x_grid, y_grid = np.meshgrid(x, x)
    cx, cy, c2x, c2y = np.cos(np.pi * x_grid), np.cos(np.pi * y_grid), np.cos(2 * np.pi * x_grid), np.cos(2 * np.pi * y_grid)
    top = eps * (0.5 + 0.16 * cx * cy + 0.08 * c2x - 0.06 * cx * c2y)
    bottom = -eps * (0.25 + 0.12 * cx * cy - 0.07 * c2y + 0.05 * c2x * cy)
    return np.stack([np.stack([x_grid, y_grid, bottom + f * (top - bottom)], axis=-1) for f in np.linspace(0, 1, layers + 1)])


def lowest(stiffness, volumes, count=5):
    values = sparse_linalg.eigsh(stiffness.tocsc(), k=count + 1, M=sparse.diags(volumes).tocsc(), sigma=-1.0, which="LM", return_eigenvectors=False)
    return np.sort(values)[1:]


def romberg(values):
    """Three values at spacings h, h/2, h/4 with errors h^2, h^4."""
    first = [(4 * values[i + 1] - values[i]) / 3 for i in (0, 1)]
    return (16 * first[1] - first[0]) / 15


if __name__ == "__main__":
    scales = (0.5, 0.25, 0.125, 0.0625)
    kinds = ("fick_jacobs", "bradley_diagonal", "second_order", "resummed", "wedge")
    grids = ((12, 3), (24, 6), (48, 12))
    errors, slopes = np.zeros((len(scales), len(kinds))), []
    for i, eps in enumerate(scales):
        exact = romberg([lowest(*fem3d.assemble(layer(n, m, eps))) for n, m in grids])
        top = layer(96, 1, eps)[1, ..., 2]
        slopes.append(np.hypot(*np.gradient(top, 1 / 96)).max())
        for j, kind in enumerate(kinds):
            reduced = romberg([lowest(*tl.thin_layer_operator(layer(n, 1, eps), kind)) for n, _ in grids])
            errors[i, j] = np.mean(np.abs(reduced / exact - 1))
        print(f"eps {eps}: largest slope {slopes[-1]:.2f}", dict(zip(kinds, [float(f"{e:.2e}") for e in errors[i]])), flush=True)
    print("orders:", np.round(np.log2(errors[:-1] / errors[1:]), 2).tolist())
    np.savez("runs/final/tensor_order.npz", eps=scales, slopes=slopes, kinds=kinds, errors=errors)
