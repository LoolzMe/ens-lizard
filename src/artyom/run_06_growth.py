"""Growth test of the 2021 paper (its Figure 5) with reduced models, for notebook 06 (PROTOCOL_06.md). GPU environment.

Published: starting from random colours (30% black, 20 starts), the mean width of the green stripes falls by about 25% and the curvature of the pattern border
rises by 34% while the skin grows 1.95-fold; with the real juvenile pattern -27% and +40%. Growth is quasi-static: the domain grows in small steps and every
step runs to the steady state. In elements the geometry stays the same and only D / epsilon^2 falls.

  python run_06_growth.py <model> <first seed> <number> [hp]     model: tensor or bradley; hp: thickness between the scales in elements (5 of 16 if
                                                                 left out); seeds from 100 on need the frozen code
  python run_06_growth.py real <first window> <number>          windows of the real scale layout, full tensor, four starts each; 0-22 are used up"""
import sys
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

import paper_2021 as pp
import run_06

START_DIFFUSION = np.array([1.125, 1.125, 13.5]) / (1044 / 1800) ** 2 * (30 / np.sqrt(1800 * 281 / 1044 * 1800 / 700 * 2 / np.sqrt(3))) ** 2
SIZES = np.linspace(1.0, 1.95, 20)
NEW_WINDOW = 23                                                                                       # windows of the real layout from here on are test cases
# START_DIFFUSION: their patch is 1044 x 281 units with 1800 elements across and about 700 scales (size of the scanned patch, our reading of the Methods),
# i.e. 37 elements per scale; converted to our 30 elements per scale.


def stripe_width(green, spacing=30.0):
    """Mean of the distances > 1 of green pixels to the border of the green area, in units of the scale radius (half the spacing). green (ny, nx) in [0, 1]."""
    distance = distance_transform_edt(green > 0.5) / (spacing / 2)
    return distance[distance > 1].mean()


def border_curvature(green, spacing=30.0):
    """Mean Menger curvature of the green-black border: points every scale radius, neighbours 5 radii away along the border, times the radius."""
    from contourpy import contour_generator
    radius, values = spacing / 2, []
    for line in contour_generator(z=green).lines(0.5):
        step = np.hypot(*np.diff(line, axis=0).T)
        length = np.concatenate([[0], np.cumsum(step)])
        closed = np.allclose(line[0], line[-1])
        n = int(length[-1] / radius)
        if n < 11:                                                                                    # shorter than twice the distance to the neighbours
            continue
        where = np.arange(n) * (length[-1] / n if closed else radius)
        points = np.stack([np.interp(where, length, line[:, k]) for k in (0, 1)], axis=1)
        middle = np.arange(n) if closed else np.arange(5, n - 5)
        a, b, c = points[(middle - 5) % n], points[middle], points[(middle + 5) % n]
        area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
        sides = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1)
        values.append(4 * area / np.maximum(sides, 1e-12) * radius)
    return np.concatenate(values).mean()


def lattice(name, border):
    """The bump lattice of Figure 4: 264 equal scales."""
    bumps = pp.Bumps(float(border))
    return dict(operator=run_06.build(name, bumps).operator, start=lambda seed: bumps.start("random", seed), shape=bumps.shape, spacing=30.0, cells=bumps.scale, diffusion=START_DIFFUSION)


def real_layout(window):
    """A window of the real scale layout with uneven scales (physical_skin.py), full tensor. Same diffusion per scale spacing as on the lattice."""
    import explicit_rd as er
    import rd3d_reference as rd
    import run_06_skins
    import thin_layer_theory as tl
    patch = run_06_skins.load_skin("patch", window)[0]

    def start(seed):
        rng = np.random.default_rng([seed, window, 3])
        scales = np.where(rng.random(patch.n_scales)[:, None] < 0.3, pp.BLACK, pp.GREEN)
        return scales[patch.cells] * (1 + rng.uniform(-0.01, 0.01, (len(patch.cells), 3)))
    return dict(operator=er.from_stiffness(*tl.thin_layer_operator(patch.points, "wedge")), start=start, shape=patch.points.shape[1:3], spacing=rd.SCALE_SPACING / (patch.x[1] - patch.x[0]),
                cells=patch.cells, diffusion=START_DIFFUSION * (rd.SCALE_SPACING / 30) ** 2)


def run(skin, path, seeds):
    if path.exists():
        return
    begin, count = time.time(), np.bincount(skin["cells"])
    c = np.stack([skin["start"](seed) for seed in seeds], axis=2)
    widths, curvatures, black, pictures = [], [], [], []
    for size in SIZES:
        c, info = pp.er.steady_state(skin["operator"], skin["diffusion"] / size ** 2, pp.PARAMETERS, c)
        green = pp.green_intensity(c).T.reshape((len(seeds),) + skin["shape"])
        widths.append([stripe_width(g, skin["spacing"]) for g in green])
        curvatures.append([border_curvature(g, skin["spacing"]) for g in green])
        black.append([(np.bincount(skin["cells"], weights=g.ravel()) / count < 0.5).mean() for g in green])
        pictures.append((255 * green[:2]).astype(np.uint8))
    widths, curvatures = np.array(widths), np.array(curvatures)
    print(f"{path.stem}: width {widths[0].mean():.3f} -> {widths[-1].mean():.3f}, {100 * (widths[-1].mean() / widths[0].mean() - 1):.0f} % (published 1.445 -> 1.12, -25 %), "
          f"curvature {100 * (curvatures[-1].mean() / curvatures[0].mean() - 1):+.0f} % (published +34 %), black {np.mean(black[0]):.2f} -> {np.mean(black[-1]):.2f}; {time.time() - begin:.0f} s", flush=True)
    np.savez_compressed(path, sizes=SIZES, widths=widths, curvatures=curvatures, black=np.array(black), pictures=np.array(pictures), seconds=time.time() - begin)


if __name__ == "__main__":
    what, first, number = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if (first >= 100) if what != "real" else (first + number > NEW_WINDOW):
        run_06.check_freeze()
    if what == "real":
        for window in range(first, first + number):
            run(real_layout(window), run_06.OUT / f"growth_real_{window:03d}.npz", range(4))
    else:
        border = int(sys.argv[4]) if len(sys.argv) > 4 else 5
        run(lattice(what, border), run_06.OUT / f"growth_{what}{'' if border == 5 else f'_hp{border}'}_{first:03d}.npz", range(first, first + number))
