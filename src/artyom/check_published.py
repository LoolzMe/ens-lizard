"""Direct checks against what the authors published in 2021 (notebook 06). GPU environment, from the folder Lizard.

  python check_published.py examples    their two released example runs (github.com/LANEvol/RD-3D, commit b4b80d1): our solver against their stored end state
  python check_published.py figure4     the three patterns printed in Figure 4 as start states: do our solvers keep them, and do the pictures agree?
  python check_published.py prisms      homogeneity error of prisms against the thickness ratio (Supplementary Figure 1)

Inputs in runs/paper_test: authors_examples.npz (voxels per column, green level 0-255 of every voxel at the start and the end) and published_figure4.npz
(colour of the 264 scales and green level of every element, read from the published image). Results: runs/paper_test/published_<part>.npz"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree

import paper_2021 as pp

OUT = Path("runs/paper_test")
EXAMPLE_DIFFUSION = np.array([1.125, 1.125, 13.5])                                                    # epsilon = 1


def prism_labels(count):
    """Number of the prism of every element (-1 in the thin channels between them); prisms cut by the periodic border are joined."""
    labels = label(count == count.max())[0]
    while True:
        pairs = {(min(p, q), max(p, q)) for a, b in ((labels[:, 0], labels[:, -1]), (labels[0], labels[-1])) for p, q in zip(a, b) if p and q and p != q}
        if not pairs:
            break
        p, q = pairs.pop()
        labels[labels == q] = p
    sizes = np.bincount(labels.ravel())
    keep = np.nonzero(sizes > 20)[0]
    keep = keep[keep > 0]
    number = np.full(len(sizes), -1)
    number[keep] = np.arange(len(keep))
    return number[labels]


def by_scale(values, scale):
    inside = scale >= 0
    return np.bincount(scale[inside], weights=values[inside]) / np.bincount(scale[inside])


def part_examples():
    data, out = np.load(OUT / "authors_examples.npz"), {}
    for name in ("prisms", "bumps"):
        model = pp.Voxels(data[f"{name}_count"], periodic=name == "prisms")
        ny, nx = data[f"{name}_count"].shape
        start, end = data[f"{name}_start"] / 255, data[f"{name}_end"] / 255
        if name == "prisms":
            scale = prism_labels(data["prisms_count"]).ravel()[model.pixel]
            green = start > 0.5                                                                       # their start: one colour per prism, stored with the run
        else:
            centres = np.array([((10 if r % 2 == 0 else 20) + 20 * i, 10 + r * 20 * np.sqrt(3) / 2) for r in range(10) for i in range(10 if r % 2 == 0 else 9)])
            grid = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), axis=-1).reshape(-1, 2)
            scale = cKDTree(centres).query(grid)[1][model.pixel]
            green = (by_scale(end, scale) > 0.5)[scale]                                               # their start is unknown noise: begin with their end colours
        rng = np.random.default_rng(0)
        field = np.where(green[:, None], pp.GREEN, pp.BLACK) * (1 + rng.uniform(-0.01, 0.01, (len(green), 3)))
        c, info = pp.er.steady_state(model.operator, EXAMPLE_DIFFUSION, pp.PARAMETERS, field)
        ours = pp.green_intensity(c[:, :, 0])
        a, b, first = by_scale(ours, scale) > 0.5, by_scale(end, scale) > 0.5, by_scale(np.asarray(green, float), scale) > 0.5
        print(f"{name}: {len(a)} scales, {(a != first).sum()} changed colour in our run, {(b != first).sum()} in theirs; {(a != b).sum()} end colours differ; "
              f"colour difference per voxel: mean {100 * np.abs(ours - end).mean():.3f} %, largest {100 * np.abs(ours - end).max():.1f} % (their file is rounded to 0.4 %); {info['seconds']:.1f} s")
        out.update({f"{name}_ours": model.column_mean(ours).ravel(), f"{name}_authors": model.column_mean(end).ravel(), f"{name}_scales": np.stack([first, a, b]), f"{name}_shape": np.array([ny, nx]),
                    f"{name}_difference": np.array([np.abs(ours - end).mean(), np.abs(ours - end).max()]), f"{name}_seconds": info["seconds"]})
    np.savez_compressed(OUT / "published_examples.npz", **out)


def part_figure4():
    data, bumps, out = np.load(OUT / "published_figure4.npz"), pp.Bumps(), {}
    order = cKDTree(data["centres"]).query(bumps.centres)[1]                                         # our numbering of the scales
    panels = ("3d", "bradley", "fick_jacobs")
    colours = np.stack([data[f"green_{p}"][order] for p in panels])
    visible = np.stack([~data[f"hidden_{p}"][order] for p in panels])
    start = np.stack([np.where(colours[k][bumps.scale][:, None], pp.GREEN, pp.BLACK) for k in range(3)], axis=2)
    models = {"voxels": lambda: pp.Voxels(bumps), "voxels_round": lambda: pp.Voxels(np.round(bumps.height).astype(int)),
              "voxels_floor": lambda: pp.Voxels(np.floor(bumps.height).astype(int)), "smooth": lambda: pp.Smooth3D(bumps, 4), "bradley": lambda: pp.Authors2D(bumps, "bradley"),
              "fick_jacobs": lambda: pp.Authors2D(bumps, "fick_jacobs"), "tensor": lambda: pp.Tensor2D(bumps)}
    for name, make in models.items():
        model = make()
        c, info = pp.steady_state(model, start)
        green = pp.green_intensity(c)
        flips, pictures = [], []
        for k, panel in enumerate(panels):
            image, element = data[f"image_{panel}"].ravel(), model.column_mean(green[:, k]).ravel()
            seen = np.isfinite(image)
            flips.append(int(((pp.scale_green(element, bumps) > 0.5) != colours[k])[visible[k]].sum()))
            pictures.append(100 * np.abs(element - image)[seen].mean())
            out[f"{name}_{panel}"] = element.astype(np.float32)
        out[f"flips_{name}"], out[f"pictures_{name}"] = np.array(flips), np.array(pictures)
        print(f"{name:12s} started from the published patterns of (3D, Bradley, Fick-Jacobs): scales that change {flips} of {visible.sum(1).tolist()}; "
              f"colour difference to the picture {np.round(pictures, 1)} %; {info['seconds']:.0f} s", flush=True)
    np.savez_compressed(OUT / "published_figure4_runs.npz", **out)


def part_prisms(seeds=(0, 1)):
    count = np.load(OUT / "authors_examples.npz")["prisms_count"]
    prism, thin = prism_labels(count).ravel(), count < count.max()
    ratios, errors = np.arange(1, 10) / 10, np.zeros((9, 2, len(seeds)))
    for i, ratio in enumerate(ratios):
        model = pp.Voxels(np.where(thin, int(round(20 * ratio)), 20), periodic=True)
        starts = []
        for kind in ("random", "uniform"):
            for seed in seeds:
                rng = np.random.default_rng([seed, 7])
                colour = np.where(rng.random(prism.max() + 1)[:, None] < 0.5, pp.BLACK, pp.GREEN) if kind == "random" else np.tile(pp.uniform_steady_state(), (prism.max() + 1, 1))
                inner = np.nonzero(prism >= 0)[0]                                                     # channel elements belong to the nearest prism
                ny, nx = count.shape
                place = np.stack(np.divmod(np.arange(ny * nx), nx), axis=1)
                owner = prism[inner[cKDTree(place[inner]).query(place)[1]]]
                starts.append(colour[owner] * (1 + rng.uniform(-0.01, 0.01, (ny * nx, 3))))
        starts = np.stack(starts, axis=2)
        c, info = pp.er.steady_state(model.operator, EXAMPLE_DIFFUSION, pp.PARAMETERS, model.lift(starts))
        green, inside = pp.green_intensity(c), prism[model.pixel] >= 0
        for m in range(starts.shape[2]):
            errors[i, m // len(seeds), m % len(seeds)] = pp.homogeneity_error(green[inside, m], prism[model.pixel][inside])
        print(f"hp/h = {ratio:.1f}: homogeneity error, random colours {errors[i, 0].mean():.1f} % {np.round(errors[i, 0], 1)}, uniform start {errors[i, 1].mean():.1f} % {np.round(errors[i, 1], 1)}; "
              f"rate {info['rate']:.1e}, {info['seconds']:.0f} s", flush=True)
    np.savez(OUT / "published_prisms.npz", ratios=ratios, errors=errors)


if __name__ == "__main__":
    begin = time.time()
    {"examples": part_examples, "figure4": part_figure4, "prisms": part_prisms}[sys.argv[1]]()
    print(f"part {sys.argv[1]}: {time.time() - begin:.0f} s")
