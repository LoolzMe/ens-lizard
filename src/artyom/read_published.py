"""How the published data used in notebook 06 were read. CPU, needs Pillow (the .venv). Both inputs are downloads: run with python -I and give the paths.

  python -I read_published.py figure4 <image> <output.npz>
      image: the picture inside page 6 of the 2021 paper (Nat. Commun. 12, 2433, CC BY 4.0), taken out with  pdfimages -png -f 6 -l 6 paper.pdf img
      output: colour of the 264 scales and green intensity (0 ... 1) of the 450 x 417 elements in the three panels of Figure 4B
  python -I read_published.py examples <repository> <output.npz>
      repository: github.com/LANEvol/RD-3D, commit b4b80d1. Output: voxels per column, green level (0-255) of every voxel at the start and at the end

The results are stored as runs/paper_test/published_figure4.npz and authors_examples.npz."""
import sys
from pathlib import Path

import numpy as np

NX, NY = 450, 417                                                                                     # elements of Figure 4
CENTRES = np.array([(i * 30 + (15 if r % 2 else 0), r * 15 * np.sqrt(3)) for r in range(17) for i in range(16 if r % 2 == 0 else 15)])
PANELS = {"fick_jacobs": (8, 652, 615, 1212), "bradley": (668, 1313, 615, 1212)}                      # first and last pixel in x and y of the two flat panels
ORIGIN, PIXELS = (1334, 618), 1.43                                                                    # the 3D panel is a render: position of element (0, 0), pixels per element


def median_colour(image, x, y, frame):
    """Median red and green of the 13 x 13 pixels around (x, y), cut at the frame of the panel."""
    columns = np.arange(max(frame[0], int(x - 6)), min(frame[1], int(x + 7)))
    rows = np.arange(max(frame[2], int(y - 6)), min(frame[3], int(y + 7)))
    patch = image[np.ix_(rows, columns)]
    return np.median(patch[..., 0]), np.median(patch[..., 1])


def resample(green, usable, origin, step):
    """Values at the element centres; elements that touch a label, circle or line of the authors become NaN."""
    from scipy.ndimage import binary_dilation, map_coordinates
    y, x = np.mgrid[0:NY, 0:NX]
    where = [origin[1] + y * step[1], origin[0] + x * step[0]]
    values = map_coordinates(green, where, order=1, mode="nearest")
    covered = map_coordinates(binary_dilation(~usable, iterations=2).astype(float), where, order=1, mode="nearest")
    values[covered > 0.01] = np.nan
    return np.clip(values, 0, 1)


def fill(green, hidden, others):
    """Scales under a label take the colour they have in another panel where they are visible; False (black) if there is none."""
    green, unknown = green.copy(), hidden.copy()
    for other, other_hidden in others:
        take = unknown & ~other_hidden
        green[take], unknown = other[take], unknown & ~take
    green[unknown] = False
    return green


def figure4(path, output):
    from PIL import Image
    image = np.asarray(Image.open(path).convert("RGB")).astype(float)
    red, level = image[..., 0], image[..., 1]
    green, hidden, pictures = {}, {}, {}
    for name, (x0, x1, y0, y1) in PANELS.items():
        colour = np.array([median_colour(image, x0 + x / (NX - 1) * (x1 - x0 - 1), y0 + y / (NY - 1) * (y1 - y0 - 1), (x0, x1, y0, y1)) for x, y in CENTRES])
        green[name], hidden[name] = colour[:, 1] / 235 > 0.5, colour[:, 0] > 150                      # labels are light grey
        step = (x1 - x0) / NX, (y1 - y0) / NY
        usable = (red < 60) & (image[..., 2] < 60)
        pictures[name] = resample((level - 2) / 231, usable, (x0 + (step[0] - 1) / 2, y0 + (step[1] - 1) / 2), step)
    colour = np.array([median_colour(image, ORIGIN[0] + x * PIXELS, ORIGIN[1] + y * PIXELS, (1322, 1983, 608, 1218)) for x, y in CENTRES])
    green["3d"], hidden["3d"] = colour[:, 1] - colour[:, 0] > 40, colour[:, 0] > 110
    pictures["3d"] = resample((level - red) / 159, (red < 75) & (image[..., 2] < 75), ORIGIN, (PIXELS, PIXELS))
    seen = {name: ~hidden[name] for name in green}
    for name in PANELS:
        both = seen[name] & seen["3d"]
        print(f"{name}: {(green[name] != green['3d'])[both].sum()} of {both.sum()} visible scales differ from the 3D panel (published: {dict(fick_jacobs='17', bradley='4')[name]} of 264)")
    order = {"3d": ("bradley", "fick_jacobs"), "bradley": ("3d", "fick_jacobs"), "fick_jacobs": ("3d", "bradley")}
    out = {f"green_{name}": fill(green[name], hidden[name], [(green[o], hidden[o]) for o in others]) for name, others in order.items()}
    np.savez_compressed(output, centres=CENTRES, **out, **{f"hidden_{n}": h for n, h in hidden.items()}, **{f"image_{n}": p for n, p in pictures.items()})


def read_points(path):
    """Integer positions and green level of every point of one of their .ply files."""
    raw = path.read_bytes()
    table = np.array(raw[raw.index(b"end_header\n") + 11:].split(), dtype=float).reshape(-1, 6)
    return table[:, :3].astype(int), table[:, 4].astype(np.uint8)


def examples(repository, output):
    out = {}
    for name, folder, last in (("prisms", "prisms_1_6_20_1_out", 200000), ("bumps", "gauss_6_20_7_1_out", 330000)):
        (place, start), (same, end) = (read_points(Path(repository) / "output" / folder / f"{k}.ply") for k in (0, last))
        assert np.array_equal(place, same)
        count = np.zeros((place[:, 1].max() + 1, place[:, 0].max() + 1), int)
        np.add.at(count, (place[:, 1], place[:, 0]), 1)
        order = np.lexsort(place.T)                                                                   # by z, then y, then x: the order of paper_2021.Voxels
        out.update({f"{name}_count": count, f"{name}_start": start[order], f"{name}_end": end[order]})
        print(f"{name}: {len(place)} voxels, columns of {count[count > 0].min()} to {count.max()} voxels")
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    {"figure4": figure4, "examples": examples}[sys.argv[1]](*sys.argv[2:])
