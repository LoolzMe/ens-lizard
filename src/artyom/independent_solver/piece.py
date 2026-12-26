"""A small piece of a virtual lizard as CONTINUOUS functions of (x, y), sampled from a 1-unit grid, so that every solver and every grid sees the same skin."""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree

PROJECT = str(Path(__file__).resolve().parents[1])                     # src/artyom
HERE = Path(__file__).parent
import os
os.chdir(PROJECT)                                                     # the project code reads files relative to its folder
sys.path.insert(0, PROJECT)


def read_constants():
    """Own reader of the control file: 'keyword value' per line."""
    out = {}
    for line in open(PROJECT + "/runs/A_authors_example/controlFile.txt"):
        words = line.split()
        if len(words) == 2:
            try:
                out[words[0]] = float(words[1])
            except ValueError:
                pass
    return out


class Piece:
    """Window [x0, x0 + width] x [y0, y0 + height] (grid units, multiples of 12) of virtual lizard `seed`."""

    def __init__(self, seed, x0, y0, width, height, flat=False):
        cache = HERE / f"skin_{seed}.npz"
        if not cache.exists():
            import random_lizards as r
            s = r.virtual_lizard(seed, pixel=1.0, layers=2)
            np.savez(cache, bottom=s.points[0, ..., 2], top=s.points[-1, ..., 2], centres=s.centres, ids=s.scale_ids, starts=s.starts)
        data = np.load(cache)
        self.seed, self.x0, self.y0, self.width, self.height = seed, x0, y0, width, height
        m = 30                                                         # margin for the splines
        r0, r1, c0, c1 = max(y0 - m, 0), min(y0 + height + m, 1368), max(x0 - m, 0), min(x0 + width + m, 1542)
        ys, xs = np.arange(r0, r1 + 1.0), np.arange(c0, c1 + 1.0)
        bottom, top = data["bottom"][r0:r1 + 1, c0:c1 + 1], data["top"][r0:r1 + 1, c0:c1 + 1]
        if flat:
            bottom, top = np.zeros_like(bottom), np.full_like(top, 33.0)
        self._b = RectBivariateSpline(ys, xs, bottom, kx=3, ky=3, s=0)
        self._t = RectBivariateSpline(ys, xs, top, kx=3, ky=3, s=0)
        # scales: number them by the 1-unit raster of the window
        self.all_centres, ids, starts = data["centres"], data["ids"], data["starts"]
        self.tree = cKDTree(self.all_centres)
        gx, gy = np.meshgrid(np.arange(x0 + 0.5, x0 + width), np.arange(y0 + 0.5, y0 + height))
        owner = self.tree.query(np.column_stack([gx.ravel(), gy.ravel()]))[1]
        self.scales, inverse = np.unique(owner, return_inverse=True)   # global numbers of the scales in the window
        self.n_scales = len(self.scales)
        self.raster = inverse.reshape(gx.shape)                        # scale of every 1 x 1 square
        self.area = np.bincount(inverse, minlength=self.n_scales).astype(float)
        place = {g: i for i, g in enumerate(ids)}
        self.starts = starts[:, :, [place[g] for g in self.scales]]    # (3 starts, 3 species, scales)
        self.big = self.area > 0.5 * np.sqrt(3) / 2 * 206.24772 ** 2    # at least half a scale inside

    # geometry, x and y are 1D arrays of absolute positions -> (len(y), len(x))
    def bottom(self, x, y, dx=0, dy=0):
        return self._b(y, x, dx=dy, dy=dx)

    def top(self, x, y, dx=0, dy=0):
        return self._t(y, x, dx=dy, dy=dx)

    def scale_of(self, x, y):
        gx, gy = np.meshgrid(x, y)
        owner = self.tree.query(np.column_stack([gx.ravel(), gy.ravel()]))[1]
        lookup = np.full(len(self.all_centres), -1)
        lookup[self.scales] = np.arange(self.n_scales)
        out = lookup[owner]
        assert (out >= 0).all()
        return out.reshape(gx.shape)

    def fractions(self, d):
        """(n_scales, ny, nx): share of every d x d cell that belongs to every scale (from a 0.25-unit raster)."""
        nx, ny = int(round(self.width / d)), int(round(self.height / d))
        q = 0.25 if d * 4 % 1 == 0 else d / 16
        m = int(round(d / q))
        x, y = self.x0 + (np.arange(nx * m) + 0.5) * q, self.y0 + (np.arange(ny * m) + 0.5) * q
        s = self.scale_of(x, y).reshape(ny, m, nx, m).transpose(0, 2, 1, 3).reshape(ny, nx, m * m)
        return np.stack([(s == k).mean(2) for k in range(self.n_scales)])

    def nodes(self, d, layers):
        """Grid of the solver under test: points (layers, rows, columns, 3) and the scale of every column."""
        x, y = self.x0 + np.arange(0, self.width + 1e-9, d), self.y0 + np.arange(0, self.height + 1e-9, d)
        b, t = self.bottom(x, y), self.top(x, y)
        gx, gy = np.meshgrid(x, y)
        f = np.linspace(0, 1, layers)
        return np.stack([np.stack([gx, gy, b + a * (t - b)], -1) for a in f]), self.scale_of(x, y).ravel()


PIECES = {**{f"W{s}": (s, 0, 0, 1536, 1368) for s in range(900, 910)}, "A": (900, 480, 480, 420, 360), "B": (901, 720, 600, 420, 360), "C": (902, 240, 720, 480, 420), "D": (903, 600, 240, 600, 540)}


def piece(name, **options):
    return Piece(*PIECES[name], **options)


if __name__ == "__main__":
    for name in PIECES:
        p = piece(name)
        x, y = p.x0 + np.arange(0, p.width + 1, 3.0), p.y0 + np.arange(0, p.height + 1, 3.0)
        h = p.top(x, y) - p.bottom(x, y)
        slope = np.hypot(p.top(x, y, dx=1), p.top(x, y, dy=1))
        print(name, PIECES[name], "scales", p.n_scales, "with more than half inside", p.big.sum(), "share of a whole scale", np.round(p.area / 36840, 2),
              "\n   thickness %.1f %.1f %.1f" % (h.min(), h.mean(), h.max()), "top slope max %.2f" % slope.max())
        print("   coin flip v:", p.starts[1, 1].round(2), "juvenile v", p.starts[0, 1].round(2))
