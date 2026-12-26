"""
Second evaluation of the 60 random lizards, written separately from evidence.py: same definitions (PROTOCOL_08.md), other code. It also tries to break the result.
CPU, 15 s:  python audit_results.py
"""
import numpy as np
from scipy import stats

FOLDER, KINDS, WINDOW = "runs/random_lizards/", ("juvenile spots", "random colours", "nearly uniform"), (1542, 1368)
METHODS = ("Bradley", "tensor", "network 60")


def scores(number):
    """(methods, 6 starts, 3): colour error; the same for scales that do not touch the edge of the window; another measure, the mean difference of v - u."""
    data = {}
    for part in ("3D", "2D", "scale"):
        data.update(np.load(f"{FOLDER}test_{number:03d}_{part}.npz"))
    use, centres = data["scored"].astype(bool), data["centres"]
    middle = use & ((centres > 206) & (centres < np.array(WINDOW) - 206)).all(1)                      # at least one scale spacing from the edge
    out = np.zeros((len(METHODS), 6, 3))
    for i, truth in enumerate(data["3D"]):
        green = truth[1] > truth[0]
        contrast = np.linalg.norm(truth[:, use & green].mean(1) - truth[:, use & ~green].mean(1))
        for m, name in enumerate(METHODS):
            x = data[name][i]
            distance = np.linalg.norm(x - truth, axis=0) / contrast
            other = np.abs((x[1] - x[0]) - (truth[1] - truth[0])) / 10                                # green and black scales differ by about 10 in v - u
            out[m, i] = 100 * np.array([distance[use].mean(), distance[middle].mean(), other[use].mean()])
    return out


def table(lizards=60):
    e = np.array([scores(n) for n in range(lizards)]).reshape(lizards, len(METHODS), 3, 2, 3)         # lizards, methods, kinds, two starts, measures
    d = e[:, :1] - e[:, 1:]                                                                           # paper's best method minus ours: every pixel, 60 values
    mean, pixel = d.mean(3), d[:, 0].mean(2)
    best = np.sort(pixel[..., 0], axis=0)[:-10]
    rows = {"all lizards, all scales that count": pixel[..., 0], "only scales away from the edge of the window": pixel[..., 1], "another error measure (v - u instead of u, v, w)": pixel[..., 2], "only the first 30 lizards": pixel[:30, :, 0],
            "only the last 30 lizards": pixel[30:, :, 0], "only the first of the two starts": d[:, 0, :, 0, 0], "without the 10 lizards most in our favour": best}
    print("Paper's best method minus ours, every pixel: percentage points of colour error (above 0: ours is closer to 3D)\n\n" + " " * 52 + "".join(f"{k:18s}" for k in KINDS))
    for name, values in rows.items():
        print(f"{name:52s}" + "".join(f"{v:+.1f}".ljust(18) for v in values.mean(0)))
    p = [[stats.ttest_1samp(mean[:, m, k, 0], 0).pvalue for k in range(3)] for m in range(2)]
    w = [[stats.wilcoxon(mean[:, m, k, 0]).pvalue for k in range(3)] for m in range(2)]
    print(f"\nTwo other tests (t test, Wilcoxon) for the six comparisons: largest p value {max(map(max, p + w)):.0e}")


if __name__ == "__main__":
    table()
