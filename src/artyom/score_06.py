"""
Scores for notebook 06 (PROTOCOL_06.md). CPU only; reads runs/paper_test/*.npz.

One start (264 scales) or one skin is one replicate. Every interval is a 95% bootstrap interval over replicates, unless stated otherwise.
"""
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

import paper_2021 as pp
import paper_2022 as p22
from final_scores import interval, paired

FOLDER = Path("runs/paper_test")
MODELS = {"voxels_round": "3D voxels, rounded heights", "voxels": "3D voxels, public script", "smooth": "smooth 3D (finite elements)", "fick_jacobs": "Fick-Jacobs (authors)", "bradley": "Bradley (authors)",
          "fick_jacobs_c": "Fick-Jacobs, conservative", "bradley_c": "Bradley, conservative", "tensor": "full tensor", "network_6": "network, 34 values per scale",
          "network_4": "network, 15 values per scale", "network_3": "network, 9 values per scale", "flat": "control: flat layer"}
SKIN_MODELS = {"fick_jacobs": "Fick-Jacobs", "bradley_diagonal": "Bradley", "wedge": "full tensor", "network_first_order_1_day": "network, 34 values, 1-day steps, first order",
               "network_4_days": "network, 34 values, 4-day steps, second order"}
PUBLISHED = {"wrong": {"fick_jacobs": 6.4, "bradley": 1.5}, "colour": {"fick_jacobs": 7.0, "bradley": 2.2}, "width": -25.0, "curvature": 34.0, "speed": (10, 20), "E_sbs": 8.5}
REFERENCES = ("voxels", "voxels_round", "smooth")
# Figure 5A, purple line (mean of 20 random starts), read from the printed figure: size of the domain, width of the green stripes
PUBLISHED_WIDTH = np.array([[1.0, 1.445], [1.1, 1.415], [1.2, 1.385], [1.3, 1.36], [1.4, 1.325], [1.5, 1.28], [1.6, 1.235], [1.7, 1.195], [1.8, 1.16], [1.9, 1.135], [1.95, 1.12]])


# ---------------------------------------------------------------------------------------------------------------- Figure 4: bumps
def bumps(borders, first=100, last=199):
    """All stored starts with these thicknesses and seeds first ... last. List of (border, kind, seed, {model: green intensity per element})."""
    runs = []
    for border in np.atleast_1d(borders):
        for path in sorted(glob.glob(str(FOLDER / f"bumps_{border}_*.npz"))):
            data = np.load(path)
            if first <= data["seeds"].min() and data["seeds"].max() <= last:
                greens = {name: data[f"green_{name}"].astype(float) for name in MODELS if f"green_{name}" in data.files}
                kinds = data["kinds"] if "kinds" in data.files else np.repeat("uniform" if "uniform" in path else "random", len(data["seeds"]))
                runs += [(int(border), str(kind), int(seed), {name: g[i] for name, g in greens.items()}) for i, (kind, seed) in enumerate(zip(kinds, data["seeds"]))]
    return runs


def compare_all(runs, reference):
    """{model: (starts, 2)} wrong scales and colour difference, in percent, against the 3D run `reference` of the same start."""
    out = {name: [] for name in MODELS if name in runs[0][3]}
    for border, _, _, green in runs:
        domain = pp.Bumps(float(border))
        for name in out:
            out[name].append(pp.compare(green[name], green[reference], domain))
    return {name: np.array(values) for name, values in out.items()}


def chance(runs, reference):
    """The same two numbers for the 3D result of another start: what an unrelated pattern with the same statistics scores."""
    domain = pp.Bumps(float(runs[0][0]))
    return np.array([np.mean([pp.compare(b[3][reference], a[3][reference], domain) for b in runs if b is not a], axis=0) for a in runs])


def over_ratios(runs, reference, name, column=1):
    """Mean over the thickness ratios (two runs per ratio) and the 95% interval in which a second set of nine single runs, like the published one, would fall."""
    values = compare_all(runs, reference)[name][:, column]
    borders = np.array([r[0] for r in runs])
    pairs = np.array([values[borders == b] for b in np.unique(borders)])                              # (ratios, 2)
    error = np.sqrt(((pairs[:, 0] - pairs[:, 1]) ** 2 / 4).sum()) / len(pairs)                        # standard error of our mean of two runs per ratio
    half = stats.t.ppf(0.975, len(pairs)) * error
    return pairs.mean(), (pairs.mean() - half, pairs.mean() + half), (pairs.mean() - np.sqrt(3) * half, pairs.mean() + np.sqrt(3) * half), pairs


# ---------------------------------------------------------------------------------------------------------------- growing skins
def skins(kind, numbers):
    """(skins, 4) for every reduced model: wrong colours, E_sbs, E_16D, E_pattern, as fractions, against 3D."""
    out = {name: [] for name in SKIN_MODELS}
    for number in numbers:
        data = np.load(FOLDER / f"{kind}_{number:03d}.npz")
        for name in SKIN_MODELS:
            out[name].append(p22.measures(data[name], data["3D"], data["pairs"], data["scored"]))
    return {name: np.array(values) for name, values in out.items()}


def growth(name, first, last):
    """Sizes, stripe width and border curvature (sizes, replicates). 'tensor': one replicate per start; 'real': one per window (mean of its starts)."""
    data = [np.load(FOLDER / f"growth_{name}_{number:03d}.npz") for number in range(first, last + 1) if (FOLDER / f"growth_{name}_{number:03d}.npz").exists()]
    join = (lambda key: np.stack([d[key].mean(1) for d in data], axis=1)) if name == "real" else (lambda key: np.concatenate([d[key] for d in data], axis=1))
    return data[0]["sizes"], join("widths"), join("curvatures")


def mean_change(curves, samples=10000, seed=0):
    """Change of the mean over the starts between the first and the last size, in percent, with its bootstrap interval (starts resampled)."""
    pick = np.random.default_rng(seed).integers(0, curves.shape[1], (samples, curves.shape[1]))
    change = lambda a, b: 100 * (b / a - 1)
    return change(curves[0].mean(), curves[-1].mean()), np.percentile(change(curves[0][pick].mean(1), curves[-1][pick].mean(1)), [2.5, 97.5])


# ---------------------------------------------------------------------------------------------------------------- statistics
def holm(p_values):
    """Holm's correction for several tests."""
    p = np.asarray(p_values, float)
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1)
    return out


def verdict(low, high, limit, below=True):
    """'holds' if the whole interval is on the right side of the limit, 'fails' if it is on the wrong side, else 'not settled'."""
    if (high < limit) if below else (low > limit):
        return "holds"
    return "fails" if ((low > limit) if below else (high < limit)) else "not settled"


def text(values, digits=1):
    """mean [low, high]"""
    low, high = interval(values)
    return f"{np.mean(values):.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def frozen():
    """Time of the freeze and the files that changed since."""
    record = json.loads((FOLDER / "freeze.json").read_text())
    return record["time"], [n for n, v in record["files"].items() if hashlib.sha256(Path(n).read_bytes()).hexdigest() != v]
