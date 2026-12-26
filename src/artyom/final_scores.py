"""
Scores of the frozen runs (PROTOCOL_04_05.md) for notebooks 04 and 05. CPU only; reads runs/final/*.npz.

The unit of replication is the skin (or patch). Every interval is a 95% bootstrap interval over skins.
"""
import glob
import json

import numpy as np
from scipy import stats

import scale_closure as sc

FOLDER = "runs/final"
TEST_SKINS, TEST_PATCHES = range(30, 50), range(3, 23)


def load(kind="skin", cases=None):
    """List of result dictionaries. kind 'skin' (lattice) or 'patch' (real layout)."""
    cases = (TEST_SKINS if kind == "skin" else TEST_PATCHES) if cases is None else cases
    files = [f"{FOLDER}/{kind}_{case:03d}.npz" for case in cases]
    missing = [f for f in files if not glob.glob(f)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} results are missing, first: {missing[0]}")
    return [dict(np.load(f)) for f in files]


def wrong_and_error(result, name, reference="3D"):
    """(fraction of wrong colours, E_sbs) of one model on one skin, scored scales only. reference '3D' or 'full' (the resolved
    thin-layer model with its own budget)."""
    use = result["scored"].astype(bool)
    truth = result["3D"] if reference == "3D" else result["budget_U"][-1]
    states = result[name] if isinstance(name, str) else name
    return sc.wrong_colour(states[:, use], truth[:, use]), sc.pattern_error(states[:, use], truth[:, use])


def collect(results, name, reference="3D"):
    """(skins, 2): wrong colours and E_sbs."""
    return np.array([wrong_and_error(r, name, reference) for r in results])


def interval(values, samples=10000, seed=0):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    return np.percentile(values[rng.integers(0, len(values), (samples, len(values)))].mean(axis=1), [2.5, 97.5])


def line(label, values, width=62):
    """Prints mean and interval of wrong colours and E_sbs, in percent."""
    values = 100 * np.asarray(values)
    (a, b), (c, d) = interval(values[:, 0]), interval(values[:, 1])
    print(f"{label:{width}s} {values[:, 0].mean():5.1f}%  [{a:4.1f}, {b:4.1f}]     {values[:, 1].mean():5.1f}%  [{c:4.1f}, {d:4.1f}]")


def header(width=62):
    print(f"{'':{width}s} wrong colour [95%]       E_sbs [95%]")


def paired(first, second):
    """Mean difference, its interval and the two-sided Wilcoxon p value."""
    difference = np.asarray(first) - np.asarray(second)
    p_value = stats.wilcoxon(difference).pvalue if np.any(difference != 0) else 1.0
    return difference.mean(), interval(difference), p_value


def best_strength(result, kind, reference="3D"):
    """Lowest wrong-colour fraction of a one-value model when its two strengths are tuned on this very skin."""
    return min(wrong_and_error(result, states, reference) for states in result[f"one_value_{kind}_strengths"])


def frozen():
    """Files that changed since the freeze (should be none)."""
    import hashlib
    from pathlib import Path
    record = json.loads(Path(f"{FOLDER}/freeze.json").read_text())
    changed = [n for n, v in record["files"].items() if hashlib.sha256(Path(n).read_bytes()).hexdigest() != v]
    return record["time"], changed
