"""
Statistics for the comparison of methods (PROTOCOL_08.md, notebook 08). CPU only.

One replicate = one lizard (its two starts of one kind are averaged first), or one random start on the equal bumps of the 2021 paper. All methods see the same skin and the
same start, so methods are compared by the difference within each replicate. Intervals: 95%, studentised bootstrap over replicates (bootstrap-t). p values: paired sign-flip
permutation test of the mean, two-sided, corrected with Holm's method for the number of comparisons.
"""
import numpy as np
from scipy import stats

import paper_2021 as p21
import paper_2022 as p22
import random_bumps as rb
import random_lizards as rl8

LEVEL, MARGIN = 0.05, 0.5                                                    # joint error rate of all comparisons; "as good": less than 0.5 percentage points worse


def load(group, number, parts=("3D", "2D", "scale")):
    """All results of one lizard: {name: (starts, 3, scales)} and the scored scales, neighbour pairs, starts."""
    data = {}
    for part in parts:
        data.update(np.load(rl8.path_of(group, number, part)))
    return data


def errors(group, numbers, start, names, reference="3D", parts=("3D", "2D", "scale")):
    """{name: (lizards, 2)}: colour error E_sbs and share of wrongly coloured scales, in percent, against the 3D run of the same skin and start.
    One row per lizard: the mean over its starts of this kind."""
    first, out = 2 * rl8.STARTS.index(start), []
    repeats = [0] if group == "pilot" else [first, first + 1]
    for number in numbers:
        data = load(group, number, parts)
        out.append([np.mean([p22.measures(data[name][i], data[reference][i], data["pairs"], data["scored"])[[1, 0]] for i in repeats], axis=0) for name in names])
    return dict(zip(names, 100 * np.array(out).transpose(1, 0, 2)))


def bump_errors(numbers, names, kind, reference="3D"):
    """The same two numbers for the equal bumps, with the measures of the 2021 paper: mean colour difference per element, share of wrong scales. One row per start.
    kind: 'random' (colours) or (nearly) 'uniform'. The two kinds are two comparisons: a pooled mean would depend on how many starts of each kind we happened to run."""
    bumps, out = p21.Bumps(), []
    for number in (n for n in numbers if rb.KINDS[n % 2] == kind):
        data = {**np.load(rb.path_of(number, "pixels")), **np.load(rb.path_of(number, "networks"))}
        out.append([p21.compare(data[name].astype(float), data[reference].astype(float), bumps)[::-1] for name in names])
    return dict(zip(names, np.array(out).transpose(1, 0, 2)))


def checked(values):
    """The values as an array. A failed run (nan) has to stop the evaluation: the permutation test would report it as p = 0.00002."""
    values = np.asarray(values, float)
    if not np.isfinite(values).all():
        raise ValueError(f"{(~np.isfinite(values)).sum()} of {values.size} values are not finite")
    return values


def interval(values, level=0.95):
    """Interval of the mean from the studentised bootstrap, which also fits skewed errors. Simulated coverage with errors like ours: 94 to 95.5% from 40 replicates on.
    Not reliable if fewer than about 10 replicates differ from zero (a nearly perfect method)."""
    values = checked(values)
    mean, spread = values.mean(), values.std(ddof=1)
    if spread == 0:
        return mean, mean
    samples = values[np.random.default_rng(0).integers(0, len(values), (9999, len(values)))]
    spreads = samples.std(axis=1, ddof=1)
    high, low = np.quantile((samples.mean(axis=1) - mean) / np.where(spreads > 0, spreads, spread), [(1 + level) / 2, (1 - level) / 2])
    return mean - high * spread, mean - low * spread


def p_value(differences):
    """Two-sided sign-flip test: if both methods were equally good, every difference could as well have the other sign."""
    return stats.permutation_test((checked(differences),), np.mean, permutation_type="samples", n_resamples=99999, random_state=0).pvalue


def holm(p_values):
    """Holm's correction for several comparisons."""
    p = np.asarray(p_values, float)
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1)
    return out


def wrong_scales(group, numbers, names, starts=range(6)):
    """{name: number of wrongly coloured scales in every simulation (lizards, starts)}."""
    out = {name: [] for name in names}
    for number in numbers:
        data = load(group, number)
        green = {name: data[name][:, 1] > data[name][:, 0] for name in (*names, "3D")}
        for name in names:
            out[name].append([((green[name][i] != green["3D"][i]) & data["scored"]).sum() for i in starts])
    return {name: np.array(rows) for name, rows in out.items()}


def lizards_needed(spread, difference, comparisons, power=0.9, level=LEVEL):
    """Number of replicates that finds a true mean difference with the given power, for `comparisons` tests at a joint level (t test, Bonferroni). Simulation: with this number
    all comparisons together are found with about the same power, because Holm's method is less strict than Bonferroni's."""
    for n in range(3, 10000):
        critical, shift = stats.t.ppf(1 - level / comparisons / 2, n - 1), abs(difference) / spread * np.sqrt(n)
        if stats.nct.sf(critical, n - 1, shift) >= power:
            return n
    raise ValueError("more than 10,000 replicates")


def text(values, digits=1):
    """mean [low, high]"""
    low, high = interval(values)
    return f"{np.mean(values):.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def verdict(mean, p_different, p_margin):
    """Rules of PROTOCOL_08.md, the first that applies. mean: error of the paper's method - error of ours, percentage points. p_different: against 'equally close to 3D';
    p_margin: against 'ours is MARGIN points worse'. Both corrected with Holm's method."""
    if p_different < LEVEL:
        return "closer to 3D" if mean > 0 else "farther from 3D"
    return "as good" if p_margin < LEVEL and mean > -MARGIN else "not settled"


def comparisons(groups, methods, against="Bradley", column=0):
    """All comparisons of one family. groups {name: errors}; returns rows (group, method, differences, corrected p, verdict)."""
    rows = [(group, method, results[against][:, column] - results[method][:, column]) for group, results in groups.items() for method in methods]
    different, margin = (holm([p_value(row[2] + shift) for row in rows]) for shift in (0, MARGIN))
    return [(*row, p, verdict(row[2].mean(), p, q)) for row, p, q in zip(rows, different, margin)]
