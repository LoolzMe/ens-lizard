"""
Why does third-order BDF3 only show order 2 over a whole simulation? Two checks on development lizard 1 (CPU, 3 cores, 1 min):  python check_order.py

cut-offs    64 days from day 325 on, with the cut-offs of the production and without them. (They are not the reason: order 2.9 both times.)
phases      whole simulations in which only the first 100 days, or only the time after them, use long steps. (The first 100 days are the reason.)
Also: limits, the step length from which a single wave that should decay grows, to 1% (python check_order.py limits, 1 min).
Results: runs/integrators/order.npz, limits.npz"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import skin_to_model as sm
import study_integrators as st
import time_integrators as ti

STEPS, SPAN, METHODS = (8.0, 4.0, 2.0, 1.0, 0.5), 64.0, ("BDF2", "BDF3")


class Uncut(ti.System):
    def source(self, k, values):
        return self.day * (self.back @ (self.couplings[k] @ values + self.constants[k]))


def cut_offs(_=None):
    """{method_cut: rms error of the nodal values of v}"""
    skin, model = st.setup("development", 1)
    before, out = ti.run(ti.System(model.network, st.P, model.sigma), model.network.start(skin.starts[0]), np.full(100, 1.0), ti.INTEGRATORS["BDF3"])[0], {}
    for cut, kind in ((1, ti.System), (0, Uncut)):
        go = lambda name, h: ti.run(kind(model.network, st.P, model.sigma, tolerance=1e-10), before, np.full(int(SPAN / h), h), ti.INTEGRATORS[name], first=325.0)[0]
        exact = go("BDF3", 0.125)
        out.update({f"{name}_{cut}": [float(np.sqrt(((go(name, h)[1] - exact[1]) ** 2).mean())) for h in STEPS] for name in METHODS})
    return out


def phases(start):
    """Colour errors (methods, long steps of 8 and 4 days, (first 100 days long, later steps long, both)) of a whole simulation."""
    skin, model = st.setup("development", 1)
    split = lambda days: (lambda s: (s[np.cumsum(s) <= 100 + 1e-6], s[np.cumsum(s) > 100 + 1e-6]))(sm.time_steps(st.P, days))
    (early, late), rows = split(1.0), []
    go = lambda name, steps: np.stack([model.network.to_scales @ x for x in ti.run(ti.System(model.network, st.P, model.sigma), model.network.start(skin.starts[start]), np.concatenate(steps), ti.INTEGRATORS[name])[0]])
    exact = go("BDF3", split(0.5))
    for name in METHODS:
        for days in (8.0, 4.0):
            long_early, long_late = split(days)
            rows.append([st.colour_error(go(name, steps), exact, skin) for steps in ((long_early, late), (early, long_late), (long_early, long_late))])
    return np.array(rows).reshape(2, 2, 3)


def limit(name):
    """Smallest unstable step in days (up to 400)."""
    waves = [ti.Wave(st.P, st.p22.SIGMA, e, o, g) for g in (1.0, 4.1) for o in itertools.product((1, 0), repeat=3) for e in st.EIGENVALUES]
    waves = [w for w in waves if np.linalg.eigvals(w.exact()).real.max() <= 0]
    grows = lambda h: any(ti.growth_per_step(w, ti.INTEGRATORS[name], h) > 1 + 1e-9 for w in waves)
    grid = np.geomspace(4, 400, 24)
    first = next((i for i, h in enumerate(grid) if grows(h)), None)
    if first is None:
        return np.inf
    low, high = (grid[first - 1] if first else 0.5), grid[first]
    while high / low > 1.01:
        middle = np.sqrt(low * high)
        low, high = (low, middle) if grows(middle) else (middle, high)
    return high


if __name__ == "__main__":
    if sys.argv[1:] == ["limits"]:
        with ProcessPoolExecutor(3) as pool:
            limits = list(pool.map(limit, ti.INTEGRATORS))
        np.savez(st.OUT / "limits.npz", names=list(ti.INTEGRATORS), limits=limits)
        sys.exit(print({name: round(float(x), 1) for name, x in zip(ti.INTEGRATORS, limits)}))
    with ProcessPoolExecutor(3) as pool:
        first, by_phase = pool.submit(cut_offs), np.mean(list(pool.map(phases, (0, 4))), axis=0)
        errors = first.result()
    for key, e in errors.items():
        print(f"{key[:4]}, {'with' if key[-1] == '1' else 'without'} cut-offs: order between 4 and 1/2 day {np.log2(e[1] / e[4]) / 3:.2f}")
    for name, rows in zip(METHODS, by_phase):
        for days, row in zip((8, 4), rows):
            print(f"{name}, long steps of {days} days: only in the first 100 days {row[0]:.3f}%, only later {row[1]:.3f}%, both {row[2]:.3f}%")
    np.savez(st.OUT / "order.npz", steps=STEPS, phases=by_phase, **errors)
