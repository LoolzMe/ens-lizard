"""Scores of part B of PROTOCOL_04_05.md: equal tuning and cross-validation on the real animal. CPU only."""
import numpy as np

import real_lizard as rl

MODELS = {"one_value": "Authors' one-value model", "relief": "Resolved, with skin relief", "no_relief": "Resolved, no relief"}


class Comparison:
    def __init__(self, folder="runs/real_lizard", blocks=4):
        self.lizard = rl.Lizard()
        self.use = self.lizard.far_from_border(2.0)
        lab = self.lizard.lab(-1)
        self.light, self.dark, _ = rl.two_clusters(lab[self.use])
        distance = lambda centre: np.linalg.norm(lab - centre, axis=1)
        self.green = distance(self.light) < distance(self.dark)
        position = self.lizard.centres[:, 0]
        edges = np.quantile(position[self.use], np.linspace(0, 1, blocks + 1))
        self.fold = np.clip(np.searchsorted(edges, position, side="right") - 1, 0, blocks - 1)
        self.blocks = blocks
        self.results = {name: dict(np.load(f"{folder}/{name}.npz")) for name in MODELS}
        side = 5 * self.lizard.spacing()
        tile = np.floor(self.lizard.centres / side).astype(int)
        self.tile = np.unique(tile, axis=0, return_inverse=True)[1].ravel()                       # patches of about 5 x 5 scales

    def wrong(self, states):
        """(..., scales) True where the simulated colour differs from the animal's."""
        return (states[..., 1, :] > states[..., 0, :]) != self.green

    def untuned(self, name):
        data = self.results[name]
        index = int(np.argmin(np.abs(np.log(data["settings"])).sum(axis=1)))
        return self.wrong(data["states"][index])

    def cross_validated(self, name):
        """Held-out errors: every scale is predicted with the setting that was best on the other three blocks."""
        data = self.results[name]
        errors = self.wrong(data["states"])                                                        # (settings, scales)
        held_out, chosen = np.zeros(self.lizard.n, bool), []
        for block in range(self.blocks):
            train = self.use & (self.fold != block)
            best = int(np.argmin(errors[:, train].mean(axis=1)))
            held_out[self.fold == block] = errors[best, self.fold == block]
            chosen.append(data["settings"][best])
        return held_out, np.array(chosen)

    def best_overall(self, name):
        data = self.results[name]
        errors = self.wrong(data["states"])[:, self.use].mean(axis=1)
        return data["settings"][int(np.argmin(errors))], errors.min()

    def interval(self, values, samples=5000, seed=0):
        """95% interval of the mean of per-scale values, resampling patches of neighbouring scales."""
        rng = np.random.default_rng(seed)
        tiles, index = np.unique(self.tile[self.use], return_inverse=True)
        total, count = np.bincount(index, weights=values[self.use].astype(float)), np.bincount(index)
        draw = rng.integers(0, len(tiles), (samples, len(tiles)))
        return np.percentile(total[draw].sum(axis=1) / count[draw].sum(axis=1), [2.5, 97.5])

    def threshold_baseline(self):
        """Predict green if the scale was lighter than a threshold as a juvenile; threshold tuned on the other blocks."""
        lightness = self.lizard.lab(6)[:, 0]
        held_out = np.zeros(self.lizard.n, bool)
        for block in range(self.blocks):
            train = self.use & (self.fold != block)
            candidates = np.quantile(lightness[train], np.linspace(0, 1, 101))
            errors = [np.mean((lightness[train] > t) != self.green[train]) for t in candidates]
            test = self.fold == block
            held_out[test] = (lightness[test] > candidates[int(np.argmin(errors))]) != self.green[test]
        return held_out


if __name__ == "__main__":
    c = Comparison()
    use = c.use
    show = lambda label, values: print(f"{label:52s} {100 * values[use].mean():5.1f}%  [{100 * c.interval(values)[0]:.1f}, {100 * c.interval(values)[1]:.1f}]")
    print(f"{use.sum()} scales, adult green share {c.green[use].mean():.3f}\nwrong adult colour [95% interval]")
    show("all black", c.green); show("juvenile lightness threshold (held out)", c.threshold_baseline())
    held = {}
    for name, label in MODELS.items():
        show(label + ", untuned", c.untuned(name))
    for name, label in MODELS.items():
        held[name], chosen = c.cross_validated(name)
        show(label + ", tuned, held out", held[name])
        print(f"      chosen factors (short, long range) per block: {np.round(chosen, 2).tolist()} | best on all data {np.round(c.best_overall(name)[0], 2)} {100 * c.best_overall(name)[1]:.1f}%")
    for a, b in (("relief", "one_value"), ("relief", "no_relief"), ("no_relief", "one_value")):
        difference = held[a].astype(float) - held[b].astype(float)
        low, high = c.interval(difference)
        print(f"{MODELS[a]} minus {MODELS[b]}: {100 * difference[use].mean():+.1f} points [{100 * low:+.1f}, {100 * high:+.1f}]")
