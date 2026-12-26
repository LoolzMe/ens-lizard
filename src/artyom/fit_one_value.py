"""
Coupling strengths of the 2022 paper's one-value-per-scale model, fitted to the 3D runs of the 8 development lizards (48 starts), so that it gets its best chance.

  python fit_one_value.py        scans the border factors (u and v, w) and stores the pair with the lowest mean colour error (CPU, 3 min)

A first scan over 11 x 11 pairs from 2^-9 to 2 (steps of 1 day, 3 lizards) found the minimum near 2^-3.5 and 2^-5.5. Result: runs/random_lizards/one_value.json"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import paper_2022 as p22
import random_lizards as rl8

LIZARDS, SHORT, LONG = range(8), 2.0 ** np.arange(-4.25, -2.7, 0.25), 2.0 ** np.arange(-6.25, -4.7, 0.25)


def score(job):
    """Mean wrong scales and colour error of one lizard, in percent."""
    number, short, long = job
    skin, judge = rl8.load_skin("development", number), np.load(rl8.path_of("development", number, "3D"))
    states = rl8.run_one_value(skin, short, long)
    return 100 * np.mean([p22.measures(a, b, judge["pairs"], judge["scored"])[:2] for a, b in zip(states, judge["3D"])], axis=0)


if __name__ == "__main__":
    pairs = [(short, long) for short in SHORT for long in LONG]
    with ProcessPoolExecutor(14) as pool:
        scores = np.array(list(pool.map(score, [(number, *pair) for pair in pairs for number in LIZARDS]))).reshape(len(pairs), len(LIZARDS), 2).mean(1)
    best = scores[:, 1].argmin()
    print(np.round(scores[:, 1].reshape(len(SHORT), len(LONG)), 1))
    print("best pair", pairs[best], "wrong scales, colour error:", scores[best].round(1), "%")
    rl8.ONE_VALUE.write_text(json.dumps({"short, long": pairs[best], "wrong scales and colour error on the development lizards, %": scores[best].tolist()}, indent=1))
