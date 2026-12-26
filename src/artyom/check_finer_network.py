"""What is the time saved by the 4-day steps good for? The 25 skins with 3D runs again, with finer networks. Added to notebook 07 after the test, not part of PROTOCOL_07.md.

The node spacing is divided by 1, 1.4 and 2; the time steps are those of the tool. CPU, from the folder Lizard:  python check_finer_network.py [speed]
Results: runs/time_steps/finer_network.npz (scores against 3D) and finer_speed.npz (seconds on one core of a quiet computer)."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import test_time_steps as tt

REFINEMENTS = (1.0, 1.4, 2.0)


def job(case):
    kind, _, seed = case
    skin = tt.load_skin(*case)
    path = tt.OUT / f"reference_{kind}_{seed:03d}.npz"
    reference = np.load(path)["states"] if case in tt.NEW_3D else np.load(f"runs/paper_test/{kind}_{seed:03d}.npz")["3D"]
    model, rows = tt.make_model(skin), []
    for refinement in REFINEMENTS:
        network = model._network(model.spacing / refinement)
        rows.append([*tt.score(model.run(skin.start, network)["scales"], reference, skin), network.n / skin.n_scales])
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["speed"]:
        rows = []
        for case in tt.CASES["juvenile"][:3] + tt.CASES["juvenile"][20:23]:
            skin = tt.load_skin(*case)
            begin = time.perf_counter()
            model = tt.make_model(skin)
            row = [time.perf_counter() - begin]
            for refinement in REFINEMENTS:
                network = model._network(model.spacing / refinement)
                begin = time.perf_counter()
                model.run(skin.start, network)
                row.append(time.perf_counter() - begin)
            rows.append(row)
            print(case, "building the model, then runs with finer and finer networks:", np.round(row, 1), "s", flush=True)
        np.savez(tt.OUT / "finer_speed.npz", seconds=np.array(rows))
    else:
        with ProcessPoolExecutor(12) as pool:
            scores = np.array(list(pool.map(job, tt.STORED_3D + tt.NEW_3D)))                          # (skins, refinements, 3): wrong scales, E_sbs, values per scale
        np.savez(tt.OUT / "finer_network.npz", scores=scores, refinements=REFINEMENTS)
        for i, refinement in enumerate(REFINEMENTS):
            print(f"spacing / {refinement}: {scores[:, i, 2].mean():.0f} values per scale, wrong scales {scores[:, i, 0].mean():.2f}%, E_sbs {scores[:, i, 1].mean():.2f}%")
