"""How large is the time error of the 3D runs of notebook 05, which used 1-day steps of first order (fast_rd.py)? Added to notebook 07, not part of PROTOCOL_07.md.

Four used-up skins are run again in 3D with the second-order stepper of notebook 06 (RKL2, 4 days; its own time error is 0.02%). Then the stored 3D run, the tool with
its old steps and the tool with its new steps are compared with it. GPU environment, from the folder Lizard:  python check_old_3D.py
Result: runs/time_steps/old_3D.npz"""
import numpy as np

import explicit_rd as er
import fem3d
import paper_2022 as p22
import test_time_steps as tt

SKINS = [("patch", 2, 2), ("patch", 3, 3), ("skin", None, 30), ("skin", None, 31)]                    # window 2 is the example in section 6 of notebook 05

if __name__ == "__main__":
    rows = []
    for kind, window, seed in SKINS:
        skin = tt.load_skin(kind, window, seed)
        stored = np.load(f"runs/final/{kind}_{seed:03d}.npz")["3D"]
        layers = skin.points.shape[0]
        cells = np.tile(skin.cells, layers)
        stiffness, mass = fem3d.assemble(skin.points)
        c, _ = p22.run_pixels(er.from_stiffness(stiffness, mass), skin.start[:, cells].T, tt.PARAMETERS, 4.0)
        accurate = p22.average_over_scales(c, cells, mass, skin.n_scales)
        model = tt.make_model(skin)
        old, new = tt.old_steps(model, skin.start), tt.new_steps(model, skin.start)
        rows.append([tt.score(stored, accurate, skin), tt.score(old, stored, skin), tt.score(new, stored, skin), tt.score(old, accurate, skin), tt.score(new, accurate, skin)])
        print(f"{kind} {seed}: E_sbs, %: stored 3D against accurate 3D {rows[-1][0][1]:.2f} | against stored 3D: old steps {rows[-1][1][1]:.2f}, new {rows[-1][2][1]:.2f} | "
              f"against accurate 3D: old steps {rows[-1][3][1]:.2f}, new {rows[-1][4][1]:.2f}", flush=True)
    rows = np.array(rows)                                                                             # (skins, comparisons, 2): wrong scales and E_sbs
    np.savez(tt.OUT / "old_3D.npz", scores=rows, comparisons=("stored 3D against accurate 3D", "old steps against stored 3D", "new steps against stored 3D",
                                                               "old steps against accurate 3D", "new steps against accurate 3D"), skins=np.array([f"{k} {s}" for k, _, s in SKINS]))
    print("mean:", np.round(rows[:, :, 1].mean(0), 2))
