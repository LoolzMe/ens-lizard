"""Gate 1 of PROTOCOL_03.md: border-to-border response of pure diffusion. For every (source, neighbour) pair, the mass that reached
the neighbour after 21 steps on a heterogeneous skin relative to Run A, authors' probes (growth 0.5) vs every model (scalar from
the separate growth-1 calibration, nothing fitted here). Development skins 3, 5, 8. GPU environment."""
import json
import numpy as np
from scipy import stats
import diffusion_probe as probe
import geometry_models as gm
import run_model_comparison as run

STEP, GROWTH_FACTOR = 21, 4.0
calibration = json.loads(run.CALIBRATION.read_text())
skins = {"A": run.load_skin(run.RUNS / "A_authors_example")} | {f"seed_{s:03d}": run.load_skin(run.RUNS / f"C_heterogeneous_seed_{s:03d}") for s in (5, 8, 3)}
skin_a = skins["A"]
settings = run.context(skin_a)
c = skin_a.centres
inner = (c[:, 0] > skin_a.x.min() + 100) & (c[:, 0] < skin_a.x.max() - 100) & (c[:, 1] > skin_a.y.min() + 100) & (c[:, 1] < skin_a.y.max() - 100)
sources, steps = probe.choose_sources(c, inner)
pairs = [(k, s, j) for k in range(3) for s in sources[k] for j in np.nonzero(steps[s] == 1)[0]]
take = lambda fractions: np.array([fractions[k, j] for k, _, j in pairs])
ratios = {}
authors = {}
for name in skins:
    data = np.load(run.RUNS / f"P_diffusion_probe_{name}" / "fractions.npz")
    authors[name] = take(data["fractions"][list(data["iterations"]).index(STEP)])
ratios["authors"] = np.concatenate([np.log(authors[n] / authors["A"]) for n in skins if n != "A"])
for name, build in gm.MODELS.items():
    rate = GROWTH_FACTOR * 0.25 * run.PARAMETERS["gdt"] / run.LENGTH ** 2 * calibration[name]["diffusion_scalar"]
    mass = {n: take(build(s, settings).tracer_fractions(sources, [rate], STEP)[0][-1]) for n, s in skins.items()}
    ratios[name] = np.concatenate([np.log(mass[n] / mass["A"]) for n in skins if n != "A"])
    print(name, flush=True)
np.savez(run.OUT / "gate1.npz", **ratios)
print(f"{'model':32s} | spread | vs authors: slope  corr | vs our 3D: slope  corr")
for name, value in ratios.items():
    if value.std() < 1e-9:
        print(f"{name:32s} | {0:.3f}"); continue
    fits = [stats.linregress(value, ratios[r]) for r in ("authors", "C2: own 3D solver")]
    print(f"{name:32s} | {value.std():.3f}  | {fits[0].slope:15.2f}  {fits[0].rvalue:.3f} | {fits[1].slope:14.2f}  {fits[1].rvalue:.3f}")
