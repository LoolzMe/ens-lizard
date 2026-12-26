"""Convergence of our own 3D solver on the Run A skin: sideways grid x2 (same surfaces, bilinear interpolation), time step / 2, and the
border-to-border diffusion response on the 2x grid (skin 5 vs Run A). GPU environment. Writes runs/comparison/own_convergence.npz."""
import time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import fem3d, diffusion_probe as probe
import geometry_models as gm, rd3d_reference as rd, run_model_comparison as run

def refined(points):
    x, y = points[0, 0, :, 0], points[0, :, 0, 1]
    fx, fy = np.linspace(x[0], x[-1], 2 * len(x) - 1), np.linspace(y[0], y[-1], 2 * len(y) - 1)
    fx[::2], fy[::2] = x, y
    gy, gx = np.meshgrid(fy, fx, indexing="ij")
    z = [RegularGridInterpolator((y, x), layer[..., 2])(np.stack([gy, gx], -1)) for layer in points]
    return np.stack([np.stack([gx, gy, h], -1) for h in z])

u = run.initial_scales(); out = {}
a = run.load_skin(run.RUNS / "A_authors_example"); b = run.load_skin(run.RUNS / "C_heterogeneous_seed_005")
fine = {"a": gm.Skin(refined(a.points)), "b": gm.Skin(refined(b.points))}
for name, skin, dt in (("base", a, 1.0), ("half_dt", a, 0.5), ("fine_grid", fine["a"], 1.0)):
    t = time.time(); model = gm.field_3d(skin, {})
    out[name] = model.simulate(u, run.PARAMETERS, [0.511, 0.722], dt)
    print(name, f"{time.time() - t:.0f} s", *["E_sbs %.2f%% mismatch %.1f%%" % tuple(100 * np.array(rd.scale_by_scale_error(out[name][i], out["base"][i]))) for i in (0, 1)], flush=True)
c = a.centres; inner = (c[:, 0] > a.x.min() + 100) & (c[:, 0] < a.x.max() - 100) & (c[:, 1] > a.y.min() + 100) & (c[:, 1] < a.y.max() - 100)
sources, steps = probe.choose_sources(c, inner); pairs = [(k, j) for k in range(3) for s in sources[k] for j in np.nonzero(steps[s] == 1)[0]]
rate = 4 * 0.25 * run.PARAMETERS["gdt"] / run.LENGTH ** 2 * 0.511
ratio = {}
for label, (p, q) in {"coarse": (a, b), "fine": (fine["a"], fine["b"])}.items():
    m = [
         (lambda f: np.array([f[k, j] for k, j in pairs]))(gm.field_3d(s, {}).tracer_fractions(sources, [rate], 21)[0][-1]) for s in (p, q)]
    ratio[label] = np.log(m[1] / m[0]); print(label, "spread of log ratio %.4f" % ratio[label].std(), flush=True)
print("fine vs coarse: slope %.3f corr %.4f" % (np.polyfit(ratio["coarse"], ratio["fine"], 1)[0], np.corrcoef(ratio["coarse"], ratio["fine"])[0, 1]))
np.savez(run.OUT / "own_convergence.npz", **out, **{f"ratio_{k}": v for k, v in ratio.items()})
