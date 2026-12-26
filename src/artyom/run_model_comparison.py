"""
Runs every model of geometry_models.MODELS on a set of skins, following PROTOCOL_03.md.

  python run_model_comparison.py calibrate   scalars from pure diffusion (Run A probe) and from Run A's pattern
  python run_model_comparison.py dev         skins 0-9
  python run_model_comparison.py freeze      records the hashes of code and calibration
  python run_model_comparison.py test        skins 10-29; refuses to run if anything changed after the freeze

Predictions only are written here (no 3D result of the test skins is read). Scoring: comparison_scores.py.
Needs the GPU environment. Results: runs/comparison/*.npz (finished models and skins are skipped).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

import diffusion_probe as probe
import drd_models as drd
import fem3d
import geometry_models as gm
import rd3d_reference as rd

RUNS = Path("runs")
OUT = RUNS / "comparison"
OUT.mkdir(exist_ok=True)
CALIBRATION = OUT / "calibration.json"
FREEZE = OUT / "freeze.json"
FROZEN_FILES = ["geometry_models.py", "fem3d.py", "drd_models.py", "rd3d_reference.py", "run_model_comparison.py",
                "comparison_scores.py", "runs/comparison/calibration.json"]
MULTIPLIERS = 2.0 ** np.arange(-1, 1.01, 0.25)          # same 9 values for every model, relative to its diffusion scalar
EXTRA = ["10: adjoint sensitivity", "11: Ising"]
PARAMETERS = drd.read_control_file(RUNS / "A_authors_example" / "controlFile.txt")
LENGTH = drd.rd_length_per_grid_unit(PARAMETERS)


def load_skin(directory):
    return gm.Skin(rd.read_vtk_structured_grid(directory / "grid_input.vtk")["points"])


def initial_scales():
    reference = rd.read_vtk_structured_grid(RUNS / "A_authors_example" / "grid_input.vtk")
    skin = gm.Skin(reference["points"])
    return rd.scale_states(reference["points"], reference["fields"], skin.cores.reshape(skin.thickness.shape), gm.N).T


def context(skin_a):
    result = {"parameters": PARAMETERS, "sigma_2d": 0.51, "lag_rate": 280.0, "lag_steps": 40, "landscape_unit": 1.0}
    stiffness = gm.model_landscape(skin_a, result).stiffness
    result["landscape_unit"] = 18.0 / -stiffness[skin_a.neighbours].mean()       # same mean coupling as model 1a on Run A
    modes = OUT / "pod_modes.npy"
    if modes.exists():
        result["pod_modes"] = np.load(modes)
    return result


def diffusion_scalar(model, skin):
    """sigma for which the model's tracer experiment matches the authors' 3D probe on Run A (growth 1, no reactions)."""
    centres = skin.centres
    inner = ((centres[:, 0] > skin.x.min() + 100) & (centres[:, 0] < skin.x.max() - 100)
             & (centres[:, 1] > skin.y.min() + 100) & (centres[:, 1] < skin.y.max() - 100))
    sources, steps = probe.choose_sources(centres, inner)
    data = np.load(RUNS / "P_diffusion_probe_A_growth1" / "fractions.npz")
    select = [np.concatenate([sources[k], np.nonzero(np.any([steps[s] == 1 for s in sources[k]], axis=0))[0]]) for k in range(3)]
    values = lambda fractions: np.concatenate([fractions[:, k][:, select[k]] for k in range(3)], axis=1)
    target = values(data["fractions"])
    reach, n_steps = 2.0, 302                                                     # simulate at sigma = 2, read at scaled times
    curve = model.tracer_fractions(sources, [reach * 0.25 * PARAMETERS["gdt"] / LENGTH ** 2], n_steps)[0]
    sigmas = np.geomspace(0.1, 2.0, 600)
    errors = []
    for sigma in sigmas:
        at = sigma / reach * data["iterations"]
        low = np.floor(at).astype(int); high = np.minimum(low + 1, n_steps)
        model_values = (1 - (at - low))[:, None, None] * curve[low] + (at - low)[:, None, None] * curve[high]
        errors.append(np.sqrt(np.mean((values(model_values) - target) ** 2)))
    best = int(np.argmin(errors))
    return float(sigmas[best]), float(errors[best])


def extend_scan(model, start_states, target, sigmas, states, errors, limit=8):
    """If the best value lies at an end of the scan, continue in that direction with the same spacing until it does not."""
    for _ in range(limit):
        best = int(np.argmin([error[0] for error in errors]))
        if 0 < best < len(sigmas) - 1:
            break
        new = sigmas[0] / 2 ** 0.25 if best == 0 else sigmas[-1] * 2 ** 0.25
        value = model.simulate(start_states, PARAMETERS, [new])
        error = rd.scale_by_scale_error(value[0], target)
        if best == 0:
            sigmas, states, errors = np.append(new, sigmas), np.concatenate([value, states]), [error] + list(errors)
        else:
            sigmas, states, errors = np.append(sigmas, new), np.concatenate([states, value]), list(errors) + [error]
    return sigmas, states, errors


def calibrate():
    start_states = initial_scales()
    skin = load_skin(RUNS / "A_authors_example")
    settings = context(skin)
    result = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    target = np.load(RUNS / "reduced_models_results.npz")["states_3d_a"]
    if "pod_modes" not in settings:
        model = gm.field_3d(skin, settings)
        model.simulate(start_states, PARAMETERS, [0.51], save_times=(300, 400, 600, 1000, 1600))
        snapshots = list(model.snapshots.values())
        modes, energy = gm.extract_snapshot_modes(skin, snapshots)
        np.save(OUT / "pod_modes.npy", modes)
        settings["pod_modes"] = modes
        result["pod_energy"] = float(energy)
        print("snapshot modes keep", energy, "of the variance", flush=True)
    for name, build in gm.MODELS.items():
        if name in result:
            continue
        begin = time.time()
        model = build(skin, settings)
        diffusion, misfit = diffusion_scalar(model, skin)
        sigmas = diffusion * MULTIPLIERS
        states = model.simulate(start_states, PARAMETERS, sigmas)
        errors = [rd.scale_by_scale_error(value, target) for value in states]
        sigmas, states, errors = extend_scan(model, start_states, target, sigmas, states, errors)
        best = int(np.argmin([error[0] for error in errors]))
        result[name] = {"diffusion_scalar": diffusion, "diffusion_misfit": misfit, "pattern_scalar": float(sigmas[best]),
                        "sigmas": sigmas.tolist(), "run_a_errors": [float(error[0]) for error in errors],
                        "run_a_mismatch": [float(error[1]) for error in errors], "seconds": time.time() - begin}
        np.save(OUT / f"run_a_{name.split(':')[0].replace(' ', '_')}.npy", states)
        CALIBRATION.write_text(json.dumps(result, indent=1))
        print(f"{name:32s} diffusion sigma {diffusion:.3f} (rms {misfit:.4f}) | Run A best {sigmas[best]:.3f}: "
              f"E_sbs {100 * errors[best][0]:.1f}% | {time.time() - begin:.0f} s", flush=True)
        cp.get_default_memory_pool().free_all_blocks()


def predict(split):
    directories = {"dev": [RUNS / f"C_heterogeneous_seed_{seed:03d}" for seed in range(10)],
                   "test": [RUNS / f"T_test_seed_{seed:03d}" for seed in range(10, 30)]}[split]
    if split == "test":
        frozen = json.loads(FREEZE.read_text())
        changed = [name for name, value in frozen["files"].items() if file_hash(name) != value]
        if changed:
            raise SystemExit(f"changed after the freeze: {changed}")
    calibration = json.loads(CALIBRATION.read_text())
    start_states = initial_scales()
    skin_a = load_skin(RUNS / "A_authors_example")
    settings = context(skin_a)
    for directory in directories:
        skin = None
        for name, build in gm.MODELS.items():
            key = name.split(":")[0].replace(" ", "_")
            path = OUT / f"{directory.name}_{key}.npz"
            if path.exists():
                continue
            skin = skin or load_skin(directory)
            begin = time.time()
            model = build(skin, settings)
            numbers = calibration[name]
            sigmas = [numbers["diffusion_scalar"], numbers["pattern_scalar"]]
            if sigmas[0] == sigmas[1]:
                states = np.repeat(model.simulate(start_states, PARAMETERS, sigmas[:1]), 2, axis=0)
            else:
                states = model.simulate(start_states, PARAMETERS, sigmas)
            extra = {}
            if isinstance(model, gm.Reduced) and model.basis is None and len(model.mass) == gm.N and not callable(model.stiffness):
                extra = {"stiffness": model.stiffness, "volumes": model.mass}
            np.savez(path, states=states, seconds=time.time() - begin, **extra)
            cp.get_default_memory_pool().free_all_blocks()
            print(directory.name, name, f"{time.time() - begin:.0f} s", flush=True)
    run_a_based(split, directories, calibration, start_states, skin_a, settings)


def run_a_based(split, directories, calibration, start_states, skin_a, settings):
    """Models 10 and 11, built on the conductances of model 1a."""
    path = OUT / f"{split}_run_a_based.npz"
    if path.exists():
        return
    reduced_a = gm.model_fick_jacobs(skin_a, settings)
    files = [np.load(OUT / f"{directory.name}_1a.npz") for directory in directories]
    skins = [gm.Reduced(f["stiffness"], f["volumes"], np.eye(gm.N), np.eye(gm.N), np.eye(gm.N)) for f in files]
    adjoint = {kind: gm.adjoint_prediction(reduced_a, skins, start_states, PARAMETERS, calibration["1a: Fick-Jacobs, per scale"][f"{kind}_scalar"])
               for kind in ("diffusion", "pattern")}
    conductance = lambda reduced: np.clip(-reduced.stiffness, 0, None) * (1 - np.eye(gm.N))
    target = np.load(RUNS / "reduced_models_results.npz")["states_3d_a"]
    ising_a, ising, best = gm.ising_prediction(conductance(reduced_a), [conductance(s) for s in skins], start_states, target,
                                               reduced_a.mass, [s.mass for s in skins])
    np.savez(path, adjoint_a=np.array([adjoint["diffusion"][0], adjoint["pattern"][0]]),
             adjoint=np.stack([adjoint["diffusion"][1], adjoint["pattern"][1]], axis=1), ising_a=ising_a, ising=np.array(ising), ising_parameters=best)
    print("models 10 and 11 done; Ising (mismatch on Run A, B, J1, H):", best, flush=True)


def file_hash(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "calibrate":
        calibrate()
    elif action == "freeze":
        FREEZE.write_text(json.dumps({"time": time.strftime("%F %T"), "files": {name: file_hash(name) for name in FROZEN_FILES}}, indent=1))
        print(FREEZE.read_text())
    else:
        predict(action)
