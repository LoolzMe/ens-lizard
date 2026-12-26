"""
Tests of the 4-day time steps in skin_to_model.py (PROTOCOL_07.md, notebook 07).

  python test_time_steps.py theory                 stability and growth-rate error of the time steppers, from the equations alone     (CPU, seconds)
  python test_time_steps.py order                  order of convergence on used-up skins                                                (CPU, 1 min)
  python test_time_steps.py cases juvenile         time error on new skins; also: shuffled, uniform, fast                                (CPU, 1 to 3 min each)
  python test_time_steps.py reference 0 ... 9      3D runs of the first new skins                                                         (GPU, 1 to 2 min each)
  python test_time_steps.py against_3D             old and new time steps against 3D                                                      (CPU, 1 min)
  python test_time_steps.py speed                  seconds on one CPU core; only on a quiet computer                                      (CPU, 1 min)

Results: runs/time_steps/*.npz. Test cases run only if the frozen files are unchanged (python test_time_steps.py freeze, once, before the test).
"""
import hashlib
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import drd_models as drd
import fast_rd
import paper_2022 as p22
import run_04_05 as earlier
import run_06_skins as rs
import skin_to_model as sm

OUT, PARAMETERS = Path("runs/time_steps"), earlier.PARAMETERS
FILES = ("PROTOCOL_07.md", "test_time_steps.py", "skin_to_model.py", "paper_2022.py", "subscale_network.py", "thin_layer_theory.py", "drd_models.py", "fast_rd.py", "physical_skin.py",
         "real_lizard.py", "rd3d_reference.py", "run_04_05.py", "run_06_skins.py", "explicit_rd.py", "fem3d.py")
# new skins: (kind, window or None, seed of the heights). Lattice seeds 0-55 and window seeds 0-31 are used up.
CASES = {"juvenile": [("skin", None, 56 + i) for i in range(20)] + [("patch", i, 100 + i) for i in range(20)],
         "shuffled": [("skin", None, 76 + i) for i in range(10)] + [("patch", 20 + i, 120 + i) for i in range(10)],
         "uniform": [("skin", None, 86 + i) for i in range(10)] + [("patch", i, 130 + i) for i in range(10)],
         "fast": [("skin", None, 96 + i) for i in range(5)] + [("patch", 10 + i, 140 + i) for i in range(5)]}
NEW_3D = [("skin", None, 56 + i) for i in range(5)] + [("patch", i, 100 + i) for i in range(5)]
STORED_3D = [("skin", None, n) for n in range(50, 56)] + [("patch", n, n) for n in range(23, 32)]     # 3D runs of notebook 06
WORKERS = 16


# ---------------------------------------------------------------------------------------------------------------- skins
def load_skin(kind, window, seed):
    if kind == "skin":
        return earlier.LatticeSkin(seed)
    import physical_skin as ps
    import real_lizard as rl
    import run_real_lizard as rr
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    return ps.RealPatch(lizard, ps.patch_windows(lizard)[window], rr.start_states(lizard, lizard.parameters), seed)


def make_model(skin, parameters=PARAMETERS):
    """The tool, with the scales of the skin instead of the ones it would find itself."""
    return sm.SkinModel(skin.x, skin.y, skin.points[0, ..., 2], skin.points[-1, ..., 2], parameters, scales=np.asarray(skin.cells).reshape(skin.points.shape[1:3]))


def start_of(skin, name, seed, parameters=PARAMETERS):
    """juvenile: the start pattern of the skin; shuffled: the same states, dealt out to the scales at random; uniform: the uniform steady state with 1% noise."""
    rng = np.random.default_rng(90000 + seed)
    if name == "shuffled":
        return skin.start[:, rng.permutation(skin.n_scales)]
    if name == "uniform":
        return drd.homogeneous_steady_state(parameters)[:, None] * (1 + 0.01 * rng.standard_normal(skin.start.shape))
    return skin.start


def score(states, reference, skin):
    """Wrong scales and E_sbs in percent."""
    return 100 * p22.measures(states, reference, p22.neighbour_pairs(skin.cells, skin.points.shape[1:3]), skin.scored)[:2]


# ---------------------------------------------------------------------------------------------------------------- time steppers
def old_steps(model, start, days=1.0):
    """The tool until now: backward Euler for diffusion and decay, explicit production, first order."""
    return model.network.simulate(start, model.parameters, model.sigma, dt=days)[0]


def plain_steps(model, start, days=4.0):
    """The stepper of notebook 06: second order, equal steps, all production terms from the two previous steps."""
    return p22.run_network(model.network, start, model.parameters, days)[0]


def ordered_steps(model, start, days=4.0):
    """The new stepper (w, u, v one after the other), but with equal steps."""
    total = model.parameters["finalTime"] - model.parameters["initTime"]
    n = int(round(total / days))
    return sm.simulate(model.network, start, model.parameters, model.sigma, np.full(n, total / n))[0]


def new_steps(model, start, days=None):
    """The tool now: w, u, v one after the other, 1-day steps for 100 days, then 4-day steps."""
    return model.run(start, days=days)["scales"]


SCHEMES = {"old": old_steps, "plain": plain_steps, "ordered": ordered_steps, "new": new_steps}


# ---------------------------------------------------------------------------------------------------------------- theory: one wave, 3 numbers
STATES = list(itertools.product((1, 0), repeat=3))                       # which production terms (u, v, w) are between their limits
SEQUENCE = np.array([[0, 0, 1], [1, 0, 1], [0, 0, 0]])                   # new scheme: u uses the new w; v uses the new u and w; w uses the expected u and v


def linear_model(p=PARAMETERS):
    """Couplings and decay per day, diffusion in grid units^2 per day (adult skin)."""
    couplings = p["gdt"] * np.array([[0, p["c1"], p["c2"]], [p["c4"], 0, p["c5"]], [p["c7"], p["c8"], 0]])
    diffusion = p["gdt"] * drd.diffusion_coefficients(p) * fast_rd.SIGMA_FLAT / drd.rd_length_per_grid_unit(p) ** 2
    return couplings, p["gdt"] * np.array([p["cu"], p["cv"], p["cw"]]), diffusion


def exact_rate(state, k):
    c, decay, diffusion = linear_model()
    return np.linalg.eigvals(np.diag(state) @ c - np.diag(decay + diffusion * k * k)).real.max()


def step_factor(scheme, days, state, k):
    """Largest growth factor of a wave in one step."""
    c, decay, diffusion = linear_model()
    c, loss = np.diag(state) @ c, np.diag(decay + diffusion * k * k)
    if scheme == "old":
        return np.abs(np.linalg.eigvals(np.linalg.solve(np.eye(3) + days * loss, np.eye(3) + days * c))).max()
    now = SEQUENCE * (scheme == "new")
    left = 1.5 * np.eye(3) + days * loss - days * c * now
    a, b = np.linalg.solve(left, 2 * np.eye(3) + 2 * days * c * (1 - now)), np.linalg.solve(left, 0.5 * np.eye(3) + days * c * (1 - now))
    return np.abs(np.linalg.eigvals(np.block([[a, -b], [np.eye(3), np.zeros((3, 3))]]))).max()


def part_theory():
    waves, steps = np.concatenate([[1e-6], np.geomspace(1e-3, 3, 160)]), np.concatenate([np.arange(1, 12.1, 0.5), np.arange(13, 61, 1.0)])
    schemes, out = ("old", "plain", "new"), {}
    rates = np.array([[exact_rate(s, k) for k in waves] for s in STATES])
    # largest growth factor, over all waves that should decay, for every state and step
    worst = np.array([[[max([step_factor(n, h, s, k) for k, r in zip(waves, rates[i]) if r <= 0], default=0) for h in steps] for i, s in enumerate(STATES)] for n in schemes])
    for i, n in enumerate(schemes):
        bad = steps[(worst[i] > 1 + 1e-9).any(0)]
        print(f"{n:6s} a wave that should decay grows for steps from", f"{bad.min():.1f} days" if len(bad) else f"- none up to {steps.max():.0f} days")
    fine, error = np.arange(0.25, 8.01, 0.25), {}
    for label, state in (("pattern", (1, 1, 1)), ("switch", (1, 1, 0))):
        k = waves[rates[STATES.index(state)].argmax()]
        r = rates[STATES.index(state)].max()
        error[label] = np.array([[100 * (np.log(step_factor(n, h, state, k)) / h / r - 1) for h in fine] for n in schemes])
        print(f"{label}: grows by {r:.4f} per day; error of this rate: old, 1 day {error[label][0, 3]:+.1f}%; plain, 4 days {error[label][1, 15]:+.1f}%; new, 4 days {error[label][2, 15]:+.1f}%")
    np.savez(OUT / "theory.npz", steps=steps, worst=worst, schemes=schemes, states=np.array(STATES), fine=fine, pattern=error["pattern"], switch=error["switch"], waves=waves, rates=rates)


# ---------------------------------------------------------------------------------------------------------------- order of convergence (used-up skins)
ORDER_STEPS = {"old": (4.0, 2.0, 1.0, 0.5), "plain": (8.0, 4.0, 2.0, 1.0, 0.5, 0.25), "ordered": (16.0, 8.0, 4.0, 2.0, 1.0), "new": (8.0, 4.0, 2.0, 1.0)}
ORDER_SKINS = [("skin", None, 1), ("skin", None, 5), ("patch", 2, 2)]


def order_job(job):
    (kind, window, seed), start_name, scheme, days = job
    skin = load_skin(kind, window, seed)
    states = SCHEMES[scheme](make_model(skin), start_of(skin, start_name, seed), days)
    return states, skin.scored


def part_order():
    jobs = [(s, name, scheme, days) for name in ("juvenile", "uniform") for s in ORDER_SKINS for scheme, days in [("new", 0.25)] + [(n, d) for n in ORDER_STEPS for d in ORDER_STEPS[n]]]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = dict(zip(jobs, pool.map(order_job, jobs)))
    out = {}
    for name in ("juvenile", "uniform"):
        for scheme, steps in ORDER_STEPS.items():
            errors = []
            for days in steps:
                rows = []
                for s in ORDER_SKINS:
                    (states, use), (reference, _) = results[s, name, scheme, days], results[s, name, "new", 0.25]
                    rows.append(np.sqrt(((states - reference)[:, use] ** 2).mean()))
                errors.append(np.mean(rows))
            out[f"{name}_{scheme}"] = np.array([steps, errors])
            print(f"{name:9s} {scheme:8s} rms error " + ", ".join(f"{d:g} d: {e:.1e}" for d, e in zip(steps, errors)) + f" | order {np.polyfit(np.log(steps), np.log(errors), 1)[0]:.2f}", flush=True)
    np.savez(OUT / "order.npz", **out)


# ---------------------------------------------------------------------------------------------------------------- time error on new skins
def case_job(job):
    name, (kind, window, seed) = job
    p = dict(PARAMETERS, gdt=3 * PARAMETERS["gdt"]) if name == "fast" else PARAMETERS                  # fast: kinetics and diffusion three times faster
    skin = load_skin(kind, window, seed)
    model, start = make_model(skin, p), start_of(skin, name, seed, p)
    out = {"tiny": new_steps(model, start, sm.time_steps(p)[-1] / 8), "scored": skin.scored, "values_per_scale": model.network.n / skin.n_scales}
    for scheme in SCHEMES:
        out[scheme] = SCHEMES[scheme](model, start)
        out[f"score_{scheme}"] = score(out[scheme], out["tiny"], skin)
    return out


def part_cases(name):
    begin = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(case_job, [(name, case) for case in CASES[name]]))
    scores = {scheme: np.array([r[f"score_{scheme}"] for r in results]) for scheme in SCHEMES}
    np.savez_compressed(OUT / f"cases_{name}.npz", scored=np.array([r["scored"].sum() for r in results]), values_per_scale=np.array([r["values_per_scale"] for r in results]), **scores)
    print(f"{name}: {len(results)} new skins, {time.time() - begin:.0f} s")
    for scheme, v in scores.items():
        print(f"  {scheme:8s} wrong scales {v[:, 0].mean():.2f}%, E_sbs {v[:, 1].mean():.3f}% (largest {v[:, 1].max():.2f})")


# ---------------------------------------------------------------------------------------------------------------- against 3D
def part_reference(numbers):
    """3D runs with the stepper of notebook 06 (RKL2, 4 days)."""
    import explicit_rd as er
    import fem3d
    for number in numbers:
        kind, window, seed = NEW_3D[number]
        path = OUT / f"reference_{kind}_{seed:03d}.npz"
        if path.exists():
            continue
        skin = load_skin(kind, window, seed)
        layers = skin.points.shape[0]
        stiffness, mass = fem3d.assemble(skin.points)
        c, seconds = p22.run_pixels(er.from_stiffness(stiffness, mass), skin.start[:, np.tile(skin.cells, layers)].T, PARAMETERS, 4.0)
        np.savez(path, states=p22.average_over_scales(c, np.tile(skin.cells, layers), mass, skin.n_scales), seconds=seconds)
        print(f"{path.stem}: {seconds:.0f} s", flush=True)


def job_3D(case):
    kind, window, seed = case
    skin = load_skin(kind, window, seed)
    path = OUT / f"reference_{kind}_{seed:03d}.npz"
    reference = np.load(path)["states"] if case in NEW_3D else np.load(f"runs/paper_test/{kind}_{seed:03d}.npz")["3D"]
    model = make_model(skin)
    return [score(SCHEMES[scheme](model, skin.start), reference, skin) for scheme in ("old", "plain", "new")] + [score(new_steps(model, skin.start, 0.5), reference, skin)]


def part_against_3D():
    cases = STORED_3D + NEW_3D
    with ProcessPoolExecutor(WORKERS) as pool:
        scores = np.array(list(pool.map(job_3D, cases)))                                             # (skins, schemes, 2)
    np.savez(OUT / "against_3D.npz", scores=scores, schemes=("old", "plain", "new", "tiny"), is_new=np.array([c in NEW_3D for c in cases]), kind=np.array([c[0] for c in cases]))
    for i, scheme in enumerate(("old", "plain", "new", "tiny")):
        print(f"{scheme:6s} against 3D, {len(cases)} skins: wrong scales {scores[:, i, 0].mean():.2f}%, E_sbs {scores[:, i, 1].mean():.2f}%")


# ---------------------------------------------------------------------------------------------------------------- speed
def part_speed():
    rows = []
    for case in CASES["juvenile"][:3] + CASES["juvenile"][20:23]:
        skin = load_skin(*case)
        model, row = make_model(skin), []
        for scheme in ("old", "plain", "new"):
            seconds = []
            for _ in range(2):
                begin = time.perf_counter()
                SCHEMES[scheme](model, skin.start)
                seconds.append(time.perf_counter() - begin)
            row.append(min(seconds))
        rows.append(row)
        print(case, "old, plain, new:", np.round(row, 2), "s", flush=True)
    np.savez(OUT / "speed.npz", seconds=np.array(rows), schemes=("old", "plain", "new"))


# ---------------------------------------------------------------------------------------------------------------- freeze
def digest(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def frozen():
    """Time of the freeze and the files that changed since."""
    record = json.loads((OUT / "freeze.json").read_text())
    return record["time"], [n for n, v in record["files"].items() if digest(n) != v]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    part, rest = sys.argv[1], sys.argv[2:]
    if part == "freeze":
        if (OUT / "freeze.json").exists():
            sys.exit("already frozen")
        (OUT / "freeze.json").write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {n: digest(n) for n in FILES}}, indent=1))
        print("frozen")
        sys.exit()
    if part in ("cases", "reference", "against_3D", "speed"):                                         # test cases
        changed = frozen()[1]
        if changed:
            sys.exit(f"changed since the freeze: {changed}")
    if part == "cases":
        part_cases(rest[0])
    elif part == "reference":
        part_reference([int(n) for n in rest])
    else:
        {"theory": part_theory, "order": part_order, "against_3D": part_against_3D, "speed": part_speed}[part]()
