"""
Numerical analysis of the scale network: convergence, stability and other time integrators (notebook 09). CPU only, WORKERS cores at low priority.

  python study_integrators.py time          error and cost of every integrator with several step sizes, development lizards
  python study_integrators.py adaptive      the same for steps that adapt to the solution
  python study_integrators.py waves         stability and growth-rate error for single waves
  python study_integrators.py skins         stability on real skins, linearised at three ages
  python study_integrators.py space         error of the network against its number of values per scale, development lizards
  python study_integrators.py freeze        once, before the test of the best candidate (PROTOCOL_09.md)
  python study_integrators.py confirm       20 new lizards: present stepper against the new one; "confirm 3,0.333": reactions and diffusion faster and slower
  python study_integrators.py against_3D    the new stepper on the 60 lizards of notebook 08 that have 3D runs
  python study_integrators.py budget        size of every single error source, first 8 test lizards of notebook 08

Results: runs/integrators/<part>.npz. Error = colour error of the scale averages (E_sbs of the 2022 paper, percent) against the reference.
"""
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import paper_2022 as p22
import random_lizards as rl8
import skin_to_model as sm
import time_integrators as ti

OUT, P, WORKERS = Path("runs/integrators"), rl8.PARAMETERS, 6
DAYS = (16.0, 8.0, 4.0, 2.0)                                                 # long time steps; the first 100 days use a quarter of it, as in the tool
PROBLEMS = list(itertools.product((1, 2, 3), (0, 2, 4)))                     # development lizards x first start of every kind


def setup(group, number, spacing=1.25):
    """Skin, its model and a fresh System."""
    skin = rl8.load_skin(group, number)
    model = sm.SkinModel(skin.x, skin.y, skin.points[0, ..., 2], skin.points[-1, ..., 2], P, scales=skin.cells, spacing=spacing * sm.front_width(P))
    return skin, model


def solve(model, start, name, steps, **options):
    """Scale averages, seconds, and the counters (systems, triangular solves, factorisations)."""
    system, begin = ti.System(model.network, P, model.sigma, **options), time.perf_counter()
    c, _ = ti.run(system, model.network.start(start), steps, ti.INTEGRATORS[name])
    return np.stack([model.network.to_scales @ x for x in c]), time.perf_counter() - begin, (system.systems, system.triangular, system.factorised)


def colour_error(states, reference, skin):
    return 100 * p22.measures(states, reference, p22.neighbour_pairs(skin.cells, skin.points.shape[1:3]), skin.scored)[1]


def time_job(job):
    number, start, name, days = job
    skin, model = setup("development", number)
    return (job, *solve(model, skin.starts[start], name, sm.time_steps(P, days)))


def part_time():
    jobs = [(*problem, name, days) for problem in PROBLEMS for name in ti.INTEGRATORS for days in DAYS]
    jobs += [(*problem, *reference) for problem in PROBLEMS for reference in (("ARS443", 1.0), ("BDF3", 0.5))]
    jobs.sort(key=lambda job: job[3] / ti.INTEGRATORS[job[2]].solves)                                 # longest first
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        results = list(pool.map(time_job, jobs))
    np.savez(OUT / "time.npz", jobs=np.array([[*map(str, job)] for job, *_ in results]), seconds=[r[2] for r in results], counts=[r[3] for r in results],
             **{"/".join(map(str, job)): states for job, states, *_ in results})
    print(len(results), "runs,", round(sum(r[2] for r in results)), "s of computing")


ADAPTIVE = [(method, tolerance, longest) for method in ("BDF2", "BDF3", "Crank-Nicolson") for tolerance in (1e-2, 3e-3, 1e-3) for longest in (8.0, 16.0, 32.0)]


def adaptive_job(job):
    number, start, method, tolerance, longest = job
    skin, model = setup("development", number)
    system, begin = ti.System(model.network, P, model.sigma), time.perf_counter()
    c, lengths = ti.run_adaptive(system, model.network.start(skin.starts[start]), tolerance, method, longest=longest)
    seconds, reference = time.perf_counter() - begin, np.load(OUT / "time.npz")[f"{number}/{start}/BDF3/0.5"]
    return colour_error(np.stack([model.network.to_scales @ x for x in c]), reference, skin), len(lengths), system.systems, system.triangular, system.factorised, seconds


def part_adaptive():
    jobs = [(*problem, *choice) for problem in PROBLEMS for choice in ADAPTIVE]
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        results = np.array(list(pool.map(adaptive_job, jobs))).reshape(len(PROBLEMS), len(ADAPTIVE), 6)
    np.savez(OUT / "adaptive.npz", choices=np.array([[*map(str, c)] for c in ADAPTIVE]), results=results)
    for choice, r in zip(ADAPTIVE, results.transpose(1, 0, 2)):
        kinds = " / ".join(f"{r[i::3, 0].mean():.3f}" for i in range(3))
        print(f"{choice[0]:15s} tolerance {choice[1]:.0e}, longest step {choice[2]:3.0f} days: error {r[:, 0].mean():.3f}% (largest {r[:, 0].max():.2f}; by kind {kinds}), {r[:, 1].mean():.0f} steps, {r[:, 2].mean():.0f} systems, {r[:, 4].mean():.0f} factorisations")


# ---------------------------------------------------------------------------------------------------------------- stability
STEPS = np.geomspace(0.5, 200, 27)
EIGENVALUES = np.concatenate([[0], np.geomspace(1e-7, 0.06, 40)])            # diffusion operator, from the whole skin to the shortest wave a network can carry
STATES = {"pattern": (1, 1, 1), "switch": (1, 1, 0)}                         # all production terms between their limits; w at its limit: switch between green and black


def waves_job(name):
    """Largest growth factor per step among all waves that should decay, and error of the growth rate of the fastest pattern wave and of the green-black switch."""
    step, worst = ti.INTEGRATORS[name], np.zeros(len(STEPS))
    for growth, open, eigenvalue in itertools.product((1.0, 4.1), itertools.product((1, 0), repeat=3), EIGENVALUES):
        wave = ti.Wave(P, rl8.p22.SIGMA, eigenvalue, open, growth)
        if np.linalg.eigvals(wave.exact()).real.max() <= 0:
            worst = np.maximum(worst, [ti.growth_per_step(wave, step, h) for h in STEPS])
    error = []
    for open in STATES.values():
        waves = [ti.Wave(P, rl8.p22.SIGMA, e, open) for e in np.geomspace(1e-7, 1e-2, 200)]
        rates = [np.linalg.eigvals(w.exact()).real.max() for w in waves]
        fastest, rate = waves[int(np.argmax(rates))], max(rates)
        error.append([100 * (np.log(ti.growth_per_step(fastest, step, h)) / h / rate - 1) for h in STEPS])
    return worst, error


def part_waves():
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        worst, error = zip(*pool.map(waves_job, ti.INTEGRATORS))
    np.savez(OUT / "waves.npz", names=list(ti.INTEGRATORS), steps=STEPS, worst=worst, error=error, states=list(STATES))
    for name, w in zip(ti.INTEGRATORS, worst):
        bad = STEPS[np.array(w) > 1 + 1e-9]
        print(f"{name:15s} a wave that should decay grows " + (f"from steps of {bad.min():.0f} days" if len(bad) else "for no step up to 200 days"))


AGES, SKIN_STEPS = (300, 600, 1693), (4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 100.0)


def skins_job(job):
    """Growth factor per step on a real skin, linearised around its state at one age."""
    age, name, h = job
    skin, model = setup("development", 2)
    state = np.load(OUT / "skin_states.npz")[str(age)]
    system = ti.Linearised(model.network, P, model.sigma, state, age)
    return ti.growth_per_step(system, ti.INTEGRATORS[name], h, model.network.n)


def part_skins():
    skin, model = setup("development", 2)
    _, states = ti.run(ti.System(model.network, P, model.sigma), model.network.start(skin.starts[0]), sm.time_steps(P), ti.INTEGRATORS["BDF2"], keep=AGES)
    np.savez(OUT / "skin_states.npz", **{str(age): c for age, c in states.items()})
    jobs = [(age, "ARS443", 4.0) for age in AGES] + [(1693, name, h) for name in ti.INTEGRATORS if name != "Strang" for h in SKIN_STEPS]
    jobs += [(300, name, h) for name in ("Euler", "SBDF2", "BDF2", "BDF3") for h in SKIN_STEPS[:6]]
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        factors = list(pool.map(skins_job, jobs, chunksize=1))
    rates = [np.log(x) / 4 for x in factors[:len(AGES)]]                                             # exact growth rate per day, from an accurate method
    np.savez(OUT / "skins.npz", ages=AGES, rates=rates, jobs=np.array([[*map(str, job)] for job in jobs[len(AGES):]]), factors=factors[len(AGES):])
    print("fastest exact rate per day at the three ages:", np.round(rates, 4))
    for (age, name, h), x in zip(jobs[len(AGES):], factors[len(AGES):]):
        print(f"day {age}, {name:15s} step {h:4.0f} days: factor {x:7.3f}, exact {np.exp(rates[AGES.index(age)] * h):.3f}")


# ---------------------------------------------------------------------------------------------------------------- convergence in space, error budget
SPACINGS = {2.5: None, 1.75: "network 30", 1.25: "network 60", 0.875: "network 120", 0.625: None}    # node spacing / front width; names: already computed for notebook 08


def space_job(job):
    """Development lizard, first start of every kind: colour error of one network against ours, every pixel, and against 3D."""
    number, factor = job
    skin, model = setup("development", number, factor)
    full, judge = (np.load(rl8.path_of("development", number, part))[name][::2] for part, name in (("2D", "tensor"), ("3D", "3D")))
    if SPACINGS[factor]:
        states = np.load(rl8.path_of("development", number, "scale"))[SPACINGS[factor]][::2]
    else:
        states = np.stack([model.run(start)["scales"] for start in skin.starts[::2]])
    return [[colour_error(x, a, skin), colour_error(x, b, skin)] for x, a, b in zip(states, full, judge)]


def part_space():
    jobs = [(number, factor) for factor in sorted(SPACINGS) for number in range(8)]
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        errors = np.array(list(pool.map(space_job, jobs))).reshape(len(SPACINGS), 8, 3, 2)
    factors = np.array(sorted(SPACINGS))
    values = (rl8.rd.SCALE_SPACING / (factors * sm.front_width(P))) ** 2                              # values per complete scale
    np.savez(OUT / "space.npz", factors=factors, values=values, errors=errors)
    for v, e in zip(values, errors):
        print(f"{v:4.0f} values per scale: against every pixel {e[..., 0].mean():.2f}%, against 3D {e[..., 1].mean():.2f}%")
    print("order in the node spacing (against every pixel):", round(np.polyfit(np.log(factors), np.log(errors[..., 0].mean((1, 2))), 1)[0], 2))


def budget_job(number):
    """Test lizard with 3D on two grids, first start of every kind: size of every single error source, colour error in %."""
    skin, model = setup("test", number)
    data = {}
    for part in ("3D", "2D", "scale", "finer"):
        data.update(np.load(rl8.path_of("test", number, part)))
    rows = []
    for i in range(3):
        j, e = 2 * i, lambda a, b: colour_error(a, b, skin)
        exact_steps = solve(model, skin.starts[j], "BDF3", sm.time_steps(P, 1.0))[0]
        rows.append([e(data["network 60"][j], exact_steps), e(data["network 60"][j], data["tensor"][j]), 4 / 3 * e(data["tensor"][j], data["tensor finer"][i]),
                     e(data["tensor finer"][i], data["3D finer"][i]), 4 / 3 * e(data["3D"][j], data["3D finer"][i]), e(data["network 60"][j], data["3D finer"][i])])
    return rows


BUDGET = ("time steps of the tool", "60 values per scale instead of every pixel", "pixel grid of our 2D model", "2D instead of 3D", "grid of the 3D simulation", "tool against 3D, all together")


def part_budget():
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        errors = np.array(list(pool.map(budget_job, range(8))))                                      # (lizards, kinds of start, sources)
    np.savez(OUT / "budget.npz", names=BUDGET, errors=errors)
    for name, e in zip(BUDGET, errors.mean((0, 1))):
        print(f"{name:45s} {e:.2f}%")


# ---------------------------------------------------------------------------------------------------------------- test of the best candidate (PROTOCOL_09.md)
FILES = ("PROTOCOL_09.md", "time_integrators.py", "study_integrators.py", "skin_to_model.py", "subscale_network.py", "random_lizards.py", "paper_2022.py", "evidence.py")
TEST_LIZARDS = range(60, 80)


def confirm_job(job):
    """One run with the present stepper of the tool and with the new one, both against a reference. speed: factor for all reactions and the diffusion."""
    number, start, speed = job
    skin, model = setup("test", number)
    p, net = dict(P, gdt=speed * P["gdt"]), model.network
    averages = lambda c: np.stack([net.to_scales @ x for x in c])
    first = net.start(skin.starts[start])
    reference = averages(ti.run(ti.System(net, p, model.sigma), first, sm.time_steps(p, 1 / speed), ti.INTEGRATORS["BDF3"])[0])
    tool, new = ti.System(net, p, model.sigma), ti.System(net, p, model.sigma)
    a = averages(ti.run(tool, first, sm.time_steps(p), ti.INTEGRATORS["BDF2"])[0])
    c, lengths = ti.run_adaptive(new, first)
    return colour_error(a, reference, skin), colour_error(averages(c), reference, skin), tool.systems, new.systems, len(lengths), lengths.max(), new.rejected


def part_confirm(speeds="1"):
    speeds = [float(x) for x in speeds.split(",")]
    jobs = [(number, start, speed) for speed in speeds for number in TEST_LIZARDS for start in ((0, 2, 4) if speed == 1 else (0,))]
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        results = np.array(list(pool.map(confirm_job, jobs, chunksize=1)))
    np.savez(OUT / f"confirm_{'_'.join(f'{x:.2g}' for x in speeds)}.npz", jobs=np.array(jobs), results=results)
    for speed in speeds:
        r = results[[job[2] == speed for job in jobs]]
        print(f"speed x {speed:.2f}: {len(r)} runs, time error tool {r[:, 0].mean():.3f}% (largest {r[:, 0].max():.2f}), new {r[:, 1].mean():.3f}% ({r[:, 1].max():.2f}); systems {r[:, 2].mean():.0f} -> {r[:, 3].mean():.0f}, "
              f"largest ratio {(r[:, 3] / r[:, 2]).max():.2f}; {r[:, 4].mean():.0f} steps of at most {r[:, 5].max():.1f} days, {r[:, 6].sum():.0f} rejected")


def judge_job(number):
    """The new stepper on a lizard of notebook 08: colour error against 3D of all six starts, and that of the tool."""
    skin, model = setup("test", number)
    judge, tool = np.load(rl8.path_of("test", number, "3D"))["3D"], np.load(rl8.path_of("test", number, "scale"))["network 60"]
    rows = []
    for i, start in enumerate(skin.starts):
        c, _ = ti.run_adaptive(ti.System(model.network, P, model.sigma), model.network.start(start))
        rows.append((colour_error(tool[i], judge[i], skin), colour_error(np.stack([model.network.to_scales @ x for x in c]), judge[i], skin)))
    return rows


def part_against_3D():
    with ProcessPoolExecutor(WORKERS, initializer=os.nice, initargs=(10,)) as pool:
        errors = np.array(list(pool.map(judge_job, range(60), chunksize=1)))                          # (lizards, starts, (tool, new))
    np.savez(OUT / "against_3D.npz", errors=errors)
    print("colour error against 3D: tool", errors[..., 0].mean().round(3), "%, new", errors[..., 1].mean().round(3), "%")


def frozen():
    """Time of the freeze and the files that changed since."""
    record = json.loads((OUT / "freeze.json").read_text())
    return record["time"], [name for name, value in record["files"].items() if rl8.digest(name) != value]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "freeze":
        if (OUT / "freeze.json").exists():
            sys.exit("already frozen")
        (OUT / "freeze.json").write_text(json.dumps({"time": time.strftime("%F %T"), "files": {name: rl8.digest(name) for name in FILES}}, indent=1))
        sys.exit(print("frozen"))
    if sys.argv[1] in ("confirm", "against_3D") and frozen()[1]:
        sys.exit(f"changed since the freeze: {frozen()[1]}")
    {"time": part_time, "adaptive": part_adaptive, "waves": part_waves, "skins": part_skins, "space": part_space, "budget": part_budget, "confirm": part_confirm,
     "against_3D": part_against_3D}[sys.argv[1]](*sys.argv[2:])
