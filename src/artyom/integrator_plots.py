"""Figures and tables of notebook 09 (numerical analysis of the scale network). Orange: the tool, blue: the new stepper, grey: everything else."""
import matplotlib.pyplot as plt
import numpy as np

import evidence as ev
import study_integrators as st
import time_integrators as ti
from evidence_plots import GREY, INK, OURS, PAPER

NAME = {"Euler": "Euler", "SBDF2": "BDF2, old values", "BDF2": "BDF2, newest values (tool)", "BDF2 implicit": "BDF2, fully implicit", "BDF3": "BDF3, newest values", "SBDF3": "BDF3, old values",
        "Crank-Nicolson": "Crank–Nicolson", "ARS222": "Runge–Kutta, order 2", "ARS443": "Runge–Kutta, order 3", "Strang": "splitting"}
COLOUR = {name: {"BDF2": PAPER, "BDF3": OURS}.get(name, "#9a9a9a") for name in NAME}
KINDS = {0: "Juvenile spots", 2: "Random colours", 4: "Nearly uniform"}


def load(name):
    return np.load(st.OUT / f"{name}.npz")


# ---------------------------------------------------------------------------------------------------------------- time scales
def ruler_figure():
    """Why explicit steps are hopeless: all time scales of the problem on one line."""
    _, model = st.setup("development", 1)
    system, p = ti.System(model.network, st.P, model.sigma), st.P
    largest = ti.sparse_linalg.eigsh(model.network.stiffness, k=1, M=model.network.mass.tocsc(), which="LM", return_eigenvectors=False)[0]
    diffusion = lambda k: 1 / (system.day * system.diffusion[k] * largest * system.growth(225.0))
    marks = [(diffusion(2), "shortest wave\nof w spreads out", 1), (diffusion(0), "shortest wave\nof u, v", -1), (1 / 0.2428, "fastest\nreaction", 1), (17.1, "green-black\nswitch", -1), (22.8, "pattern\ngrows", 1),
             (1 / p["gParam1"], "skin\ngrows", -1), (1468, "whole\nsimulation", 1)]
    fig, axis = plt.subplots(figsize=(13, 3.1))
    axis.axhline(0, color=INK, linewidth=2)
    for x, text, side in marks:
        axis.plot([x, x], [0, 0.35 * side], color=GREY, linewidth=1)
        axis.plot(x, 0, "o", color=INK, markersize=8)
        axis.text(x, 0.4 * side, text, ha="center", va="bottom" if side > 0 else "top")
    axis.axvspan(1e-4, 2 * diffusion(2), color="#e02020", alpha=0.12, linewidth=0)
    axis.text(1.3e-4, -0.35, f"steps an explicit method\nmay take: below {2 * diffusion(2) * 24 * 60:.0f} minutes", va="top", color="#b01010")
    axis.axvspan(4, 16, color=OURS, alpha=0.18, linewidth=0)
    axis.text(8, -1.0, "steps we take: 4 to 16 days", ha="center", color=OURS)
    axis.set(xscale="log", xlim=(1e-4, 4000), ylim=(-1.1, 1.05), yticks=[], xticks=[1 / 1440, 1 / 24, 1, 10, 100, 1000])
    axis.set_xticklabels(["1 minute", "1 hour", "1 day", "10 days", "100 days", "1,000 days"])
    axis.minorticks_off()
    for side in ("left", "bottom"):
        axis.spines[side].set_visible(False)
    print(f"stiffness: the slowest and the fastest process differ by a factor of {1468 / diffusion(2):,.0f}; an explicit method would need {1468 / (2 * diffusion(2)):,.0f} steps")


# ---------------------------------------------------------------------------------------------------------------- stability
def stability_figure():
    """Left: single waves that should decay. Right: the adult skin itself."""
    waves, skins = load("waves"), load("skins")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"wspace": 0.24})
    shown = ("SBDF3", "SBDF2", "ARS222", "Crank-Nicolson", "BDF3", "BDF2")
    style = {"SBDF3": ":", "SBDF2": "--", "ARS222": "-.", "Crank-Nicolson": (0, (6, 2))}
    for name in shown:
        axes[0].plot(waves["steps"], waves["worst"][list(waves["names"]).index(name)], color=COLOUR[name], linestyle=style.get(name, "-"), linewidth=3 if name in ("BDF2", "BDF3") else 2, label=NAME[name])
    rate = float(skins["rates"][list(skins["ages"]).index(1693)])
    jobs, factors = skins["jobs"], skins["factors"]
    for name in shown:
        rows = [(float(h), f) for (age, n, h), f in zip(jobs, factors) if age == "1693" and n == name]
        x, y = np.array(sorted(rows)).T
        axes[1].plot(x, y / np.exp(rate * x), color=COLOUR[name], linestyle=style.get(name, "-"), linewidth=3 if name in ("BDF2", "BDF3") else 2, marker="o", markersize=5)
    for axis in axes:
        axis.axhline(1, color=INK, linewidth=1.2)
        axis.axvspan(4, 16, color=OURS, alpha=0.12, linewidth=0)
        axis.set(xscale="log", xticks=[1, 2, 4, 8, 16, 32, 64, 128], xlabel="time step, days")
        axis.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
        axis.minorticks_off()
        axis.grid(axis="y", color="0.92")
    axes[0].set(ylim=(0.5, 2.5), xlim=(1, 200), ylabel="growth per step of a wave\nthat should fade", title="A  Theory: single waves")
    axes[1].set(ylim=(0.8, 2.5), xlim=(3.5, 110), ylabel="growth per step of the fastest disturbance,\ncompared with the exact value", title="B  A real adult skin")
    axes[0].text(1.1, 1.05, "above this line: false growth, unstable", color=INK)
    axes[0].legend(loc="upper left", fontsize=10.5)
    axes[1].text(8, 0.84, "steps we take", color=OURS, ha="center")


def stability_table():
    waves, skins, limits = load("waves"), load("skins"), load("limits")["limits"]
    rate = float(skins["rates"][list(skins["ages"]).index(1693)])
    print(f"{'':30s}{'false growth of waves':26s}{'false growth on a':22s}{'growth of the pattern':26s}{'linear systems':16s}\n{'':30s}{'from steps of':26s}{'real skin from':22s}{'with 4-day steps, error':26s}{'per step':16s}\n" + "-" * 118)
    four = int(np.argmin(abs(waves["steps"] - 4)))
    for i, name in enumerate(waves["names"]):
        rows = sorted((float(h), f) for (age, n, h), f in zip(skins["jobs"], skins["factors"]) if age == "1693" and n == name)
        real = [h for h, f in rows if f > 1.02 * np.exp(rate * h)]
        print(f"{NAME[name]:30s}{(f'{limits[i]:.0f} days' if np.isfinite(limits[i]) else 'never (up to 400)'):26s}{('-' if not rows else f'{real[0]:.0f} days' if real else 'never (up to 100)'):22s}{waves['error'][i][0][four]:+6.1f}%{'':19s}{ti.INTEGRATORS[name].solves:<16d}")


# ---------------------------------------------------------------------------------------------------------------- error against step and cost
class TimeRuns:
    """Results of study_integrators.py time: errors in % against BDF3 with half-day steps, and the numbers of linear systems."""

    def __init__(self):
        data = load("time")
        jobs = [tuple(job) for job in data["jobs"]]
        counts, states = dict(zip(jobs, data["counts"])), {job: data["/".join(job)] for job in jobs}
        skins = {number: st.rl8.load_skin("development", number) for number in {p[0] for p in st.PROBLEMS}}
        key = lambda problem, name, days: tuple(map(str, (*problem, name, days)))
        self.error = {(p, name, days): st.colour_error(states[key(p, name, days)], states[key(p, "BDF3", 0.5)], skins[p[0]])
                      for p in st.PROBLEMS for name, days in [(n, d) for n in ti.INTEGRATORS for d in st.DAYS] + [("ARS443", 1.0)]}
        self.systems = {(name, days): np.mean([counts[key(p, name, days)][0] for p in st.PROBLEMS]) for name in ti.INTEGRATORS for days in st.DAYS}

    def mean(self, name, days):
        return np.mean([self.error[p, name, days] for p in st.PROBLEMS])


def percent_axis(axis, ticks=(0.01, 0.1, 1, 10)):
    axis.set_yticks(ticks, [f"{x:g}%" for x in ticks])
    axis.grid(axis="y", color="0.92")
    axis.minorticks_off()


def time_figure(runs):
    """Left: error against step. Right: error against cost."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5), sharey=True, gridspec_kw={"wspace": 0.06})
    days = np.array(st.DAYS)
    grey = {"Strang": "splitting", "SBDF3": "BDF3, old values", "Euler": "Euler", "ARS443": "Runge–Kutta, order 3", "ARS222": "Runge–Kutta, order 2", "Crank-Nicolson": "Crank–Nicolson", "BDF2 implicit": "BDF2, fully implicit"}
    for name in ("Strang", "SBDF3", "Euler", "ARS443", "ARS222", "BDF2 implicit", "Crank-Nicolson", "BDF2", "BDF3"):
        errors, bold = [runs.mean(name, d) for d in days], name in ("BDF2", "BDF3")
        axes[0].loglog(days, errors, "o-", color=COLOUR[name], linewidth=3 if bold else 1.5, markersize=7 if bold else 5, zorder=3 if bold else 2)
        axes[1].loglog([runs.systems[name, d] for d in days], errors, "o-", color=COLOUR[name], linewidth=3 if bold else 1.5, markersize=7 if bold else 5, zorder=3 if bold else 2)
        if not bold:
            shift = {"ARS222": 1.28, "ARS443": 0.86, "SBDF3": 1.12, "Strang": 0.9}.get(name, 1)
            axes[0].text(days[0] * 1.08, errors[0] * shift, grey[name], va="center", fontsize=10.5, color="#6b6b6b")
    a = load("adaptive")
    rows = [i for i, c in enumerate(a["choices"]) if c[0] == "BDF3" and c[2] == "16.0"]
    x, y = a["results"][:, rows, 2].mean(0), a["results"][:, rows, 0].mean(0)
    axes[1].loglog(x, y, "D-", color=OURS, markerfacecolor="white", markeredgewidth=2.2, linewidth=2, markersize=8, zorder=4)
    axes[1].annotate("BDF3 with\nadaptive steps", (x[-1], y[-1]), xytext=(4, -46), textcoords="offset points", ha="left", color=OURS, fontweight="bold")
    axes[0].text(2.0, runs.mean("BDF2", 2.0) * 1.35, "tool", color=PAPER, fontweight="bold", ha="right")
    axes[0].text(2.0, runs.mean("BDF3", 2.0) * 0.62, "BDF3", color=OURS, fontweight="bold", ha="right")
    axes[1].plot(runs.systems["BDF2", 4.0], runs.mean("BDF2", 4.0), "o", markersize=15, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5, zorder=5)
    axes[1].annotate("the tool now", (runs.systems["BDF2", 4.0], runs.mean("BDF2", 4.0)), xytext=(14, 8), textcoords="offset points")
    axes[0].set(xlim=(1.5, 48), xticks=days[::-1], xlabel="long time step, days", ylabel="error from the time steps (colour error)", title="A  Error against step length")
    axes[0].set_xticklabels([f"{d:.0f}" for d in days[::-1]])
    axes[1].set(xticks=[300, 500, 1000, 2000, 5000, 10000], xlabel="cost: number of linear systems to solve", title="B  Error against cost (lower left is better)")
    axes[1].set_xticklabels(["300", "500", "1,000", "2,000", "5,000", "10,000"])
    for axis in axes:
        percent_axis(axis)
        axis.minorticks_off()


def time_table(runs):
    print("Mean error from the time steps in % (nine problems: three lizards, three kinds of start)\n\n" + f"{'long step:':30s}" + "".join(f"{d:.0f} days".ljust(12) for d in st.DAYS) + "order (8 to 2 days)")
    for name in ti.INTEGRATORS:
        e = [runs.mean(name, d) for d in st.DAYS]
        print(f"{NAME[name]:30s}" + "".join(f"{x:.3f}".ljust(12) for x in e) + f"{np.log2(e[1] / e[3]) / 2:.1f}")
    other = np.mean([runs.error[p, "ARS443", 1.0] for p in st.PROBLEMS])
    print(f"\nHow exact is the reference? A quite different method (Runge-Kutta of order 3, 1-day steps) differs from it by {other:.3f}%.")


# ---------------------------------------------------------------------------------------------------------------- order on a real skin
def order_table():
    o = load("order")
    order = lambda key: np.log2(o[key][1] / o[key][4]) / 3
    print("64 days of a real skin, from day 325 on: order of convergence between steps of 4 and 1/2 day")
    for name in ("BDF2", "BDF3"):
        print(f"   {name}: {order(name + '_1'):.1f} (without the cut-offs of the production: {order(name + '_0'):.1f})")
    print("\nWhole simulations: which part of the error comes from which phase?   (colour error; two problems)")
    print(f"{'':32s}{'first 100 days':18s}{'later':10s}{'both':10s}")
    for name, rows in zip(("BDF2", "BDF3"), o["phases"]):
        for days, row in zip((8, 4), rows):
            print(f"   {name}, long steps of {days} days".ljust(32) + f"{row[0]:.2f}%".ljust(18) + f"{row[1]:.2f}%".ljust(10) + f"{row[2]:.2f}%")


# ---------------------------------------------------------------------------------------------------------------- space, error budget
def space_figure():
    d = load("space")
    values, full, judge = d["values"], d["errors"][..., 0].mean(2), d["errors"][..., 1].mean(2)      # (networks, lizards)
    fig, axis = plt.subplots(figsize=(8.5, 4.6))
    for errors, colour, label in ((full, OURS, "against ours, every pixel (error of the network alone)"), (judge, INK, "against 3D")):
        shift = 1.04 if colour == INK else 0.96
        axis.loglog(np.repeat(values * shift, errors.shape[1]), errors.ravel(), "o", color=colour, markersize=4, alpha=0.35, markeredgewidth=0)
        axis.loglog(values, errors.mean(1), "o-", color=colour, linewidth=2.5, markersize=8, label=label)
    axis.loglog(values, full.mean(1)[-1] * values[-1] / values, "--", color=GREY, linewidth=1.5, label="theory: twice the values, half the error")
    axis.set(xticks=values, xlabel="values per scale", ylabel="colour error  (small dots: single lizards)", ylim=(0.2, 12), xlim=(14, 340))
    axis.set_xticklabels([f"{10 * round(v / 10):.0f}" if v > 20 else f"{v:.0f}" for v in values])
    percent_axis(axis, (0.3, 1, 3, 10))
    axis.legend(fontsize=10.5)


def budget_figure():
    d = load("budget")
    names, errors = [str(n) for n in d["names"]], d["errors"].mean(1)                                # (lizards, sources)
    order = [5, 1, 3, 4, 2, 0]
    fig, axis = plt.subplots(figsize=(9, 3.8))
    for row, i in enumerate(order[::-1]):
        axis.barh(row, errors[:, i].mean(), color="#4a4a4a" if i == 5 else PAPER if i == 0 else "#c4c4c4", height=0.62)
        axis.plot(errors[:, i], np.full(len(errors), row), "o", color="white", markeredgecolor=INK, markersize=5, markeredgewidth=1)
        axis.text(1.02, row, f"{errors[:, i].mean():.1f}%", transform=axis.get_yaxis_transform(), va="center", fontweight="bold")
    axis.set_yticks(range(6), [names[i] for i in order[::-1]])
    axis.tick_params(axis="y", length=0)
    axis.set(xlabel="colour error, %  (bars: mean of 8 lizards, dots: single lizards)", xlim=(0, None))


# ---------------------------------------------------------------------------------------------------------------- the new stepper
def adaptive_figure(number=1):
    """Step lengths of the tool and of the new stepper, and the contrast of the growing pattern, for one development lizard."""
    skin, model = st.setup("development", number)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"hspace": 0.12, "height_ratios": (1, 1.4)})
    fixed = st.sm.time_steps(st.P)
    bottom.step(225 + np.cumsum(fixed) - fixed, fixed, where="post", color=PAPER, linewidth=3)
    for start, colour in ((0, "#9dc8f7"), (2, "#338ced"), (4, "#0e3d7e")):
        contrast, system = [], ti.System(model.network, st.P, model.sigma)
        measure = system.relative_error
        volumes = np.asarray(model.network.mass.sum(0)).ravel() / model.network.mass.sum()

        def spy(difference, c):
            contrast.append(float(np.sqrt(((c[1] - c[1] @ volumes) ** 2) @ volumes)))
            return measure(difference, c)
        system.relative_error = spy
        _, lengths = ti.run_adaptive(system, model.network.start(skin.starts[start]))
        days = 225 + np.cumsum(lengths)
        bottom.step(days - lengths, lengths, where="post", color=colour, linewidth=2, label=f"new, {KINDS[start].lower()}: {len(lengths)} steps")
        top.plot(days[-len(contrast):], contrast[-len(days):], color=colour, linewidth=2)
    top.set(ylabel="contrast of the pattern\n(spread of v)", ylim=(0, None))
    bottom.plot([], [], color=PAPER, linewidth=3, label=f"tool: {len(fixed)} steps")
    bottom.set(yscale="log", yticks=[0.1, 1, 4, 16], xlabel="age of the lizard, days", ylabel="time step, days", xlim=(225, 1693))
    bottom.set_yticklabels(["0.1", "1", "4", "16"])
    bottom.minorticks_off()
    bottom.legend(loc="lower right", fontsize=10.5)
    for axis in (top, bottom):
        axis.grid(axis="y", color="0.92")


def confirm_figure():
    """20 new lizards: error and cost of the tool and of the new stepper, one line per run."""
    d = load("confirm_1")
    r, kinds = d["results"], d["jobs"][:, 1].astype(int)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2), gridspec_kw={"wspace": 0.42})
    for axis, kind in zip(axes, KINDS):
        for error in r[kinds == kind][:, :2]:
            axis.plot([0, 1], np.maximum(error, 1e-3), color="#cfcfcf", linewidth=1)
        for x, colour in ((0, PAPER), (1, OURS)):
            values = r[kinds == kind][:, x]
            axis.plot(np.full(len(values), x), np.maximum(values, 1e-3), "o", color=colour, markersize=5, alpha=0.5, markeredgewidth=0)
            axis.plot([x - 0.18, x + 0.18], [values.mean()] * 2, color=INK, linewidth=3)
            axis.text(x + (0.24 if x else -0.24), values.mean(), f"{values.mean():.2f}%", va="center", ha="left" if x else "right", fontweight="bold")
        axis.set(yscale="log", ylim=(0.002, 5), xlim=(-0.75, 1.75), xticks=[0, 1], title=KINDS[kind])
        axis.set_xticklabels(["tool", "new"])
        percent_axis(axis)
    axes[0].set_ylabel("error from the time steps")
    for x, colour, column in ((0, PAPER, 2), (1, OURS, 3)):
        axes[3].bar(x, r[:, column].mean(), color=colour, width=0.6)
        axes[3].text(x, r[:, column].mean() + 25, f"{r[:, column].mean():,.0f}", ha="center", fontweight="bold")
    axes[3].set(xticks=[0, 1], title="Cost per run", ylabel="linear systems", ylim=(0, 1550))
    axes[3].set_xticklabels(["tool", "new"])


def verdict_table():
    """The five tests of PROTOCOL_09.md."""
    lizards = lambda values, size: values.reshape(-1, size).mean(1)
    d, waves, skins, speeds, judge = load("confirm_1"), load("waves"), load("skins"), load("confirm_3_0.33"), load("against_3D")["errors"]
    r = d["results"]
    t1 = lizards(r[:, 1] - r[:, 0], 3)
    ratio = (r[:, 3] / r[:, 2]).max()
    unstable = load("limits")["limits"][list(waves["names"]).index("BDF3")]
    t4 = (judge[..., 1] - judge[..., 0]).mean(1)
    fast, slow = (speeds["results"][abs(speeds["jobs"][:, 2] - x) < 0.01] for x in (3, 1 / 3))
    interval = lambda v, digits: f"{v.mean():+.{digits}f} [{ev.interval(v)[0]:+.{digits}f}, {ev.interval(v)[1]:+.{digits}f}]"
    rows = [("T1 as exact as the tool (20 new lizards)", f"new - tool: {interval(t1, 3)} points; {r[:, 0].mean():.3f}% -> {r[:, 1].mean():.3f}%", ev.interval(t1)[1] < 0.02),
            ("T2 at most half the linear systems, in every run", f"{r[:, 2].mean():,.0f} -> {r[:, 3].mean():,.0f}; largest share {100 * ratio:.0f}%", ratio <= 0.5),
            ("T3 longest step at most half the unstable one", f"{r[:, 5].max():.0f} days; false growth from {unstable:.0f} days (waves), above 100 (real skin)", 2 * r[:, 5].max() <= unstable),
            ("T4 not further from 3D (60 lizards, 360 runs)", f"new - tool: {interval(t4, 3)} points; {judge[..., 0].mean():.2f}% -> {judge[..., 1].mean():.2f}%", ev.interval(t4)[1] < 0.1),
            ("T5 everything 3 times faster / slower, same settings", f"time error {fast[:, 1].mean():.3f}% / {slow[:, 1].mean():.3f}% (tool {fast[:, 0].mean():.3f}% / {slow[:, 0].mean():.3f}%)", max(fast[:, 1].mean(), slow[:, 1].mean()) < 0.2)]
    print(f"{'test':56s}{'result':86s}passed\n" + "-" * 148)
    for name, result, passed in rows:
        print(f"{name:56s}{result:86s}{'yes' if passed else 'NO'}")


# ---------------------------------------------------------------------------------------------------------------- short tables
def convergence_table():
    """Order of every integrator on one wave with a known exact solution, and of the tool on real skins."""
    from scipy.linalg import expm
    wave, start = ti.Wave(st.P, st.p22.SIGMA, (2 * np.pi / 739) ** 2), np.array([[1.0], [-0.5], [0.2]])
    exact, theory = expm(40 * wave.exact()) @ start, {"Euler": 1, "BDF3": 3, "SBDF3": 3, "ARS443": 3}
    print("One wave with a known exact solution, steps of 1/8 and 1/16 day\n" + f"   {'':30s}{'order':10s}theory")
    for name, step in ti.INTEGRATORS.items():
        e = [np.linalg.norm(ti.run(wave, start, np.full(int(40 / h), h), step)[0] - exact) for h in (1 / 8, 1 / 16)]
        print(f"   {NAME[name]:30s}{np.log2(e[0] / e[1]):<10.2f}{theory.get(name, 2)}")
    space, o = load("space"), load("order")
    e = space["errors"][..., 0].mean((1, 2))[::-1][:3]
    print(f"\nReal skins\n   {'tool, time steps':30s}{np.log2(o['BDF2_1'][1] / o['BDF2_1'][4]) / 3:<10.2f}2   (64 days, steps of 4 to 1/2 day)\n   {'tool, spacing of the network':30s}{np.polyfit(np.log(space['factors'][::-1][:3]), np.log(e), 1)[0]:<10.2f}2   (17 to 70 values per scale)")


def speed_table():
    seconds = load("speed")["seconds"].mean(0)
    rows = (("tool now, 60 values per scale", seconds[0]), ("tool with the leaner linear solver", seconds[1]), ("new stepper, 60 values per scale", seconds[2]), ("new stepper, 120 values per scale", seconds[3]))
    print("Seconds per simulation on one processor core (development lizard 1, fastest of three to four measurements on a busy computer)")
    for name, s in rows:
        print(f"   {name:40s}{s:5.1f}")
