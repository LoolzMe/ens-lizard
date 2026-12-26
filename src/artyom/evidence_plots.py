"""Figures of notebook 08. Orange: methods of the papers, blue: ours, black: 3D. A dot is one lizard (or one start on the equal bumps); a bar is the 95% interval of a mean."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

import evidence as ev
import paper_2022 as p22
import random_bumps as rb
import random_lizards as rl8

PAPER, OURS, INK, GREY = "#f47230", "#257de0", "#191919", "#8a8a8a"
GREEN, BROWN, CREAM = np.array([0.25, 0.80, 0.30]), np.array([0.42, 0.29, 0.16]), np.array([0.98, 0.93, 0.72])
LABEL = {"Fick-Jacobs": "Paper: no slope correction\n(Fick–Jacobs)", "Bradley": "Paper's best method\n(Bradley)", "one value": "Paper: one value per scale", "Bradley FE": "Paper's best formula,\nour programming",
         "tensor": "Ours, every pixel", "network 120": "Ours, 120 values per scale", "network 60": "Ours, 60 values per scale", "network 30": "Ours, 30 values per scale"}
COLOUR = {name: PAPER if "aper" in label else OURS for name, label in LABEL.items()}
GROUP = {"juvenile": "Juvenile spots", "coin flip": "Random colours", "nearly uniform": "Nearly uniform", "bumps, random": "Equal bumps,\nrandom colours", "bumps, uniform": "Equal bumps,\nnearly uniform"}
NAME = {group: title.replace("\n", " ") for group, title in GROUP.items()}


def style():
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlelocation": "left", "figure.dpi": 100, "legend.frameon": False})


# ---------------------------------------------------------------------------------------------------------------- pictures of skins
def picture(axis, skin, image, title="", below=""):
    axis.imshow(image, origin="lower", extent=[skin.x[0], skin.x[-1], skin.y[0], skin.y[-1]], interpolation="nearest")
    axis.set(xticks=[], yticks=[], xlim=(skin.x[0], skin.x[-1]), ylim=(skin.y[0], skin.y[-1]))
    axis.set_title(title, loc="center")
    axis.set_xlabel(below, labelpad=4)
    for side in axis.spines.values():
        side.set_visible(False)


def skin_map(axis, skin, colours, title="", below="", wrong=()):
    """Every scale in one colour; scales listed in `wrong` get a red ring. below: text under the picture."""
    cells = skin.cells.reshape(len(skin.y), len(skin.x))
    picture(axis, skin, np.asarray(colours)[cells], title, below)
    axis.contour(skin.x, skin.y, (cells != np.roll(cells, 1, 0)) | (cells != np.roll(cells, 1, 1)), levels=[0.5], colors="white", linewidths=0.25)
    for x, y in skin.centres[skin.scale_ids][list(wrong)]:
        axis.add_patch(plt.Circle((x, y), 78, fill=False, edgecolor="#e02020", linewidth=2.5))


def start_colours(states):
    """Juvenile colours: brown to cream."""
    level = np.clip((states[1] - states[0] + 4.2) / 1.7, 0, 1)[:, None]
    return (1 - level) * BROWN + level * CREAM


def adult_colours(states):
    """Black to green, by the difference v - u."""
    return np.clip((states[1] - states[0]) / 12 + 0.5, 0, 1)[:, None] * GREEN


def draw_start(axis, skin, start, kind, title=""):
    states = skin.starts[start]
    if kind == "nearly uniform":                                                                      # the noise of 1%, made visible in grey
        colours = np.repeat(np.clip(0.5 + 6 * (states[1] / states[1].mean() - 1), 0, 1)[:, None], 3, axis=1)
    else:
        colours = start_colours(states) if kind == "juvenile" else adult_colours(states)
    skin_map(axis, skin, colours, title)


def comparison_figure(cases, methods=("Bradley", "tensor", "network 60")):
    """One row per case (label, group, number of the lizard, number of the start, kind of start): the start, the adult in 3D, and the adult of every method."""
    fig, axes = plt.subplots(len(cases), 2 + len(methods), figsize=(15.5, 3 * len(cases)), gridspec_kw={"wspace": 0.08, "hspace": 0.16})
    for i, (row, (label, group, number, start, kind)) in enumerate(zip(axes, cases)):
        skin, data, title = rl8.load_skin(group, number), ev.load(group, number), lambda text: text if i == 0 else ""
        truth, use = data["3D"][start], data["scored"]
        draw_start(row[0], skin, start, kind, title("start"))
        skin_map(row[1], skin, adult_colours(truth), title("adult, 3D simulation"))
        for axis, name in zip(row[2:], methods):
            states = data[name][start]
            colour_error = 100 * p22.measures(states, truth, data["pairs"], use)[1]
            wrong = np.nonzero(((states[1] > states[0]) != (truth[1] > truth[0])) & use)[0]
            skin_map(axis, skin, adult_colours(states), title(LABEL[name].split("\n")[0]), f"colour error {colour_error:.1f}%, {len(wrong)} wrong", wrong)
        row[0].set_ylabel(label)


def juvenile_figure():
    """Four pieces of the only public juvenile."""
    comparison_figure([(place, "pilot", number, 0, "juvenile") for number, place in enumerate(("neck", "back", "flank", "tail"))])


def typical_figure(groups, group="test"):
    """For every kind of start the lizard with the median difference between the paper's best method and our full 2D model (first of its two starts)."""
    cases = []
    for i, kind in enumerate(rl8.STARTS):
        difference = groups[kind]["Bradley"][:, 0] - groups[kind]["tensor"][:, 0]
        number = int(np.argsort(difference)[len(difference) // 2])
        cases.append((f"{GROUP[kind].lower()}\n(lizard {number + 1})", group, number, 2 * i, kind))
    comparison_figure(cases)


def random_figure(group="test", numbers=(0, 1)):
    """What is random: layout, relief and starts of two lizards."""
    fig, axes = plt.subplots(len(numbers), 5, figsize=(15.5, 3.1 * len(numbers)), gridspec_kw={"wspace": 0.08, "hspace": 0.1})
    for number, row in zip(numbers, axes):
        skin, truth, title = rl8.load_skin(group, number), ev.load(group, number, ("3D",))["3D"], lambda text: text if number == numbers[0] else ""
        picture(row[0], skin, LightSource(315, 40).shade(skin.points[-1, ..., 2], cmap=plt.cm.Greys_r, vert_exag=0.25, blend_mode="soft"), title("relief (light: high)"))
        draw_start(row[1], skin, 0, "juvenile", title("start: juvenile spots"))
        skin_map(row[2], skin, adult_colours(truth[0]), title("adult in 3D,\nfrom these juvenile spots"))
        draw_start(row[3], skin, 2, "coin flip", title("start: random colours"))
        draw_start(row[4], skin, 4, "nearly uniform", title("start: nearly uniform\n(contrast enlarged)"))
        row[0].set_ylabel(f"lizard {number + 1}")


# ---------------------------------------------------------------------------------------------------------------- numerical consistency
def numerics_table(networks=("network 30", "network 60", "network 120"), lizards=range(60), group="test"):
    """Results of the numerical checks C1 to C5 and C7 of PROTOCOL_08.md."""
    stored = lambda name: np.load(rl8.OUT / f"check_{name}.npz")
    solvers, judge = stored("solvers"), ev.load("development", 0, ("3D",))
    two = [100 * p22.measures(solvers["states"][i], judge["3D"][2 * i], judge["pairs"], judge["scored"])[1] for i in range(3)]
    grids, difference = stored("independent")["grids"], stored("independent")["difference"]
    order, slope, pigment = np.load("runs/final/tensor_order.npz"), stored("slope"), stored("pigment")
    orders = {str(kind): np.log2(a / b) for kind, a, b in zip(order["kinds"], order["errors"][2], order["errors"][3])}
    down = dict(zip(slope["methods"], slope["spreading"][:, :, 0] / slope["spreading"][0, :, 0] - 1))
    lost = {name: np.abs(pigment[name]).max() for name in ("Bradley", "tensor", "network 60", "3D")}
    apart = [np.mean([p22.measures(d[name][i], d["tensor"][i], d["pairs"], d["scored"])[1] for d in (ev.load(group, n) for n in lizards) for i in range(6)]) for name in networks]
    rows = [("two different 3D solvers, same skin", " / ".join(f"{x:.3f}%" for x in two) + "  colour difference (juvenile / random / nearly uniform)", max(two[:2]) < 0.1 and two[2] < 0.5),
            ("a third 3D solver, written from the equations only", " -> ".join(f"{x:.2f}%" for x in difference) + f"  largest difference, pixels of {' -> '.join(f'{g:.0f}' for g in grids)} units", difference[-1] < difference[0] / 3),
            ("half the steepness, how many times smaller is the error?", f"ours {2 ** orders['wedge']:.0f} times, paper's best method {2 ** orders['bradley_diagonal']:.0f} times", orders["wedge"] >= 3.5),
            ("speed down a 45° slope, largest error over all directions", f"ours {100 * np.abs(down['tensor']).max():.1f}%, paper's best method {100 * np.abs(down['Bradley']).max():.0f}%", np.abs(down["tensor"]).max() < 0.005),
            ("pigment made or lost by diffusion alone", f"3D {lost['3D']:.4f}%, ours practically 0, paper's best method {lost['Bradley']:.2f}%", max(lost["3D"], lost["tensor"], lost["network 60"]) < 1e-3),
            ("ours, reduced to a network, against ours, every pixel", " -> ".join(f"{100 * x:.1f}%" for x in apart) + "  colour difference with 30 -> 60 -> 120 values per scale", apart[0] > apart[1] > apart[2])]
    print(f"{'check':60s}{'result':86s}as required\n" + "-" * 157)
    for check, result, passed in rows:
        print(f"{check:60s}{result:86s}{'yes' if passed else 'NO'}")


def judge_table(numbers=range(8)):
    """Check C6: 3D, Bradley and tensor on a grid twice as fine in every direction, first start of every kind. Mean colour differences in percent."""
    names = ("3D", "Bradley", "tensor")
    rows = []
    for number in numbers:
        d = ev.load("test", number, ("3D", "2D", "finer"))
        between = lambda a, i, b, j: 100 * p22.measures(d[a][i], d[b][j], d["pairs"], d["scored"])[1]
        rows += [[between("3D finer", i, "3D", 2 * i), *(between(name, 2 * i, "3D", 2 * i) for name in names[1:]), *(between(f"{name} finer", i, "3D finer", i) for name in names[1:])] for i in range(3)]
    values = np.array(rows).reshape(len(numbers), 3, 5).mean(0)
    print(f"{'':20s}{'3D itself:':26s}{'on the usual grid, against 3D':36s}{'on the fine grid, against fine 3D':36s}")
    print(f"{'':20s}{'fine against usual grid':26s}{'paper best':18s}{'ours':18s}{'paper best':18s}{'ours':18s}")
    for start, row in zip(rl8.STARTS, values):
        print(f"{GROUP[start]:20s}" + f"{row[0]:.1f}%".ljust(26) + "".join(f"{x:.1f}%".ljust(18) for x in row[1:]))
    print(f"{'all':20s}" + f"{values.mean(0)[0]:.1f}%".ljust(26) + "".join(f"{x:.1f}%".ljust(18) for x in values.mean(0)[1:]))


def consistency_figure():
    slope, order = np.load(rl8.OUT / "check_slope.npz"), np.load("runs/final/tensor_order.npz")
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 4.6), gridspec_kw={"wspace": 0.38})
    down = dict(zip(slope["methods"], 100 * slope["spreading"][:, :, 0]))
    left.plot(slope["angles"], down["Bradley"], color=PAPER, linewidth=3)
    left.plot(slope["angles"], down["tensor"], color=OURS, linewidth=3)
    left.plot(slope["angles"], down["3D"], "o", color="white", markeredgecolor=INK, markeredgewidth=2, markersize=8)
    left.text(45, 69, "paper's best method", ha="center")
    left.text(45, 43, "3D (circles) and ours (blue line)", ha="center")
    left.set(ylim=(0, 80), xticks=range(0, 91, 15), xlabel="direction of the slope, degrees\n(0 and 90: along the pixel grid, 45: diagonal)", ylabel="speed downhill, % of flat skin", title="A  Pigment spreading down a 45° slope")
    for name, colour, label in (("fick_jacobs", "#f9b48f", "paper, no correction"), ("bradley_diagonal", PAPER, "paper's best"), ("wedge", OURS, "ours")):
        errors = 100 * order["errors"][:, list(order["kinds"]).index(name)]
        right.loglog(order["slopes"], errors, "o-", color=colour, linewidth=3, markersize=8)
        right.text(order["slopes"][-1] * 0.92, errors[-1], label, ha="right", va="center")
    right.set(xlim=(0.012, 0.6), xticks=order["slopes"], ylim=(5e-5, 6), yticks=[1e-4, 1e-3, 1e-2, 1e-1, 1], xlabel="steepest slope of the surface (100% = 45°)", ylabel="error of the spreading speed\n(each line: 10 times less)", title="B  Gentle slopes: how fast does the error shrink?")
    right.set_xticklabels([f"{100 * s:.0f}%" for s in order["slopes"]])
    right.set_yticklabels(["0.0001%", "0.001%", "0.01%", "0.1%", "1%"])
    right.minorticks_off()
    left.grid(axis="y", color="0.9")
    right.grid(color="0.9")


# ---------------------------------------------------------------------------------------------------------------- errors
def mean_and_interval(axis, x, y, low, high, colour, vertical=False, size=9):
    axis.plot(*(([x, x], [low, high]) if vertical else ([low, high], [y, y])), color=colour, linewidth=4, solid_capstyle="butt")
    axis.plot(x, y, "o", color="white", markeredgecolor=colour, markeredgewidth=2, markersize=size)


def error_figure(groups, methods, limit=8, column=0, label="colour error, % of the difference between green and black  (0: same as 3D, further left is better)"):
    """groups {name: {method: (replicates, 2)}}. Replicates beyond the limit are drawn as triangles at the edge."""
    fig, axes = plt.subplots(1, len(groups), figsize=((4.6 if "bumps, random" in groups else 3.6) * len(groups) + 1, 0.62 * len(methods) + 1), sharey=True, gridspec_kw={"wspace": 0.38})
    rng = np.random.default_rng(0)
    what = "start" if "bumps, random" in groups else "lizard (mean of its two starts)"
    axes[0].text(0, 1.2, f"small dot: one {what};  circle and number: mean;  bar: 95% interval;  triangle: beyond the axis", transform=axes[0].transAxes, color=GREY)
    for axis, (group, results) in zip(axes, groups.items()):
        for row, name in enumerate(methods[::-1]):
            values = results[name][:, column]
            height, outside = row + rng.uniform(-0.25, 0.25, len(values)), values > limit
            axis.plot(values[~outside], height[~outside], "o", color=COLOUR[name], markersize=4.5, alpha=0.4, markeredgewidth=0)
            axis.plot(np.full(outside.sum(), limit), height[outside], ">", color=COLOUR[name], markersize=6, alpha=0.6, markeredgewidth=0, clip_on=False)
            mean_and_interval(axis, values.mean(), row, *ev.interval(values), INK, size=6)
            axis.text(1.06, row, f"{values.mean():.1f}%", transform=axis.get_yaxis_transform(), va="center", fontweight="bold")
        axis.set(xlim=(0, limit), ylim=(-0.6, len(methods) - 0.4), title=f"{NAME[group]}\n{len(values)} {'starts' if 'bumps' in group else 'lizards'}")
        axis.set_yticks(range(len(methods)), [LABEL[name] for name in methods[::-1]])
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", color="0.9")
        axis.set_axisbelow(True)
    fig.supxlabel(label, y=-0.03, fontsize=12)


def difference_figure(comparisons, limits=(-2, 5), label="colour error of the paper's best method minus ours, percentage points\n(right of 0: ours is closer to 3D)", margin=ev.MARGIN):
    """comparisons: rows of evidence.comparisons. Grey zone: ours is worse, but by less than the margin."""
    groups = list(dict.fromkeys(row[0] for row in comparisons))
    fig, axis = plt.subplots(figsize=(6.2, 0.4 * (len(comparisons) + len(groups)) + 0.8))
    edge, y = axis.get_yaxis_transform(), 0
    for x, heading in ((1.02, "mean difference\n[95% interval]"), (1.45, "corrected\np"), (1.65, "ours closer\nin"), (1.90, "result")):
        axis.text(x, 0.3, heading, transform=edge, color=GREY, va="bottom")
    for group in groups:
        y -= 1
        axis.text(-0.01, y, NAME[group], transform=edge, ha="right", va="center", fontweight="bold")
        for _, method, values, p, verdict in (row for row in comparisons if row[0] == group):
            y -= 1
            low, high = ev.interval(values)
            mean_and_interval(axis, np.mean(values), y, max(low, limits[0]), min(high, limits[1]), OURS)
            axis.text(-0.01, y, LABEL[method].replace("Ours", "ours"), transform=edge, ha="right", va="center")
            for x, text in ((1.02, f"{np.mean(values):+.1f}  [{low:+.1f}, {high:+.1f}]"), (1.45, "< 0.001" if p < 0.001 else f"{p:.3f}"), (1.65, f"{(values > 0).sum()} of {len(values)}")):
                axis.text(x, y, text, transform=edge, va="center")
            axis.text(1.90, y, verdict, transform=edge, va="center", fontweight="bold")
    axis.axvspan(-margin, 0, color="0.88", zorder=0)
    axis.axvline(0, color=INK, linewidth=1.5)
    axis.set(yticks=[], xlim=limits, ylim=(y - 0.7, 0.2), xlabel=label)
    axis.spines["left"].set_visible(False)
    axis.grid(axis="x", color="0.9")
    axis.set_axisbelow(True)


def flips_figure(counts):
    """counts {method: number of wrong scales in every simulation}: share of the simulations with 0, 1, 2 and more wrong scales."""
    fig, axis = plt.subplots(figsize=(9.5, 0.56 * len(counts) + 0.8))
    shades, words = ("#00a08a", "#cfcfcf", "#a0a0a0", "#6b6b6b"), ("all scales right", "1 scale wrong", "2 wrong", "3 or more wrong")
    for row, (name, values) in enumerate(list(counts.items())[::-1]):
        shares, left = [100 * (values == k).mean() for k in range(3)] + [100 * (values > 2).mean()], 0
        for share, shade in zip(shares, shades):
            axis.barh(row, share, left=left, color=shade, height=0.7, edgecolor="white", linewidth=2)
            if share > 3.5:
                axis.text(left + share / 2, row, f"{share:.0f}%", ha="center", va="center", color="white" if shade in shades[::3] else INK)
            left += share
        if 0 < shares[-1] <= 3.5:
            axis.text(101, row, f"{shares[-1]:.0f}%" if shares[-1] >= 1 else "< 1%", va="center", color="#6b6b6b")
    for shade, word in zip(shades, words):
        axis.barh(0, 0, color=shade, label=word)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=4, handlelength=1, columnspacing=1.5)
    axis.set_yticks(range(len(counts)), [LABEL[name] for name in list(counts)[::-1]])
    axis.tick_params(axis="y", length=0)
    axis.set(xlim=(0, 100), xlabel="share of all simulations, %")


def size_figure(groups, networks=("network 30", "network 60", "network 120", "tensor")):
    """Error of our method against the number of values per scale; the band is the paper's best method."""
    fig, axes = plt.subplots(1, len(groups), figsize=(13.5, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for axis, (group, results) in zip(axes, groups.items()):
        paper = results["Bradley"][:, 0]
        axis.axhspan(*ev.interval(paper), color=PAPER, alpha=0.25, linewidth=0)
        axis.axhline(paper.mean(), color=PAPER, linewidth=2.5)
        axis.plot(range(len(networks)), [results[name][:, 0].mean() for name in networks], color=OURS, linewidth=2, alpha=0.5)
        for x, name in enumerate(networks):
            mean_and_interval(axis, x, results[name][:, 0].mean(), *ev.interval(results[name][:, 0]), OURS, vertical=True)
        axis.set(title=GROUP[group], xlim=(-0.4, len(networks) - 0.6), ylim=(0, 1.25 * max(r["Bradley"][:, 0].mean() for r in groups.values())))
        axis.set_xticks(range(len(networks)), ["30", "60", "120", "every\npixel"])
        axis.grid(axis="y", color="0.9")
        axis.set_axisbelow(True)
    axes[0].set_ylabel("colour error against 3D, %")
    axes[0].text(0, 1.25, "orange: paper's best method;  blue: ours;  bars and bands: 95% intervals", transform=axes[0].transAxes, color=GREY)
    fig.supxlabel("values per scale in our method", y=-0.13, fontsize=12)


def enough_figure(groups, name="tensor", first=10, limits=(-1, 6)):
    """The mean difference and its interval as more and more replicates are added."""
    fig, axes = plt.subplots(1, len(groups), figsize=(13.5, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for axis, (group, results) in zip(axes, groups.items()):
        values = results["Bradley"][:, 0] - results[name][:, 0]
        numbers = np.arange(first, len(values) + 1)
        low, high = np.array([ev.interval(values[:n]) for n in numbers]).T
        axis.fill_between(numbers, low, high, color=OURS, alpha=0.25, linewidth=0)
        axis.plot(numbers, [values[:n].mean() for n in numbers], color=OURS, linewidth=2.5)
        axis.axhline(0, color=INK, linewidth=1.5)
        axis.set(title=GROUP[group], xlim=(first, len(values)), ylim=limits, xlabel="number of starts" if "bumps" in group else "number of lizards")
        axis.grid(axis="y", color="0.9")
    axes[0].set_ylabel("paper's best minus ours,\npercentage points")
    axes[0].text(0.96, 0.05, "above 0: ours is closer", transform=axes[0].transAxes, ha="right", color=GREY)


# ---------------------------------------------------------------------------------------------------------------- tables
def result_table(groups, methods):
    """Mean colour error with its 95% interval and mean share of wrong scales, all methods and groups."""
    print("Colour error in % [95% interval], and in round brackets the wrong scales in %")
    for part in filter(None, ([g for g in groups if "bumps" not in g], [g for g in groups if "bumps" in g])):
        print("\n" + " " * 46 + "".join(f"{NAME[group]:29s}" for group in part))
        for method in methods:
            if method in groups[part[0]]:
                cells = [f"{ev.text(groups[group][method][:, 0]):18s}({groups[group][method][:, 1].mean():.1f})" for group in part]
                print(f"{LABEL[method].replace(chr(10), ' '):46s}" + "".join(f"{cell:29s}" for cell in cells))


def verdict_table(groups, main):
    """The hypotheses of PROTOCOL_08.md and the decision about the size of the network."""
    lizards = {name: results for name, results in groups.items() if "bumps" not in name}
    verdicts = {(group, method): verdict for group, method, *_, verdict in main}
    closer = lambda method: all(verdicts[group, method] == "closer to 3D" for group in lizards)
    not_worse = all(verdict in ("closer to 3D", "as good") for (group, _), verdict in verdicts.items() if "bumps" in group)
    formula = ev.comparisons(lizards, ("tensor",), against="Bradley FE")
    rows = [("H1  random lizards: ours, every pixel, is closer to 3D than the paper's best method", closer("tensor")), ("H2  random lizards: ours with 60 values per scale is closer, too", closer("network 60")),
            ("H3  paper's own test, smooth 3D layer as judge: neither of the two is worse", not_worse if len(lizards) < len(groups) else None), ("H4  the advantage comes from the formula, not from the programming", all(row[-1] == "closer to 3D" for row in formula))]
    for text, holds in rows:
        print(f"{text:90s}{'still computing' if holds is None else 'holds' if holds else 'NOT SHOWN'}")
    sizes = ev.comparisons(groups, ("network 30", "network 60", "network 120"))
    print(f"\nSize of the network ({len(sizes)} comparisons with the paper's best method):")
    for method in ("network 30", "network 60", "network 120"):
        print(f"   {method.split()[1]:>3s} values per scale: " + "; ".join(f"{NAME[group].lower()}: {verdict}" for group, name, *_, verdict in sizes if name == method))


def second_judge_table(numbers=range(100, 120), methods=("Fick-Jacobs", "Bradley", "Bradley FE", "network 60", "tensor")):
    """The first 20 starts on the equal bumps, judged by the smooth 3D layer and by the layer of cubes (voxels) of the authors' public script."""
    results = {judge: {kind: ev.bump_errors(numbers, (*methods, "3D voxels"), kind, judge) for kind in rb.KINDS} for judge in ("3D", "3D voxels")}
    both = lambda judge, name: ev.text(np.concatenate([results[judge][kind][name][:, 0] for kind in rb.KINDS]))
    print(f"Colour error in % [95% interval], first {len(numbers)} starts\n\n{'judge:':58s}{'smooth 3D layer':24s}{'3D layer of cubes (authors)':24s}")
    for name in methods:
        print(f"{LABEL[name].replace(chr(10), ' '):58s}{both('3D', name):24s}{both('3D voxels', name):24s}")
    print(f"{'the two 3D layers against each other':58s}{both('3D', '3D voxels')}\n\nPaper's best method minus ours, every pixel (above 0: ours is closer)")
    for kind, name in zip(rb.KINDS, ("random colours", "nearly uniform")):
        differences = [ev.text(results[judge][kind]["Bradley"][:, 0] - results[judge][kind]["tensor"][:, 0]) for judge in results]
        print(f"{f'   {name}, {len(numbers) // 2} starts':58s}{differences[0]:24s}{differences[1]:24s}")
