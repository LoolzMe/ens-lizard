"""The final method on one computer-made lizard, from the shape of the skin to the adult colours. CPU only, about 10 seconds.

From the folder src/artyom, once (parameters of the 2022 paper, from the authors' public repository):
    git clone --depth 1 https://github.com/LANEvol/RD-Curvilinear.git third_party/RD-Curvilinear
    mkdir -p runs/A_authors_example && cp third_party/RD-Curvilinear/example/controlFile.txt runs/A_authors_example/
Then:
    python example_one_lizard.py [number of the lizard]         picture: runs/example_one_lizard.png
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import random_lizards as rl
import skin_to_model as sm

number = int(sys.argv[1]) if len(sys.argv) > 1 else 0
skin = rl.load_skin("test", number)                                          # shape of the skin, scales, random starts
bottom, top = skin.points[0, ..., 2], skin.points[-1, ..., 2]                # the two surfaces of the pigment layer
start = skin.starts[0]                                                       # (u, v, w) of every scale: juvenile spots

begin = time.time()
model = sm.SkinModel(skin.x, skin.y, bottom, top, rl.PARAMETERS, scales=skin.cells)      # 3D shape -> 2D -> about 60 values per scale
result = model.run(start)                                                    # day 225 to day 1693
print(f"lizard {number}: {model.n_scales} scales, {model.network.n} values instead of {top.size} pixels; {time.time() - begin:.1f} s")
print(f"adult: {result['green'].sum()} green and {(~result['green']).sum()} black scales")

cells, extent = skin.cells.reshape(top.shape), [skin.x[0], skin.x[-1], skin.y[0], skin.y[-1]]
colours = LinearSegmentedColormap.from_list("skin", ["black", "#35801f", "#a5e05a"])
u, v, _ = result["field"]
figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
axes[0].imshow(top, origin="lower", extent=extent, cmap="Greys_r")
axes[1].imshow((start[1] - start[0])[cells], origin="lower", extent=extent, cmap="Greys_r")
axes[2].imshow((v - u) / (v + u) + 0.5, origin="lower", extent=extent, cmap=colours, vmin=0, vmax=1)
for axis, title in zip(axes, ("1. height of the skin", "2. start, day 225 (light = greener)", "3. adult pattern, day 1693")):
    axis.contour(skin.x, skin.y, cells, levels=range(model.n_scales), colors="0.6", linewidths=0.3)
    axis.set_title(title, loc="left")
    axis.set_xticks([])
    axis.set_yticks([])
figure.savefig("runs/example_one_lizard.png", dpi=130)
