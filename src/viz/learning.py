"""How our method learns: one GIF, the 5 shapes side by side, showing the best assembly after the start, after every
generation and at the end (after pruning). A fresh run of ours.py's method with seed 0, so the end can differ slightly
from results/ours (GPU runs are not bit-for-bit repeatable).

Run from the project root:  python src/viz/learning.py   (writes figures/learning.gif)
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
import geometry
import superfrustums
from baseline import SHAPES
from data import load_shape
from ours import ours
from render import draw, keep_colors

HOLD = 8  # extra frames on the final result

histories = {}
for name in SHAPES:
    history = []
    ours(load_shape(name), history=history)
    histories[name] = [ind for ind, _, _ in history[1:]]  # from the start after Adam on
meshes = {name: [[geometry.to_mesh(superfrustums, ind[k:k + 1]) for k in range(len(ind))] for ind in h]
          for name, h in histories.items()}
colors = {name: keep_colors(h) for name, h in histories.items()}
n = len(histories[SHAPES[0]])
label = lambda i: "start" if i == 0 else "end (pruned)" if i == n - 1 else f"generation {i}"

fig, axes = plt.subplots(1, len(SHAPES), figsize=(4.5 * len(SHAPES), 5.2))
fig.subplots_adjust(left=0, right=1, bottom=0.08, top=0.84, wspace=0)  # pictures edge to edge


def frame(f):
    i = min(f, n - 1)
    for ax, name in zip(axes, SHAPES):
        ax.clear()
        draw(ax, meshes[name][i], "", colors=colors[name][i])
        ax.text(0.5, 0.0, f"K={len(meshes[name][i])}", transform=ax.transAxes, ha="center", va="top", fontsize=16)
        ax.set_title(name, fontsize=18, fontweight="bold")
    fig.suptitle(label(i), fontsize=22)


FuncAnimation(fig, frame, n + HOLD).save("figures/learning.gif", PillowWriter(fps=2), dpi=100)
