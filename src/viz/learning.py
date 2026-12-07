"""How our method learns: one GIF, the 5 shapes side by side, showing the best assembly after the start, after every
generation and at the end (after pruning). A fresh run of ours.py's method with seed 0, so the end can differ slightly
from results/ours (GPU runs are not bit-for-bit repeatable).

Run from the project root:  python src/viz/learning.py   (writes figures/learning.gif)
"""
import itertools
import os
import sys

import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
import geometry
import superfrustums
from baseline import SHAPES
from data import load_shape
from ours import ours
from render import draw

HOLD = 8  # extra frames on the final result
SAME = 0.3  # a primitive this close (position + log size) to one of the previous generation is the same primitive


def keep_colors(history):
    """A colour number per primitive per generation. Edits reorder the primitives, so each one is matched to the
    previous generation's primitives (closest in position and size, one to one) and keeps its colour; a primitive
    with no close match is new and gets the first colour not used in its generation."""
    colors = [list(range(len(history[0])))]
    for prev, ind in zip(history, history[1:]):
        cost = torch.cdist(ind[:, :6], prev[:, :6]).cpu().numpy()  # log size (3) and position (3)
        current = [None] * len(ind)
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] < SAME:
                current[r] = colors[-1][c]
        free = (k for k in itertools.count() if k not in current)
        colors.append([k if k is not None else next(free) for k in current])
    return colors


histories = {}
for name in SHAPES:
    histories[name] = []
    ours(load_shape(name), history=histories[name])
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
