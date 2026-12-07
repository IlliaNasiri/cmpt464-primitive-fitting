"""The story GIF: how our method rebuilds one shape, step by step, while the camera circles it.

  the goal       the target shape
  1 pieces       the start: convex pieces drop in one by one, over a faint ghost of the target
  2 Adam         gradient descent pulls them into place
  3 evolution    one generation at a time; the caption names the edit that made the best child
  4 pruning      primitives that do not pay for themselves shrink away
  result         a full turn of the final assembly

Primitives move smoothly between steps: a primitive matched to one of the step before (render.match) slides its
parameters over, a new one grows from nothing, a removed one shrinks away. A fresh run of ours.py's method, seed 0.

Run from the project root:  python src/viz/story.py [SHAPE]   (default pot; writes figures/story_<shape>.gif)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
import geometry
import superfrustums
from baseline import evaluate
from data import load_shape
from ours import ours
from render import keep_colors, match, picture, target_mesh

WINNER = {  # the edit that made the generation's best child -> caption
    "add": "Winning edit: add one primitive on the largest uncovered part.",
    "add_parts": "Winning edit: cover an uncovered part with convex pieces.",
    "refit_parts": "Winning edit: replace a primitive that spills outside the shape.",
    "split": "Winning edit: split a primitive in two.",
    "merge": "Winning edit: merge two primitives into one.",
    "remove": "Winning edit: remove a primitive.",
    "reshape": "Winning edit: give a primitive a new shape type.",
    "keep": "Winning edit: no change, just more tuning.",
    None: "No child beat its parents: the best assembly survives.",
}
VANISH = 4.0  # log sizes this much smaller: invisible (for growing in and shrinking away)

name = sys.argv[1] if len(sys.argv) > 1 else "pot"
shape = load_shape(name)
history = []
ours(shape, history=history)
steps = [ind for ind, _, _ in history]
colors = keep_colors(steps[1:])
colors = [colors[0]] + colors  # the start and the start after Adam: same primitives, same order
target = target_mesh(name)[0]
iou = evaluate(steps[-1], shape, superfrustums)["iou"]

frames = []  # (meshes, colours, ghost?, title, caption); the camera turns a little every frame


def show(ind, cols, n, title, caption, ghost=True):
    meshes = [geometry.to_mesh(superfrustums, ind[k:k + 1]) for k in range(len(ind))]
    frames.extend([(meshes, cols, ghost, title, caption)] * n)


def morph(a, ca, b, cb, n, title, caption, pairs=None):
    """n frames from assembly a to assembly b, eased. pairs: (index in b, index in a) of the same primitive; by
    default found by render.match."""
    pairs = match(a, b) if pairs is None else pairs
    old = [c for c in range(len(a)) if c not in {c for _, c in pairs}]
    new = [r for r in range(len(b)) if r not in {r for r, _ in pairs}]
    start = torch.cat([a[[c for _, c in pairs]], b[new], a[old]])
    end = torch.cat([b[[r for r, _ in pairs]], b[new], a[old]])
    start[len(pairs):len(pairs) + len(new), :3] -= VANISH  # new ones grow in
    end[len(pairs) + len(new):, :3] -= VANISH  # unmatched old ones shrink away
    cols = [cb[r] for r, _ in pairs] + [cb[r] for r in new] + [ca[c] for c in old]
    for t in np.linspace(0, 1, n):
        show(start + (end - start) * (t * t * (3 - 2 * t)), cols, 1, title, caption)


frames.extend([([target], None, False, "The goal", f"Rebuild this {name} from a few simple solids.")] * 30)
title, caption = "1 · Convex pieces", "Cut the shape into near-convex parts and drop one primitive on each."
for k in range(len(steps[0])):
    morph(steps[0][:k], colors[0][:k], steps[0][:k + 1], colors[0][:k + 1], 3, title, caption)
show(steps[0], colors[0], 10, title, caption)
title, caption = "2 · Gradient descent", "Adam tunes every primitive: size, pose, roundness, taper, bend."
same = [(k, k) for k in range(len(steps[0]))]  # Adam keeps the order: each primitive is itself
morph(steps[0], colors[0], steps[1], colors[1], 18, title, caption, same)
show(steps[1], colors[1], 10, title, caption)
generations = len(steps) - 3
for g in range(1, generations + 1):
    title, caption = f"3 · Evolution, generation {g}/{generations}", WINNER[history[g + 1][1]]
    if history[g + 1][1] is None:
        show(steps[g + 1], colors[g + 1], 6, title, caption)
    else:
        morph(steps[g], colors[g], steps[g + 1], colors[g + 1], 8, title, caption)
        show(steps[g + 1], colors[g + 1], 5, title, caption)
title, caption = "4 · Pruning", "Remove primitives that do not pay for themselves, then tune once more."
morph(steps[-2], colors[-2], steps[-1], colors[-1], 16, title, caption)
show(steps[-1], colors[-1], 8, title, caption)
show(steps[-1], colors[-1], 90, "Result", f"{len(steps[-1])} primitives, IoU {iou:.3f} with the target.", ghost=False)

fig = plt.figure(figsize=(6, 6.9))
image = fig.add_axes([0, 0, 1, 6 / 6.9]).imshow(np.ones((10, 10, 3)))
image.axes.set_axis_off()
title_text = fig.text(0.5, 0.965, "", ha="center", va="top", fontsize=17, fontweight="bold")
caption_text = fig.text(0.5, 0.915, "", ha="center", va="top", fontsize=10.5, color="0.3")
count_text = fig.text(0.97, 0.02, "", ha="right", va="bottom", fontsize=11, color="0.3")


def frame(f):
    meshes, cols, ghost, title, caption = frames[f]
    story = len(frames) - 90  # one degree per frame, then the last 90 frames make a full turn
    azim = 150 + min(f, story) + 4 * max(0, f - story)
    image.set_data(picture(meshes, azim, colors=cols, ghost=target if ghost else None))
    title_text.set_text(title)
    caption_text.set_text(caption)
    count_text.set_text("" if cols is None else f"K = {len(meshes)}")


FuncAnimation(fig, frame, len(frames)).save(f"figures/story_{name}.gif", PillowWriter(fps=15), dpi=80)
print(len(frames), "frames")
