"""Turntable GIFs: one per shape, the target and every method side by side, turning 360 degrees.

Run from the project root:  python src/viz/turntable.py [SHAPE ...]   (writes figures/turntable_<shape>.gif)
"""
import sys

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from render import draw, method_name, picture, result_meshes, target_mesh

FOLDERS = ["results/ours/seed0", "results/resfit_convex/seed0", "results/resfit/seed0", "results/adam/seed0"]
FRAMES = 72

for name in sys.argv[1:] or ["dog", "hand", "pot", "sofa"]:
    panels = [(f"Target: {name}", target_mesh(name), "")]
    for folder in FOLDERS:
        meshes, score = result_meshes(folder, name)
        panels.append((method_name(folder), meshes, f"K={score['k']}  IoU {score['iou']:.3f}"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4))
    images = []
    for ax, (label, meshes, score) in zip(axes, panels):
        images.append(draw(ax, meshes, score))
        ax.set_title(label, fontsize=12, fontweight="bold")
    plt.tight_layout()

    def turn(f):
        for image, (_, meshes, _) in zip(images, panels):
            image.set_data(picture(meshes, 150 + 360 * f / FRAMES))

    FuncAnimation(fig, turn, FRAMES).save(f"figures/turntable_{name}.gif", PillowWriter(fps=18), dpi=100)
    plt.close(fig)
    print(name, flush=True)
