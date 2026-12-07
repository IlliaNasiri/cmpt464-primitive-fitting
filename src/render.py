"""Render results to check them by eye: one row per shape, the target and then one column per results folder, one
colour per primitive, K and IoU in the title.

Run from the project root:  python src/render.py OUT.png FOLDER [FOLDER ...]
e.g. python src/render.py ours_vs_resfit.png results/ours/seed0 results/resfit_convex/seed0
"""
import json
import os
import sys

import matplotlib
import numpy as np
import torch
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(__file__))
import geometry
import superfrustums
from baseline import SHAPES
from data import DATA_DIR

LIGHT = np.array([0.4, -0.6, 0.8]) / np.linalg.norm([0.4, -0.6, 0.8])


def target_mesh(name):
    d = np.load(f"{DATA_DIR}/{name}/voxel_and_sdf.npz")
    mesh = trimesh.load(f"{DATA_DIR}/{name}/{name}.obj", force="mesh")
    mesh.vertices = (mesh.vertices - d["centroid"]) * d["scale"]  # into the frame of the sdf samples
    return [mesh]


def draw(ax, meshes, title):
    """All faces in one collection, so matplotlib depth-sorts them together."""
    tris, colors = [], []
    for k, m in enumerate(meshes):
        tri = m.vertices[m.faces][:, :, [0, 2, 1]]  # y up
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        base = np.array(plt.cm.tab20(k % 20)[:3]) if len(meshes) > 1 else np.full(3, 0.75)
        tris.append(tri)
        colors.append(base * (0.4 + 0.6 * np.abs(normal @ LIGHT))[:, None])
    ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=np.concatenate(colors), linewidths=0))
    ax.set_xlim(-0.8, 0.8), ax.set_ylim(-0.8, 0.8), ax.set_zlim(-0.8, 0.8)
    ax.view_init(15, -60)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


if __name__ == "__main__":
    out, folders = sys.argv[1], sys.argv[2:]
    fig = plt.figure(figsize=(4 * (len(folders) + 1), 4 * len(SHAPES)))
    for r, name in enumerate(SHAPES):
        draw(fig.add_subplot(len(SHAPES), len(folders) + 1, r * (len(folders) + 1) + 1, projection="3d"),
             target_mesh(name), f"{name}: target")
        for c, folder in enumerate(folders):
            params = torch.load(f"{folder}/{name}.pt").to(geometry.torch.get_default_device())
            score = json.load(open(f"{folder}/metrics.json"))[name]
            meshes = [geometry.to_mesh(superfrustums, params[k:k + 1]) for k in range(len(params))]
            draw(fig.add_subplot(len(SHAPES), len(folders) + 1, r * (len(folders) + 1) + c + 2, projection="3d"),
                 meshes, f"{folder.split('superfrustums/')[-1]}\nK={score['k']}  IoU {score['iou']:.3f}")
    plt.tight_layout()
    plt.savefig(out, dpi=70)
