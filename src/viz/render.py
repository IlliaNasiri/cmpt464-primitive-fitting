"""Render results to check them by eye: one row per shape, the target and then one column per results folder, one
colour per primitive, K and IoU under each picture. Pictures are drawn on the GPU with pyrender (OpenGL, headless
through EGL); matplotlib only lays them out.

Run from the project root:  python src/viz/render.py OUT.png FOLDER [FOLDER ...] [--shapes ...] [--views AZIMUTH ...]
e.g. python src/viz/render.py ours_vs_resfit.png results/ours/seed0 results/resfit_convex/seed0
"""
import argparse
import itertools
import json
import os
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")  # render without a window
import matplotlib
import numpy as np
import pyrender
import torch
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
import geometry
import superfrustums
from baseline import SHAPES
from data import DATA_DIR

NAMES = {"ours": "Ours", "resfit_convex": "ResFit + pieces", "resfit": "ResFit (our reimpl.)", "adam": "Adam",
         "evolution": "Ours without piece edits"}  # results/<method>/seed<N> -> column label
SIZE = 600  # pixels per picture
PALETTE = plt.cm.tab20.colors + plt.cm.tab20b.colors  # 40 colours
renderer = None


def method_name(folder):
    return NAMES.get(folder.strip("/").split("/")[-2], folder)


def target_mesh(name):
    d = np.load(f"{DATA_DIR}/{name}/voxel_and_sdf.npz")
    mesh = trimesh.load(f"{DATA_DIR}/{name}/{name}.obj", force="mesh")
    mesh.vertices = (mesh.vertices - d["centroid"]) * d["scale"]  # into the frame of the sdf samples
    return [mesh]


def look_from(azim, elev, distance=3.0):
    """Camera pose looking at the origin from the given angles (degrees), y up."""
    a, e = np.radians(azim), np.radians(elev)
    z = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])  # camera looks along -z
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    pose[:3, 3] = distance * z
    return pose


def match(prev, ind, same=0.3):
    """Which primitive of `ind` is which of `prev` (K, P tensors): one-to-one, closest in log size and position,
    only pairs closer than `same`. -> list of (index in ind, index in prev)."""
    cost = torch.cdist(ind[:, :6], prev[:, :6]).cpu().numpy()
    return [(r, c) for r, c in zip(*linear_sum_assignment(cost)) if cost[r, c] < same]


def keep_colors(steps):
    """A colour number per primitive for a sequence of assemblies. Edits reorder the primitives, so each one keeps
    the colour of its match in the previous assembly; a primitive without a match is new and gets the first colour
    not used in its assembly."""
    colors = [list(range(len(steps[0])))]
    for prev, ind in zip(steps, steps[1:]):
        current = [None] * len(ind)
        for r, c in match(prev, ind):
            current[r] = colors[-1][c]
        free = (k for k in itertools.count() if k not in current)
        colors.append([k if k is not None else next(free) for k in current])
    return colors


def picture(meshes, azim=150, elev=15, colors=None, ghost=None):
    """RGB image of the meshes, one colour each (grey if only one). colors: a colour number per mesh (default 0, 1,
    2, ...), so an animation can keep a primitive's colour when the list order changes. ghost: a mesh drawn faintly
    see-through (the target, behind a fit)."""
    global renderer
    renderer = renderer or pyrender.OffscreenRenderer(SIZE, SIZE)
    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.35] * 3)
    if ghost is not None:
        material = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.55, 0.55, 0.6, 0.18], alphaMode="BLEND")
        scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(ghost.vertices, ghost.faces), material=material,
                                             smooth=False))
    for k, m in zip(range(len(meshes)) if colors is None else colors, meshes):
        color = list(PALETTE[k % len(PALETTE)]) if len(meshes) > 1 or colors is not None else [0.75] * 3
        material = pyrender.MetallicRoughnessMaterial(baseColorFactor=color + [1.0], metallicFactor=0.0,
                                                      roughnessFactor=0.8)
        plain = trimesh.Trimesh(m.vertices, m.faces)  # drop the file's own colours, so every mesh is lit alike
        scene.add(pyrender.Mesh.from_trimesh(plain, material=material, smooth=False))  # smooth breaks on the sofa's CAD mesh
    scene.add(pyrender.OrthographicCamera(xmag=1.05, ymag=1.05), pose=look_from(azim, elev))
    scene.add(pyrender.DirectionalLight(intensity=3.0), pose=look_from(azim - 30, elev + 40))
    return renderer.render(scene)[0]


def draw(ax, meshes, title, azim=150, colors=None):
    """The picture on a matplotlib axis, `title` under it. Returns the image, so animations can replace it."""
    image = ax.imshow(picture(meshes, azim, colors=colors))
    ax.set_axis_off()
    ax.text(0.5, 0.0, title, transform=ax.transAxes, ha="center", va="top", fontsize=10)
    return image


def result_meshes(folder, name):
    """One mesh per primitive of a saved result, and its metrics."""
    params = torch.load(f"{folder}/{name}.pt").to(geometry.torch.get_default_device())
    return [geometry.to_mesh(superfrustums, params[k:k + 1]) for k in range(len(params))], json.load(open(f"{folder}/metrics.json"))[name]


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("out")
    args.add_argument("folders", nargs="+")
    args.add_argument("--shapes", nargs="+", default=SHAPES)
    args.add_argument("--views", type=float, nargs="+", default=[150], help="camera azimuths, one set of columns each")
    args = args.parse_args()
    columns = [(azim, folder) for azim in args.views for folder in [None] + args.folders]  # None: the target
    fig, axes = plt.subplots(len(args.shapes), len(columns), figsize=(4 * len(columns), 4 * len(args.shapes)),
                             squeeze=False)
    for r, name in enumerate(args.shapes):
        axes[r, 0].text(-0.05, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=16,
                        fontweight="bold")
        for c, (azim, folder) in enumerate(columns):
            if folder is None:
                draw(axes[r, c], target_mesh(name), "", azim)
            else:
                meshes, score = result_meshes(folder, name)
                draw(axes[r, c], meshes, f"K={score['k']}  IoU {score['iou']:.3f}", azim)
    for ax, (azim, folder) in zip(axes[0], columns):
        label = "Target" if folder is None else method_name(folder)
        ax.set_title(label if len(args.views) == 1 else f"{label}, {azim:.0f}°", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(args.out, dpi=100, bbox_inches="tight")  # tight: keep the row labels left of the first column
