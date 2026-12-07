"""Render results to check them by eye: one row per shape, the target and then one column per results folder, one
colour per primitive, K and IoU under each picture. Pictures are drawn on the GPU with pyrender (OpenGL, headless
through EGL); matplotlib only lays them out.

Run from the project root:  python src/viz/render.py OUT.png FOLDER [FOLDER ...]
e.g. python src/viz/render.py ours_vs_resfit.png results/ours/seed0 results/resfit_convex/seed0
"""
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
import geometry
import superfrustums
from baseline import SHAPES
from data import DATA_DIR

NAMES = {"ours": "Ours", "resfit_convex": "ResFit + convex pieces", "resfit": "ResFit (our reimpl.)", "adam": "Adam",
         "evolution": "Ours without convex pieces"}  # results/<method>/seed<N> -> column label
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


def picture(meshes, azim=150, elev=15, colors=None):
    """RGB image of the meshes, one colour each (grey if only one). colors: a colour number per mesh (default 0, 1,
    2, ...), so an animation can keep a primitive's colour when the list order changes."""
    global renderer
    renderer = renderer or pyrender.OffscreenRenderer(SIZE, SIZE)
    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.35] * 3)
    for k, m in zip(colors or range(len(meshes)), meshes):
        color = list(PALETTE[k % len(PALETTE)]) if len(meshes) > 1 else [0.75] * 3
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
    out, folders = sys.argv[1], sys.argv[2:]
    fig, axes = plt.subplots(len(SHAPES), len(folders) + 1, figsize=(4 * (len(folders) + 1), 4 * len(SHAPES)))
    for r, name in enumerate(SHAPES):
        draw(axes[r, 0], target_mesh(name), "")
        axes[r, 0].text(-0.05, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=16,
                        fontweight="bold")
        for c, folder in enumerate(folders):
            meshes, score = result_meshes(folder, name)
            draw(axes[r, c + 1], meshes, f"K={score['k']}  IoU {score['iou']:.3f}")
    for ax, label in zip(axes[0], ["Target"] + [method_name(f) for f in folders]):
        ax.set_title(label, fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out, dpi=100, bbox_inches="tight")  # tight: keep the row labels left of the first column
