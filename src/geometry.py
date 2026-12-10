"""Geometry that works for any primitive type. A primitive module (here superfrustums.py) only defines its parameters and its signed distance; everything here works from that distance:
union, inside test, points on the surface, meshes.

Primitive module interface:
    N_PARAMS                      number of parameters per primitive
    sdf(params, p)                params (K, N_PARAMS), p (..., K or 1, 3) -> signed distance (..., K), < 0 inside
    bounds(params)                center (K, 3) and radius (K,) of a ball containing each primitive
    random_primitives(k, surface) k random primitives in the shape's bounding box (the baseline's start)
    fit_region(points)            one primitive fitted to a region, (N, 3) numpy -> (1, N_PARAMS)
    candidates(points)            several primitives fitted to a region, for ours.py to choose from -> (C, N_PARAMS)
    split_one(row)                one primitive cut in two -> (2, N_PARAMS)
    reshape(row)                  same placement, a random new shape (box / round / tapered / ...) -> (N_PARAMS,)
"""
import math

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")  # every new tensor goes to the GPU when there is one


def rotation(rotvec):
    """Axis-angle (K, 3) -> rotation matrices (K, 3, 3), Rodrigues' formula (matrix_exp waits for the GPU)."""
    skew = torch.zeros(len(rotvec), 3, 3)
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -rotvec[:, 2], rotvec[:, 1], -rotvec[:, 0]
    skew = skew - skew.transpose(1, 2)
    angle = (rotvec.pow(2).sum(1) + 1e-12).sqrt()[:, None, None]
    return torch.eye(3) + angle.sin() / angle * skew + (1 - angle.cos()) / angle ** 2 * skew @ skew


def to_local(p, position, rotvec):
    """World points p (..., K or 1, 3) -> each primitive's local frame R^T (p - position), (..., K, 3)."""
    r = rotation(rotvec)
    if p.shape[-2] == 1:  # the same points for every primitive: one matrix product, much faster than K small ones
        return (p[..., 0, :] @ r.transpose(0, 1).flatten(1)).unflatten(-1, (-1, 3)) - torch.einsum("ki,kij->kj", position, r)
    return torch.einsum("...ki,kij->...kj", p - position, r)


def pca_frame(points):
    """Principal axes of (N, 3) numpy points: rotation vector (3,) whose matrix has the axes as columns, sorted by
    increasing variance (so the local z axis is the longest), and the points in that frame (N, 3)."""
    _, axes = np.linalg.eigh(np.cov(points.T))
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1  # a rotation, not a reflection
    return Rotation.from_matrix(axes).as_rotvec(), (points - points.mean(0)) @ axes


def union_sdf(prim, params, points):
    """Signed distance of the union (min over primitives) at (N, 3) points -> (N,)."""
    return prim.sdf(params, points[:, None]).min(1).values


def fibonacci_sphere(n):
    i = torch.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = i * math.pi * (3 - math.sqrt(5))  # golden angle
    return torch.stack([(1 - z ** 2).sqrt() * phi.cos(), (1 - z ** 2).sqrt() * phi.sin(), z], -1)


def surface_points(prim, params, n=100, steps=5):
    """Fixed points on each primitive's surface -> (n, K, 3) and whether each converged (n, K).
    Start on a ball around each primitive and take Newton steps p <- p - f(p) grad f / |grad f|^2 toward its zero set.
    Deterministic, so an individual always gets the same fitness."""
    center, radius = prim.bounds(params)
    p = center + radius[:, None] * fibonacci_sphere(n)[:, None]  # (n, K, 3)
    with torch.enable_grad():
        for _ in range(steps):
            p = p.detach().requires_grad_()
            f = prim.sdf(params, p)
            (grad,) = torch.autograd.grad(f.sum(), p)
            p = p - (f / (grad.pow(2).sum(-1) + 1e-12))[..., None] * grad
    p = p.detach()
    return p, prim.sdf(params, p).abs() < 1e-3


def grid(lo, hi, res):
    """res^3 grid of points between corners lo and hi (3,) -> (res^3, 3), indexed [x, y, z]."""
    axes = [torch.linspace(lo[i], hi[i], res) for i in range(3)]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _mesh_from_values(values, lo, hi, res):
    v = values.reshape(res, res, res).cpu().numpy()
    if v.min() >= 0 or v.max() <= 0:
        return None
    spacing = tuple(((hi - lo) / (res - 1)).tolist())
    verts, faces, _, _ = marching_cubes(v, 0.0, spacing=spacing)
    return trimesh.Trimesh(verts + lo.cpu().numpy(), faces)


def to_mesh(prim, params, res=48):
    """One marching-cubes mesh per primitive, concatenated (the parts stay visible as separate pieces)."""
    center, radius = prim.bounds(params)
    meshes = []
    for k in range(len(params)):
        lo, hi = center[k] - radius[k] * 1.05, center[k] + radius[k] * 1.05
        mesh = _mesh_from_values(prim.sdf(params[k:k + 1], grid(lo, hi, res)[:, None])[:, 0], lo, hi, res)
        if mesh is not None:
            meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def union_mesh(prim, params, res=128, chunk=262144):
    """Marching-cubes mesh of the union over [-1.1, 1.1]^3 (used to sample its surface uniformly for Chamfer)."""
    lo, hi = torch.full((3,), -1.1), torch.full((3,), 1.1)
    points = grid(lo, hi, res)
    values = torch.cat([union_sdf(prim, params, points[i:i + chunk]) for i in range(0, len(points), chunk)])
    return _mesh_from_values(values, lo, hi, res)
