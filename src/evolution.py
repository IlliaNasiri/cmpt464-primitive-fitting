"""Evolution decides the structure, Adam tunes the numbers, interleaved (a memetic algorithm).

Gradients are good at continuous parameters (size, position, rotation, shape) and cannot make yes/no decisions: how
many primitives, where a new one goes, whether to split, merge or delete one. Evolution makes those decisions.

Individual: a (K, P) tensor of primitive parameters (SuperFrustum by default, P = 14).
Each generation:
  1. each child = a random survivor + one structural edit: add / split / merge / remove / reshape / keep (no edit)
  2. every child gets `steps` Adam steps (all children at once on the GPU, each with its own loss)
  3. the `mu` best of survivors + children survive, judged on the fitness after refinement
Fitness (lower is better), on the fitting data only:
    (1 - IoU) + 3 * (completeness + accuracy) + k_penalty * K
    IoU:          inside/outside agreement on the fitting sdf samples
    completeness: mean |union sdf| at the target's surface points (is every part of the target covered by a surface?)
    accuracy:     mean distance from points on the union's surface to the target's surface (does anything stick out?)
Start: 4 add edits on an empty assembly (like ResFit's first decomposition). End: greedy pruning, then a longer Adam run.

Also here: resfit(), our reimplementation of ResFit's greedy loop (Ganeshan et al., CVPR 2026), the baseline that
makes the same decisions without a population and without going back.

Run from the project root:  python src/evolution.py [--method evolution|resfit] [--seed N]
Writes results/<method>/seed<seed>.
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
import geometry
import superfrustums
from baseline import run_all


def distance_grid(surface, res=128):
    """Unsigned distance from every cell of a res^3 grid over [-1, 1]^3 to the nearest target surface point, laid out
    [z, y, x] as grid_sample wants. Computed once per shape, then looked up on the GPU."""
    c = (np.arange(res) + 0.5) / res * 2 - 1
    zyx = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    dist = cKDTree(surface).query(zyx[:, ::-1], workers=-1)[0]  # grid point (z, y, x) -> query at (x, y, z)
    return torch.tensor(dist.reshape(1, 1, res, res, res), dtype=torch.float32)


def distance_to_target(points, grid):
    return torch.nn.functional.grid_sample(grid, points.view(1, -1, 1, 1, 3), align_corners=False,
                                           padding_mode="border").view(-1)


@torch.no_grad()
def fitness(inds, d, batch=8):
    """Fitness of a list of individuals -> list of floats. All primitives of `batch` individuals are evaluated in one
    go on the GPU, then split per individual."""
    if len(inds) > batch:
        return fitness(inds[:batch], d) + fitness(inds[batch:], d)
    prim = d["prim"]
    flat, counts = torch.cat(inds), [len(ind) for ind in inds]
    inside = torch.stack([s.min(1).values < 0 for s in prim.sdf(flat, d["points"][:, None]).split(counts, 1)])
    iou = (inside & d["inside"]).sum(1) / (inside | d["inside"]).sum(1)
    completeness = torch.stack([s.min(1).values.abs().mean() for s in prim.sdf(flat, d["surface"][:, None]).split(counts, 1)])
    points, converged = geometry.surface_points(prim, flat)
    accuracy = []
    for ind, p, ok in zip(inds, points.split(counts, 1), converged.split(counts, 1)):
        p = p[ok]
        p = p[geometry.union_sdf(prim, ind, p) > -1e-3]  # drop points inside another primitive
        accuracy.append(distance_to_target(p, d["distance_grid"]).mean() if len(p) else torch.tensor(1.0))
    k = torch.tensor(counts, dtype=torch.float32)
    return (1 - iou + 3 * (completeness + torch.stack(accuracy)) + d["k_penalty"] * k).tolist()


CHUNK = 3072


def refine(inds, d, steps, lr=0.01):
    """Adam on every individual at once: all primitives sit in one tensor, but each individual's loss only sees its own
    primitives, so this is the same as separate runs, just faster. Same loss as the baseline, on a random batch of
    d["points_per_step"] = (fitting points, surface points) each step; None surface points: all of them."""
    n_points, n_surface = d["points_per_step"]
    prim, counts = d["prim"], [len(ind) for ind in inds]
    params = torch.cat(inds).clone().requires_grad_()
    owner = torch.arange(len(inds)).repeat_interleave(torch.tensor(counts))  # which individual each primitive is in
    opt = torch.optim.Adam([params], lr=lr, capturable=True)

    n_surface = n_surface or len(d["surface"])
    weight = torch.cat([torch.full((n_points,), 1 / n_points), torch.full((n_surface,), 1 / n_surface)])

    def step():
        i = torch.randint(len(d["points"]), (n_points,))
        surface = d["surface"] if n_surface == len(d["surface"]) else d["surface"][torch.randint(len(d["surface"]), (n_surface,))]
        points, target = torch.cat([d["points"][i], surface]), torch.cat([d["sdf"][i], torch.zeros(n_surface)])
        opt.zero_grad()
        # the loss is a sum over points: chunks of CHUNK points give the same gradient, and a chunk's
        # (points, primitives) tensors stay in the GPU's cache (a 12k-point step is ~2x faster this way)
        for p, t, w in zip(points.split(CHUNK), target.split(CHUNK), weight.split(CHUNK)):
            f = prim.sdf(params, p[:, None])  # (points, all primitives)
            union = f.new_zeros(len(f), len(inds)).scatter_reduce(1, owner.expand_as(f), f, "amin", include_self=False)
            ((union - t[:, None]).abs() * w[:, None]).sum().backward()
        opt.step()

    # Each step launches ~1000 tiny GPU kernels, so Python is the bottleneck. A CUDA graph records one step after a
    # few warm-up steps and replays all its kernels in one call.
    with torch.enable_grad():
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        for _ in range(steps - 3):
            graph.replay()
    return list(params.detach().split(counts))


# --- structural edits: (individual, data) -> new individual ---

def residual_region(ind, d):
    """A region of the shape that no primitive covers yet, as a boolean voxel mask (None if there is none).
    Residual = target voxels outside every primitive. Its thickness (distance to the nearest non-residual voxel) says
    how deep each residual voxel is. Seed: a residual voxel picked with probability ~ thickness^2 (thinner than 1.5
    voxels: ignored, those are slivers along the surface). Region, as in ResFit's morphological decomposition: keep the
    residual at least half as thick as the seed (erode: thick parts split apart where the residual narrows), take the
    seed's connected piece, grow it back by that half-thickness (dilate)."""
    voxels = d["voxels"]
    covered = np.zeros_like(voxels) if len(ind) == 0 else \
        (geometry.union_sdf(d["prim"], ind, d["voxel_centers"]) < 0).reshape(voxels.shape).cpu().numpy()
    thickness = ndimage.distance_transform_edt(voxels & ~covered)
    weight = thickness ** 2 * (thickness >= 1.5)
    if weight.sum() == 0:
        return None
    seed = np.unravel_index(np.random.choice(weight.size, p=(weight / weight.sum()).ravel()), voxels.shape)
    radius = thickness[seed] / 2
    labels, _ = ndimage.label(thickness >= radius)
    box = ndimage.find_objects(labels)[labels[seed] - 1]  # bounding box of the seed's piece, padded for the dilation
    pad = int(np.ceil(radius)) + 1
    box = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in box)
    region = np.zeros_like(voxels)
    region[box] = (thickness[box] > 0) & (ndimage.distance_transform_edt(labels[box] != labels[seed]) <= radius)
    return region


def add(ind, d):
    """Fit one new primitive to an uncovered region (see residual_region)."""
    region = residual_region(ind, d)
    if region is None:
        return ind
    return torch.cat([ind, d["prim"].fit_region(d["voxel_centers_np"][region.ravel()])])


def split(ind, d):
    """Cut one primitive in two."""
    i = random.randrange(len(ind))
    return torch.cat([ind[:i], d["prim"].split_one(ind[i]), ind[i + 1:]])


def merge(ind, d):
    """Replace a primitive and its nearest neighbour by one primitive fitted to the target voxels inside either."""
    if len(ind) == 1:
        return ind
    center = d["prim"].bounds(ind)[0]
    i = random.randrange(len(ind))
    j = int((center - center[i]).norm(dim=1).add(torch.eye(len(ind))[i] * 1e9).argmin())
    inside = d["prim"].sdf(ind[[i, j]], d["voxel_centers"][:, None]).min(1).values < 0
    region = inside.cpu().numpy() & d["voxels"].ravel()
    if region.sum() < 10:
        return ind
    keep = [k for k in range(len(ind)) if k not in (i, j)]
    return torch.cat([ind[keep], d["prim"].fit_region(d["voxel_centers_np"][region])])


def remove(ind, d):
    if len(ind) == 1:
        return ind
    i = random.randrange(len(ind))
    return torch.cat([ind[:i], ind[i + 1:]])


def reshape(ind, d):
    """Same placement, a random new shape (roundness, taper, bend, ...): a jump that small gradient steps never make."""
    ind = ind.clone()
    i = random.randrange(len(ind))
    ind[i] = d["prim"].reshape(ind[i])
    return ind


def keep(ind, d):
    """No edit: the child only gets more Adam steps."""
    return ind


EDITS = (add, split, merge, remove, reshape, keep)


def prune(ind, d):
    """Drop the primitive whose removal lowers the fitness most; repeat until no removal helps."""
    best = fitness([ind], d)[0]
    while len(ind) > 1:
        candidates = [torch.cat([ind[:i], ind[i + 1:]]) for i in range(len(ind))]
        fits = fitness(candidates, d)
        i = int(np.argmin(fits))
        if fits[i] >= best:
            break
        ind, best = candidates[i], fits[i]
    return ind


def setup(shape, prim, k_penalty, seed, start_edit, points_per_step, n_start=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    res = len(shape["voxels"])
    centers = geometry.grid(torch.full((3,), -1 + 1 / res), torch.full((3,), 1 - 1 / res), res)  # voxel centers
    sdf = torch.tensor(shape["fit_sdf"])
    d = {"prim": prim, "k_penalty": k_penalty, "points_per_step": points_per_step, "points": torch.tensor(shape["fit_points"]), "sdf": sdf,
         "inside": sdf < 0, "surface": torch.tensor(shape["surface"]), "distance_grid": distance_grid(shape["surface"]),
         "voxels": shape["voxels"].astype(bool), "voxel_centers": centers, "voxel_centers_np": centers.cpu().numpy()}
    first = torch.zeros(0, prim.N_PARAMS)
    for _ in range(n_start):
        first = start_edit(first, d)
    return d, first


def evolve(shape, prim, mu=4, n_children=12, generations=12, steps=300, final_steps=500, k_penalty=0.003, seed=0,
           edits=EDITS, start_edit=add, points_per_step=(8192, None), history=None):
    """history: a list that, if given, receives (best assembly, step, fitness) for the start before and after Adam,
    every generation (step = name of the edit that made the best child, or None if no child beat the survivors) and
    the end (after pruning). For the figures; the method does not use it."""
    history = [] if history is None else history
    d, first = setup(shape, prim, k_penalty, seed, start_edit, points_per_step)
    history.append((first, "start", fitness([first], d)[0]))
    first = refine([first], d, steps)[0]
    pop = [(fitness([first], d)[0], first)]
    history.append((first, "adam", pop[0][0]))
    for gen in range(generations):
        parents = [random.choice(pop)[1] for _ in range(n_children)]
        used = [random.choice(edits) for _ in parents]
        children = refine([edit(parent, d) for edit, parent in zip(used, parents)], d, steps)
        pop = sorted(pop + list(zip(fitness(children, d), children)), key=lambda x: x[0])[:mu]  # (mu + lambda)
        winner = next((edit.__name__ for edit, child in zip(used, children) if child is pop[0][1]), None)
        history.append((pop[0][1], winner, pop[0][0]))
        print(f"  gen {gen:3d}  fitness {pop[0][0]:.4f}  K {len(pop[0][1])}", flush=True)
    final = refine([prune(pop[0][1], d)], d, final_steps)[0]
    history.append((final, "prune", fitness([final], d)[0]))
    return final


def resfit(shape, prim, n_add=4, steps=300, final_steps=500, k_penalty=0.003, seed=0, max_rounds=20, patience=3,
           add_edit=add, start_edit=add, points_per_step=(8192, None)):
    """ResFit's loop, simplified: each round adds n_add primitives on the residual, optimizes all primitives together,
    prunes. It stops after `patience` rounds in a row without a better fitness and returns the best assembly seen.
    One trajectory, decisions are never revisited (their existence probabilities can only delete primitives).
    Not in our version: their Gumbel-softmax existence, curvature weights, two-phase schedule."""
    d, ind = setup(shape, prim, k_penalty, seed, start_edit, points_per_step)
    ind = refine([ind], d, steps)[0]
    best, best_fit, waited = ind, fitness([ind], d)[0], 0
    for r in range(max_rounds):
        for _ in range(n_add):
            ind = add_edit(ind, d)
        ind = prune(refine([ind], d, steps)[0], d)
        fit = fitness([ind], d)[0]
        print(f"  round {r}  fitness {fit:.4f}  K {len(ind)}", flush=True)
        if fit < best_fit:
            best, best_fit, waited = ind, fit, 0
        else:
            waited += 1
            if waited == patience:
                break
    return refine([best], d, final_steps)[0]

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--method", choices=("evolution", "resfit"), default="evolution")
    args.add_argument("--seed", type=int, default=0)
    args = args.parse_args()
    method = evolve if args.method == "evolution" else resfit
    run_all(lambda name, shape: method(shape, superfrustums, seed=args.seed), superfrustums,
            f"results/{args.method}/seed{args.seed}")
