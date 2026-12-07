"""Our method: evolution decides the structure, Adam tunes the numbers (evolution.py), plus two structural edits that
cut regions into convex pieces.

Why convex pieces: a solid, straight SuperFrustum is convex. Fitted to a region with dents or holes, it fills them
in: a ring becomes a disc, a palm with fingers becomes a mitten, an L-bracket becomes a box. This happens on any shape.
How: convexity = region volume / volume of its convex hull. Below 0.7 the region is cut in two at the median of its
longest axis and each half is checked again (the idea of approximate convex decomposition, e.g. V-HACD).

  add_parts    an uncovered region (residual_region in evolution.py), cut into convex pieces, one primitive per piece.
               The starting assembly is built with it, and it is offered next to the plain add (one primitive for
               the whole region); the fitness decides which survives.
  refit_parts  revisits an earlier decision. A primitive can cover far more than the shape (a plate across a
               handle's hole, one box over three fingers); the add edits only look at what is uncovered, so nothing
               else fixes this. Pick a primitive (probability ~ its volume outside the shape), keep only the shape's
               voxels it covers, cut them into convex pieces, one primitive per piece.

--method resfit runs the fair baseline: ResFit-lite with the same convex start and add_parts as its add step. No
refit_parts: greedy ResFit never revisits a primitive.

Run from the project root:  python src/ours.py [--method evolution|resfit] [--seed N]
Writes results/ours/seed<N> or results/resfit_convex/seed<N>.
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.spatial import ConvexHull, QhullError

sys.path.insert(0, os.path.dirname(__file__))
import superfrustums
from baseline import run_all
from evolution import EDITS, evolve, residual_region, resfit


def convex_pieces(points, voxel_size, threshold=0.7, min_points=30, max_pieces=8):
    """Split (N, 3) voxel centers into roughly convex groups -> list of (n_i, 3) arrays."""
    corners = voxel_size / 2 * np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    pieces, done = [points], []
    while pieces and len(pieces) + len(done) < max_pieces:
        p = pieces.pop()
        try:  # hull of the voxels' corners, not their centers: a hull through centers is too small for thin regions
            convexity = len(p) * voxel_size ** 3 / ConvexHull((p[:, None] + corners).reshape(-1, 3)).volume
        except QhullError:  # flat or tiny: nothing to split
            convexity = 1.0
        if convexity >= threshold or len(p) < 2 * min_points:
            done.append(p)
            continue
        axis = np.linalg.eigh(np.cov(p.T))[1][:, -1]  # longest axis
        t = (p - p.mean(0)) @ axis
        pieces += [p[t <= np.median(t)], p[t > np.median(t)]]
    return done + pieces


def fit_pieces(points, d):
    """One primitive per convex piece of (N, 3) voxel centers -> (pieces, N_PARAMS)."""
    return torch.cat([d["prim"].fit_region(p) for p in convex_pieces(points, 2 / len(d["voxels"]))])


def add_parts(ind, d):
    region = residual_region(ind, d)
    if region is None:
        return ind
    return torch.cat([ind, fit_pieces(d["voxel_centers_np"][region.ravel()], d)])


def refit_parts(ind, d):
    inside = (d["prim"].sdf(ind, d["voxel_centers"][:, None]) < 0).cpu().numpy()  # (voxels, K)
    target = d["voxels"].ravel()
    spill = (inside & ~target[:, None]).sum(0)
    if spill.sum() == 0:
        return ind
    i = int(torch.multinomial(torch.tensor(spill, dtype=torch.float32), 1))
    rest = torch.cat([ind[:i], ind[i + 1:]])
    covered = inside[:, i] & target
    if covered.sum() < 10:
        return rest
    return torch.cat([rest, fit_pieces(d["voxel_centers_np"][covered], d)])


def ours(shape, seed=0, history=None):
    return evolve(shape, superfrustums, seed=seed, edits=EDITS + (add_parts, refit_parts), start_edit=add_parts,
                  generations=24, steps=100, points_per_step=(2048, 1024), history=history)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--method", choices=("evolution", "resfit"), default="evolution")
    args.add_argument("--seed", type=int, default=0)
    args = args.parse_args()
    prim = superfrustums
    if args.method == "evolution":
        method = lambda _, shape: ours(shape, args.seed)
        out = "ours"
    else:
        method = lambda _, shape: resfit(shape, prim, seed=args.seed, add_edit=add_parts, start_edit=add_parts,
                                         points_per_step=(2048, 1024))
        out = "resfit_convex"
    run_all(method, prim, f"results/{out}/seed{args.seed}")
