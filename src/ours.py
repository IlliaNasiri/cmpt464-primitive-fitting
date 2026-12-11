"""Our method: evolution decides the structure, Adam tunes the numbers (evolution.py), plus two structural edits that
cut regions into pieces that one primitive each can cover.

Why pieces: one straight, solid primitive fitted to a region with dents or holes fills them in: a ring becomes a disc,
a palm with fingers becomes a mitten. But a SuperFrustum can also bend and be hollow, so the test is not "is the piece
convex" but "does one primitive fit it": for each piece, superfrustums.candidates gives a straight, a bent and a hollow
primitive fitted in closed form; the best voxel IoU with the piece is kept. Below 0.7, the piece is cut in two at the
median of its longest axis and each half is tried again. A handle's arc stays one bent primitive, a ring one hollow one.
(Version 10 cut on convexity, volume / convex-hull volume < 0.7, the idea of approximate convex decomposition, e.g.
V-HACD; that cut every handle into straight sticks.)

  add_parts    an uncovered region (residual_region in evolution.py), cut into pieces, one primitive per piece.
               The starting assembly is built with it, and it is offered next to the plain add (one primitive for
               the whole region); the fitness decides which survives.
  refit_parts  revisits an earlier decision. A primitive can cover far more than the shape (a plate across a
               handle's hole, one box over three fingers); the add edits only look at what is uncovered, so nothing
               else fixes this. Pick a primitive (probability ~ its volume outside the shape), keep only the shape's
               voxels it covers, cut them into pieces, one primitive per piece.

--method resfit runs the fair baseline: ResFit-lite with the same start and add_parts as its add step. No
refit_parts: greedy ResFit never revisits a primitive.

Run from the project root:  python src/ours.py [--method evolution|resfit] [--seed N]
Writes results/ours/seed<N> or results/resfit_convex/seed<N>.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import superfrustums
from baseline import run_all
from evolution import EDITS, evolve, residual_region, resfit


def fit_pieces(mask, d, threshold=0.7, min_voxels=30, max_pieces=8):
    """Cover the voxels in mask (V,) with primitives -> (pieces, N_PARAMS). Each piece gets the candidate primitive
    (straight, bent, ring) with the best voxel IoU against it; below `threshold`, the piece is cut in two at the median
    of its longest axis and each half is tried again."""
    todo, done = [mask], []
    while todo:
        piece = todo.pop()
        points = d["voxel_centers_np"][piece]
        options = d["prim"].candidates(points)
        inside = d["prim"].sdf(options, d["voxel_centers"][:, None]) < 0  # (V, candidates)
        target = torch.tensor(piece)[:, None]
        iou = (inside & target).sum(0) / (inside | target).sum(0)
        best = int(iou.argmax())
        if iou[best] >= threshold or piece.sum() < 2 * min_voxels or len(todo) + len(done) + 2 > max_pieces:
            done.append(options[best])
            continue
        axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]  # longest axis
        t = (points - points.mean(0)) @ axis
        for half in (t <= np.median(t), t > np.median(t)):
            sub = np.zeros_like(piece)
            sub[np.flatnonzero(piece)[half]] = True
            todo.append(sub)
    return torch.stack(done)


def add_parts(ind, d):
    region = residual_region(ind, d)
    if region is None:
        return ind
    return torch.cat([ind, fit_pieces(region.ravel(), d)])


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
    return torch.cat([rest, fit_pieces(covered, d)])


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
