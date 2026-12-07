"""Baseline: K random primitives fitted by gradient descent (Adam); K stays fixed. Best of several random restarts
(lowest loss), to give it a compute budget comparable to the evolution's.
For a fair comparison K is, per shape, the K our method ended with (results/ours/seed<seed>/
metrics.json, so run ours.py first; without that file K = 8). Same primitive (SuperFrustum), same data, same metrics.

Loss = mean |union_sdf(p) - sdf(p)| over the fitting half of the sdf samples  +  mean |union_sdf(s)| over the surface
points (pulls the union's surface onto the target's surface).

This file also holds what every method shares: the evaluation and the writing of results.
Evaluation: IoU of inside/outside on the held-out sdf samples; voxel IoU against the given 64^3 voxels; Chamfer between 10k points sampled uniformly on the
union's surface (marching cubes, 128^3) and the target's surface points; K.
Run from the project root:  python src/baseline.py [--seed N]   (after python src/ours.py --seed N)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import geometry
import superfrustums
from data import load_shape
from metrics import chamfer, iou

SHAPES = ["dog", "hand", "pot", "rod", "sofa"]


def fit(shape, prim, k, steps=2000, lr=0.01, seed=0, restarts=4):
    torch.manual_seed(seed)
    surface, pts, vals = (torch.tensor(shape[key]) for key in ("surface", "fit_points", "fit_sdf"))
    best = None
    for _ in range(restarts):
        params = prim.random_primitives(k, surface).requires_grad_()
        opt = torch.optim.Adam([params], lr=lr)
        for _ in range(steps):
            loss = (geometry.union_sdf(prim, params, pts) - vals).abs().mean() + geometry.union_sdf(prim, params, surface).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if best is None or loss.item() < best[0]:
            best = (loss.item(), params.detach())
    return best[1]


@torch.no_grad()
def evaluate(params, shape, prim):
    pred_inside = (geometry.union_sdf(prim, params, torch.tensor(shape["test_points"])) < 0).cpu().numpy()
    res = len(shape["voxels"])
    centers = geometry.grid(torch.full((3,), -1 + 1 / res), torch.full((3,), 1 - 1 / res), res)
    pred_voxels = (geometry.union_sdf(prim, params, centers) < 0).cpu().numpy()
    mesh = geometry.union_mesh(prim, params)
    return {"chamfer": float(chamfer(mesh.sample(10000, seed=0), shape["surface"])),
            "iou": float(iou(pred_inside, shape["test_sdf"] < 0)),
            "voxel_iou": float(iou(pred_voxels, shape["voxels"].ravel() > 0)),
            "k": len(params)}


def run_all(method, prim, out):
    """method(name, shape) -> params (K, N_PARAMS). Writes out/<shape>.pt (params), out/<shape>.obj (one closed mesh
    per primitive) and out/metrics.json (per shape and mean)."""
    os.makedirs(out, exist_ok=True)
    scores = {}
    for name in SHAPES:
        shape = load_shape(name)
        start = time.time()
        params = method(name, shape)
        seconds = time.time() - start
        torch.save(params.cpu(), f"{out}/{name}.pt")
        geometry.to_mesh(prim, params).export(f"{out}/{name}.obj")
        scores[name] = {**evaluate(params, shape, prim), "seconds": round(seconds)}
        print(name, scores[name], flush=True)
    scores["mean"] = {m: float(np.mean([s[m] for s in scores.values()])) for m in ("chamfer", "iou", "voxel_iou", "k", "seconds")}
    print("mean", scores["mean"], flush=True)
    json.dump(scores, open(f"{out}/metrics.json", "w"), indent=2)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, default=0)
    args = args.parse_args()
    ours_file = f"results/ours/seed{args.seed}/metrics.json"
    ours = json.load(open(ours_file)) if os.path.exists(ours_file) else {}
    run_all(lambda name, shape: fit(shape, superfrustums, ours[name]["k"] if name in ours else 8, seed=args.seed),
            superfrustums, f"results/adam/seed{args.seed}")
