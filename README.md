# Primitive fitting with evolution + gradients

CMPT 464/764 course project (SFU, Fall 2026). We describe a 3D shape as a small set of simple solids ("primitives"),
here **SuperFrusta**, the primitive of the current state of the art, ResFit (Ganeshan et al., CVPR 2026).

**The idea in one sentence:** gradient descent is good at the continuous numbers of a primitive (size, position,
rotation, roundness), but it cannot make yes/no decisions (how many primitives, where a new one goes, whether to split
or delete one). So we let an **evolution strategy make the discrete decisions** and **Adam tune the numbers**,
interleaved. ResFit makes those decisions greedily and never revisits them; a population can.

<p align="center"><img src="figures/story_pot.gif" width="480" alt="How our method rebuilds the pot, step by step"></p>

![Our method vs the baselines on the 5 shapes](figures/methods_seed0.png)
*Columns: target, ours, ResFit + convex pieces, ResFit (our reimplementation), Adam. One colour per primitive.*

| method (seed 0, mean of 5 shapes) | IoU ↑ | Chamfer ↓ | primitives | seconds / shape |
|---|---|---|---|---|
| **ours** (evolution + Adam + convex pieces) | **0.919** | **0.0153** | 16.6 | 25 |
| ResFit + convex pieces (same tools, greedy, no evolution) | 0.882 | 0.0165 | 14.0 | 13 |
| ResFit, our reimplementation (3 seeds) | 0.802 | 0.0225 | 6.8 | 54 |
| Adam from random primitives (same K as ours) | 0.837 | 0.0218 | 16.6 | 102 |

IoU: volume overlap with the shape, on held-out points. Chamfer: distance between the two surfaces.

---

## Contents

1. [The problem and the data](#1-the-problem-and-the-data)
2. [The primitive: SuperFrustum](#2-the-primitive-superfrustum)
3. [Our method](#3-our-method)
4. [Baselines](#4-baselines)
5. [Results](#5-results)
6. [What we tried along the way](#6-what-we-tried-along-the-way)
7. [Making it fast](#7-making-it-fast)
8. [Repository layout](#8-repository-layout)
9. [How to run](#9-how-to-run)
10. [Limitations and next steps](#10-limitations-and-next-steps)

## 1. The problem and the data

Input: a shape (dog, hand, pot, rod, sofa), given as 100k points with their signed distance to the surface (negative
inside), 4096 points on the surface and a 64³ voxel grid. Output: a few primitives whose union looks like the shape.

The signed-distance points are split once (seed 0) into a **fitting half**, the only data any method sees, and a
**held-out half** for evaluation.

Metrics (`src/baseline.py: evaluate`):
- **IoU**: inside/outside agreement on the held-out points (volume).
- **Voxel IoU**: the same against the given 64³ voxels.
- **Chamfer**: 10k points on the union's surface vs. the 4096 target surface points (surface).
- **K**: number of primitives, and **seconds** per shape.

## 2. The primitive: SuperFrustum

One primitive that covers boxes, cylinders, cones and spheres, plus tapered, bent and hollow versions
(`src/superfrustums.py`, 14 numbers: size 3, position 3, rotation 3, and roundness, dilation, taper, bend, hollowness).
We implemented it from the ResFit supplementary material (their code is not public), with one documented change: the
paper's formula gives wrong distances deep inside solid primitives, so we moved the inner edge (details in the file).

Using their primitive means the only difference between us and ResFit is **how the primitives are chosen**.

## 3. Our method

```mermaid
flowchart LR
    S["start: cover the shape<br/>with convex pieces"] --> P["population<br/>(4 best assemblies)"]
    P --> C["12 children:<br/>survivor + 1 structural edit"]
    C --> A["100 Adam steps per child<br/>(all children at once on the GPU)"]
    A --> F["fitness of each child"]
    F -->|"keep the 4 best"| P
    P -->|"after 24 generations"| E["prune useless primitives<br/>+ 500 Adam steps"]
```

![How our method learns: best assembly per generation](figures/learning.gif)
*The best assembly of the population after the start, after each generation, and at the end (after pruning).*

This is a *memetic algorithm*: evolution on top, local optimization (Adam) inside every step
(`src/evolution.py: evolve`).

**Structural edits** (each child gets one, chosen at random):

| edit | what it does | file |
|---|---|---|
| add | fit one primitive to the largest uncovered part of the shape | evolution.py |
| add_parts | same region, but cut into convex pieces first, one primitive each | ours.py |
| refit_parts | take a primitive that spills outside the shape, cut what it covers into convex pieces, refit | ours.py |
| split | cut a primitive in two along its longest axis | evolution.py |
| merge | replace two nearby primitives by one | evolution.py |
| remove | delete a primitive | evolution.py |
| reshape | same place, new shape type (box ↔ cylinder ↔ cone ...): a jump gradients never make | evolution.py |
| keep | no edit, just more Adam steps | evolution.py |

**Fitness** (lower is better, fitting data only):

`(1 − IoU) + 3 · (completeness + accuracy) + 0.003 · K`

- completeness: is every part of the target's surface covered?
- accuracy: does anything stick out of the target?
- The last term makes every primitive pay for itself.

IoU alone is not enough: it ignores thin parts (the pot's handles) and lets primitives poke out.

**Why convex pieces** (`src/ours.py`). A straight, solid SuperFrustum is convex. Fitted to a region with holes or dents
it fills them in: a ring becomes a disc, a hand becomes a mitten. So before fitting, a region is cut in two at the
median of its longest axis until each piece is close to convex (volume / convex-hull volume ≥ 0.7). This is the idea
behind approximate convex decomposition (e.g. V-HACD).

**Why refit_parts.** This is the "change your mind" move that a greedy method lacks. Early on, one primitive often
covers three fingers or closes a handle's hole. The add edits only look at what is still uncovered, so without
refit_parts nothing would ever fix that. It is what opened the pot's handle loops.

## 4. Baselines

All use the same primitive, data and metrics.

- **Adam** (`src/baseline.py`): K random SuperFrustums, 2000 Adam steps, best of 4 restarts. K is set per shape to
  the K our method found, so both get the same number of primitives.
- **ResFit** (`src/evolution.py: resfit`, our reimplementation of their greedy loop): each round adds primitives on
  the uncovered region, optimizes everything, prunes; stops after 3 rounds without improvement. Simplified: no
  Gumbel existence probabilities, curvature weights or two-phase schedule, so it is weaker than the paper's numbers.
- **ResFit + convex pieces** (`python src/ours.py --method resfit`): the same greedy loop, with our convex
  pieces for the start and every add. This is the **fair** comparison: same tools as ours, no evolution.
  The gap between it and ours is what evolution adds.

## 5. Results

Per shape, seed 0 (IoU / Chamfer / K):

| shape | ours | ResFit + convex | ResFit | Adam |
|---|---|---|---|---|
| dog | **.916** / **.0152** / 27 | .902 / .0161 / 20 | .795 / .0245 / 10 | .915 / .0155 / 27 |
| hand | **.882** / **.0132** / 20 | .808 / .0172 / 16 | .829 / .0157 / 10 | .798 / .0254 / 20 |
| pot | **.920** / **.0175** / 29 | .907 / .0188 / 26 | .767 / .0312 / 11 | .845 / .0227 / 29 |
| rod | .980 / .0100 / 1 | **.981** / .0100 / 1 | .980 / .0100 / 1 | .952 / .0194 / 1 |
| sofa | **.896** / .0207 / 6 | .810 / **.0205** / 7 | .805 / .0244 / 3 | .674 / .0261 / 6 |

**Turning views** (target, ours, ResFit + convex, ResFit, Adam):

![hand](figures/turntable_hand.gif)
![pot](figures/turntable_pot.gif)
![dog](figures/turntable_dog.gif)
![sofa](figures/turntable_sofa.gif)

**Ablation: convex pieces.** Evolution without the convex edits (`results/evolution`, seeds 0–2) reaches mean IoU
0.823 with ~7 primitives; ResFit without them 0.802. The convex pieces are worth about +0.08 to +0.10 IoU for both search
methods, and evolution adds another +0.04 on top of them.

![Ablation: evolution without vs with convex pieces](figures/convex_ablation_seed0.png)
*Columns: target, evolution without convex pieces, ours.*

Caveats: the ablation runs (`evolution`, `resfit`) used the older, slower settings (12 generations × 300 Adam steps,
8192 points per step). Ours, ResFit + convex and Adam are single-seed so far; IoU differences around 0.01 can be
run-to-run noise.

## 6. What we tried along the way

| version | idea | outcome |
|---|---|---|
| 1 | Adam on random superquadrics (fixed K) | first baseline |
| 2 | evolution strategy over superquadrics, Adam polish at the end | same IoU as Adam, much better Chamfer, but K = 47 |
| 3 | + ResFit-style seeding on the uncovered region, pruning | fewer primitives (K 31); pot handles break |
| 4 | + supertoroids (rings) for the handles | worse; did not fix the pot |
| 5–6 | accuracy term in the fitness, occasional Adam inside evolution | better pot |
| 7 | pure evolution, no gradients, 3 primitive types | **does not beat Adam**: evolution can't fine-tune continuous numbers |
| 8 | switch to SuperFrustum; Adam inside every generation; convex pieces | big jump (IoU .877 over 3 seeds); hand unstable |
| 9 | + refit_parts, convex start | hand fixed, handle loops open (IoU .917) |
| 10 | 7× faster code, lighter schedule | same accuracy at 25 s / shape (was 182 s) |

Also tried and dropped (short tests on hand + pot): trying 54 shape variants per piece (slower, no better); an overlap
penalty in the loss or fitness (less overlap, lower accuracy); a higher cost per primitive (hand becomes a mitten); a
final pruning with re-tuning (fewer primitives, but hand and pot got worse).

The lesson of version 7 is the core of the project: **gradients for numbers, evolution for decisions**.

## 7. Making it fast

Profiling showed 93% of the time is the batched Adam refinement. The fixes (`src/geometry.py`, `src/evolution.py: refine`):

- **Rotation** by Rodrigues' formula instead of `matrix_exp`, which made the GPU wait on every call.
- **One matrix product** for all primitives instead of one small product per primitive.
- **Fewer, cache-friendly points**: 2048 random fitting points and 1024 surface points per step, in chunks that fit
  the GPU's cache.
- **A CUDA graph**: one Adam step is recorded once and replayed, removing about 1000 kernel launches from Python per step.
- **Schedule**: 24 generations × 100 Adam steps per child instead of 12 × 300. More decisions, the same quality.

Result: 182 → 25 seconds per shape on a laptop RTX 4070, same accuracy.

## 8. Repository layout

```
src/
  data.py            load a shape; split the sdf samples into fitting / held-out halves
  metrics.py         IoU and Chamfer
  geometry.py        everything that works for any primitive: union, rotation, surface points, meshes
  superfrustums.py   the SuperFrustum: parameters, signed distance, fit to a region, split, reshape
  baseline.py        Adam baseline + evaluate() and run_all(), which every method uses to write results
  evolution.py       the evolution loop (fitness, Adam refinement, structural edits, pruning) + ResFit baseline
  ours.py            our method: convex pieces, add_parts, refit_parts; runs ours or ResFit + convex
  viz/
    render.py        the static figures: one row per shape, one column per results folder
    turntable.py     the turning GIFs: one per shape, target and all methods side by side
    learning.py      the learning GIF: a fresh run of ours, best assembly after every generation
    story.py         the story GIF: one shape rebuilt step by step, primitives morphing between steps
results/<method>/seed<N>/
  metrics.json       per shape and mean: iou, voxel_iou, chamfer, k, seconds
  <shape>.pt         the fitted parameters, (K, 14) tensor      (Git LFS)
  <shape>.obj        one mesh per primitive, for MeshLab         (Git LFS)
figures/             the images in this README
```

`results/`: `ours`, `resfit_convex`, `adam` (seed 0) and the ablations `evolution`, `resfit` (seeds 0–2).

## 9. How to run

**Requirements:** Linux or Windows with an NVIDIA GPU (CUDA). The Adam refinement uses CUDA graphs, so there is no
CPU fallback. Tested with Python 3.13, PyTorch 2.5.1 (CUDA 12.4) on an RTX 4070 Laptop (8 GB), and
[Git LFS](https://git-lfs.com) for the result meshes.

**1. Clone** (with the result meshes):

```bash
git lfs install
git clone https://github.com/IlliaNasiri/cmpt464-primitive-fitting.git
cd cmpt464-primitive-fitting
```

**2. Create the virtual environment** (run everything from the repository root):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

If it prints `False`, install the CUDA build of PyTorch for your driver from
[pytorch.org](https://pytorch.org/get-started/locally/), then run the pip line again.

**3. Add the data** (the course's shapes, not in git). Copy them so this path exists:

```
context/5_shapes/reference_models_processed/
  dog/  hand/  pot/  rod/  sofa/
    <shape>.obj   surface_points.ply   voxel_and_sdf.npz
```

**4. Run.** Each command fits all 5 shapes and writes `metrics.json`, `.pt` and `.obj` per shape. It **overwrites**
the folder it writes to, so copy the old results first if you want to keep them.

| command | method | writes to | time (all 5 shapes) |
|---|---|---|---|
| `.venv/bin/python src/ours.py` | ours | `results/ours/seed0` | ~2 min |
| `.venv/bin/python src/ours.py --method resfit` | ResFit + convex pieces | `results/resfit_convex/seed0` | ~1 min |
| `.venv/bin/python src/baseline.py` | Adam, at ours' K (run ours first) | `results/adam/seed0` | ~9 min |
| `.venv/bin/python src/evolution.py --method resfit` | ResFit, no convex pieces | `results/resfit/seed0` | ~5 min |
| `.venv/bin/python src/evolution.py` | evolution, no convex pieces | `results/evolution/seed0` | ~5 min |

Add `--seed N` for another seed (writes `seed<N>`). Progress is printed per generation, and the metrics per shape at
the end.

**5. Look at the results:**

```bash
.venv/bin/python src/viz/render.py out.png results/ours/seed0 results/resfit_convex/seed0
```

This draws one row per shape: the target, then one column per folder. `src/viz/turntable.py` makes the turning GIFs
`src/viz/learning.py` the learning GIF and `src/viz/story.py [SHAPE]` the story GIF (default: pot), all in `figures/`. Pictures are drawn on the GPU with pyrender (headless OpenGL through EGL), so all figures take about 3 minutes, most of it the fresh run behind the learning GIF. The `.obj` files open in MeshLab or Blender,
one mesh per primitive.

## 10. Limitations and next steps

- **Handles are built from straight sticks.** A bent primitive only appears if it starts near the right bend.
- **Overlap**: in the palm and the pot's body several primitives cover the same volume, so K is higher than needed.
- **Compute is not equal yet**: ResFit + convex stops on its own after ~13 s per shape, ours runs 25 s. A fair
  comparison should give ResFit the same time budget.
- More seeds, and the plan's next step: **symmetry edits** (one primitive mirrored or repeated, e.g. a chair's 4
  legs become one leg and 4 placements), a yes/no decision only evolution can make.

---

Ideas developed together with Claude (Anthropic's AI assistant). Primitive and baseline from A. Ganeshan et al.,
*Residual Primitive Fitting of 3D Shapes with SuperFrusta*, CVPR 2026.
