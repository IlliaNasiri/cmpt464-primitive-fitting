# Primitive fitting with evolution + gradients

CMPT 464/764 course project (SFU, Fall 2026). We describe a 3D shape as a small set of simple solids ("primitives"),
here **SuperFrusta**, the primitive of the current state of the art, ResFit (Ganeshan et al., CVPR 2026).

**The idea in one sentence:** gradient descent is good at the continuous numbers of a primitive (size, position,
rotation, roundness), but it cannot make yes/no decisions (how many primitives, where a new one goes, whether to split
or delete one). So we let an **evolution strategy make the discrete decisions** and **Adam tune the numbers**,
interleaved. ResFit makes those decisions greedily and never revisits them; a population can.

<p align="center"><img src="figures/story_pot.gif" width="480" alt="How our method rebuilds the pot, step by step"></p>

![Our method vs the baselines on the 5 shapes](figures/methods_seed0.png)
*Columns: target, ours, ResFit + pieces, ResFit (our reimplementation), Adam; seed 0. One colour per primitive.*

| method (mean of 5 shapes, 3 seeds) | IoU ↑ | Chamfer ↓ | primitives | seconds / shape |
|---|---|---|---|---|
| **ours** (evolution + Adam + piece edits) | **0.914** ± .006 | **0.0161** | 16.5 | 48 |
| ResFit + pieces (same tools, greedy, no evolution) | 0.878 ± .019 | 0.0178 | 14.1 | 34 |
| ResFit, our reimplementation | 0.804 ± .004 | 0.0213 | 7.3 | 66 |
| Adam from random primitives (same K as ours) | 0.799 ± .024 | 0.0222 | 16.5 | 336 |

IoU: volume overlap with the shape, on held-out points. Chamfer: distance between the two surfaces. ± is the standard
deviation over seeds 0–2. Seconds: median per shape on a laptop RTX 4060 (a median, because the laptop slept during
some runs and the wall-clock time of those shapes in `metrics.json` includes the sleep).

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

The five shape numbers (roundness, dilation, taper, bend, hollowness) are squashed by a sigmoid. Adam moves each raw
number by about its learning rate per step, so a value started near 0 or 1 barely moves in the 100 steps a child gets.
Worse, a primitive started straight (bend 0.001) has a bend angle below the formula's floor, where its gradient is
exactly zero: in our first versions no primitive ever bent. Two fixes: primitives start near, not at, the straight
solid shape (bend and hollowness 0.02, taper 0.99), and the raw numbers enter the sigmoid multiplied by 4.

Using their primitive means the only difference between us and ResFit is **how the primitives are chosen**.

## 3. Our method

```mermaid
flowchart LR
    S["start: cover the shape<br/>with pieces"] --> P["population<br/>(4 best assemblies)"]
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
| add_parts | same region, but cut into pieces first, one primitive each | ours.py |
| refit_parts | take a primitive that spills outside the shape, cut what it covers into pieces, refit | ours.py |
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

**Why pieces** (`src/ours.py: fit_pieces`). One straight, solid primitive fitted to a region with holes or dents fills
them in: a ring becomes a disc, a hand becomes a mitten. So a region is cut in two at the median of its longest axis
until one primitive fits each piece. "Fits" is tested directly: `superfrustums.candidates` fits five primitives to the
piece in closed form, and the piece is kept whole if the best reaches voxel IoU 0.7 with it.

| candidate | closed-form fit |
|---|---|
| straight | box on the piece's principal axes, sized to its extent |
| bent | circle fitted to the piece in the plane of its two longest axes; the arc is the circle minus the largest angular gap between the piece's points |
| ring (one per principal axis) | circle fitted to the piece seen along that axis; inner and outer radius from the spread in radius (a plain cylinder if there is no hole) |

On test shapes each candidate wins where it should: a half ring goes to the bent one (IoU 0.82, straight 0.36), a
closed ring to the ring (0.85), a bar to the straight one (0.75). An earlier version cut on convexity instead (volume /
convex-hull volume ≥ 0.7, the idea of approximate convex decomposition, e.g. V-HACD); a handle is not convex, so it was
always cut into straight sticks (see §6, version 11).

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
- **ResFit + pieces** (`python src/ours.py --method resfit`): the same greedy loop, with our pieces for the
  start and every add. This is the **fair** comparison: same tools as ours, no evolution.
  The gap between it and ours is what evolution adds.

## 5. Results

Per shape, mean of seeds 0–2 (IoU / Chamfer / K):

| shape | ours | ResFit + pieces | ResFit | Adam |
|---|---|---|---|---|
| dog | **.932** / **.0145** / 26.3 | **.932** / .0147 / 23.3 | .875 / .0176 / 13.7 | .887 / .0191 / 26.3 |
| hand | **.915** / **.0123** / 22.0 | .766 / .0194 / 12.7 | .721 / .0199 / 7.7 | .805 / .0171 / 22.0 |
| pot | **.920** / **.0180** / 22.7 | .891 / .0216 / 20.7 | .784 / .0308 / 11.0 | .792 / .0255 / 22.7 |
| rod | .981 / .0100 / 1 | .981 / .0100 / 1 | **.982** / .0100 / 1 | .863 / .0218 / 1 |
| sofa | **.820** / .0256 / 10.3 | .819 / **.0233** / 13.0 | .658 / .0280 / 3.3 | .649 / .0276 / 10.3 |

Evolution matters most on the hand (+0.15 IoU over ResFit + pieces): there the first pieces cover several fingers at
once, and only `refit_parts`, which greedy ResFit lacks, takes them apart again. On the dog and the sofa the two tie.

**Turning views** (target, ours, ResFit + pieces, ResFit, Adam):

![hand](figures/turntable_hand.gif)
![pot](figures/turntable_pot.gif)
![dog](figures/turntable_dog.gif)
![sofa](figures/turntable_sofa.gif)

**Ablation: piece edits.** Evolution without `add_parts` and `refit_parts` (`results/evolution`) reaches mean IoU
0.849 ± .002 with 6.2 primitives; ResFit without them 0.804. The piece edits are worth +0.07 IoU for both search
methods, and evolution adds another +0.04 on top of them.

![Ablation: evolution without vs with piece edits](figures/pieces_ablation_seed0.png)
*Columns: target, evolution without piece edits, ours; seed 0.*

Caveat: the ablation runs (`evolution`, `resfit`) use `evolution.py`'s default schedule (12 generations × 300 Adam
steps, 8192 points per step), not ours' (24 × 100, 2048 + 1024 points).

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
| 11 | pieces cut by "does one primitive fit" (straight, bent, ring) instead of convexity; bend, taper, hollowness made reachable (§2) | IoU .914 vs .894 for version 10, 3 seeds, same GPU; hand .915 vs .880; pot handles become bent primitives |

Version 10 is commit `158c7e2`; its 3-seed numbers above were run on the same RTX 4060 as version 11.

Also tried and dropped (short tests on hand + pot): trying 54 shape variants per piece (slower, no better; that was
before the zero-gradient fix in §2, so bent variants could not be tuned); an overlap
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

Result: 182 → 25 seconds per shape on a laptop RTX 4070, same accuracy. (Version 11 takes ~48 s per shape on a
laptop RTX 4060.)

## 8. Repository layout

```
src/
  data.py            load a shape; split the sdf samples into fitting / held-out halves
  metrics.py         IoU and Chamfer
  geometry.py        everything that works for any primitive: union, rotation, surface points, meshes
  superfrustums.py   the SuperFrustum: parameters, signed distance, closed-form fits (straight, bent, ring), split, reshape
  baseline.py        Adam baseline + evaluate() and run_all(), which every method uses to write results
  evolution.py       the evolution loop (fitness, Adam refinement, structural edits, pruning) + ResFit baseline
  ours.py            our method: fit_pieces, add_parts, refit_parts; runs ours or ResFit + pieces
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

`results/`: `ours`, `resfit_convex` (ResFit + pieces), `adam` and the ablations `evolution`, `resfit`, all seeds 0–2.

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
| `.venv/bin/python src/ours.py` | ours | `results/ours/seed0` | ~4 min |
| `.venv/bin/python src/ours.py --method resfit` | ResFit + pieces | `results/resfit_convex/seed0` | ~3 min |
| `.venv/bin/python src/baseline.py` | Adam, at ours' K (run ours first) | `results/adam/seed0` | ~28 min |
| `.venv/bin/python src/evolution.py --method resfit` | ResFit, no piece edits | `results/resfit/seed0` | ~6 min |
| `.venv/bin/python src/evolution.py` | evolution, no piece edits | `results/evolution/seed0` | ~7 min |

(Times on a laptop RTX 4060.)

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

- **Too many primitives, and overlap**: in the palm and the pot's body several primitives cover the same volume.
  Version 11 did not lower K (16.5, was 15.7). The cost per primitive (0.003) is small next to IoU differences, and
  pruning can only delete, never replace two primitives by one bent one.
- **Sofa surfaces**: ours' Chamfer on the sofa is worse than ResFit + pieces' (.0256 vs .0233). Likely cause, not
  yet verified: thin slabs get hollowness above 0.5, which leaves a thin cavity inside that barely changes IoU but
  adds inner walls to the surface Chamfer samples.
- **Compute is not equal yet**: ResFit + pieces stops on its own after ~34 s per shape, ours runs ~48 s. A fair
  comparison should give ResFit the same time budget.
- The plan's next step: **symmetry edits** (one primitive mirrored or repeated, e.g. a chair's 4
  legs become one leg and 4 placements), a yes/no decision only evolution can make.

---

Ideas developed together with Claude (Anthropic's AI assistant). Primitive and baseline from A. Ganeshan et al.,
*Residual Primitive Fitting of 3D Shapes with SuperFrusta*, CVPR 2026.
