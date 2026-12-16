# Primitive fitting with evolution + gradients

CMPT 464/764 project (SFU, Fall 2026). Each reference shape is approximated by a small set of SuperFrusta, the
primitive of ResFit (Ganeshan et al.): boxes, cylinders, cones and spheres, plus tapered, bent and hollow versions.
An evolution strategy decides the structure (how many primitives, where they go) and Adam fits each primitive's
numbers inside every generation. The full description is in the report (`report/report.tex`).

![Target, ours and the baselines on the five shapes](figures/methods_seed0.png)
*Columns: target, ours, ResFit + pieces, ResFit (our reimplementation), Adam. Seed 0, one colour per primitive.*

## Results

Mean over the 5 shapes and seeds 0–2 (± is the standard deviation over seeds):

| method | IoU ↑ | Chamfer ↓ | primitives | seconds / shape |
|---|---|---|---|---|
| **ours** | **0.914** ± .006 | **0.0161** | 16.5 | 48 |
| ResFit + pieces (same edits, greedy, no evolution) | 0.878 ± .019 | 0.0178 | 14.1 | 34 |
| ResFit, our reimplementation | 0.804 ± .004 | 0.0213 | 7.3 | 66 |
| Adam from random primitives (same K as ours) | 0.799 ± .024 | 0.0222 | 16.5 | 336 |

- **IoU**: inside/outside agreement with the target on held-out signed-distance samples (volume).
- **Chamfer**: mean distance between 10k points on the union's surface and the target's 4096 surface points (surface).
- **Seconds**: median per shape on a laptop RTX 4060.

Per-shape numbers, the ablations and the failure cases are in the report. Every method writes
`results/<method>/seed<N>/metrics.json`.

## Method in short

- **Primitive** (`src/superfrustums.py`): 14 numbers per SuperFrustum, implemented from the ResFit supplementary
  material. We changed the inner edge of its distance formula so that distances inside solid primitives are exact.
- **Search** (`src/evolution.py`): 4 survivors, 12 children per generation, 24 generations. Each child gets one
  structural edit (add, split, merge, remove, reshape, keep, add_parts, refit_parts) and then 100 Adam steps.
  The children are ranked by `(1 − IoU) + 3·(completeness + accuracy) + 0.003·K`.
- **Pieces** (`src/ours.py`): `add_parts` and `refit_parts` cut a region in two until one primitive (straight, bent
  or ring, fitted in closed form) covers each piece with voxel IoU ≥ 0.7. `refit_parts` lets the search take back an
  early primitive that covers too much, such as one box over three fingers.

## Repository layout

```
src/
  data.py            load a shape; split the sdf samples into fitting / held-out halves
  metrics.py         IoU and Chamfer
  geometry.py        union, rotation, surface points, meshes (works for any primitive)
  superfrustums.py   the SuperFrustum: signed distance, closed-form fits, split, reshape
  baseline.py        Adam baseline; evaluate() and run_all(), used by every method
  evolution.py       the evolution loop, the generic edits, and the ResFit baseline
  ours.py            our method: fit_pieces, add_parts, refit_parts
  viz/render.py      figures: one row per shape, one column per results folder
  viz/turntable.py, viz/learning.py, viz/story.py   animated GIFs used in the presentation
results/<method>/seed<N>/   metrics.json, <shape>.pt (parameters), <shape>.obj (one mesh per primitive)
report/                     the report (LaTeX)
```

## How to run

Needs Python 3.10+ and an NVIDIA GPU with CUDA.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Put the course data (not in git) at `context/5_shapes/reference_models_processed/<shape>/` with `<shape>.obj`,
`surface_points.ply` and `voxel_and_sdf.npz` for dog, hand, pot, rod and sofa. Then, from the repository root:

| command | method | writes to |
|---|---|---|
| `.venv/bin/python src/ours.py` | ours | `results/ours/seed0` |
| `.venv/bin/python src/ours.py --method resfit` | ResFit + pieces | `results/resfit_convex/seed0` |
| `.venv/bin/python src/baseline.py` | Adam (run ours first: it uses ours' K) | `results/adam/seed0` |
| `.venv/bin/python src/evolution.py --method resfit` | ResFit | `results/resfit/seed0` |
| `.venv/bin/python src/evolution.py` | ours without piece edits (ablation) | `results/evolution/seed0` |

Add `--seed N` for another seed. Each command overwrites its output folder. Figures:

```bash
.venv/bin/python src/viz/render.py figures/methods_seed0.png results/ours/seed0 results/resfit_convex/seed0 results/resfit/seed0 results/adam/seed0
.venv/bin/python src/viz/render.py figures/views_hand_pot_seed0.png results/ours/seed0 results/resfit_convex/seed0 --shapes hand pot --views 150 330
```

## Credits

SuperFrustum primitive and the ResFit baseline: A. Ganeshan et al., *Residual Primitive Fitting of 3D Shapes with
SuperFrusta*, arXiv:2512.09201. All code is our own. Developed with help from Claude (Anthropic's AI assistant).
