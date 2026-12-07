"""Two metrics that measure different things: surface distance (Chamfer) and volume overlap (IoU)."""
from scipy.spatial import cKDTree


def chamfer(a, b):
    """Symmetric mean nearest-neighbour distance between two point sets (lower is better)."""
    return 0.5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def iou(pred_inside, true_inside):
    """Intersection over union of two boolean inside/outside labelings of the same points (higher is better)."""
    return (pred_inside & true_inside).sum() / (pred_inside | true_inside).sum()
