"""SuperFrustum, implemented from the supplementary material of A. Ganeshan et al., "Residual Primitive Fitting of 3D
Shapes with SuperFrusta", arXiv:2512.09201, 2025 (Sec. 2). One primitive covering boxes, cylinders, cones and
spheres plus tapered, bent and hollow variants.

params (K, 14) = log full size sx sy sz (3) | position (3) | rotation, axis-angle (3) | raw r, d, t, c, o (5)
    r  roundness of the (x, y) cross-section, 0 = rectangle, 1 = fully rounded    sigmoid(raw)
    d  dilation (inflates every surface), as a fraction of the cross-section       0.5 * sigmoid(raw)
    t  taper toward +z, 1 = none, 0 = cone                                          sigmoid(raw)
    c  curvature: bends the z axis in the x-z plane, 0 = straight, 1 = half circle  sigmoid(raw)
    o  onion: hollows the inside, 0 = solid                                         0.95 * sigmoid(raw)
The raw shape values enter their sigmoid multiplied by SHAPE_GAIN = 4: Adam moves every raw value by about lr per
step, and at gain 1 a straight start (c ~ 0) needs ~700 steps to bend; a child gets 100.
Roundness, dilation and onion are relative to the cross-section size ("size-relative parameterization", Sec. 2.6).

Distance, in the paper's order (approximate, like theirs):
    p* = DomainCurve3D(p)           unbend: map the bent region back to a straight one         (Sec. 2.5)
    s  = RoundedRect2D(p*_xy)       signed distance to the rounded (x, y) rectangle           (Sec. 2.1, eq. 3)
    f  = Trapezoid2D(s, p*_z) - d   exact distance to a trapezoid in the (s, z) plane, whose  (Sec. 2.2-2.4, eq. 10)
                                    slant gives the taper and whose inner edge gives the hole
What we chose where the text leaves it open: c only bends toward +x (rotation covers the other directions), the
bend's half-angle has a floor of 0.01 (the paper's epsilon), and the chart coordinate is y' = h * phi / theta.
What we changed: the paper puts the trapezoid's inner edge at s = -inner (1 - o) (eq. 10). For a solid (o = 0) that edge
sits on the medial axis, so every interior point near the axis gets distance ~0 instead of its depth. We mirror the
outer edge about s = -inner instead, at -2 inner (1 - o): interior distances are exact for solids, and the hole opens
once o > 0.5 (our o = (1 + paper's o) / 2).
"""
import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from geometry import pca_frame, rotation, to_local

N_PARAMS = 14
SHAPE_GAIN = 4.0


def _shape(params):
    size, raw = params[:, :3].exp(), torch.sigmoid(SHAPE_GAIN * params[:, 9:14])
    return size, raw[:, 0], 0.5 * raw[:, 1], raw[:, 2], raw[:, 3], 0.95 * raw[:, 4]  # size, r, d, t, c, o


def _unbend(x, z, h, c):
    """DomainCurve3D: the arc through (0, +-h) around center (xc, 0) maps to the straight segment x' = 0, |z'| <= h.
    Inside the arc's sector: x' = R - |p - C|, z' = h * phi / theta; beyond its ends: follow the end tangents."""
    theta = (c * math.pi / 2).clamp(min=0.01)
    xc = h / torch.tan(theta)
    radius = torch.sqrt(xc ** 2 + h ** 2)
    phi = torch.atan2(z, xc - x)
    sin, cos = torch.sin(theta), torch.cos(theta)
    inside = (radius - torch.sqrt((x - xc) ** 2 + z ** 2 + 1e-12), h * phi / theta)
    top = (x * cos - (z - h) * sin, h + x * sin + (z - h) * cos)
    bottom = (x * cos + (z + h) * sin, -h - x * sin + (z + h) * cos)
    xs = torch.where(phi > theta, top[0], torch.where(phi < -theta, bottom[0], inside[0]))
    zs = torch.where(phi > theta, top[1], torch.where(phi < -theta, bottom[1], inside[1]))
    return xs, zs


def _rounded_rect(x, y, hx, hy, r):
    """Signed distance to a rectangle of half-sizes (hx, hy) with corner radius r (eq. 3)."""
    qx, qy = x.abs() - (hx - r), y.abs() - (hy - r)
    return torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2 + 1e-12) + torch.maximum(qx, qy).clamp(max=0) - r


def _convex_polygon(px, py, vertices):
    """Exact signed distance to a convex polygon given counter-clockwise: min distance to its edges, negative when
    the point is on the inner side of every edge (Sec. 2.2)."""
    dist, inside = None, None
    for (ax, ay), (bx, by) in zip(vertices, vertices[1:] + vertices[:1]):
        ex, ey, wx, wy = bx - ax, by - ay, px - ax, py - ay
        t = ((wx * ex + wy * ey) / (ex ** 2 + ey ** 2 + 1e-12)).clamp(0, 1)
        d = torch.sqrt((wx - ex * t) ** 2 + (wy - ey * t) ** 2 + 1e-12)
        left = ex * wy - ey * wx >= 0
        dist = d if dist is None else torch.minimum(dist, d)
        inside = left if inside is None else inside & left
    return torch.where(inside, -dist, dist)


def sdf(params, p):
    size, r, d, t, c, o = _shape(params)
    local = to_local(p, params[:, 3:6], params[:, 6:9])
    half = size / 2
    inner = half[:, :2].min(1).values  # the deepest the cross-section's distance goes
    x, z = _unbend(local[..., 0], local[..., 2], half[:, 2], c)
    s = _rounded_rect(x, local[..., 1], half[:, 0], half[:, 1], r * inner)
    x3 = -(1 - t) * inner  # top-right corner: pulled inward by the taper
    h = half[:, 2]
    # inner (hole) edge = the outer edge mirrored about s = -inner, moved in by the onion factor (see module docstring)
    trapezoid = [(-2 * inner * (1 - o), -h), (torch.zeros_like(h), -h), (x3, h), (x3 - 2 * (x3 + inner) * (1 - o), h)]
    return _convex_polygon(s, z, trapezoid) - d * inner


def bounds(params):
    size, _, d, _, c, _ = _shape(params)
    return params[:, 3:6], (size / 2).norm(dim=1) + size[:, 2] / 2 * c + d * size[:, :2].min(1).values


def _raw(value, scale=1.0):
    return torch.logit(torch.as_tensor(value / scale, dtype=torch.float32), eps=1e-3) / SHAPE_GAIN


def random_primitives(k, surface):
    lo, hi = surface.min(0).values, surface.max(0).values
    log_size = torch.log(0.1 + 0.2 * torch.rand(k, 3))
    return torch.cat([log_size, lo + (hi - lo) * torch.rand(k, 3), torch.randn(k, 3), torch.randn(k, 5) / SHAPE_GAIN], 1)


def _row(size, center, axes, r=0.5, c=0.02, o=0.02):
    """One primitive from its full size (3,), center (3,) and frame (3, 3), axes as columns. The defaults are a
    straight, solid, untapered shape, but not so close to the sigmoid's ends that Adam cannot change them (at
    c = 0.001 the bend angle is below the floor in _unbend and its gradient is exactly zero)."""
    if np.linalg.det(axes) < 0:
        axes = axes * np.array([1, -1, 1])  # a rotation, not a reflection (flips y, which the shape is symmetric in)
    shape = torch.stack([_raw(r), _raw(0.01, 0.5), _raw(0.99), _raw(c), _raw(o, 0.95)])
    return torch.cat([torch.tensor(np.maximum(size, 0.02)).log(), torch.tensor(center),
                      torch.tensor(Rotation.from_matrix(axes).as_rotvec()), shape]).float()


def _circle(a, b):
    """Least-squares circle through 2D points (Kasa's fit): center (2,) and radius."""
    (ca, cb, k), *_ = np.linalg.lstsq(np.stack([2 * a, 2 * b, np.ones_like(a)], 1), a ** 2 + b ** 2, rcond=None)
    return np.array([ca, cb]), np.sqrt(k + ca ** 2 + cb ** 2)


def fit_region(points):
    """Straight, solid, half-rounded box on the region's principal axes (z = longest), sized to its extent."""
    rotvec, local = pca_frame(points)
    lo, hi = local.min(0), local.max(0)
    axes = Rotation.from_rotvec(rotvec).as_matrix()
    return _row(hi - lo, points.mean(0) + axes @ ((lo + hi) / 2), axes)[None]


def fit_bent(points):
    """An arc: circle fitted to the region in the plane of its two longest axes. The arc is the circle minus the
    largest angular gap between the region's points (a closed ring has only small gaps, and the arc is then capped at
    a half circle, c = 1). Thickness from the region's spread in radius."""
    _, axes = np.linalg.eigh(np.cov(points.T))  # columns sorted by increasing variance
    mean = points.mean(0)
    a, b = (points - mean) @ axes[:, 1], (points - mean) @ axes[:, 2]
    center2, radius = _circle(a, b)
    rel = np.stack([a, b], 1) - center2
    angle = np.sort(np.arctan2(rel[:, 1], rel[:, 0]))
    gaps = np.diff(angle, append=angle[0] + 2 * math.pi)
    i = int(gaps.argmax())
    half = (2 * math.pi - gaps[i]) / 2  # half the angle the region spans
    middle = angle[(i + 1) % len(angle)] + half
    mid = np.array([np.cos(middle), np.sin(middle)])  # direction from the circle's center to the arc's middle
    theta = np.clip(half, 0.05, math.pi / 2)
    to_world = axes[:, 1:]  # (3, 2): plane coordinates -> world directions
    x = -(to_world @ mid)  # the primitive bends toward +x: from the arc's middle toward the circle's center
    z = to_world @ np.array([-mid[1], mid[0]])  # tangent at the arc's middle
    rho = np.linalg.norm(rel, axis=1)
    thickness = (points - mean) @ axes[:, 0]
    size = [np.ptp(rho), np.ptp(thickness), 2 * radius * np.sin(theta)]
    center = mean + to_world @ center2 - x * radius * np.cos(theta) + axes[:, 0] * (thickness.max() + thickness.min()) / 2
    return _row(size, center, np.stack([x, np.cross(z, x), z], 1), c=theta / (math.pi / 2))


def fit_ring(points, axis):
    """A hollow cylinder around one principal axis: circle fitted to the region seen along that axis, inner and outer
    radius from the spread in radius (with the inner edge of sdf(): hole radius = outer radius * (2 o - 1))."""
    _, axes = np.linalg.eigh(np.cov(points.T))
    axes = np.roll(axes, 2 - axis, axis=1)  # the chosen axis becomes z
    mean = points.mean(0)
    local = (points - mean) @ axes
    center2, _ = _circle(local[:, 0], local[:, 1])
    rho = np.linalg.norm(local[:, :2] - center2, axis=1)
    inner, outer = np.percentile(rho, [1, 99])
    outer = max(outer, 0.01)  # a piece one voxel thin around this axis: no ring, a thin rod
    o = min((1 + inner / outer) / 2, 0.94)
    center = mean + axes @ np.array([*center2, (local[:, 2].max() + local[:, 2].min()) / 2])
    return _row([2 * outer, 2 * outer, np.ptp(local[:, 2])], center, axes, r=0.999, o=o)


def candidates(points):
    """Ways to cover one region with one primitive -> (5, N_PARAMS): straight box, arc, and a ring around each
    principal axis (a plain cylinder when the region has no hole). The caller keeps the one that fits best."""
    return torch.stack([fit_region(points)[0], fit_bent(points), *(fit_ring(points, i) for i in range(3))])


def split_one(row):
    """Cut in half across the longest axis (exact for a straight primitive)."""
    axis = int(row[:3].argmax())
    offset = rotation(row[None, 6:9])[0, :, axis] * row[axis].exp() / 4  # a quarter of the full size
    a, b = row.clone(), row.clone()
    a[axis] = b[axis] = row[axis] - math.log(2)
    a[3:6] += offset
    b[3:6] -= offset
    return torch.stack([a, b])


def reshape(row):
    """Same size and placement, new random r, d, t, c, o."""
    row = row.clone()
    row[9:14] = torch.logit(torch.rand(5), eps=1e-3) / SHAPE_GAIN
    return row
