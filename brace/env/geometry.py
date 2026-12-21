"""Obstacle primitives beyond spheres: capsules (thin poles and bars) and axis-aligned boxes.

F1 (GCBF+'s scenes) uses spheres only, handled by lidar.scan and the existing sphere code
in linear_drone. F2 (thin poles / bars) and F3 (dead ends built from slabs) need two more
primitives. For each we provide a signed distance (negative inside) and the first hit of
unit rays, so that collision checks, clearances and LiDAR all use the same exact geometry.

    capsules: (K, 7) rows [a (3), b (3), rho]: points within rho of the segment a-b
    boxes:    (B, 6) rows [centre (3), half extents (3)], axis-aligned

Collision with a primitive follows the sphere convention of GCBF+: sdf(p) <= r.
"""
from __future__ import annotations

import numpy as np

NO_CAPS = np.zeros((0, 7))
NO_BOXES = np.zeros((0, 6))


# ---------------------------------------------------------------------- distances
def sdf_capsules(Z: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Signed distances (P, K) from points Z (P, 3) to capsules."""
    Z = np.atleast_2d(Z)
    if caps.shape[0] == 0:
        return np.zeros((Z.shape[0], 0))
    a, b, rho = caps[:, 0:3], caps[:, 3:6], caps[:, 6]
    ab = b - a                                                     # (K, 3)
    L2 = np.maximum((ab ** 2).sum(1), 1e-300)
    w = Z[:, None, :] - a[None]                                    # (P, K, 3)
    t = np.clip((w * ab[None]).sum(-1) / L2[None], 0.0, 1.0)       # (P, K)
    d = np.linalg.norm(w - t[..., None] * ab[None], axis=-1)
    return d - rho[None]


def sdf_boxes(Z: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Signed distances (P, B) from points Z (P, 3) to axis-aligned boxes (exact)."""
    Z = np.atleast_2d(Z)
    if boxes.shape[0] == 0:
        return np.zeros((Z.shape[0], 0))
    q = np.abs(Z[:, None, :] - boxes[None, :, 0:3]) - boxes[None, :, 3:6]   # (P, B, 3)
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(q.max(-1), 0.0)
    return outside + inside


def sdf_spheres(Z: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    Z = np.atleast_2d(Z)
    if centers.shape[0] == 0:
        return np.zeros((Z.shape[0], 0))
    return np.linalg.norm(Z[:, None, :] - centers[None], axis=-1) - radii[None]


def sdf_all(Z: np.ndarray, centers: np.ndarray, radii: np.ndarray,
            caps: np.ndarray = NO_CAPS, boxes: np.ndarray = NO_BOXES) -> np.ndarray:
    """Signed distance (P,) to the nearest obstacle of any kind (+inf if there is none)."""
    Z = np.atleast_2d(Z)
    parts = [sdf_spheres(Z, centers, radii), sdf_capsules(Z, caps), sdf_boxes(Z, boxes)]
    allp = np.concatenate(parts, axis=1)
    if allp.shape[1] == 0:
        return np.full(Z.shape[0], np.inf)
    return allp.min(axis=1)


# --------------------------------------------------------------------------- rays
def _sphere_entry(s: np.ndarray, dirs: np.ndarray, c: np.ndarray, rad: np.ndarray) -> np.ndarray:
    """Nearer non-negative root of |s + t e - c| = rad, (R, M); inf if none. s outside."""
    sc = s[None, :] - c                                            # (M, 3)
    bb = dirs @ sc.T                                               # (R, M)
    cc = (np.sum(sc ** 2, axis=1) - rad ** 2)[None, :]
    disc = bb ** 2 - cc
    ok = disc >= 0
    t = -bb - np.sqrt(np.where(ok, disc, 0.0))
    return np.where(ok & (t >= 0), t, np.inf)


def ray_capsules(s: np.ndarray, dirs: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """First hit distance (R,) of unit rays from s against capsules (inf if no hit).

    The capsule is the union of its lateral cylinder (axial parameter in [0, |ab|]) and its
    two end spheres; with s outside, the first boundary point is the minimum over the
    lateral entry (if its axial parameter is in range) and the two sphere entries. A ray
    that enters the infinite cylinder beyond an end crosses the end disc, which lies in an
    end sphere, so the sphere entry catches it first.
    """
    n = dirs.shape[0]
    if caps.shape[0] == 0:
        return np.full(n, np.inf)
    a, b, rho = caps[:, 0:3], caps[:, 3:6], caps[:, 6]
    ab = b - a
    Lc = np.linalg.norm(ab, axis=1)
    u = ab / np.maximum(Lc, 1e-300)[:, None]                       # (K, 3)
    w = s[None, :] - a                                             # (K, 3)
    eu = dirs @ u.T                                                # (R, K)
    wu = (w * u).sum(1)                                            # (K,)
    w_perp = w - wu[:, None] * u                                   # (K, 3)
    # e_perp = e - (e.u) u; A = |e_perp|^2, B/2 = w_perp . e_perp = w_perp . e, C = |w_perp|^2 - rho^2
    A = 1.0 - eu ** 2
    hb = dirs @ w_perp.T
    C = (w_perp ** 2).sum(1) - rho ** 2
    disc = hb ** 2 - A * C[None, :]
    okA = A > 1e-12
    ok = okA & (disc >= 0)
    t = np.where(ok, (-hb - np.sqrt(np.where(ok, disc, 0.0))) / np.where(okA, A, 1.0), np.inf)
    y = wu[None, :] + np.where(ok, t, 0.0) * eu
    t_lat = np.where(ok & (t >= 0) & (y >= 0) & (y <= Lc[None, :]), t, np.inf)
    t_a = _sphere_entry(s, dirs, a, rho)
    t_b = _sphere_entry(s, dirs, b, rho)
    return np.minimum(np.minimum(t_lat, t_a), t_b).min(axis=1)


def ray_boxes(s: np.ndarray, dirs: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """First hit distance (R,) of unit rays from s (outside every box) against boxes (slab method)."""
    n = dirs.shape[0]
    if boxes.shape[0] == 0:
        return np.full(n, np.inf)
    lo = boxes[:, 0:3] - boxes[:, 3:6]                             # (B, 3)
    hi = boxes[:, 0:3] + boxes[:, 3:6]
    e = dirs[:, None, :]                                           # (R, 1, 3)
    zero = np.abs(e) < 1e-15
    safe_e = np.where(zero, 1.0, e)
    t1 = (lo[None] - s) / safe_e
    t2 = (hi[None] - s) / safe_e
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)
    inside_slab = (s >= lo[None]) & (s <= hi[None])                # (1, B, 3)
    tmin = np.where(zero, np.where(inside_slab, -np.inf, np.inf), tmin)
    tmax = np.where(zero, np.where(inside_slab, np.inf, -np.inf), tmax)
    t_near = tmin.max(-1)                                          # (R, B)
    t_far = tmax.min(-1)
    hit = (t_near <= t_far) & (t_near >= 0)
    return np.where(hit, t_near, np.inf).min(axis=1)


def scan_primitives(start: np.ndarray, caps: np.ndarray, boxes: np.ndarray,
                    dirs: np.ndarray, d_max: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Clean per-ray scan (d, hit) against capsules and boxes, same conventions as lidar.scan."""
    n = dirs.shape[0]
    if caps.shape[0] == 0 and boxes.shape[0] == 0:
        return np.full(n, d_max), np.zeros(n, dtype=bool)
    if sdf_all(start, np.zeros((0, 3)), np.zeros(0), caps, boxes)[0] <= 0:
        return np.zeros(n), np.ones(n, dtype=bool)
    t = np.minimum(ray_capsules(start, dirs, caps), ray_boxes(start, dirs, boxes))
    hit = t <= d_max
    return np.where(hit, t, d_max), hit
