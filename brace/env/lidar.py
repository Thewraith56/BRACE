"""3D LiDAR for sphere obstacles, matching GCBF+'s LinearDrone sensor.

GCBF+ (gcbfplus/env/utils.py: get_lidar, raytracing; obstacle.py: Sphere.raytracing)
casts num_beams // 2 elevation rings x num_beams azimuths, plus one ray straight up
and one straight down, all of length sense_range. Each ray gets a fraction
alpha in [0, 1] of its length (1e6 if the ray's line misses every sphere), and the
agent keeps only the max_returns rays with the smallest alpha.

Two outputs are provided:
  * gcbf_returns(): GCBF+'s exact output (hit points of the max_returns nearest rays,
    including its quirks), used for cross-checking and for feeding GCBF+.
  * scan(): a clean per-ray scan (range d_l and hit flag for every ray), used by our
    own labelling and map.
"""
from __future__ import annotations

import numpy as np


def ray_directions(num_beams: int = 32) -> np.ndarray:
    """Unit ray directions in GCBF+'s order: elevation-major rings, then up, then down."""
    thetas = np.linspace(-np.pi / 2 + 2 * np.pi / num_beams,
                         np.pi / 2 - 2 * np.pi / num_beams, num_beams // 2)
    phis = np.linspace(-np.pi, np.pi - 2 * np.pi / num_beams, num_beams)
    th, ph = np.meshgrid(thetas, phis, indexing="ij")
    dirs = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)], axis=-1).reshape(-1, 3)
    return np.concatenate([dirs, [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]], axis=0)


def _gcbf_alphas(start: np.ndarray, dirs: np.ndarray, sense_range: float,
                 centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """GCBF+'s per-ray alpha, reproduced exactly (including its conventions).

    Per sphere: solve |s + alpha (e - s) - c|^2 = r^2. Negative roots become 1,
    both roots are clipped to [0, 1], the smaller is kept; no real root -> 1e6.
    Min over spheres. Rays starting inside any sphere get alpha = 0.
    """
    n_rays = dirs.shape[0]
    if centers.shape[0] == 0:
        return np.full(n_rays, 1e6)
    seg = dirs * sense_range                                   # (R, 3) = e - s
    A = sense_range ** 2
    sc = start[None, :] - centers                              # (M, 3)
    B = 2.0 * seg @ sc.T                                       # (R, M)
    C = (np.sum(sc ** 2, axis=1) - radii ** 2)[None, :]        # (1, M)
    delta = B ** 2 - 4 * A * C
    valid = delta >= 0
    sq = np.sqrt(np.where(valid, delta, 0.0))
    a1 = np.where(valid, (-B - sq) / (2 * A), 1.0)
    a2 = np.where(valid, (-B + sq) / (2 * A), 1.0)
    a1 = np.where(a1 >= 0, a1, 1.0)
    a2 = np.where(a2 >= 0, a2, 1.0)
    alphas = np.clip(np.minimum(a1, a2), 0.0, 1.0)
    alphas = np.where(valid, alphas, 1e6)
    alphas = alphas.min(axis=1)
    inside = np.any(np.linalg.norm(start[None, :] - centers, axis=1) <= radii)
    return alphas * (1.0 - float(inside))


def gcbf_returns(start: np.ndarray, centers: np.ndarray, radii: np.ndarray,
                 num_beams: int = 32, sense_range: float = 0.5, max_returns: int = 16) -> np.ndarray:
    """GCBF+'s LiDAR output: hit points of the max_returns rays with the smallest alpha.

    Ties are broken by a stable sort, as jnp.argsort does.
    """
    dirs = ray_directions(num_beams)
    alphas = _gcbf_alphas(start, dirs, sense_range, centers, radii)
    order = np.argsort(alphas, kind="stable")[:max_returns]
    pts = start[None, :] + dirs * sense_range * alphas[:, None]
    return pts[order]


def scan(start: np.ndarray, centers: np.ndarray, radii: np.ndarray,
         dirs: np.ndarray, d_max: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Clean per-ray scan: first intersection distance along each unit direction.

    Returns (d, hit): d[l] in [0, d_max] is the range of ray l (d_max if no hit
    within range); hit[l] is True if an obstacle surface lies within range.
    A start point inside an obstacle gives d = 0, hit = True for every ray.
    """
    n_rays = dirs.shape[0]
    d = np.full(n_rays, d_max)
    hit = np.zeros(n_rays, dtype=bool)
    if centers.shape[0] == 0:
        return d, hit
    sc = start[None, :] - centers                              # (M, 3)
    if np.any(np.linalg.norm(sc, axis=1) <= radii):
        return np.zeros(n_rays), np.ones(n_rays, dtype=bool)
    b = dirs @ sc.T                                            # (R, M), half of B for unit dirs
    c = (np.sum(sc ** 2, axis=1) - radii ** 2)[None, :]
    disc = b ** 2 - c
    ok = disc >= 0
    t = -b - np.sqrt(np.where(ok, disc, 0.0))                  # nearer root (start is outside)
    t = np.where(ok & (t >= 0), t, np.inf)
    t_min = t.min(axis=1)
    hit = t_min <= d_max
    d = np.where(hit, t_min, d_max)
    return d, hit
