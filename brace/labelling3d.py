"""From a 3D LiDAR scan to labelled training points (UNISON's rule, along 3D rays).

Configuration space: obstacles are grown by the drone radius r, so the map is a
function of the drone centre. For a scan from p, ray l with unit direction e_l and
range d_l (hit if d_l < d_max), points z = p + s e_l are placed every ds:

    obstacle (y = +1): s in [d_l - r, d_l + r]                       (hit rays)
    free     (y = -1): s in [ds, d_l - r - 2m]                       (hit rays)
                       s in [ds, d_max - nohit_trim]                 (no-hit rays)
    filter:  drop free points within r + 2m (+ filter_extra) of any hit of the same scan
    gap:     (d_l - r - 2m, d_l - r) is left unlabelled, so the fitted boundary
             lands about m before contact.

3D-specific step: near the sensor, hundreds of rays put points within a few cm of
each other. Points are de-duplicated per label into voxel bins (bin_obs for +1,
bin_free for -1), keeping one point (the bin centroid) per bin. This removes
near-identical evidence that would otherwise count as independent observations.

Own centre: the scanning drone's own centre p is added as one free
label (y = -1) per scan, after de-duplication and filtering. A drone not in collision knows
its centre is in free configuration space. Without it, a drone stopped next to an obstacle
gets no free labels near itself (the filter removes free points within r + 2m + 0.05 of hits)
and forgetting decays the old ones, so h at its own position goes negative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LabelParams:
    r: float = 0.05          # drone radius (C-space growth)
    m: float = 0.05          # label margin
    ds: float = 0.05         # spacing of points along a ray
    d_max: float = 0.5       # LiDAR range
    bin_obs: float = 0.05    # de-duplication bin for obstacle points (0 = off)
    bin_free: float = 0.1    # de-duplication bin for free points (0 = off)
    filter_extra: float = 0.05  # added to the free-point filter radius r + 2m
    nohit_trim: float = 0.15    # no-hit rays are free only up to d_max - nohit_trim (default r + 2m):
                                # an obstacle just beyond the range can lie within r of the ray tip
    own_free: bool = True       # add the drone's own centre as a free label


def _dedup(points: np.ndarray, b: float) -> np.ndarray:
    if b <= 0 or points.shape[0] == 0:
        return points
    keys = np.floor(points / b).astype(np.int64)
    _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((cnt.size, 3))
    np.add.at(out, inv, points)
    return out / cnt[:, None]


def label_scan(p: np.ndarray, dirs: np.ndarray, d: np.ndarray, hit: np.ndarray,
               lp: LabelParams = LabelParams()) -> tuple[np.ndarray, np.ndarray]:
    """Return (points (P, 3), labels (P,) in {+1, -1}) for one scan taken at p."""
    r, m, ds, dmax = lp.r, lp.m, lp.ds, lp.d_max
    steps = np.arange(1, int(np.floor(dmax / ds + 1e-9)) + 1) * ds          # ds, 2ds, ..., <= dmax

    # free points: s <= d - r - 2m on hit rays, s <= d_max - nohit_trim on no-hit rays
    s_lim = np.where(hit, d - r - 2 * m, dmax - lp.nohit_trim)
    mask = steps[None, :] <= s_lim[:, None] + 1e-9                           # (R, S)
    li, si = np.nonzero(mask)
    free = p[None, :] + dirs[li] * steps[si, None]

    # obstacle points: s in [d - r, d + r] on hit rays
    n_obs = int(round(2 * r / ds)) + 1
    offs = np.linspace(-r, r, n_obs)
    hl = np.nonzero(hit)[0]
    hits = p[None, :] + dirs[hl] * d[hl, None]
    obs = (p[None, None, :] + dirs[hl, None, :] * (d[hl, None, None] + offs[None, :, None])).reshape(-1, 3)

    # de-duplicate, then filter free points near any hit of this scan. The filter radius
    # adds filter_extra to r + 2m: between neighbouring hits the surface is unsampled
    # (ray tips ~0.1 m apart at full range), so a free point 0.15 m from every hit can
    # still be close to the surface.
    free = _dedup(free, lp.bin_free)
    if hits.shape[0] and free.shape[0]:
        d2 = ((free[:, None, :] - hits[None, :, :]) ** 2).sum(-1).min(axis=1)
        free = free[d2 > (r + 2 * m + lp.filter_extra) ** 2]
    obs = _dedup(obs, lp.bin_obs)
    if lp.own_free:
        free = np.concatenate([free, p[None, :]], axis=0)
    pts = np.concatenate([obs, free], axis=0)
    y = np.concatenate([np.ones(obs.shape[0]), -np.ones(free.shape[0])])
    return pts, y
