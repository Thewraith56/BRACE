"""Saving and loading scene sets (obstacles, starts, goals) as .npz.

A scene set file holds arrays stacked over episodes:
    obs_centers (E, M, 3), obs_radii (E, M), starts (E, N, 3), goals (E, N, 3)
plus optional 'seeds' (E,) and a 'source' string. Scenes with capsules or boxes (F2, F3)
also store them padded to the largest count with NaN rows: capsules (E, K, 7), boxes (E, B, 6).
"""
from __future__ import annotations

import numpy as np

from .linear_drone import LinearDroneEnv, Scene


def _pad(arrs: list[np.ndarray], width: int) -> np.ndarray:
    k = max([a.shape[0] for a in arrs] + [0])
    out = np.full((len(arrs), k, width), np.nan)
    for e, a in enumerate(arrs):
        out[e, :a.shape[0]] = a
    return out


def _unpad(a: np.ndarray) -> np.ndarray:
    return a[~np.isnan(a).any(axis=1)]


def save_scenes(path: str, scenes: list[Scene], source: str = "", seeds=None) -> None:
    extra = {}
    if any(s.has_primitives for s in scenes):
        extra = dict(capsules=_pad([s.capsules for s in scenes], 7),
                     boxes=_pad([s.boxes for s in scenes], 6))
    np.savez_compressed(
        path, **extra,
        obs_centers=np.stack([s.obs_centers for s in scenes]),
        obs_radii=np.stack([s.obs_radii for s in scenes]),
        starts=np.stack([s.starts for s in scenes]),
        goals=np.stack([s.goals for s in scenes]),
        seeds=np.asarray(seeds if seeds is not None else np.arange(len(scenes))),
        source=np.asarray(source),
    )


def load_scenes(path: str) -> list[Scene]:
    z = np.load(path, allow_pickle=False)
    seeds = z["seeds"]
    src = str(z["source"])
    out = []
    for e in range(z["starts"].shape[0]):
        sc = Scene(z["obs_centers"][e], z["obs_radii"][e], z["starts"][e], z["goals"][e],
                   {"seed": int(seeds[e]), "source": src, "index": e})
        if "capsules" in z.files:
            sc.capsules = _unpad(z["capsules"][e])
            sc.boxes = _unpad(z["boxes"][e])
        out.append(sc)
    return out


def make_scenes(env: LinearDroneEnv, seeds) -> list[Scene]:
    """Our own scene sets (NumPy RNG), one scene per seed."""
    out = []
    for s in seeds:
        sc = env.sample_scene(np.random.default_rng(int(s)))
        sc.meta = {"seed": int(s), "source": "brace"}
        out.append(sc)
    return out
