"""Single-drone scene generators for families F2 (thin obstacles) and F3 (occluded dead ends).

Parameters are fixed (tests/test_families.py pins them). Each scene is a pure function of (family, seed): the
NumPy generator is seeded with [family number, seed], so F2 and F3 draw independent
streams from the same seed ranges (development 90000-90999, test 1000-1999).

Both families share one layout: the drone starts at x = 0.2 and its goal is at x = 1.8
(y and z drawn near the middle of the 2 m arena), and the obstacles sit between, so the
straight line to the goal, which the nominal controller follows, meets them.

F2, thin obstacles: capsules of radius U[0.01, 0.03] m, thinner than the gap between
neighbouring LiDAR ray tips (about 0.1 m at 0.5 m range), so they are often missed until
close. Vertical poles (along z) and horizontal bars (along y) that span well beyond the
arena. One pole and one bar are placed through the start-goal segment (blockers); the
rest are uniform in a slab x in [0.6, 1.4]. Parallel obstacles keep their axes at least
0.4 m apart, so every gap passes a drone with the map's ~0.1 m boundary margin on both sides.

F3, occluded dead ends: a trap built from 0.05 m thick slabs (boxes), open towards the
start and centred near the start-goal line, with the goal behind it. Variants:
  'cup': back wall and four side walls; the only way out is back through the mouth.
  'u':   back wall and two opposite side walls (pair along y or along z); a U-shape
         extruded across the path, open on two sides as well as at the mouth.
The nominal controller flies into the trap and stops at the back wall (a local minimum).

F4, doorways and head-on swaps (several drones): a 0.05 m wall at x = 1 spanning well beyond
the arena in y and z, with one or two square gaps 0.5 m wide; drones in head-on pairs swap
places across the wall, so they must find a gap and pass each other in or near it.
"""
from __future__ import annotations

import numpy as np

from .geometry import NO_BOXES, NO_CAPS, sdf_all
from .linear_drone import Scene

R_DRONE = 0.05
X_START, X_GOAL = 0.2, 1.8

# ----------------------------------------------------------------- F2 parameters
F2 = dict(
    max_step=256,
    yz_range=(0.6, 1.4),          # start / goal y and z
    n_poles=6,                    # vertical capsules (along z), incl. 1 blocker
    n_bars=4,                     # horizontal capsules (along y), incl. 1 blocker
    radius=(0.01, 0.03),
    span=(-0.5, 2.5),             # capsule axis extent along its own direction
    x_range=(0.6, 1.4),           # obstacle slab
    other_range=(0.2, 1.8),       # pole y / bar z (non-blockers)
    pole_blocker_frac=(0.3, 0.5), # blocker positions as fractions of the start-goal segment
    bar_blocker_frac=(0.5, 0.7),
    min_axis_sep=0.4,             # between parallel obstacles (axis-to-axis, m)
)

# ----------------------------------------------------------------- F3 parameters
F3 = dict(
    max_step=512,
    yz_range=(0.7, 1.3),
    variants=("cup", "u"),        # drawn uniformly; for 'u', wall pair along y or z uniformly
    mouth_x=(0.6, 0.8),           # x of the open end
    depth=(0.3, 0.5),             # inner depth along x
    half_width=(0.2, 0.3),        # inner half-width, drawn separately for y and z
    thickness=0.05,
    axis_offset=0.05,             # trap axis = start-goal line at mid-depth + U[-0.05, 0.05] in y, z
)

# ----------------------------------------------------------------- F4 parameters
F4 = dict(
    max_step=541,                 # ceil(1.25 x worst-case uninformed search)
    n_agents=4,                   # two head-on swapping pairs
    wall_x=1.0,                   # wall plane
    thickness=0.05,
    wall_span=(-0.5, 2.5),        # wall extent in y and z (beyond the arena)
    n_gaps=(1, 2),                # drawn uniformly
    gap_half=0.25,                # square gaps 0.5 m wide: 0.2 m of C-space either side of the
                                  # centre, twice the map's ~0.1 m standoff
    gap_centre=(0.5, 1.5),        # gap centre y, z
    min_gap_sep=0.8,              # between the centres of two gaps
    x_sides=(0.3, 1.7),           # start / goal x on the two sides
    yz_range=(0.4, 1.6),          # start y, z
)

FAMILY_CODE = {"F2": 2, "F3": 3, "F4": 4}


def _rng(family: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([FAMILY_CODE[family], int(seed)])


def _endpoints(rng, yz_range):
    start = np.array([X_START, *rng.uniform(*yz_range, size=2)])
    goal = np.array([X_GOAL, *rng.uniform(*yz_range, size=2)])
    return start, goal


def _clear(scene: Scene, pts: np.ndarray, dist: float) -> bool:
    d = sdf_all(pts, scene.obs_centers, scene.obs_radii, scene.capsules, scene.boxes)
    return bool(np.all(d > dist))


# --------------------------------------------------------------------------- F2
def make_f2(seed: int, params: dict | None = None) -> Scene:
    P = dict(F2, **(params or {}))
    rng = _rng("F2", seed)
    lo, hi = P["span"]
    while True:
        start, goal = _endpoints(rng, P["yz_range"])
        seg = lambda f: start + f * (goal - start)
        poles = [seg(rng.uniform(*P["pole_blocker_frac"]))[[0, 1]]]      # (x, y) of vertical poles
        bars = [seg(rng.uniform(*P["bar_blocker_frac"]))[[0, 2]]]        # (x, z) of bars along y
        ok = True
        for lst, n in ((poles, P["n_poles"]), (bars, P["n_bars"])):
            while len(lst) < n:
                for _ in range(1000):
                    c = np.array([rng.uniform(*P["x_range"]), rng.uniform(*P["other_range"])])
                    if np.min(np.linalg.norm(np.array(lst) - c, axis=1)) >= P["min_axis_sep"]:
                        lst.append(c)
                        break
                else:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        rad = rng.uniform(*P["radius"], size=len(poles) + len(bars))
        caps = [[x, y, lo, x, y, hi, rad[k]] for k, (x, y) in enumerate(poles)]
        caps += [[x, lo, z, x, hi, z, rad[len(poles) + k]] for k, (x, z) in enumerate(bars)]
        sc = Scene(np.zeros((0, 3)), np.zeros(0), start[None], goal[None],
                   {"seed": int(seed), "source": "F2", "max_step": P["max_step"]},
                   capsules=np.array(caps), boxes=NO_BOXES.copy())
        if _clear(sc, np.stack([start, goal]), 4 * R_DRONE):
            return sc


# --------------------------------------------------------------------------- F3
def trap_boxes(variant: str, mouth_x: float, depth: float, wy: float, wz: float,
               yc: float, zc: float, t: float, u_axis: str = "y") -> np.ndarray:
    """Slabs (B, 6) of a trap open towards -x. Inner region: x in [mouth_x, mouth_x + depth],
    |y - yc| <= wy, |z - zc| <= wz. For variant 'u', u_axis names the axis of the wall pair."""
    xb = mouth_x + depth + t / 2                    # back wall centre
    xs = mouth_x + (depth + t) / 2                  # side wall centre (x)
    hx = (depth + t) / 2
    boxes = [[xb, yc, zc, t / 2, wy + t, wz + t]]
    side_y = [[xs, yc + sgn * (wy + t / 2), zc, hx, t / 2, wz + t] for sgn in (-1, 1)]
    side_z = [[xs, yc, zc + sgn * (wz + t / 2), hx, wy + t, t / 2] for sgn in (-1, 1)]
    if variant == "cup":
        boxes += side_y + side_z
    elif variant == "u":
        boxes += side_y if u_axis == "y" else side_z
    else:
        raise ValueError(variant)
    return np.array(boxes)


def make_f3(seed: int, params: dict | None = None) -> Scene:
    P = dict(F3, **(params or {}))
    rng = _rng("F3", seed)
    while True:
        start, goal = _endpoints(rng, P["yz_range"])
        variant = P["variants"][rng.integers(len(P["variants"]))]
        u_axis = ("y", "z")[rng.integers(2)]
        mx = rng.uniform(*P["mouth_x"])
        depth = rng.uniform(*P["depth"])
        wy, wz = rng.uniform(*P["half_width"], size=2)
        f = (mx + depth / 2 - start[0]) / (goal[0] - start[0])
        axis = start + f * (goal - start)
        yc, zc = axis[1:] + rng.uniform(-P["axis_offset"], P["axis_offset"], size=2)
        boxes = trap_boxes(variant, mx, depth, wy, wz, yc, zc, P["thickness"], u_axis)
        meta = {"seed": int(seed), "source": "F3", "max_step": P["max_step"], "variant": variant,
                "u_axis": u_axis if variant == "u" else "", "mouth_x": mx, "depth": depth,
                "half_width": (wy, wz), "axis": (yc, zc)}
        sc = Scene(np.zeros((0, 3)), np.zeros(0), start[None], goal[None], meta,
                   capsules=NO_CAPS.copy(), boxes=boxes)
        if _clear(sc, np.stack([start, goal]), 4 * R_DRONE):
            return sc


# --------------------------------------------------------------------------- F4
def wall_with_gaps(x: float, t: float, span: tuple, gaps: np.ndarray, g: float) -> np.ndarray:
    """Slabs (B, 6) of a wall x = const across y, z in span, with square gaps of half-width g at
    centres gaps (G, 2) [y, z]. The wall is cut into boxes along y and z at the gap edges, and
    every cell of that grid that does not lie in a gap becomes a box."""
    lo, hi = span
    ys = sorted({lo, hi, *[c[0] - g for c in gaps], *[c[0] + g for c in gaps]})
    zs = sorted({lo, hi, *[c[1] - g for c in gaps], *[c[1] + g for c in gaps]})
    boxes = []
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for z0, z1 in zip(zs[:-1], zs[1:]):
            yc, zc = (y0 + y1) / 2, (z0 + z1) / 2
            if any(abs(yc - c[0]) < g and abs(zc - c[1]) < g for c in gaps):
                continue
            boxes.append([x, yc, zc, t / 2, (y1 - y0) / 2, (z1 - z0) / 2])
    return np.array(boxes)


def make_f4(seed: int, params: dict | None = None) -> Scene:
    """F4, doorways and head-on swaps: a wall at x = 1 with one or two square gaps; n_agents
    drones in head-on pairs, each pair swapping positions across the wall."""
    P = dict(F4, **(params or {}))
    rng = _rng("F4", seed)
    n = P["n_agents"]
    assert n % 2 == 0
    while True:
        ng = int(rng.integers(P["n_gaps"][0], P["n_gaps"][1] + 1))
        gaps = rng.uniform(*P["gap_centre"], size=(ng, 2))
        if ng == 2 and np.linalg.norm(gaps[0] - gaps[1]) < P["min_gap_sep"]:
            continue
        a = np.column_stack([np.full(n // 2, P["x_sides"][0]), rng.uniform(*P["yz_range"], size=(n // 2, 2))])
        b = np.column_stack([np.full(n // 2, P["x_sides"][1]), rng.uniform(*P["yz_range"], size=(n // 2, 2))])
        starts = np.vstack([a, b])
        goals = np.vstack([b, a])                       # pair k: a_k <-> b_k swap
        d = np.linalg.norm(starts[:, None] - starts[None], axis=-1) + np.eye(n) * 9
        if d.min() <= 4 * R_DRONE:
            continue
        boxes = wall_with_gaps(P["wall_x"], P["thickness"], P["wall_span"], gaps, P["gap_half"])
        sc = Scene(np.zeros((0, 3)), np.zeros(0), starts, goals,
                   {"seed": int(seed), "source": "F4", "max_step": P["max_step"], "n_gaps": ng,
                    "gaps": gaps.tolist()},
                   capsules=NO_CAPS.copy(), boxes=boxes)
        if _clear(sc, np.vstack([starts, goals]), 4 * R_DRONE):
            return sc


def make_family(family: str, seeds) -> list[Scene]:
    gen = {"F2": make_f2, "F3": make_f3, "F4": make_f4}[family]
    return [gen(int(s)) for s in seeds]
