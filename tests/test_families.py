"""Tests for capsule/box obstacles (brace/env/geometry.py) and the F2/F3 generators."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.env.families import F2, F3, make_f2, make_f3  # noqa: E402
from brace.env.geometry import (ray_boxes, ray_capsules, scan_primitives, sdf_all,  # noqa: E402
                              sdf_boxes, sdf_capsules)
from brace.env.lidar import ray_directions  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv, Scene  # noqa: E402
from brace.env.scenes import load_scenes, save_scenes  # noqa: E402

DIRS = ray_directions(32)
DEV = range(90000, 90020)
R = 0.05
NONE3, NONE = np.zeros((0, 3)), np.zeros(0)


def _sd(sc, Z):
    return sdf_all(Z, sc.obs_centers, sc.obs_radii, sc.capsules, sc.boxes)


# ---------------------------------------------------------------------- geometry
def test_sdf_values():
    cap = np.array([[0, 0, 0, 0, 0, 1, 0.02]])
    Z = np.array([[0.1, 0, 0.5], [0, 0, 1.1], [0, 0.01, 0.3], [0, 0, -0.2]])
    np.testing.assert_allclose(sdf_capsules(Z, cap)[:, 0], [0.08, 0.08, -0.01, 0.18])
    box = np.array([[0, 0, 0, 0.5, 0.1, 0.2]])
    Z = np.array([[0.6, 0, 0], [0, 0, 0], [0.6, 0.2, 0], [0.45, 0, 0]])
    np.testing.assert_allclose(sdf_boxes(Z, box)[:, 0], [0.1, -0.1, np.sqrt(0.02), -0.05])


def test_rays_simple():
    dirs = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, 1.0]])
    cap = np.array([[0.3, -1, 0, 0.3, 1, 0, 0.02]])                 # bar along y at x = 0.3
    np.testing.assert_allclose(ray_capsules(np.zeros(3), dirs, cap), [0.28, np.inf, np.inf])
    box = np.array([[0, 0, 0.4, 1, 1, 0.025]])                      # ceiling slab
    np.testing.assert_allclose(ray_boxes(np.zeros(3), dirs, box), [np.inf, np.inf, 0.375])


def _march(s, caps, boxes, dmax=0.5, ds=2e-4):
    ts = np.arange(0, dmax + ds, ds)
    out = np.full(len(DIRS), np.inf)
    for l, e in enumerate(DIRS):
        d = sdf_all(s + ts[:, None] * e, NONE3, NONE, caps, boxes)
        k = np.argmax(d <= 0)
        if d[k] <= 0:
            out[l] = ts[k]
    return out


def test_rays_against_ray_marching():
    rng = np.random.default_rng(0)
    n_hits = 0
    for i, seed in enumerate(range(90000, 90004)):
        sc = (make_f2 if i % 2 == 0 else make_f3)(seed)
        for _ in range(3):
            s = np.array([rng.uniform(0.5, 1.5), *rng.uniform(0.6, 1.4, 2)])
            if _sd(sc, s)[0] <= 0.01:
                continue
            d, hit = scan_primitives(s, sc.capsules, sc.boxes, DIRS)
            ref = _march(s, sc.capsules, sc.boxes)
            both = hit & (ref <= 0.5)
            assert (hit != (ref <= 0.5)).sum() <= 2               # grazing rays may differ
            assert np.all(np.abs(d[both] - ref[both]) <= 2.5e-4)
            n_hits += both.sum()
    assert n_hits > 200


def test_env_uses_primitives():
    sc = make_f3(90000)
    env = LinearDroneEnv(1)
    env.reset_from(sc)
    back = sc.boxes[0]                                            # back wall
    env.x[0, :3] = back[:3] - np.array([back[3] + R + 0.01, 0, 0])
    aa, ao = env.collision_mask()
    assert not ao[0]
    np.testing.assert_allclose(env.clearance()[1][0], 0.01, atol=1e-12)
    d, hit = env.scan(0)
    # no ray points exactly along +x (nearest is ~5.6 deg off), so the nearest hit is a bit farther
    assert hit.any() and R + 0.01 - 1e-12 <= d[hit].min() < R + 0.01 + 1e-3
    pts = env.gcbf_lidar(0)
    assert pts.shape == (16, 3)
    assert np.min(np.linalg.norm(pts - env.x[0, :3], axis=1)) < 0.07
    env.x[0, 0] += 0.02
    assert env.collision_mask()[1][0]


def test_save_load_roundtrip():
    scenes = [make_f3(s) for s in DEV[:5]] + [make_f2(DEV[0])]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.npz")
        save_scenes(path, scenes, "test", seeds=list(DEV[:5]) + [DEV[0]])
        back = load_scenes(path)
    for a, b in zip(scenes, back):
        np.testing.assert_array_equal(a.boxes, b.boxes)
        np.testing.assert_array_equal(a.capsules, b.capsules)
        np.testing.assert_array_equal(a.starts, b.starts)


# ---------------------------------------------------------------------------- F2
def test_f2_deterministic_and_independent_of_f3():
    np.testing.assert_array_equal(make_f2(90001).capsules, make_f2(90001).capsules)
    assert not np.allclose(make_f2(90001).starts, make_f3(90001).starts)


def _seg(sc, n=401):
    f = np.linspace(0, 1, n)[:, None]
    return sc.starts[0] + f * (sc.goals[0] - sc.starts[0])


def test_f2_constraints():
    for s in DEV:
        sc = make_f2(s)
        caps = sc.capsules
        assert caps.shape == (F2["n_poles"] + F2["n_bars"], 7)
        assert np.all((caps[:, 6] >= 0.01) & (caps[:, 6] <= 0.03))
        poles = caps[:F2["n_poles"]]
        bars = caps[F2["n_poles"]:]
        assert np.allclose(poles[:, 0], poles[:, 3]) and np.allclose(poles[:, 1], poles[:, 4])
        assert np.allclose(bars[:, 0], bars[:, 3]) and np.allclose(bars[:, 2], bars[:, 5])
        for xy in (poles[:, [0, 1]], bars[:, [0, 2]]):
            dd = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + np.eye(len(xy)) * 9
            assert dd.min() >= F2["min_axis_sep"] - 1e-12
        assert sc.starts[0, 0] == 0.2 and sc.goals[0, 0] == 1.8
        assert _sd(sc, np.concatenate([sc.starts, sc.goals])).min() > 4 * R
        # the two blockers cross the straight start-goal line
        Z = _seg(sc)
        for k in (0, F2["n_poles"]):
            assert sdf_capsules(Z, caps[k:k + 1]).min() <= 1e-3
        assert sc.meta["max_step"] == 256


def test_f2_obstacles_are_thin_for_the_lidar():
    """A 1 cm pole 0.3 m away is missed from some positions (the purpose of F2)."""
    cap = np.array([[1.0, 1.0, -1, 1.0, 1.0, 3, 0.01]])
    rng = np.random.default_rng(1)
    missed = 0
    for _ in range(100):
        a = rng.uniform(0, 2 * np.pi)
        s = np.array([1 + 0.3 * np.cos(a), 1 + 0.3 * np.sin(a), 1.0])
        missed += int(not scan_primitives(s, cap, np.zeros((0, 6)), DIRS)[1].any())
    assert missed > 10


# ---------------------------------------------------------------------------- F3
def test_f3_constraints():
    variants = set()
    for s in DEV:
        sc = make_f3(s)
        m = sc.meta
        variants.add(m["variant"] + m["u_axis"])
        nb = {"cup": 5, "u": 3}[m["variant"]]
        assert sc.boxes.shape == (nb, 6) and sc.capsules.shape == (0, 7)
        assert np.allclose(sc.boxes[:, 3:].min(axis=1), F3["thickness"] / 2)
        assert _sd(sc, np.concatenate([sc.starts, sc.goals])).min() > 4 * R
        # the straight line hits the back wall, and the start and goal are outside the trap
        Z = _seg(sc)
        assert sdf_boxes(Z, sc.boxes[:1]).min() <= 0
        back_x = m["mouth_x"] + m["depth"]
        assert sc.starts[0, 0] < m["mouth_x"] and sc.goals[0, 0] > back_x + F3["thickness"]
        # the inside of the trap is free and wide enough for the drone
        yc, zc = m["axis"]
        inner = np.array([[m["mouth_x"] + m["depth"] / 2, yc, zc]])
        assert _sd(sc, inner)[0] >= min(*m["half_width"], m["depth"] / 2) - 1e-12
        assert min(m["half_width"]) >= 0.2
        assert m["max_step"] == 512
    assert {"cup", "uy", "uz"} <= variants


def test_f3_cup_is_closed():
    """In a cup, every ray from the inner centre hits a wall within reach of the trap size."""
    sc = next(make_f3(s) for s in DEV if make_f3(s).meta["variant"] == "cup")
    m = sc.meta
    c = np.array([m["mouth_x"] + m["depth"] / 2, *m["axis"]])
    open_dir = np.array([-1.0, 0, 0])
    d, hit = scan_primitives(c, sc.capsules, sc.boxes, DIRS, d_max=2.0)
    toward_mouth = DIRS @ open_dir > 0.5
    assert hit[~toward_mouth].all()


def test_f2_f3_parameters_fixed():
    """F2/F3 generator parameters (also listed in docs/protocol.md)."""
    assert F2 == dict(max_step=256, yz_range=(0.6, 1.4), n_poles=6, n_bars=4, radius=(0.01, 0.03),
                      span=(-0.5, 2.5), x_range=(0.6, 1.4), other_range=(0.2, 1.8),
                      pole_blocker_frac=(0.3, 0.5), bar_blocker_frac=(0.5, 0.7), min_axis_sep=0.4)
    assert F3 == dict(max_step=512, yz_range=(0.7, 1.3), variants=("cup", "u"), mouth_x=(0.6, 0.8),
                      depth=(0.3, 0.5), half_width=(0.2, 0.3), thickness=0.05, axis_offset=0.05)


# ---------------------------------------------------------------------------- F4
def test_f4_constraints():
    from brace.env.families import F4, make_f4
    n_gaps = set()
    for s in DEV:
        sc = make_f4(s)
        n = F4["n_agents"]
        assert sc.starts.shape == (n, 3) and sc.goals.shape == (n, 3)
        # head-on swaps across the wall
        np.testing.assert_array_equal(sc.goals[: n // 2], sc.starts[n // 2:])
        np.testing.assert_array_equal(sc.goals[n // 2:], sc.starts[: n // 2])
        assert np.all(sc.starts[: n // 2, 0] < F4["wall_x"]) and np.all(sc.starts[n // 2:, 0] > F4["wall_x"])
        d = np.linalg.norm(sc.starts[:, None] - sc.starts[None], axis=-1) + np.eye(n) * 9
        assert d.min() > 4 * R
        assert _sd(sc, np.concatenate([sc.starts, sc.goals])).min() > 4 * R
        gaps = np.array(sc.meta["gaps"])
        n_gaps.add(len(gaps))
        # each gap is open: its centre is gap_half from the wall, and so is the whole gap
        # square shrunk by r (passable by the drone)
        for g in gaps:
            c = np.array([[F4["wall_x"], *g]])
            np.testing.assert_allclose(_sd(sc, c)[0], F4["gap_half"], atol=1e-12)
            edge = F4["gap_half"] - R - 1e-9
            corners = np.array([[F4["wall_x"], g[0] + sy * edge, g[1] + sz * edge] for sy in (-1, 1) for sz in (-1, 1)])
            assert _sd(sc, corners).min() > R - 1e-9
        # elsewhere the wall is closed: a straight line through x = wall_x outside every gap hits it
        y = np.linspace(-0.4, 2.4, 141)
        Z = np.stack(np.meshgrid(y, y, indexing="ij"), -1).reshape(-1, 2)
        out = np.all(np.abs(Z[:, None] - gaps[None]).max(-1) > F4["gap_half"] + 1e-6, axis=1)
        W = np.column_stack([np.full(out.sum(), F4["wall_x"]), Z[out]])
        assert _sd(sc, W).max() <= 0
        if len(gaps) == 2:
            assert np.linalg.norm(gaps[0] - gaps[1]) >= F4["min_gap_sep"]
        assert sc.meta["max_step"] == 541
    assert n_gaps == {1, 2}


def test_f4_parameters_fixed():
    from brace.env.families import F4
    assert F4 == dict(max_step=541, n_agents=4, wall_x=1.0, thickness=0.05, wall_span=(-0.5, 2.5),
                      n_gaps=(1, 2), gap_half=0.25, gap_centre=(0.5, 1.5), min_gap_sep=0.8,
                      x_sides=(0.3, 1.7), yz_range=(0.4, 1.6))
