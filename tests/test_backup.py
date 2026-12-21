"""Tests for brace/backup.py: the braking path against the simulator, samples, barriers."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.backup import BackupParams, BrakingPath, map_h_fn  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv  # noqa: E402

ENV = LinearDroneEnv(1)
BP = BrakingPath(ENV.p)


def _states(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 6))
    x[:, :3] = rng.uniform(0, 2, (n, 3))
    x[:, 3:] = rng.uniform(-0.5, 0.5, (n, 3))
    corners = np.array(np.meshgrid(*[[-0.5, 0.5]] * 3, indexing="ij")).reshape(3, -1).T
    x[:8, 3:] = corners                                   # worst-case speeds included
    return x


def _simulate(x, n_steps):
    """Exact simulator rollout under a = -c v (the simulator clips a and v itself)."""
    traj = [x.copy()]
    xs = x[None].copy()
    for _ in range(n_steps):
        xs = ENV.step_states(xs, -BP.c * xs[:, 3:])
        traj.append(xs[0].copy())
    return np.array(traj)


def test_closed_form_matches_simulator():
    for x in _states(50):
        traj = _simulate(x, 40)
        n = np.arange(41)
        np.testing.assert_allclose(BP.positions(x, n), traj[:, :3], atol=1e-12, rtol=0)
        np.testing.assert_allclose(BP.velocities(x, n), traj[:, 3:], atol=1e-12, rtol=0)
        # between steps the simulator moves on straight segments
        f = 0.37
        mid = traj[:-1, :3] + f * (traj[1:, :3] - traj[:-1, :3])
        np.testing.assert_allclose(BP.positions(x, n[:-1] + f), mid, atol=1e-12, rtol=0)
        np.testing.assert_allclose(BP.rest_point(x), _simulate(x, 400)[-1, :3], atol=1e-12, rtol=0)


def test_braking_action_never_clipped():
    for x in _states(50, seed=1):
        v = BP.velocities(x, np.arange(30))
        assert np.all(np.abs(BP.c * v) <= ENV.p.a_lim + 1e-12)


def test_discrete_path_is_not_the_continuous_one():
    """Pins the choice: the continuous-time formula would be off by millimetres."""
    x = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    t = 1 * ENV.p.dt
    cont = x[:3] + x[3:] * (1 - np.exp(-BP.lam * t)) / BP.lam
    assert np.abs(cont - BP.positions(x, [1.0])[0]).max() > 2e-3
    np.testing.assert_allclose(BP.rest_point(x), x[:3] + x[3:] / BP.lam, atol=1e-15)


def test_samples_and_residual():
    assert BP.taus.size == 8 and BP.taus[0] == 0 and np.all(np.diff(BP.taus) > 0)
    for x in _states(50, seed=2):
        assert BP.residual(x) <= BP.bp.eps_T + 1e-12
    # worst case is attained at the speed limit in every axis
    x = np.array([0, 0, 0, 0.5, -0.5, 0.5])
    assert BP.residual(x) > 0.8 * BP.bp.eps_T
    # stopping distance from the speed limit (2.4 cm in x, y; 1.9 cm in z)
    np.testing.assert_allclose(0.5 * BP.D_inf, [0.0237, 0.0237, 0.0192], atol=1e-4)


def _ball_h(L, centre, R):
    def f(Z):
        d = Z - centre
        nr = np.linalg.norm(d, axis=1)
        return L * (nr - R), L * d / nr[:, None]
    return f


def test_covering_guarantee():
    """If every h_k >= 0, h >= 0 on the whole dense braking trajectory (h L-Lipschitz)."""
    rng = np.random.default_rng(3)
    L, R = 5.0, 0.2
    centre = np.array([1.0, 1.0, 1.0])
    h_fn = _ball_h(L, centre, R)
    dense_tau = np.linspace(0, 60, 6001)
    n_certified = n_tight = n_miss_no_eps = 0
    for _ in range(3000):
        # states just outside the ball, moving towards it: the tight cases
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        x = np.zeros(6)
        x[:3] = centre + u * (R + rng.uniform(0.0, 0.05))
        x[3:] = np.clip(-u * 0.5 + rng.normal(scale=0.2, size=3), -0.5, 0.5)
        out = BP.barriers(x, h_fn, L)
        h_dense, _ = h_fn(BP.positions(x, dense_tau))
        h_rest, _ = h_fn(BP.rest_point(x)[None])
        if np.all(out["h"] >= 0):
            n_certified += 1
            assert h_dense.min() >= -1e-12 and h_rest[0] >= -1e-12
            n_tight += int(h_dense.min() < 0.02)
        if np.all(out["h_map"] >= 0) and h_dense.min() < 0:
            n_miss_no_eps += 1                          # samples alone would not be enough
    assert n_certified > 300 and n_tight > 30
    assert n_miss_no_eps > 0


def _smooth_h(Z):
    a = np.array([3.0, -2.0, 4.0])
    h = np.sin(Z @ a) + 0.5 * Z[:, 0] * Z[:, 2]
    g = np.cos(Z @ a)[:, None] * a[None] + 0.5 * np.stack([Z[:, 2], 0 * Z[:, 0], Z[:, 0]], 1)
    return h, g


def test_barrier_gradient_finite_difference():
    L = 7.0
    for x in _states(20, seed=4)[8:]:
        out = BP.barriers(x, _smooth_h, L)
        G = np.zeros((BP.taus.size, 6))
        e = 1e-6
        for i in range(6):
            dx = np.zeros(6)
            dx[i] = e
            G[:, i] = (BP.barriers(x + dx, _smooth_h, L)["h"] - BP.barriers(x - dx, _smooth_h, L)["h"]) / (2 * e)
        np.testing.assert_allclose(out["grad"], G, atol=1e-6)


def test_zero_velocity():
    x = np.array([1.0, 1.0, 1.0, 0, 0, 0])
    out = BP.barriers(x, _smooth_h, 3.0)
    np.testing.assert_allclose(out["points"], np.tile(x[:3], (8, 1)))
    np.testing.assert_allclose(out["eps"], 0.0)
    assert np.all(np.isfinite(out["grad"]))


def test_invalid_gain_rejected():
    with pytest.raises(ValueError):
        BrakingPath(ENV.p, BackupParams(c=3.0))


def test_with_belief_map():
    from brace.env.lidar import ray_directions, scan
    from brace.labelling3d import LabelParams, label_scan
    from brace.map3d import BeliefMap, Lattice, MapParams, scan_increment
    dirs = ray_directions(32)
    cen, rad = np.array([[1.3, 1.0, 1.0]]), np.array([0.12])
    lat = Lattice(MapParams())
    bm = BeliefMap(lat)
    for p in ([1.0, 1.0, 1.0], [1.0, 1.05, 0.95], [0.98, 0.95, 1.03]):
        p = np.array(p)
        d, hit = scan(p, cen, rad, dirs, 0.5)
        pts, y = label_scan(p, dirs, d, hit, LabelParams())
        bm.add([scan_increment(lat, pts, y)])
    bm.solve(np.array([1.0, 1.0, 1.0]), margin_mult=2.0, q_reach=0.3)
    # h of this map changes by up to ~15 per metre near the boundary; L_h = 20 bounds it here
    x = np.array([0.95, 1.0, 1.0, 0.4, 0.0, 0.0])
    out = BP.barriers(x, map_h_fn(bm), 20.0)
    assert out["h"].shape == (8,) and out["grad"].shape == (8, 6)
    q = bm.query(out["points"])
    np.testing.assert_allclose(out["h"], q["h"] - out["eps"])
    assert out["h"].min() > 0                           # well-seen free space: certified
    # closer to the obstacle (contact at x = 1.13; h boundary near 1.0): not certified
    x[0] = 1.0
    assert BP.barriers(x, map_h_fn(bm), 20.0)["h"].min() < 0
