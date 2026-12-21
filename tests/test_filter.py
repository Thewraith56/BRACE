"""Tests for brace/filter.py: QP filter, braking fallback, commitment rule (analytic h)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.env.linear_drone import LinearDroneEnv  # noqa: E402
from brace.filter import BackupFilter, FilterParams  # noqa: E402

ENV = LinearDroneEnv(1)
DENSE = np.linspace(0, 15, 1501)


def ball_h(centre, R, slope=5.0):
    """h > 0 outside a ball of radius R (slope per metre <= L_h)."""
    def f(Z):
        d = Z - centre
        nr = np.linalg.norm(d, axis=1)
        return slope * (nr - R), slope * d / nr[:, None]
    return f


def const_h(val):
    return lambda Z: (np.full(Z.shape[0], float(val)), np.zeros((Z.shape[0], 3)))


def _run(filt, x, goal, h_fn, steps):
    xs, infos = [x.copy()], []
    for _ in range(steps):
        a_nom = ENV.u_ref(x[None], goal[None])[0]
        a, info = filt.step(x, a_nom, h_fn)
        x = ENV.step_states(x[None], a[None])[0]
        xs.append(x.copy())
        infos.append(info)
    return np.array(xs), infos


def test_step_state_matches_simulator():
    f = BackupFilter(ENV.p)
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = np.concatenate([rng.uniform(0, 2, 3), rng.uniform(-0.5, 0.5, 3)])
        a = rng.uniform(-1.5, 1.5, 3)
        np.testing.assert_allclose(f.step_state(x, a)[0], ENV.step_states(x[None], a[None])[0], atol=1e-15)


def test_free_space_passes_nominal():
    f = BackupFilter(ENV.p)
    x = np.array([0.2, 1.0, 1.0, 0, 0, 0])
    f.reset(x)
    goal = np.array([1.8, 1.0, 1.0])
    for _ in range(30):
        a_nom = ENV.u_ref(x[None], goal[None])[0]
        a, info = f.step(x, a_nom, const_h(1.0))
        np.testing.assert_allclose(a, a_nom)
        assert info.accepted
        x = ENV.step_states(x[None], a[None])[0]


def test_stops_before_obstacle_and_paths_stay_safe():
    centre, R = np.array([1.0, 1.0, 1.0]), 0.2
    h_fn = ball_h(centre, R)
    for off in (0.0, 0.03, 0.1):                         # head-on and glancing approaches
        f = BackupFilter(ENV.p)
        x = np.array([0.2, 1.0 + off, 1.0, 0, 0, 0])
        f.reset(x)
        xs, infos = _run(f, x, np.array([1.8, 1.0 + off, 1.0]), h_fn, 200)
        # every visited position and every committed braking path (dense) has h >= 0
        assert h_fn(xs[:, :3])[0].min() >= 0
        for c in f.history[1:]:
            assert h_fn(f.path.positions(c.state, DENSE))[0].min() >= -1e-12
        # it got close (the filter is not trivially conservative): within 4 cm of the ball
        assert h_fn(xs[:, :3])[0].min() < 0.2
        # after every accepted step the committed path certifies itself
        for c in f.history[1:]:
            assert f.certificate(c.state, h_fn)["b"].min() >= -1e-9


def test_map_change_keeps_drone_in_committed_set():
    """If the map suddenly calls everything unsafe, the drone brakes along its commitment."""
    f = BackupFilter(ENV.p, fp=FilterParams())
    x = np.array([0.2, 1.0, 1.0, 0, 0, 0])
    f.reset(x)
    goal = np.array([1.8, 1.0, 1.0])
    xs, _ = _run(f, x, goal, const_h(1.0), 25)           # moving fast in free space
    assert np.abs(xs[-1, 3:]).max() > 0.3
    c = f.history[-1]
    xs2, infos = _run(f, xs[-1], goal, const_h(-1.0), 40)
    L = f.fp.L_h
    # every position stays inside the committed balls B(p_j, m_j / L) of the last commitment
    d = np.linalg.norm(xs2[:, None, :3] - c.points[None], axis=-1) - c.margins[None] / L
    assert d.min(axis=1).max() <= 1e-9
    # the first steps may still be accepted, certified by the commitment alone (its balls have
    # radius m_j / L ~ 3 cm here); then the filter must brake. Every path committed after the
    # change, dense, lies inside the old committed balls.
    assert any(i.braked for i in infos)
    i0 = next(i for i, hc in enumerate(f.history) if hc is c)
    for cn in f.history[i0 + 1:]:
        Z = f.path.positions(cn.state, DENSE)
        dz = np.linalg.norm(Z[:, None] - c.points[None], axis=-1) - c.margins[None] / L
        assert dz.min(axis=1).max() <= 1e-9
    assert np.abs(xs2[-1, 3:]).max() < 1e-3                # came to rest


def test_initial_ball_lets_the_drone_start():
    """Unknown space everywhere (h < 0): the drone may only move inside its start ball."""
    f = BackupFilter(ENV.p)
    x = np.array([0.2, 1.0, 1.0, 0, 0, 0])
    f.reset(x)
    xs, infos = _run(f, x, np.array([1.8, 1.0, 1.0]), const_h(-1.0), 100)
    assert np.linalg.norm(xs[:, :3] - x[:3], axis=1).max() <= f.fp.init_ball
    assert any(i.accepted for i in infos)
