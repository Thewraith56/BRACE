"""Tests for brace/pairwise.py: covering, the reciprocal split, and two filtered drones."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.backup import BrakingPath  # noqa: E402
from brace.controller import sharing_radius  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv  # noqa: E402
from brace.filter import BackupFilter  # noqa: E402
from brace.pairwise import PairConstraints, dense_pair_distance  # noqa: E402

ENV = LinearDroneEnv(2)
PATH = BrakingPath(ENV.p)
PC = PairConstraints(PATH, ENV.p.drone_radius)
TAUS = np.linspace(0, 15, 3001)


def _pair(rng, sep):
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    xi = np.concatenate([np.ones(3), rng.uniform(-0.5, 0.5, 3)])
    xj = np.concatenate([np.ones(3) + u * sep, rng.uniform(-0.5, 0.5, 3)])
    return xi, xj


def test_covering_pairs():
    """If every h_ij,k >= 0, the drones braking together stay D_sep apart (dense)."""
    rng = np.random.default_rng(0)
    n_cert = n_tight = 0
    for _ in range(4000):
        xi, xj = _pair(rng, rng.uniform(0.1, 0.25))
        if PC.h(xi, xj).min() >= 0:
            n_cert += 1
            d = dense_pair_distance(PATH, xi, xj, TAUS)
            assert d >= PC.D_sep - 1e-12
            n_tight += int(d < PC.D_sep + 0.01)
    assert n_cert > 500 and n_tight > 20


def test_reciprocal_split_is_exact():
    """If both drones satisfy their halves (exact next velocities, clipping included),
    the pair satisfies h(x+) >= (1 - gamma) max(h(x), 0) for every sample."""
    rng = np.random.default_rng(1)
    f = BackupFilter(ENV.p)
    n_both = 0
    for _ in range(3000):
        xi, xj = _pair(rng, rng.uniform(0.12, 0.3))
        Wi, wi, _ = PC.build(xi, [xj])
        Wj, wj, _ = PC.build(xj, [xi])
        ai, aj = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        xin, _ = f.step_state(xi, ai)
        xjn, _ = f.step_state(xj, aj)
        if np.all(Wi @ xin[3:] >= wi) and np.all(Wj @ xjn[3:] >= wj):
            n_both += 1
            lhs = PC.h(xin, xjn)
            rhs = (1 - PC.pp.gamma) * np.maximum(PC.h(xi, xj), 0)
            assert np.all(lhs >= rhs - 1e-12)
    assert n_both > 200


def test_two_filtered_drones_head_on():
    """Two drones swapping places on one line (free space) never get closer than D_sep
    along their joint braking paths, and do not collide."""
    const = lambda Z: (np.ones(Z.shape[0]), np.zeros((Z.shape[0], 3)))  # noqa: E731
    for off in (0.0, 0.01):
        x = np.array([[0.4, 1.0, 1.0, 0, 0, 0], [1.6, 1.0 + off, 1.0, 0, 0, 0]])
        goals = np.array([[1.6, 1.0 + off, 1.0], [0.4, 1.0, 1.0]])
        fs = [BackupFilter(ENV.p) for _ in range(2)]
        for i in range(2):
            fs[i].reset(x[i])
        dmin = np.inf
        for _ in range(250):
            a_nom = ENV.u_ref(x, goals)
            a = np.zeros((2, 3))
            for i in range(2):
                W, w0, _ = PC.build(x[i], [x[1 - i]])
                a[i], _ = fs[i].step(x[i], a_nom[i], const, (W, w0))
            x = ENV.step_states(x, a)
            dmin = min(dmin, dense_pair_distance(PATH, x[0], x[1], TAUS))
        assert dmin >= PC.D_sep - 1e-9
        assert dmin < PC.D_sep + 0.05                     # they did approach each other


def test_sharing_radius():
    R = sharing_radius(ENV.p, PC.D_sep)
    np.testing.assert_allclose(R, 1.5 * (2 * 0.5 * np.linalg.norm(PATH.D_inf) + 0.12 + 2 * 0.03 * 0.5 * np.sqrt(3)))
    assert R <= 0.375
