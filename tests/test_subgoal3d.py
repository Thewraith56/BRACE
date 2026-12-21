"""Tests for brace/subgoal3d.py (analytic h, no map)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.backup import BrakingPath  # noqa: E402
from brace.env.linear_drone import LinearDroneParams  # noqa: E402
from brace.subgoal3d import SubgoalParams, SubgoalPlanner, fibonacci_sphere  # noqa: E402

PATH = BrakingPath(LinearDroneParams())


def wall_h(x_wall):
    """Safe for x < x_wall - 0.1 (a wall across the path), slope 5."""
    return lambda Z: (5 * (x_wall - 0.1 - Z[:, 0]), np.tile([-5.0, 0, 0], (Z.shape[0], 1)))


def free_h(Z):
    return np.ones(Z.shape[0]), np.zeros((Z.shape[0], 3))


def _planner(**kw):
    return SubgoalPlanner(PATH, 35.0, 0.05, 2.0, SubgoalParams(**kw))


def test_fibonacci_directions():
    d = fibonacci_sphere(48)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.abs(d.mean(0)).max() < 0.05                       # spread over the sphere
    dots = d @ d.T - 2 * np.eye(48)
    assert np.arccos(dots.max()) > 0.4                          # no two directions within ~23 deg


def test_free_space_heads_to_goal():
    pl = _planner()
    p, goal = np.array([0.5, 1.0, 1.0]), np.array([1.8, 1.0, 1.0])
    t = pl.step(p, goal, lambda: free_h)
    assert abs(np.linalg.norm(t - p) - 0.4) < 1e-9
    assert (t - p) @ (goal - p) / np.linalg.norm(goal - p) > 0.38   # nearly straight at the goal
    # goal within the outer shell is chosen
    pl2 = _planner()
    assert np.allclose(pl2.step(p, p + np.array([0.3, 0, 0]), lambda: free_h), p + [0.3, 0, 0])


def test_wall_forces_sideways_and_all_choices_feasible():
    pl = _planner(h_sg=0.05)
    p, goal = np.array([0.5, 1.0, 1.0]), np.array([1.8, 1.0, 1.0])
    h = wall_h(0.75)                                            # safe for x < 0.65 only
    t = pl.step(p, goal, lambda: h)
    assert t[0] < 0.65 - 0.01                                   # not through the wall
    assert pl.feasible(p, t[None], h)[0]
    # nothing safe at all -> fallback to the goal
    pl2 = _planner()
    t2 = pl2.step(p, goal, lambda: (lambda Z: (-np.ones(Z.shape[0]), np.zeros((Z.shape[0], 3)))))
    assert np.allclose(t2, goal) and pl2.n_fallback == 1


def test_batched_search_equals_full_search():
    rng = np.random.default_rng(0)
    for _ in range(20):
        c, R = rng.uniform(0.6, 1.4, 3), rng.uniform(0.1, 0.3)
        h = lambda Z, c=c, R=R: (np.linalg.norm(Z - c, axis=1) - R - 0.1, np.zeros((Z.shape[0], 3)))  # noqa: E731
        pl = _planner()
        p, goal = np.array([0.4, 1.0, 1.0]), np.array([1.8, 1.0, 1.0])
        t, ok = pl.plan(p, goal, h)
        cands, _ = pl.candidates(p, goal)
        f = pl.feasible(p, cands, h)
        if f.any():
            s = np.where(f, pl.scores(cands, goal), np.inf)
            assert ok and np.allclose(t, cands[np.argmin(s)])
        else:
            assert not ok


def test_revisit_penalty_and_replan_period():
    pl = _planner()
    p, goal = np.array([0.5, 1.0, 1.0]), np.array([1.8, 1.0, 1.0])
    calls = []
    for _ in range(40):
        pl.step(p, goal, lambda: (calls.append(1), free_h)[1])
    assert len(calls) == 3                                       # steps 0, 17, 34
    assert len(pl.hist) == 3
    pen = pl.scores(p[None], goal)[0] - np.linalg.norm(p - goal)
    np.testing.assert_allclose(pen, 3 * 0.3)


def test_goal_at_arena_edge_not_moved_with_zero_clip_margin():
    p, goal = np.array([1.8, 1.8, 1.7]), np.array([1.9, 1.84, 1.97])
    t0 = _planner().step(p, goal, lambda: free_h)
    assert np.linalg.norm(t0 - goal) > 0.01                    # old clip box moves the goal
    t1 = _planner(clip_margin=0.0).step(p, goal, lambda: free_h)
    np.testing.assert_allclose(t1, goal)


def test_cruise_action_reaches_cruise_speed():
    from brace.env.linear_drone import LinearDroneEnv
    from brace.subgoal3d import cruise_action
    env = LinearDroneEnv(1)
    x = np.array([0.5, 1.0, 1.0, 0, 0, 0])
    tgt = np.array([0.9, 1.3, 1.0])
    u = (tgt - x[:3]) / np.linalg.norm(tgt - x[:3])
    for _ in range(10):
        a = cruise_action(x, tgt + 10 * u, env.p)          # far target: keep cruising
        assert np.all(np.abs(a) <= 1.0)
        x = env.step_states(x[None], a[None])[0]
    # |v| = v_max, pointing at the target (the clipped first steps move the drone slightly off
    # the original line, so the direction is compared with the current one)
    np.testing.assert_allclose(np.linalg.norm(x[3:]), 0.5, atol=1e-9)
    d = tgt + 10 * u - x[:3]
    np.testing.assert_allclose(x[3:] / 0.5, d / np.linalg.norm(d), atol=1e-3)


def _wall_gap_h():
    from brace.env.families import wall_with_gaps
    from brace.env.geometry import sdf_boxes
    boxes = wall_with_gaps(1.0, 0.05, (-0.5, 2.5), np.array([[1.4, 1.0]]), 0.25)
    return lambda Z: (5 * (sdf_boxes(Z, boxes).min(1) - 0.15), np.zeros((Z.shape[0], 3)))


def _kinematic(sp, steps=1500):
    """Point moving at 0.5 m/s towards its sub-goal; wall at x = 1 with one gap at y = 1.4, z = 1."""
    h = _wall_gap_h()
    pl = SubgoalPlanner(PATH, 35.0, 0.05, 2.0, sp)
    p, g = np.array([0.5, 0.6, 1.0]), np.array([1.5, 0.6, 1.0])
    for t in range(steps):
        tg = pl.step(p, g, lambda: h)
        d = tg - p
        p = p + d * min(1.0, 0.015 / max(np.linalg.norm(d), 1e-9))
        if np.linalg.norm(p - g) < 0.1:
            return t, pl
    return None, pl


def test_f4_search_fix_finds_the_gap():
    base = dict(h_sg=0.1, r_in=0.25, r_out=0.45, period=8, clip_margin=0.0)
    t0, _ = _kinematic(SubgoalParams(**base))
    assert t0 is None                                          # greedy + revisit: stuck at the wall
    t1, pl = _kinematic(SubgoalParams(**base, stall=True, w_cov=0.1))
    assert t1 is not None and pl.n_stalls >= 1                 # stall rule + coverage: through the gap


def test_coverage_decays():
    pl = _planner(w_cov=0.1)
    c = np.array([[0.6, 0.6, 0.6]])
    pl.cov[tuple(np.floor(c[0] / 0.25).astype(int))] = [0, 0]
    pl.t = 0
    np.testing.assert_allclose(pl.coverage(c), 2.0)
    pl.t = int(round(20.0 / 0.03))                             # one time constant later
    np.testing.assert_allclose(pl.coverage(c), 2 * np.exp(-pl.t * 0.03 / 20.0))
