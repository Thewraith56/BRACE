"""Self-contained tests (NumPy only)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.env.lidar import ray_directions, scan  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv, LinearDroneParams, Scene  # noqa: E402
from brace.eval.rollout import run_episode, summarize  # noqa: E402


def test_ray_pattern():
    d = ray_directions(32)
    assert d.shape == (16 * 32 + 2, 3)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0)


def test_scan_single_sphere():
    dirs = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0]])
    d, hit = scan(np.zeros(3), np.array([[0.4, 0, 0]]), np.array([0.1]), dirs, d_max=0.5)
    np.testing.assert_allclose(d, [0.3, 0.5, 0.5])
    np.testing.assert_array_equal(hit, [True, False, False])


def test_scan_out_of_range():
    dirs = np.array([[1.0, 0, 0]])
    d, hit = scan(np.zeros(3), np.array([[0.7, 0, 0]]), np.array([0.1]), dirs, d_max=0.5)
    assert not hit[0] and d[0] == 0.5


def test_scene_sampling_constraints():
    env = LinearDroneEnv(8, LinearDroneParams(n_obs=8, area_size=2.0))
    for s in range(20):
        sc = env.sample_scene(np.random.default_rng(s))
        r = 0.05
        for pts in (sc.starts, sc.goals):
            d = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(8) * 9
            assert d.min() > 4 * r
            do = np.linalg.norm(pts[:, None] - sc.obs_centers[None], axis=-1) - sc.obs_radii[None]
            assert do.min() > 4 * r
        assert np.all((sc.goals >= 0) & (sc.goals <= 2.0))


def test_velocity_and_action_limits():
    env = LinearDroneEnv(2)
    env.reset_from(Scene(np.zeros((0, 3)), np.zeros(0), np.zeros((2, 3)), np.ones((2, 3))))
    for _ in range(200):
        env.step(np.full((2, 3), 5.0))
    assert np.all(np.abs(env.x[:, 3:]) <= 0.5 + 1e-12)


def test_nominal_episode_runs():
    env = LinearDroneEnv(4, LinearDroneParams(n_obs=0, area_size=2.0))
    sc = env.sample_scene(np.random.default_rng(0))
    res = run_episode(env, sc)
    s = summarize([res])
    assert 0.0 <= s["success_rate"] <= 1.0
