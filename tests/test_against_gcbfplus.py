"""Cross-check the NumPy simulator against GCBF+'s JAX LinearDrone, function by function.

Needs a working GCBF+ install (see requirements-gcbfplus.txt). Run from anywhere:
    GCBFPLUS_DIR=/path/to/gcbfplus python -m pytest tests/test_against_gcbfplus.py -q
Skipped automatically if GCBF+ cannot be imported.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if os.environ.get("GCBFPLUS_DIR"):
    sys.path.insert(0, os.environ["GCBFPLUS_DIR"])
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

gcbf_env = pytest.importorskip("gcbfplus.env")
jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
from gcbfplus.env.utils import get_lidar  # noqa: E402

from brace.env.linear_drone import LinearDroneEnv, LinearDroneParams, Scene  # noqa: E402
from brace.env.lidar import gcbf_returns  # noqa: E402

N, OBS, L = 8, 8, 2.0


@pytest.fixture(scope="module")
def envs():
    genv = gcbf_env.make_env("LinearDrone", num_agents=N, num_obs=OBS, area_size=L, max_step=256)
    nenv = LinearDroneEnv(N, LinearDroneParams(n_obs=OBS, area_size=L))
    return genv, nenv


def _scene_from_key(genv, key):
    g = genv.reset(key)
    st = g.env_states
    sc = Scene(np.asarray(st.obstacle.center), np.asarray(st.obstacle.radius),
               np.asarray(st.agent[:, :3]), np.asarray(st.goal[:, :3]))
    return g, sc


def test_lqr_gain(envs):
    genv, nenv = envs
    np.testing.assert_allclose(nenv.K_lqr, np.asarray(genv._K), rtol=1e-6, atol=1e-8)


def test_dynamics_step(envs):
    genv, nenv = envs
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform(-1, 1, size=(N, 6))
        a = rng.uniform(-2, 2, size=(N, 3))           # includes out-of-range actions
        ref = np.asarray(genv.agent_step_euler(jnp.asarray(x), genv.clip_action(jnp.asarray(a))))
        np.testing.assert_allclose(nenv.step_states(x, a), ref, rtol=1e-5, atol=1e-6)


def test_lidar_returns(envs):
    genv, nenv = envs
    rng = np.random.default_rng(1)
    for k in range(10):
        g, sc = _scene_from_key(genv, jr.PRNGKey(k))
        for _ in range(5):
            # points near obstacles so that many rays hit
            c = sc.obs_centers[rng.integers(len(sc.obs_centers))]
            p = c + rng.normal(scale=0.25, size=3)
            ref = np.asarray(get_lidar(jnp.asarray(p), g.env_states.obstacle, num_beams=32,
                                       sense_range=0.5, max_returns=16))
            ours = gcbf_returns(p, sc.obs_centers, sc.obs_radii, 32, 0.5, 16)
            # compare as sets of hit distances (argsort tie order can differ between 1e6 entries)
            dr = np.sort(np.linalg.norm(ref - p, axis=1))
            do = np.sort(np.linalg.norm(ours - p, axis=1))
            near = dr < 1.0
            np.testing.assert_allclose(do[near], dr[near], rtol=1e-4, atol=1e-5)


def test_u_ref_and_masks(envs):
    genv, nenv = envs
    rng = np.random.default_rng(2)
    for k in range(10):
        g, sc = _scene_from_key(genv, jr.PRNGKey(100 + k))
        nenv.reset_from(sc)
        x = np.concatenate([sc.starts + rng.normal(scale=0.3, size=(N, 3)),
                            rng.uniform(-0.5, 0.5, size=(N, 3))], axis=1)
        st = g.env_states._replace(agent=jnp.asarray(x))
        gg = genv.get_graph(st)
        np.testing.assert_allclose(nenv.u_ref(x), np.asarray(genv.u_ref(gg)), rtol=1e-4, atol=1e-5)
        aa, ao = nenv.collision_mask(x)
        np.testing.assert_array_equal(aa | ao, np.asarray(genv.collision_mask(gg)))
        np.testing.assert_array_equal(nenv.finish_mask(x), np.asarray(genv.finish_mask(gg)))


def test_nominal_rollout_matches(envs):
    """Full 256-step closed loop with the nominal controller: trajectories must agree."""
    genv, nenv = envs
    for k in range(3):
        key = jr.split(jr.split(jr.PRNGKey(1234), 1000)[k], 2)[0]
        g, sc = _scene_from_key(genv, key)
        ro = jax.jit(genv.rollout_fn(genv.u_ref, 256))(key)
        ref_traj = np.asarray(ro.Tp1_graph.env_states.agent)        # (T+1, N, 6)
        x = nenv.reset_from(sc)
        traj = [x]
        for _ in range(256):
            x = nenv.step_states(x, nenv.u_ref(x))
            traj.append(x)
        np.testing.assert_allclose(np.stack(traj), ref_traj, rtol=1e-3, atol=1e-4)
