"""GCBF+ comparison sets: scene export and pretrained GCBF+ runs.

Runs in the pinned GCBF+ environment (requirements-gcbfplus.txt; GCBFPLUS_DIR = a clone of
MIT-REALM/gcbfplus):

    python baselines/gcbfplus/gcbf_sets.py scenes            # all sets -> data/gcbf_sets/*.npz + MANIFEST.json
    python baselines/gcbfplus/gcbf_sets.py run --set G2       # pretrained GCBF+ -> results/gcbfplus/G2.json
    python baselines/gcbfplus/gcbf_sets.py run --set G        # original data/scenes_gcbf_n8_o8_L2_seed1234.npz

Scenes come from GCBF+'s own LinearDrone reset, with GCBF+'s test.py key convention:
keys = jr.split(PRNGKey(seed), 1000)[:epi]; key_x0 = jr.split(keys[e])[0]; env.reset(key_x0).
The run re-creates each episode from key_x0 and asserts it matches the exported npz.
Agents continue after collision (GCBF+ convention). Collision masks follow env.collision_mask:
agent-agent if centre distance < 2r, agent-obstacle if Sphere.inside(p, r); finish if
|p - goal| < 2r. Flags are "ever" over steps 0..T.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
GCBF_DIR = os.environ.get("GCBFPLUS_DIR", os.path.expanduser("~/ext/gcbfplus"))
sys.path.insert(0, GCBF_DIR)

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SET_DIR = os.path.join(ROOT, "data", "gcbf_sets")
RES_DIR = os.path.join(ROOT, "results", "gcbfplus")
MODEL = os.path.join(GCBF_DIR, "pretrained", "LinearDrone", "gcbf+")


def _scale(n):
    L = 2.0 * (n / 8.0) ** (1.0 / 3.0)
    return dict(num_agents=n, n_obs=n, area_size=float(L), max_step=int(round(256 * L / 2.0)), epi=20)


# Fresh base keys (not 1234, 4321, 7, 2025, 3030). Fixed before any run.
SETS = {
    "G2": dict(num_agents=8, n_obs=8, area_size=2.0, max_step=256, epi=128, key=5101),
    "Gsmall": dict(num_agents=8, n_obs=32, area_size=2.0, max_step=256, epi=64, key=5102,
                   obs_len_range=(0.02, 0.08)),  # GCBF+ samples radius in obs_len_range / 2 -> 0.01-0.04 m
    "Gdense": dict(num_agents=32, n_obs=8, area_size=2.0, max_step=256, epi=32, key=5103),
    "Gscale16": dict(_scale(16), key=5116),
    "Gscale32": dict(_scale(32), key=5132),
    "Gscale64": dict(_scale(64), key=5164),
}
# Original G scenes (GCBF+ test seed 1234), already exported by scripts/export_gcbf_scenes.py.
ORIGINAL = {"G": dict(num_agents=8, n_obs=8, area_size=2.0, max_step=256, epi=32, key=1234,
                      path=os.path.join(ROOT, "data", "scenes_gcbf_n8_o8_L2_seed1234.npz"))}
DEFAULT_LEN = (0.15, 0.3)


def spec(name):
    return dict(SETS[name] if name in SETS else ORIGINAL[name])


def npz_path(name):
    return ORIGINAL[name]["path"] if name in ORIGINAL else os.path.join(SET_DIR, f"{name}.npz")


def make_env(s):
    from gcbfplus.env import make_env as gmake
    from gcbfplus.env.linear_drone import LinearDrone
    if not hasattr(make_env, "base"):
        make_env.base = dict(LinearDrone.PARAMS)
    LinearDrone.PARAMS.clear()
    LinearDrone.PARAMS.update(make_env.base)          # make_env mutates the class dict
    env = gmake("LinearDrone", num_agents=s["num_agents"], area_size=s["area_size"],
                max_step=s["max_step"], num_obs=s["n_obs"])
    env._params = dict(env._params)
    env._params["n_obs"] = s["n_obs"]
    env._params["obs_len_range"] = list(s.get("obs_len_range", DEFAULT_LEN))
    return env


def episode_keys(s):
    import jax.random as jr
    keys = jr.split(jr.PRNGKey(s["key"]), 1_000)[: s["epi"]]
    return [jr.split(keys[e], 2)[0] for e in range(s["epi"])]


def scene_of(graph):
    st = graph.env_states
    return (np.asarray(st.obstacle.center), np.asarray(st.obstacle.radius),
            np.asarray(st.agent[:, :3]), np.asarray(st.goal[:, :3]))


def cmd_scenes(names):
    import jax
    os.makedirs(SET_DIR, exist_ok=True)
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "generator": "gcbfplus LinearDrone reset "
                "(baselines/gcbfplus/gcbf_sets.py)", "key_convention": "keys = jr.split(PRNGKey(key), 1000)[:epi]; "
                "key_x0 = jr.split(keys[e])[0]; env.reset(key_x0); 'seeds' = episode index e",
                "drone_radius": 0.05, "dt": 0.03, "sets": {}}
    for name in names:
        s = spec(name)
        env = make_env(s)
        reset = jax.jit(env.reset)
        C, R, S, G = [], [], [], []
        t0 = time.time()
        for k in episode_keys(s):
            c, r, a, g = scene_of(reset(k))
            C.append(c); R.append(r); S.append(a); G.append(g)
        src = (f"gcbfplus LinearDrone n={s['num_agents']} obs={s['n_obs']} L={s['area_size']:.4f} "
               f"seed={s['key']} obs_len_range={list(s.get('obs_len_range', DEFAULT_LEN))} max_step={s['max_step']}")
        path = npz_path(name)
        np.savez_compressed(path, obs_centers=np.stack(C), obs_radii=np.stack(R), starts=np.stack(S),
                            goals=np.stack(G), seeds=np.arange(s["epi"]), source=np.asarray(src))
        rr = np.stack(R)
        manifest["sets"][name] = {
            "file": f"data/gcbf_sets/{name}.npz", "episodes": s["epi"], "num_agents": s["num_agents"],
            "num_obs": s["n_obs"], "area_size": s["area_size"], "max_step": s["max_step"], "prng_key": s["key"],
            "obs_radius_range": [x / 2 for x in s.get("obs_len_range", DEFAULT_LEN)],
            "obs_radius_observed": [float(rr.min()), float(rr.max())], "source": src}
        print(f"{name}: {s['epi']} episodes, radii {rr.min():.3f}-{rr.max():.3f}, {time.time() - t0:.0f}s",
              flush=True)
    with open(os.path.join(SET_DIR, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("wrote MANIFEST.json")


def load_algo(env):
    import yaml
    from gcbfplus.algo import make_algo
    with open(os.path.join(MODEL, "config.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.UnsafeLoader)
    algo = make_algo(algo=cfg.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim,
                     state_dim=env.state_dim, action_dim=env.action_dim, n_agents=env.num_agents,
                     gnn_layers=cfg.gnn_layers, batch_size=cfg.batch_size, buffer_size=cfg.buffer_size,
                     horizon=cfg.horizon, lr_actor=cfg.lr_actor, lr_cbf=cfg.lr_cbf, alpha=cfg.alpha,
                     eps=0.02, inner_epoch=8, loss_action_coef=cfg.loss_action_coef,
                     loss_unsafe_coef=cfg.loss_unsafe_coef, loss_safe_coef=cfg.loss_safe_coef,
                     loss_h_dot_coef=cfg.loss_h_dot_coef, max_grad_norm=2.0, seed=cfg.seed)
    mp = os.path.join(MODEL, "models")
    step = max(int(m) for m in os.listdir(mp) if m.isdigit())
    algo.load(mp, step)
    return algo, step


def cmd_run(name):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from gcbfplus.env.utils import inside_obstacles

    s = spec(name)
    env = make_env(s)
    algo, model_step = load_algo(env)
    r = env.params["drone_radius"]
    T, n = s["max_step"], s["num_agents"]
    act = algo.act

    def flags(graph):
        p = graph.type_states(type_idx=0, n_type=n)[:, :3]
        d = jnp.linalg.norm(p[:, None] - p[None], axis=-1) + jnp.eye(n) * (2 * r + 1)
        ca = (d < 2 * r).any(axis=1)
        co = inside_obstacles(p, graph.env_states.obstacle, r)
        fin = jnp.linalg.norm(p - graph.env_states.goal[:, :3], axis=1) < 2 * r
        dmin_a = d.min(axis=1) - 2 * r
        obs = graph.env_states.obstacle
        dmin_o = (jnp.linalg.norm(p[:, None] - obs.center[None], axis=-1) - obs.radius[None]).min(axis=1) - r
        return ca, co, fin, dmin_a, dmin_o

    def rollout(key):
        g0 = env.reset(key)

        def body(g, _):
            g1 = env.step(g, act(g))[0]
            return g1, flags(g1)

        _, seq = lax.scan(body, g0, None, length=T)
        f0 = flags(g0)
        seq = tuple(jnp.concatenate([a[None], b]) for a, b in zip(f0, seq))
        return g0, seq

    rollout = jax.jit(rollout)
    ref = np.load(npz_path(name))
    eps = []
    t_all = time.time()
    os.makedirs(RES_DIR, exist_ok=True)
    for e, k in enumerate(episode_keys(s)):
        t0 = time.time()
        g0, (ca, co, fin, da, do) = rollout(k)
        c, rad, st, gl = scene_of(g0)
        for a, b, lab in ((c, ref["obs_centers"][e], "obs_centers"), (rad, ref["obs_radii"][e], "obs_radii"),
                          (st, ref["starts"][e], "starts"), (gl, ref["goals"][e], "goals")):
            assert np.allclose(a, b, atol=1e-6), f"{name} epi {e}: {lab} differ from npz"
        ca, co, fin = (np.asarray(x).astype(bool) for x in (ca, co, fin))       # (T+1, N)
        col = ca | co

        def first(m):
            return np.where(m.any(0), m.argmax(0), -1)

        reached = fin.any(0)
        collided = col.any(0)
        ep = {
            "episode": e, "agents": n,
            "collided_agent": int(ca.any(0).sum()), "collided_obs": int(co.any(0).sum()),
            "collided": int(collided.sum()),
            "finished": int(reached.sum()),
            "reached_safely": int((reached & ~collided).sum()),
            "timed_out": int((~reached & ~collided).sum()),
            "time_to_goal_steps": [int(x) for x in first(fin)],
            "per_drone": {
                "collided_agent": ca.any(0).tolist(), "collided_obs": co.any(0).tolist(),
                "first_collision": [int(x) for x in first(col)],
                "finished": reached.tolist(), "first_reach": [int(x) for x in first(fin)],
                "timed_out": (~reached & ~collided).tolist(),
                "min_clear_agent": np.asarray(da).min(0).round(5).tolist(),
                "min_clear_obs": np.asarray(do).min(0).round(5).tolist(),
            },
            "wall_s": round(time.time() - t0, 2),
        }
        eps.append(ep)
        print(f"{name} epi {e}: collided {ep['collided']} (agent {ep['collided_agent']}, obs {ep['collided_obs']}), "
              f"finished {ep['finished']}/{n}, timed out {ep['timed_out']}, {ep['wall_s']}s", flush=True)

    agents = sum(x["agents"] for x in eps)
    ttg = [t for x in eps for t, ok_c, f in zip(x["time_to_goal_steps"], x["per_drone"]["first_collision"],
                                                   x["per_drone"]["finished"]) if f]
    ttg_safe = [t for x in eps for t, c, f in zip(x["time_to_goal_steps"],
                                                    x["per_drone"]["first_collision"], x["per_drone"]["finished"])
                if f and c < 0]
    summ = {
        "set": name, "method": "GCBF+ pretrained", "model": f"pretrained/LinearDrone/gcbf+ step {model_step}",
        "scenes": os.path.relpath(npz_path(name), ROOT).replace(os.sep, "/"),
        "num_agents": n, "num_obs": s["n_obs"], "area_size": s["area_size"], "max_step": T, "prng_key": s["key"],
        "episodes": len(eps), "agents": agents,
        "collided_agents": sum(x["collided"] for x in eps),
        "collided_with_agent": sum(x["collided_agent"] for x in eps),
        "collided_with_obstacle": sum(x["collided_obs"] for x in eps),
        "finished_agents": sum(x["finished"] for x in eps),
        "reached_safely": sum(x["reached_safely"] for x in eps),
        "timed_out_agents": sum(x["timed_out"] for x in eps),
        "episodes_with_collision": sum(x["collided"] > 0 for x in eps),
        "safe_rate": 1 - sum(x["collided"] for x in eps) / agents,
        "finish_rate": sum(x["finished"] for x in eps) / agents,
        "success_rate": sum(x["reached_safely"] for x in eps) / agents,
        "mean_time_to_goal_steps": float(np.mean(ttg)) if ttg else None,
        "mean_time_to_goal_steps_safe": float(np.mean(ttg_safe)) if ttg_safe else None,
        "wall_s": round(time.time() - t_all, 1),
        "conventions": "agents continue after collision; flags 'ever' over steps 0..T; time_to_goal = first "
                       "step with |p-goal| < 2r (-1 if never); timed_out = not finished and not collided",
        "episodes_detail": eps,
    }
    out = os.path.join(RES_DIR, f"{name}.json")
    with open(out, "w") as f:
        json.dump(summ, f, indent=1)
    print(f"saved {out}: collided {summ['collided_agents']}/{agents}, success {summ['success_rate']:.4f}, "
          f"timeouts {summ['timed_out_agents']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("scenes")
    a.add_argument("--sets", nargs="*", default=list(SETS))
    b = sub.add_parser("run")
    b.add_argument("--set", required=True, choices=list(SETS) + list(ORIGINAL))
    args = ap.parse_args()
    if args.cmd == "scenes":
        cmd_scenes(args.sets)
    else:
        cmd_run(args.set)


if __name__ == "__main__":
    main()
