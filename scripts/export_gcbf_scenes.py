"""Export GCBF+ LinearDrone test scenes (and, optionally, pretrained GCBF+ results on them).

Runs inside the GCBF+ environment (JAX), from the root of a gcbfplus checkout:

    python /path/to/scripts/export_gcbf_scenes.py --out scenes_gcbf_n8_o8.npz \
        -n 8 --obs 8 --area-size 2 --epi 32 --seed 1234 \
        --model pretrained/LinearDrone/gcbf+

Scenes use exactly the keys gcbfplus/test.py uses (jr.split(PRNGKey(seed), 1000)[:epi],
then key_x0 = jr.split(key)[0]), so they are GCBF+'s own test episodes. With --model,
the pretrained policy is rolled out on each scene and per-agent unsafe / finish flags
are stored, giving a GCBF+ baseline on identical scenes for our NumPy simulator.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", "--num-agents", type=int, default=8)
    ap.add_argument("--obs", type=int, default=8)
    ap.add_argument("--area-size", type=float, default=2.0)
    ap.add_argument("--epi", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-step", type=int, default=256)
    ap.add_argument("--model", type=str, default=None)
    args = ap.parse_args()

    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    import jax
    import jax.random as jr
    import yaml
    from gcbfplus.env import make_env
    from gcbfplus.utils.utils import jax_jit_np, jax_vmap

    env = make_env("LinearDrone", num_agents=args.num_agents, num_obs=args.obs,
                   area_size=args.area_size, max_step=args.max_step)
    keys = jr.split(jr.PRNGKey(args.seed), 1_000)[: args.epi]

    centers, radii, starts, goals = [], [], [], []
    unsafe, finish = [], []

    act_fn = None
    if args.model:
        from gcbfplus.algo import make_algo
        with open(os.path.join(args.model, "config.yaml")) as f:
            cfg = yaml.load(f, Loader=yaml.UnsafeLoader)
        algo = make_algo(algo=cfg.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim,
                         state_dim=env.state_dim, action_dim=env.action_dim, n_agents=env.num_agents,
                         gnn_layers=cfg.gnn_layers, batch_size=cfg.batch_size, buffer_size=cfg.buffer_size,
                         horizon=cfg.horizon, lr_actor=cfg.lr_actor, lr_cbf=cfg.lr_cbf, alpha=cfg.alpha,
                         eps=0.02, inner_epoch=8, loss_action_coef=cfg.loss_action_coef,
                         loss_unsafe_coef=cfg.loss_unsafe_coef, loss_safe_coef=cfg.loss_safe_coef,
                         loss_h_dot_coef=cfg.loss_h_dot_coef, max_grad_norm=2.0, seed=cfg.seed)
        mp = os.path.join(args.model, "models")
        step = max(int(m) for m in os.listdir(mp) if m.isdigit())
        algo.load(mp, step)
        act_fn = jax.jit(algo.act)
        rollout_fn = jax_jit_np(env.rollout_fn(act_fn, args.max_step))
        is_unsafe_fn = jax_jit_np(jax_vmap(env.collision_mask))
        is_finish_fn = jax_jit_np(jax_vmap(env.finish_mask))

    for e in range(args.epi):
        key_x0, _ = jr.split(keys[e], 2)
        g = env.reset(key_x0)
        st = g.env_states
        centers.append(np.asarray(st.obstacle.center))
        radii.append(np.asarray(st.obstacle.radius))
        starts.append(np.asarray(st.agent[:, :3]))
        goals.append(np.asarray(st.goal[:, :3]))
        if act_fn is not None:
            ro = rollout_fn(key_x0)
            unsafe.append(np.asarray(is_unsafe_fn(ro.Tp1_graph)).max(axis=0))
            finish.append(np.asarray(is_finish_fn(ro.Tp1_graph)).max(axis=0))
            print(f"epi {e}: safe {1 - unsafe[-1].mean():.3f} finish {finish[-1].mean():.3f}", flush=True)

    out = dict(obs_centers=np.stack(centers), obs_radii=np.stack(radii), starts=np.stack(starts),
               goals=np.stack(goals), seeds=np.arange(args.epi), source=np.asarray(
                   f"gcbfplus LinearDrone n={args.num_agents} obs={args.obs} L={args.area_size} seed={args.seed}"))
    if unsafe:
        out["gcbf_unsafe"] = np.stack(unsafe)
        out["gcbf_finish"] = np.stack(finish)
    np.savez_compressed(args.out, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
