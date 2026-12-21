"""Diagnose the Gsmall E-events and collisions of the FROZEN evaluation run.

Reruns Gsmall episodes under FROZEN with logging only (no change to control): every scan's hits
and labels are recorded, so for each E-event we can tell which obstacle the committed braking
path entered, whether that obstacle had ever been hit by a ray (own or shared scans) before,
and how many free labels had been placed inside its C-space ball (obstacle + r).
Ground truth is used for the diagnosis only.

    OPENBLAS_NUM_THREADS=1 python scripts/diagnose_gsmall.py 31 55 61
        -> results/gsmall_diagnosis/gsmall_diagnosis.json
"""
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import brace.controller as C  # noqa: E402
import scripts.episode as pipe  # noqa: E402
from brace.env.geometry import sdf_all  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv  # noqa: E402
from brace.eval.rollout import run_episode  # noqa: E402
from brace.labelling3d import LabelParams, label_scan  # noqa: E402
from brace.subgoal3d import SubgoalParams  # noqa: E402
from scripts.batch_common import resolve  # noqa: E402

OUT = "results/gsmall_diagnosis/gsmall_diagnosis.json"


def per_obstacle_sdf(Z, sc):
    return np.linalg.norm(Z[:, None] - sc.obs_centers[None], axis=-1) - sc.obs_radii[None]   # (P, M)


def diagnose(seed: int) -> dict:
    sc, P = pipe.scene_for("Gsmall", seed)
    n, r = sc.starts.shape[0], P.drone_radius
    m, h_sg, sp, _ = resolve("FROZEN")
    log = []                                   # per scan: step, drone, obstacles hit, false-free labels per obstacle
    state = {"t": 0, "i": 0}
    orig = C.label_scan

    def logged(p, dirs, d, hit, lp):
        pts, y = orig(p, dirs, d, hit, lp)
        q = p + dirs[hit] * d[hit, None]
        hit_obs = sorted(set(per_obstacle_sdf(q, sc).argmin(axis=1).tolist())) if q.shape[0] else []
        free = pts[y < 0]
        sd = per_obstacle_sdf(free, sc) - r                        # C-space signed distance per obstacle
        inside = {int(j): int((sd[:, j] <= 0).sum()) for j in range(sc.obs_centers.shape[0]) if (sd[:, j] <= 0).any()}
        near = {int(j): int((sd[:, j] <= 0.05).sum()) for j in range(sc.obs_centers.shape[0]) if (sd[:, j] <= 0.05).any()}
        log.append({"step": state["t"], "drone": state["i"], "pos": p.tolist(), "hits": int(hit.sum()),
                    "obstacles_hit": hit_obs, "free_labels_inside": inside, "free_labels_within_5cm": near})
        state["i"] += 1
        return pts, y

    C.label_scan = logged
    try:
        env = LinearDroneEnv(n, P)
        lp = LabelParams(m=m, nohit_trim=0.05 + 2 * m)
        ctrl = C.MultiController(env, lp=lp, lattice=pipe.lattice_for(P.area_size), sp=SubgoalParams(h_sg=h_sg, **sp))
        orig_update = ctrl._update_maps

        def upd(xs, near):
            state["t"], state["i"] = ctrl.t, 0
            return orig_update(xs, near)
        ctrl._update_maps = upd
        res = run_episode(env, sc, ctrl, max_step=sc.meta["max_step"], record=True)
    finally:
        C.label_scan = orig

    taus = np.arange(0.0, 12.0 + 1e-9, 0.05)
    out = {"seed": seed, "collided_obs": int(res.collided_obs.sum()), "e_events": 0, "drones": [],
           "obs_radii": sc.obs_radii.tolist()}
    for i, f in enumerate(ctrl.filters):
        evs = []
        for c in f.history[1:]:
            Z = np.vstack([f.path.positions(c.state, taus), f.path.rest_point(c.state)[None]])
            sd = per_obstacle_sdf(Z, sc) - r
            if sd.min() <= 0:
                j = int(np.unravel_index(np.argmin(sd), sd.shape)[1])
                evs.append({"step": c.step, "obstacle": j, "depth": float(-sd.min()),
                            "drone_to_obstacle": float(np.linalg.norm(c.state[:3] - sc.obs_centers[j]) - sc.obs_radii[j] - r)})
        if not evs and not res.collided_obs[i]:
            continue
        out["e_events"] += len(evs)
        js = sorted({e["obstacle"] for e in evs})
        d = {"drone": i, "collided": bool(res.collided_obs[i]), "first_collision": int(res.first_collision[i]),
             "min_clear_obs": float(res.min_clear_obs[i]), "e_events": evs[:30], "obstacles": []}
        t0 = evs[0]["step"] if evs else int(res.first_collision[i])
        for j in js or [int(per_obstacle_sdf(res.traj[:, i, :3], sc).min(axis=0).argmin())]:
            before = [s for s in log if s["step"] < t0]
            own_hits = sum(j in s["obstacles_hit"] for s in before if s["drone"] == i)
            any_hits = sum(j in s["obstacles_hit"] for s in before)
            free_in = sum(s["free_labels_inside"].get(j, 0) for s in before if s["drone"] == i)
            free_in_any = sum(s["free_labels_inside"].get(j, 0) for s in before)
            d["obstacles"].append({"obstacle": j, "radius": float(sc.obs_radii[j]),
                                   "scans_hitting_it_before_first_event": {"own": own_hits, "all_drones": any_hits},
                                   "free_labels_inside_its_cspace_ball_before": {"own": free_in, "all_drones": free_in_any}})
        out["drones"].append(d)
    # whole-episode count of false free labels (inside some C-space obstacle), all drones and obstacles
    out["false_free_labels_total"] = int(sum(sum(s["free_labels_inside"].values()) for s in log))
    out["scans"] = len(log)
    return out


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [31, 55, 61]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for s in seeds:
        if str(s) in done:
            continue
        done[str(s)] = diagnose(s)
        json.dump(done, open(OUT, "w"), indent=1)
        d = done[str(s)]
        print(s, "collided", d["collided_obs"], "E", d["e_events"], "false-free labels", d["false_free_labels_total"],
              [(x["drone"], x["collided"], [(o["obstacle"], round(o["radius"], 3), o["scans_hitting_it_before_first_event"],
                                              o["free_labels_inside_its_cspace_ball_before"]) for o in x["obstacles"]])
               for x in d["drones"]], flush=True)


if __name__ == "__main__":
    main()
