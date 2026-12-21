"""Run one evaluation episode of the method and return its result record.

    run_one(family, seed, m, h_sg, sp_kwargs) -> dict

Families: F1 (open space, 8 drones), F2 (thin poles and bars), F3 (cup and U traps), F4 (doorway
swaps through a wall), G (GCBF+'s own 32 LinearDrone test scenes) and the GCBF+-style scene sets
listed in data/gcbf_sets/MANIFEST.json (G2, Gsmall, Gdense, Gscale16/32/64).

Configurations are resolved by scripts/batch_common.resolve (FROZEN in scripts/frozen.py, the
evaluation variants in scripts/variants.py); scripts/run_batch.py runs episode lists in parallel.
`totals` and `clean` summarise a list of records.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.controller import MultiController, MultiParams, audit_filter, audit_pairs  # noqa: E402
from brace.filter import FilterParams  # noqa: E402
from brace.env.families import make_f2, make_f3, make_f4  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv, LinearDroneParams  # noqa: E402
from brace.env.scenes import load_scenes  # noqa: E402
from brace.eval.rollout import Checkpoint, run_episode  # noqa: E402
from brace.labelling3d import LabelParams  # noqa: E402
from brace.map3d import Lattice, MapParams  # noqa: E402
from brace.subgoal3d import SubgoalParams  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G_SCENES = None
LAT = None


def scene_for(family, seed):
    if family == "F1":
        P = LinearDroneParams(n_obs=8, area_size=2.0)
        sc = LinearDroneEnv(8, P).sample_scene(np.random.default_rng(seed))
        sc.meta = {"seed": seed, "source": "brace F1", "max_step": 256}
        return sc, P
    if family == "G":
        # family G: GCBF+'s own 32 LinearDrone test scenes (PRNGKey(1234),
        # 8 drones, 8 spheres, L = 2), exported to data/; seed = scene index 0-31; 256 steps
        global G_SCENES
        if G_SCENES is None:
            G_SCENES = load_scenes(os.path.join(ROOT, "data", "scenes_gcbf_n8_o8_L2_seed1234.npz"))
        sc = G_SCENES[int(seed)]
        sc.meta = dict(sc.meta, seed=int(seed), source="G (GCBF+ test scenes)", max_step=256)
        return sc, LinearDroneParams(n_obs=sc.obs_centers.shape[0], area_size=2.0)
    if family in gcbf_sets():
        return gcbf_set_scene(family, seed)
    sc = {"F2": make_f2, "F3": make_f3, "F4": make_f4}[family](seed)
    return sc, LinearDroneParams()


# ---- GCBF+ scene sets : data/gcbf_sets/MANIFEST.json ----
GCBF_SETS_DIR = os.path.join(ROOT, "data", "gcbf_sets")
_GSETS = None
_GSCENES = {}


def gcbf_sets() -> dict:
    """Family name -> manifest entry, read from data/gcbf_sets/MANIFEST.json ({} if it does not exist).

    Accepted manifest forms: {"sets": {name: entry}}, {"sets": [entry with "name"]}, or {name: entry}.
    An entry needs the scene file ("file" or "path", relative to data/gcbf_sets/); the arena size
    ("area_size" or "L") and the episode length ("max_step", default 256) are read if present,
    else the arena size is taken from the file's "area_size" array or the GCBF+ rule below.
    """
    global _GSETS
    if _GSETS is None:
        path = os.path.join(GCBF_SETS_DIR, "MANIFEST.json")
        if not os.path.exists(path):
            return {}
        man = json.load(open(path))
        sets = man.get("sets", man)
        if isinstance(sets, list):
            sets = {e["name"]: e for e in sets}
        _GSETS = {k: v for k, v in sets.items() if isinstance(v, dict) and ("file" in v or "path" in v)}
    return _GSETS


def gcbf_set_scene(family: str, seed: int):
    e = gcbf_sets()[family]
    rel = e.get("file", e.get("path"))
    f = os.path.join(GCBF_SETS_DIR, rel)
    if not os.path.exists(f):                 # the manifest may give paths relative to the repo root
        f = os.path.join(ROOT, rel)
    if family not in _GSCENES:
        _GSCENES[family] = load_scenes(f)
    sc = _GSCENES[family][int(seed)]
    n, m = sc.starts.shape[0], sc.obs_centers.shape[0]
    L = e.get("area_size", e.get("L"))
    if L is None:
        z = np.load(f, allow_pickle=False)
        L = float(np.ravel(z["area_size"])[0]) if "area_size" in z.files else None
    if L is None:
        raise KeyError(f"{family}: no arena size in MANIFEST.json or {f}")
    sc.meta = dict(sc.meta, seed=int(seed), source=f"{family} (GCBF+ scenes)", max_step=int(e.get("max_step", 256)))
    return sc, LinearDroneParams(n_obs=m, area_size=float(L))


def lattice_for(area: float) -> Lattice:
    """Map lattice covering [-0.4, L + 0.4]^3 (FROZEN's lattice for L = 2), cached per arena size."""
    key = round(float(area), 9)
    if key not in _LATS:
        _LATS[key] = Lattice(MapParams() if key == 2.0 else MapParams(lo=(-0.4,) * 3, hi=(area + 0.4,) * 3))
    return _LATS[key]


_LATS = {}



def checkpoint_for(family, seed, m, h_sg, sp_kwargs, var, nosub):
    """Resumable episodes: on when BRACE_CKPT_DIR is set (scripts/run_batch.py
    --checkpoint-dir). BRACE_DEADLINE (unix time) stops the episode with a checkpoint; BRACE_CKPT_EVERY
    sets the periodic save (steps). The file name identifies the episode and its configuration."""
    d = os.environ.get("BRACE_CKPT_DIR")
    if not d:
        return None
    os.makedirs(d, exist_ok=True)
    tag = hashlib.sha1(json.dumps([m, h_sg, sp_kwargs, var, nosub], sort_keys=True).encode()).hexdigest()[:10]
    dl = os.environ.get("BRACE_DEADLINE")
    return Checkpoint(os.path.join(d, f"{family}_{int(seed)}_{tag}.pkl"), every=int(os.environ.get("BRACE_CKPT_EVERY", 50)),
                      deadline=float(dl) if dl else None)


def run_one(family, seed, m, h_sg, sp_kwargs=None):
    """One episode. sp_kwargs: sub-goal settings; two reserved keys select evaluation variants: "_nosub" (True: no sub-goal layer) and "_variant"
    (dict: beta, own_free, R_share, use_commit, scan_period, noise_e). FROZEN uses neither."""
    sc, P = scene_for(family, seed)
    n = sc.starts.shape[0]
    sp_kwargs = dict(sp_kwargs or {})
    nosub = bool(sp_kwargs.pop("_nosub", False))
    var = dict(sp_kwargs.pop("_variant", {}) or {})
    lat = lattice_for(P.area_size)
    mp = MapParams(beta=var["beta"]) if "beta" in var else None
    lp = LabelParams(m=m, nohit_trim=0.05 + 2 * m, own_free=var.get("own_free", True))
    mup = MultiParams(R_share=var.get("R_share", MultiParams().R_share), scan_period=var.get("scan_period"),
                      noise_e=var.get("noise_e", 0.0), noise_seed=int(seed))
    fp = FilterParams(use_commit=var.get("use_commit", True))
    sp = None if nosub else SubgoalParams(h_sg=h_sg, **sp_kwargs)
    for attempt in range(4):
        try:
            env = LinearDroneEnv(n, P)
            ctrl = MultiController(env, mp=mp, lp=lp, fp=fp, mup=mup, lattice=lat, sp=sp)
            t0 = time.time()
            ck = checkpoint_for(family, seed, m, h_sg, sp_kwargs, var, nosub)
            res = run_episode(env, sc, ctrl, max_step=sc.meta["max_step"], record=True, checkpoint=ck)
            if ck is not None and ck.controller is not None:      # restored objects (resumed episode)
                env, ctrl = ck.env, ck.controller
            break
        except MemoryError:
            print(f"{family} {seed}: MemoryError, retrying the episode", flush=True)
            time.sleep(30)
    else:
        raise RuntimeError("repeated MemoryError")
    au = [audit_filter(f, sc, P.drone_radius) for f in ctrl.filters]
    apr = audit_pairs(ctrl.filters[0].path, res.traj, ctrl.pairs.D_sep, P.drone_radius, ctrl.mup.R_safe)
    st = ctrl.stats()
    L = ctrl.filters[0].fp.L_h
    fr = res.first_reach[res.reached & ~res.unsafe]
    return {"family": family, "seed": seed, "m": m, "h_sg": h_sg, "agents": n,
            "collided_agent": int(res.collided_agent.sum()), "collided_obs": int(res.collided_obs.sum()),
            "reached_safely": int(((~res.unsafe) & res.reached).sum()),
            "timed_out": int(((~res.unsafe) & ~res.reached).sum()),
            "time_to_goal_steps": [int(x) for x in fr],
            "e_events": sum(x["e_events"] for x in au), **apr, **st, "grad_h_over_L": st["grad_h_max"] / L,
            "min_clear_agent": float(res.min_clear_agent.min()), "min_clear_obs": float(res.min_clear_obs.min()),
            "first_reach": [int(x) for x in res.first_reach],
            "ms_per_drone_step": res.ctrl_ms_per_step / n, "wall_s": round(time.time() - t0, 1)}



def totals(recs):
    tg = [t for r in recs for t in r["time_to_goal_steps"]]
    return {"episodes": len(recs), "drones": sum(r["agents"] for r in recs),
            "collided_agent": sum(r["collided_agent"] for r in recs),
            "collided_obs": sum(r["collided_obs"] for r in recs),
            "e_events": sum(r["e_events"] for r in recs), "pair_e_events": sum(r["pair_e_events"] for r in recs),
            "reached_safely": sum(r["reached_safely"] for r in recs), "timed_out": sum(r["timed_out"] for r in recs),
            "mean_time_to_goal_steps": float(np.mean(tg)) if tg else None,
            "grad_h_over_L": max(r["grad_h_over_L"] for r in recs),
            "grad_h_violations": sum(r["grad_h_violations"] for r in recs),
            "subgoal_fallbacks": sum(r["subgoal_fallbacks"] for r in recs),
            "subgoal_plans": sum(r["subgoal_plans"] for r in recs),
            "recovery_steps": sum(r.get("recovery_steps", 0) for r in recs),
            "brake_steps": sum(r["brake_steps"] for r in recs), "drone_steps": sum(r["drone_steps"] for r in recs),
            "qp_infeasible": sum(r["qp_infeasible"] for r in recs),
            "pair_gap_steps": sum(r["pair_gap_steps"] for r in recs),
            "min_clear_agent": min(r["min_clear_agent"] for r in recs),
            "min_clear_obs": min(r["min_clear_obs"] for r in recs),
            "ms_per_drone_step": float(np.mean([r["ms_per_drone_step"] for r in recs]))}


def clean(t):
    return t["collided_agent"] + t["collided_obs"] + t["e_events"] + t["pair_e_events"] == 0
