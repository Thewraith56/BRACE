"""Profile the FROZEN controller on one episode: where the time per drone-step goes.

    OPENBLAS_NUM_THREADS=1 python scripts/profile_controller.py --family G --seed 0 --steps 45

Runs the first --steps steps of the episode under cProfile and prints the controller time per
drone-step and the most expensive functions (by own time and by cumulative time). Used for the
compute analysis: on an Intel i5-1135G7, G seed 0 (8 drones, 45 steps) took about 257 ms per
drone-step, about 60% of it in the sub-goal planner's dense Cholesky factorisation of its map
window (scipy.linalg.cholesky, called from map3d.BeliefMap.solve).
"""
from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from brace.controller import MultiController, MultiParams  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv  # noqa: E402
from brace.eval.rollout import run_episode  # noqa: E402
from brace.filter import FilterParams  # noqa: E402
from brace.labelling3d import LabelParams  # noqa: E402
from brace.subgoal3d import SubgoalParams  # noqa: E402
from scripts import episode  # noqa: E402
from scripts.frozen import CONFIGS, HSG, M  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="G")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args(argv)
    sc, P = episode.scene_for(a.family, a.seed)
    n = sc.starts.shape[0]
    env = LinearDroneEnv(n, P)
    ctrl = MultiController(env, lp=LabelParams(m=M, nohit_trim=0.05 + 2 * M), fp=FilterParams(),
                           mup=MultiParams(), lattice=episode.lattice_for(P.area_size),
                           sp=SubgoalParams(h_sg=HSG, **CONFIGS["FROZEN"]))
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    res = run_episode(env, sc, ctrl, max_step=a.steps)
    pr.disable()
    print(f"{a.family} seed {a.seed}: {n} drones, {a.steps} steps, controller "
          f"{res.ctrl_ms_per_step / n:.1f} ms per drone-step, wall {time.time() - t0:.0f} s")
    for key in ("tottime", "cumulative"):
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats(key).print_stats(a.top)
        print(s.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
