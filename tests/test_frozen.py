"""The frozen configuration and family G.

Pins every value of the frozen configuration, including the code defaults it relies on, so any
change to them fails here.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.controller import ControllerParams, MultiParams  # noqa: E402
from brace.env.families import F4  # noqa: E402
from brace.filter import FilterParams  # noqa: E402
from brace.labelling3d import LabelParams  # noqa: E402
from brace.map3d import MapParams  # noqa: E402
from brace.pairwise import PairParams  # noqa: E402
from scripts import frozen  # noqa: E402
from scripts.batch_common import resolve  # noqa: E402
from scripts.episode import scene_for  # noqa: E402


def test_frozen_values():
    assert frozen.M == 0.025 and frozen.HSG == 0.1
    c = frozen.CONFIGS["FROZEN"]
    assert c == dict(r_in=0.25, r_out=0.45, period=8, plan_reach=0.51, clip_margin=0.0, cruise=True, recovery=True,
                     w_rev=0.3, r_rev=0.15, stall=True, stall_window=67, stall_dist=0.1, w_dir=1.0,
                     w_cov=0.3, cov_cell=0.25, cov_tau=20.0)
    assert resolve("FROZEN") == (0.025, 0.1, c, "FROZEN")


def test_frozen_code_defaults():
    assert FilterParams().L_h == 35.0 and FilterParams().gamma == 0.2 and FilterParams().init_ball == 0.1
    assert LabelParams().own_free is True
    mup = MultiParams()
    assert mup.R_safe == 0.375 and mup.R_share == 1.0
    assert ControllerParams().kappa == 1.1 and ControllerParams().map_every == 3
    assert PairParams().delta_a == 0.02 and PairParams().gamma == 0.2
    mp = MapParams()
    assert (mp.kernel, mp.R, mp.s, mp.sigma_n2, mp.tau, mp.beta) == ("wendland", 0.3, 0.1, 0.3, 1.0, 2.0)
    assert F4["max_step"] == 541


def test_family_g_loads():
    """Family G: the 32 GCBF+ test scenes in data/ (8 drones, 8 spheres, 256 steps)."""
    seen = set()
    for i in range(32):
        sc, P = scene_for("G", i)
        assert sc.starts.shape == (8, 3) and sc.goals.shape == (8, 3)
        assert sc.obs_centers.shape == (8, 3) and np.all((sc.obs_radii >= 0.075) & (sc.obs_radii <= 0.15))
        assert sc.meta["max_step"] == 256 and sc.meta["seed"] == i
        assert P.area_size == 2.0
        seen.add(tuple(np.round(sc.starts[0], 6)))
    assert len(seen) == 32                                       # 32 different scenes
