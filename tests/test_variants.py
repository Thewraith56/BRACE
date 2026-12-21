"""Evaluation variants.

FROZEN must be untouched by the hooks: its configuration is pinned in tests/test_frozen.py,
and here a FROZEN episode is rerun and compared with a stored reference record.
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.episode as pipe  # noqa: E402
from brace.controller import MultiController, MultiParams  # noqa: E402
from brace.env.linear_drone import LinearDroneEnv  # noqa: E402
from brace.filter import BackupFilter, FilterParams  # noqa: E402
from scripts import variants  # noqa: E402
from scripts.frozen import CONFIGS as FROZEN  # noqa: E402
from scripts.batch_common import TIMING_FIELDS, resolve  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _same(rec, ref):
    """Equal to the stored record in every non-timing field (floats to 1e-9, so BLAS thread counts
    that change only the last bits do not fail the test)."""
    for k, v in ref.items():
        if k in TIMING_FIELDS or k == "config":
            continue
        if isinstance(v, float) and rec[k] != v:
            assert abs(rec[k] - v) <= 1e-9 * max(1.0, abs(v)), k
        else:
            assert rec[k] == v, k


def test_each_variant_differs_from_frozen_only_as_stated():
    base = FROZEN["FROZEN"]
    want = {"FROZEN-beta0": {"beta": 0.0}, "FROZEN-noshare": {"R_share": 0.0}, "FROZEN-noown": {"own_free": False},
            "FROZEN-nocommit": {"use_commit": False}, "FROZEN-F5-Tu2": {"scan_period": 2},
            "FROZEN-F5-Tu4": {"scan_period": 4}, "FROZEN-F5-e0.005": {"noise_e": 0.005},
            "FROZEN-F5-e0.01": {"noise_e": 0.01}, "FROZEN-F5-e0.02": {"noise_e": 0.02},
            "FROZEN-F5-Tu4-e0.01": {"scan_period": 4, "noise_e": 0.01},
            "FROZEN-beta0-F5-e0.02": {"beta": 0.0, "noise_e": 0.02},
            "FROZEN-beta0-F5-Tu4-e0.01": {"beta": 0.0, "scan_period": 4, "noise_e": 0.01}}
    for name, var in want.items():
        c = dict(variants.CONFIGS[name])
        assert c.pop("_variant") == var
        assert c == base
        assert resolve(name)[:2] == (0.025, 0.1) and resolve(name)[3] == name
    c = dict(variants.CONFIGS["FROZEN-nosub"])
    assert c.pop("_nosub") is True and c == base
    assert sorted(variants.ABLATIONS + variants.F5 + variants.BETA0_NOISE) == sorted(variants.CONFIGS)


def test_frozen_episode_unchanged_by_the_hooks():
    """F2 seed 90000 under FROZEN equals the stored reference record (tests/data)."""
    ref = json.load(open(os.path.join(ROOT, "tests", "data", "frozen_F2_90000.json")))
    m, h, sp, _ = resolve("FROZEN")
    rec = pipe.run_one("F2", 90000, m, h, sp)
    assert len(rec.pop("first_reach")) == 1
    _same(rec, ref)


def test_f5_scan_clock_and_staleness():
    env = LinearDroneEnv(1)
    sc = pipe.scene_for("F2", 90000)[0]
    for period, n_added in ((None, 5), (2, 5), (4, 4)):
        env.reset_from(sc)
        c = MultiController(env, mup=MultiParams(scan_period=period))
        for _ in range(13):                              # map updates at steps 0, 3, 6, 9, 12
            env.step(c(env, env.x.copy()))
        # Tu = 4: scans at 0, 4, 8, 12; the update at 3 has nothing new, so 4 scans are added
        assert c.scan_steps == n_added


def test_f5_noise_is_bounded_and_deterministic():
    env = LinearDroneEnv(1)
    sc = pipe.scene_for("F3", 90000)[0]
    env.reset_from(sc)
    env.x[0, :3] = sc.boxes[0, :3] - np.array([0.3, 0, 0])           # in front of the cup's back wall
    xs = env.x.copy()
    c0 = MultiController(env)
    p, dirs, d, hit = c0._scan(0, xs)
    assert hit.any()
    e = 0.02
    c1 = MultiController(env, mup=MultiParams(noise_e=e, noise_seed=7))
    _, dirs1, d1, hit1 = c1._scan(0, xs)
    np.testing.assert_array_equal(hit1, hit)
    q0 = p + dirs * d[:, None]
    q1 = p + dirs1 * d1[:, None]
    dev = np.abs(q1 - q0)[hit]
    assert dev.max() <= e + 1e-12 and dev.max() > 0.5 * e
    np.testing.assert_array_equal(q1[~hit], q0[~hit])                 # missed rays unchanged
    _, dirs2, d2, _ = MultiController(env, mup=MultiParams(noise_e=e, noise_seed=7))._scan(0, xs)
    np.testing.assert_array_equal(d2, d1)                             # same (seed, step, drone): same noise
    c3 = MultiController(env, mup=MultiParams(noise_e=e, noise_seed=8))
    assert not np.array_equal(c3._scan(0, xs)[2], d1)


def test_nocommit_has_no_initial_ball():
    unknown = lambda Z: (-np.ones(Z.shape[0]), np.zeros((Z.shape[0], 3)))  # noqa: E731
    x = np.array([0.5, 1.0, 1.0, 0, 0, 0])
    for use_commit, can_move in ((True, True), (False, False)):
        f = BackupFilter(fp=FilterParams(use_commit=use_commit))
        f.reset(x)
        a, info = f.step(x, np.array([1.0, 0, 0]), unknown)
        assert info.accepted == can_move


def test_gcbf_set_loader(monkeypatch):
    """A set listed in a MANIFEST.json loads as a family (temporary copy; data/gcbf_sets is not touched)."""
    tmp = tempfile.mkdtemp()
    try:
        shutil.copy(os.path.join(ROOT, "data", "scenes_gcbf_n8_o8_L2_seed1234.npz"), os.path.join(tmp, "g2.npz"))
        json.dump({"sets": {"Gtest": {"file": "g2.npz", "area_size": 2.0, "max_step": 300}}},
                  open(os.path.join(tmp, "MANIFEST.json"), "w"))
        monkeypatch.setattr(pipe, "GCBF_SETS_DIR", tmp)
        monkeypatch.setattr(pipe, "_GSETS", None)
        monkeypatch.setattr(pipe, "_GSCENES", {})
        assert list(pipe.gcbf_sets()) == ["Gtest"]
        sc, P = pipe.scene_for("Gtest", 5)
        ref, _ = pipe.scene_for("G", 5)
        np.testing.assert_array_equal(sc.starts, ref.starts)
        assert sc.meta["max_step"] == 300 and P.area_size == 2.0
        assert pipe.lattice_for(4.0).mp.hi == (4.4, 4.4, 4.4)
        assert pipe.lattice_for(2.0).mp.hi == (2.4, 2.4, 2.4)
    finally:
        shutil.rmtree(tmp)
