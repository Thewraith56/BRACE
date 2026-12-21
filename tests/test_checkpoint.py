"""Resumable episodes: a suspended and resumed episode equals an uninterrupted one."""
import json
import os
import shutil
import sys
import tempfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.episode as pipe  # noqa: E402
from brace.eval.rollout import EpisodeSuspended  # noqa: E402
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


def test_suspend_and_resume_equals_uninterrupted(monkeypatch):
    ref = json.load(open(os.path.join(ROOT, "tests", "data", "frozen_F2_90000.json")))
    m, h, sp, _ = resolve("FROZEN")
    tmp = tempfile.mkdtemp()
    try:
        monkeypatch.setenv("BRACE_CKPT_DIR", tmp)
        monkeypatch.setenv("BRACE_CKPT_EVERY", "40")
        monkeypatch.setenv("BRACE_DEADLINE", str(time.time() + 8))      # stops part-way through
        with pytest.raises(EpisodeSuspended):
            pipe.run_one("F2", 90000, m, h, sp)
        files = os.listdir(tmp)
        assert len(files) == 1 and files[0].endswith(".pkl")
        monkeypatch.setenv("BRACE_DEADLINE", str(time.time() + 3))      # a second suspension
        try:
            pipe.run_one("F2", 90000, m, h, sp)
        except EpisodeSuspended:
            pass
        monkeypatch.delenv("BRACE_DEADLINE")
        rec = pipe.run_one("F2", 90000, m, h, sp)                     # resumes and finishes
        assert os.listdir(tmp) == []                                  # checkpoint removed when done
    finally:
        shutil.rmtree(tmp)
    rec.pop("first_reach")
    _same(rec, ref)
