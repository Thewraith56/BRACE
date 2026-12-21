"""Run one shard of an episode list, one JSON result file per episode (resumable).

    python scripts/run_batch.py EPISODES.jsonl --out DIR [--shard K --nshards N] [--workers W]
                                [--blas-threads 1]

Each episode runs through `scripts.episode.run_one(family, seed, m, h_sg, sp_kwargs)`, with the
configuration resolved by scripts/batch_common.resolve.

Output: DIR/episodes/<family>_<seed>_<config>_<hash>.json =
    {"episode": {...}, "record": {...}, "meta": {code hash, versions, timings, ...}}
written atomically when the episode finishes. Episodes that already have a file are skipped,
so a killed shard is resumed by running the same command again. Failures are written to
DIR/errors/ (and retried on the next run). Merge the shards with scripts/merge_batch.py.

Shards: the list is split deterministically and cost-balanced (batch_common.split), so shards can
run on different machines and be merged afterwards.

Threads and bit-exactness: OpenBLAS's thread count changes the last bits of some floats
(grad_h_max, min_clear_obs); outcomes are unaffected. All reported results were produced with
--blas-threads 1, which pins BLAS/OpenMP threads per process before numpy is imported.
Results record the thread setting and the BLAS kernels chosen at run time.

Long episodes (Gscale64): --checkpoint-dir and --deadline-hours save an episode's state when a
time limit is reached; running the same command again resumes it (identical result).
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pin_threads(n: int) -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(n)


if __name__ == "__main__":  # pin before anything imports numpy (spawned workers inherit the env)
    _bt = "0"
    for i, a in enumerate(sys.argv):
        if a == "--blas-threads" and i + 1 < len(sys.argv):
            _bt = sys.argv[i + 1]
        elif a.startswith("--blas-threads="):
            _bt = a.split("=", 1)[1]
    if int(_bt) > 0:
        _pin_threads(int(_bt))

sys.path.insert(0, ROOT)

import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import multiprocessing as mp  # noqa: E402

from scripts.batch_common import (code_hash, episode_filename, episode_key, read_episodes,  # noqa: E402
                                  resolve, split)


def _versions() -> dict:
    from importlib.metadata import version
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in ("numpy", "scipy", "osqp", "qdldl", "psutil"):
        try:
            out[p] = version(p)
        except Exception:  # noqa: BLE001
            out[p] = None
    return out


def _numerics() -> dict:
    """What decides the last bits: thread settings and the kernels chosen at run time."""
    out = {v: os.environ.get(v) for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                          "OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES")}
    out["logical_cpus"] = os.cpu_count()
    try:
        import numpy
        import scipy
        out["numpy_blas"] = numpy.show_config(mode="dicts")["Build Dependencies"]["blas"].get("openblas configuration")
        out["scipy_blas"] = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"].get("openblas configuration")
        from numpy._core._multiarray_umath import __cpu_features__ as f
        out["numpy_cpu_top"] = [k for k, v in f.items() if v][-4:]
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def _atomic_write(path: str, obj) -> None:
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def run_task(ep: dict, out_dir: str, chash: str) -> tuple[str, str, float]:
    """Run one episode in this process; return (status, key, seconds)."""
    os.chdir(ROOT)  # run_one uses no relative paths, but keep the cwd the pipeline assumes
    from scripts.episode import run_one
    from brace.eval.rollout import EpisodeSuspended
    key = episode_key(ep)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        m, h_sg, sp, name = resolve(ep["config"])
        rec = run_one(ep["family"], ep["seed"], m, h_sg, sp)
        if name is not None:
            rec["config"] = name
    except EpisodeSuspended as e:          # deadline reached; state saved, resumes on the next run
        print(f"suspended {key}: {e}", flush=True)
        return "suspended", key, time.time() - t0
    except Exception:  # noqa: BLE001
        _atomic_write(os.path.join(out_dir, "errors", episode_filename(ep)),
                      {"episode": ep, "error": traceback.format_exc(), "started_utc": started})
        return "error", key, time.time() - t0
    meta = {"code_hash": chash, "versions": _versions(), "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1), "pid": os.getpid(), "numerics": _numerics()}
    _atomic_write(os.path.join(out_dir, "episodes", episode_filename(ep)),
                  {"episode": ep, "record": rec, "meta": meta})
    err = os.path.join(out_dir, "errors", episode_filename(ep))
    if os.path.exists(err):
        os.remove(err)
    return "done", key, time.time() - t0


def is_done(ep: dict, out_dir: str) -> bool:
    p = os.path.join(out_dir, "episodes", episode_filename(ep))
    if not os.path.exists(p):
        return False
    try:
        with open(p) as f:
            d = json.load(f)
        return episode_key(d["episode"]) == episode_key(ep) and "record" in d
    except Exception:  # noqa: BLE001  (truncated file: rerun it)
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", help="episode list (JSONL: family, seed, config)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--shard", type=int, default=0, help="shard index k (0-based)")
    ap.add_argument("--nshards", type=int, default=1, help="number of shards n")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes (0 = all cores)")
    ap.add_argument("--blas-threads", type=int, default=0,
                    help="BLAS threads per process, set before numpy (0 = library default: logical cores)")
    ap.add_argument("--limit", type=int, default=None, help="run at most this many pending episodes")
    ap.add_argument("--checkpoint-dir", default=None,
                    help="resumable episodes: save episode state here (and resume from it)")
    ap.add_argument("--deadline-hours", type=float, default=None,
                    help="with --checkpoint-dir: stop running episodes after this many hours, saving their state")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="periodic checkpoint, in steps (0 = only at the deadline; a 64-drone state is several GB)")
    ap.add_argument("--dry-run", action="store_true", help="list this shard's pending episodes and exit")
    a = ap.parse_args(argv)
    if not 0 <= a.shard < a.nshards:
        ap.error("need 0 <= shard < nshards")
    workers = a.workers or os.cpu_count() or 1
    if a.checkpoint_dir:                       # read by scripts/episode.checkpoint_for in each worker
        os.environ["BRACE_CKPT_DIR"] = os.path.abspath(a.checkpoint_dir)
        os.environ["BRACE_CKPT_EVERY"] = str(a.checkpoint_every if a.checkpoint_every > 0 else 10 ** 9)
        if a.deadline_hours:
            os.environ["BRACE_DEADLINE"] = str(time.time() + 3600 * a.deadline_hours)

    eps = split(read_episodes(a.episodes), a.nshards)[a.shard]
    os.makedirs(os.path.join(a.out, "episodes"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "errors"), exist_ok=True)
    out_dir = os.path.abspath(a.out)
    todo = [ep for ep in eps if not is_done(ep, out_dir)]
    n_done = len(eps) - len(todo)
    if a.limit is not None:
        todo = todo[:a.limit]
    print(f"shard {a.shard}/{a.nshards}: {len(eps)} episodes, {n_done} already done, "
          f"{len(todo)} to run on {workers} worker(s), BLAS threads "
          f"{os.environ.get('OPENBLAS_NUM_THREADS') or 'default'}",
          flush=True)
    if a.dry_run:
        for ep in todo:
            print(" ", episode_key(ep))
        return 0
    if not todo:
        return 0
    chash = code_hash()
    print(f"code hash {chash[:16]}  {json.dumps(_versions())}", flush=True)
    print(f"numerics {json.dumps(_numerics())}", flush=True)

    t0, n_ok, n_err, n_sus = time.time(), 0, 0, 0

    def report(status, key, secs):
        nonlocal n_ok, n_err, n_sus
        n_ok += status == "done"
        n_err += status == "error"
        n_sus += status == "suspended"
        done = n_ok + n_err + n_sus
        el = time.time() - t0
        eta = el / done * (len(todo) - done)
        print(f"[{done}/{len(todo)}] {status:5s} {key}  {secs:.0f}s  elapsed {el / 60:.1f} min  "
              f"eta {eta / 60:.1f} min", flush=True)

    if workers == 1:
        for ep in todo:
            report(*run_task(ep, out_dir, chash))
    else:
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
                futs = [ex.submit(run_task, ep, out_dir, chash) for ep in todo]
                for fu in as_completed(futs):
                    report(*fu.result())
        except BrokenProcessPool:
            print("a worker process died (out of memory?); finished episodes are saved. "
                  "Rerun the same command (perhaps with fewer --workers) to resume.", flush=True)
            return 3
    print(f"shard {a.shard}/{a.nshards}: {n_ok} done, {n_err} errors, {n_sus} suspended (rerun to resume), "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return 1 if n_err else (4 if n_sus else 0)


if __name__ == "__main__":
    sys.exit(main())
