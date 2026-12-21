"""Helpers for the notebooks in notebooks/: plan, run, merge and check one reported run on this machine.

Each reported run has its episode list in results/<run>/episodes.jsonl and its stored records in
results/<run>/runs.jsonl. A rerun writes to runs/<run>/ (ignored by git):

    runs/<run>/batch/episodes/*.json    one result per finished episode (scripts/run_batch.py)
    runs/<run>/merged/                  runs.jsonl, summary.json, report.md (scripts/merge_batch.py)

Rerunning the same cell resumes: finished episodes are skipped.
"""
from __future__ import annotations

import heapq
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.batch_common import config_ref, episode_cost, episode_key, read_episodes  # noqa: E402

RUNS = ("test", "gate", "gcbf_sets", "gscale64", "ablations", "robustness", "beta0_noise")


def _ram_gb() -> float | None:
    try:
        import psutil  # optional
        return psutil.virtual_memory().total / 2 ** 30
    except ImportError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        return None


def environment() -> None:
    """Print the Python, library and machine details that matter for reproducing the records."""
    import numpy
    import osqp
    import scipy
    ram = _ram_gb()
    print("repository  ", ROOT)
    print("python      ", sys.version.split()[0], "|", platform.platform())
    print("numpy       ", numpy.__version__, "| scipy", scipy.__version__, "| osqp", osqp.__version__)
    print("CPU cores   ", os.cpu_count(), "| RAM", f"{ram:.0f} GB" if ram else "unknown")
    print("stored runs used Python 3.13, numpy 2.4.1, scipy 1.18.0, osqp 1.1.3, one BLAS thread per worker")


def paths(run: str) -> dict:
    assert run in RUNS, f"unknown run {run!r}; choose from {RUNS}"
    out = os.path.join(ROOT, "runs", run)
    return {"episodes": os.path.join(ROOT, "results", run, "episodes.jsonl"),
            "reference": os.path.join(ROOT, "results", run, "runs.jsonl"),
            "stored_summary": os.path.join(ROOT, "results", run, "summary.json"),
            "out": out, "batch": os.path.join(out, "batch"), "merged": os.path.join(out, "merged"),
            "checkpoints": os.path.join(out, "checkpoints")}


def _stored_seconds(run: str) -> dict:
    """Episode key -> wall time of the stored run (one core per episode)."""
    sec = {}
    with open(paths(run)["reference"]) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                k = f'{r["family"]}|{int(r["seed"])}|{config_ref(r.get("config", "FROZEN"))}'
                sec[k] = float(r.get("wall_s") or 0.0)
    return sec


def _done(run: str) -> set:
    d = os.path.join(paths(run)["batch"], "episodes")
    if not os.path.isdir(d):
        return set()
    keys = set()
    for name in os.listdir(d):
        if name.endswith(".json"):
            try:
                with open(os.path.join(d, name)) as f:
                    keys.add(episode_key(json.load(f)["episode"]))
            except (ValueError, KeyError, OSError):
                pass
    return keys


def _episode_list(run: str, families=None) -> str:
    """The run's episode list, or a copy restricted to some scene families (for a short trial)."""
    p = paths(run)
    if not families:
        return p["episodes"]
    fams = {families} if isinstance(families, str) else set(families)
    eps = [e for e in read_episodes(p["episodes"]) if e["family"] in fams]
    assert eps, f"no episodes of {sorted(fams)} in {run}"
    os.makedirs(p["out"], exist_ok=True)
    sub = os.path.join(p["out"], "episodes_" + "_".join(sorted(fams)) + ".jsonl")
    with open(sub, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    return sub


def plan(run: str, workers: int = 0, limit: int | None = None, families=None) -> None:
    """How many episodes are left and roughly how long they take on `workers` cores.

    Times come from the stored run (one core per episode); a faster or slower CPU scales them."""
    workers = workers or os.cpu_count() or 1
    eps = read_episodes(_episode_list(run, families))
    sec = _stored_seconds(run)
    done = _done(run)
    todo = [e for e in eps if episode_key(e) not in done]
    if limit is not None:
        todo = todo[:limit]
    cost = sorted((sec.get(episode_key(e)) or episode_cost(e) for e in todo), reverse=True)
    load = [0.0] * workers                       # longest episode first, to the least loaded worker
    heapq.heapify(load)
    for c in cost:
        heapq.heappush(load, heapq.heappop(load) + c)
    wall = max(load) if cost else 0.0
    print(f"{run}: {len(eps)} episodes, {len(done)} already finished, {len(todo)} to run now")
    print(f"about {sum(cost) / 3600:.1f} core-hours; about {wall / 3600:.1f} h on {workers} workers "
          f"(longest single episode {max(cost, default=0) / 3600:.2f} h)")


def _rel(cmd: list) -> list:
    """Paths inside the repository relative to it (the scripts run from the repository root)."""
    out = []
    for c in cmd:
        try:
            if os.path.isabs(c) and os.path.commonpath([os.path.abspath(c), ROOT]) == ROOT:
                c = os.path.relpath(c, ROOT)
        except ValueError:          # another drive on Windows
            pass
        out.append(c)
    return out


def _stream(cmd: list) -> int:
    cmd = _rel(cmd)
    print("$ python", " ".join(cmd[1:]), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def run(run: str, workers: int = 0, limit: int | None = None, families=None, checkpoint: bool = False,
        deadline_hours: float | None = None, checkpoint_every: int = 0) -> int:
    """Run the pending episodes of `run` with scripts/run_batch.py (resumable, one BLAS thread per worker).

    families restricts the run to some scene families (e.g. "F2" for a short trial).
    checkpoint=True saves an unfinished episode's state when `deadline_hours` is reached (and every
    `checkpoint_every` steps if > 0), so a later call continues it. Exit code 0 = all done,
    1 = some episodes failed (see runs/<run>/batch/errors; call again to retry them),
    4 = some episodes stopped at the deadline (call again to continue)."""
    p = paths(run)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "run_batch.py"), _episode_list(run, families),
           "--out", p["batch"],
           "--workers", str(workers), "--blas-threads", "1"]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if checkpoint:
        cmd += ["--checkpoint-dir", p["checkpoints"]]
        if deadline_hours:
            cmd += ["--deadline-hours", str(deadline_hours)]
        if checkpoint_every:
            cmd += ["--checkpoint-every", str(checkpoint_every)]
    return _stream(cmd)


def merge(run: str) -> int:
    """Merge the finished episodes into runs/<run>/merged (runs.jsonl, summary.json, report.md)."""
    p = paths(run)
    return _stream([sys.executable, os.path.join(ROOT, "scripts", "merge_batch.py"), p["episodes"], p["batch"],
                    "--out", p["merged"]])


def check(run: str, rtol: float = 1e-9, quiet: bool = True) -> int:
    """Compare every finished episode with the stored record (all fields except timings).

    rtol allows last-bit float differences from other numpy/BLAS builds; outcomes must match exactly.
    Exit code 0 = PASS."""
    p = paths(run)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "check_batch.py"), p["batch"], p["reference"],
           "--rtol", str(rtol)]
    if not quiet:
        return _stream(cmd)
    if not os.path.isdir(os.path.join(p["batch"], "episodes")) or not any(
            n.endswith(".json") for n in os.listdir(os.path.join(p["batch"], "episodes"))):
        print("no finished episodes yet")
        return 0
    r = subprocess.run(_rel(cmd), cwd=ROOT, capture_output=True, text=True)
    lines = r.stdout.splitlines()
    n_match = sum(line.startswith("MATCH") for line in lines)
    for line in lines:
        if not line.startswith(("MATCH", "PASS", "FAIL")):
            print(line)
    print(f"{n_match} episodes match the stored records:", "PASS" if r.returncode == 0 else "FAIL")
    return r.returncode


FIELDS = ("episodes", "drones", "collided_agent", "collided_obs", "e_events", "reached_safely", "timed_out",
          "mean_time_to_goal_steps")


def compare(run: str) -> None:
    """Print the rerun's summary next to the stored one, per configuration and scene family."""
    p = paths(run)
    if not os.path.exists(os.path.join(p["merged"], "summary.json")):
        print("nothing merged yet: run merge() first")
        return
    new = json.load(open(os.path.join(p["merged"], "summary.json")))
    old = json.load(open(p["stored_summary"]))
    head = f"{'config':16s} {'family':9s} " + " ".join(f"{f[:12]:>12s}" for f in FIELDS)
    print(head)
    for cfg in old:
        fams = list(old[cfg]["families"]) + ["pooled"]
        for fam in fams:
            o = old[cfg]["pooled"] if fam == "pooled" else old[cfg]["families"][fam]
            n = (new.get(cfg, {}).get("pooled") if fam == "pooled"
                 else new.get(cfg, {}).get("families", {}).get(fam))
            for tag, s in (("stored", o), ("rerun", n)):
                if s is None:
                    print(f"{cfg:16s} {fam:9s} {'(not run yet)':>12s}")
                    continue
                vals = []
                for f in FIELDS:
                    v = s.get(f)
                    vals.append(f"{v:12.1f}" if isinstance(v, float) else f"{str(v):>12s}")
                print(f"{cfg:16s} {fam + ' ' + tag[0]:9s} " + " ".join(vals))
    print("(s = stored record, r = this rerun; the rows agree once every episode of the family has run)")
