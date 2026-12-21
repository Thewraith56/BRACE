"""Shared pieces of the batch runner (run_batch.py, merge_batch.py, check_batch.py, make_episodes.py).

Episode list: a JSONL file, one episode per line,
    {"family": "F2", "seed": 1000, "config": "FROZEN"}

Config references (resolved by `resolve`):
  * a bare name (e.g. "FROZEN", "FROZEN-beta0"): CONFIGS[name] in scripts/frozen.py, or else in
    scripts/variants.py, with that module's M (label margin) and HSG (sub-goal threshold).
    The episode runs as `scripts.episode.run_one(family, seed, M, HSG, CONFIGS[name])` and the
    record gets "config" = name.
  * "<module>:<name>": CONFIGS[name] of scripts/<module>.py, which must define CONFIGS, M and HSG.
  * "pipeline:m=<m>,h_sg=<h>": `run_one(family, seed, m, h)` with no sub-goal overrides.
  * a dict {"m": .., "h_sg": .., "sp": {..}, "name": ..}: an explicit configuration; the record
    gets "config" = name.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Timing fields depend on the machine; everything else in a record is deterministic.
TIMING_FIELDS = ("wall_s", "ms_per_drone_step")

# Episode cost in seconds, for balancing shards and estimating run time: median wall time per
# episode in the FROZEN test run (one CPU core per episode, BLAS_THREADS = 1; F4 at 541 steps). Families not listed: COST_PER_DRONE_STEP x drones x steps when the episode
# carries them ("agents", "max_step"), else 400.
COST = {"F1": 681, "F2": 83, "F3": 178, "F4": 840, "G": 687}
COST_PER_DRONE_STEP = 687 / (8 * 256)


def episode_cost(ep: dict) -> float:
    if ep["family"] in COST:
        return COST[ep["family"]]
    if "agents" in ep and "max_step" in ep:
        return COST_PER_DRONE_STEP * ep["agents"] * ep["max_step"]
    return 400.0


def config_ref(cfg) -> str:
    """Canonical string form of a config reference (dicts as sorted JSON)."""
    return cfg if isinstance(cfg, str) else json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def episode_key(ep: dict) -> str:
    return f'{ep["family"]}|{int(ep["seed"])}|{config_ref(ep["config"])}'


def episode_filename(ep: dict) -> str:
    ref = config_ref(ep["config"])
    slug = re.sub(r"[^A-Za-z0-9.=_-]+", "-", ref)[:60]
    h = hashlib.sha1(ref.encode()).hexdigest()[:8]
    return f'{ep["family"]}_{int(ep["seed"])}_{slug}_{h}.json'


def resolve(cfg):
    """Config reference -> (m, h_sg, sp_kwargs or None, record config name or None)."""
    if isinstance(cfg, dict):
        return float(cfg["m"]), float(cfg["h_sg"]), cfg.get("sp"), cfg.get("name", config_ref(cfg))
    mod, sep, name = cfg.partition(":")
    if not sep:                                  # bare name: frozen.py, else variants.py
        mod, name = "frozen", cfg
        if name not in importlib.import_module("scripts.frozen").CONFIGS:
            mod = "variants"
    if mod == "pipeline":
        kv = dict(p.split("=") for p in name.split(","))
        return float(kv["m"]), float(kv["h_sg"]), None, None
    m = importlib.import_module(f"scripts.{mod}")
    if name not in m.CONFIGS:
        raise KeyError(f"{name!r} not in scripts/{mod}.py CONFIGS ({list(m.CONFIGS)})")
    return m.M, m.HSG, m.CONFIGS[name], name


def read_episodes(path: str) -> list[dict]:
    eps, seen = [], set()
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ep = json.loads(line)
            for k in ("family", "seed", "config"):
                if k not in ep:
                    raise ValueError(f"{path}:{i}: missing {k!r}")
            ep["seed"] = int(ep["seed"])
            if episode_key(ep) in seen:
                continue
            seen.add(episode_key(ep))
            eps.append(ep)
    return eps


def write_episodes(path: str, eps: list[dict]) -> None:
    with open(path, "w") as f:
        for ep in eps:
            f.write(json.dumps({"family": ep["family"], "seed": int(ep["seed"]), "config": ep["config"]}) + "\n")


def split(eps: list[dict], n: int) -> list[list[dict]]:
    """Deterministic, cost-balanced split into n shards (longest first, to the lightest shard).

    Depends only on the episode list (order-independent), so every machine computes the same split.
    """
    order = sorted(eps, key=lambda e: (-episode_cost(e), episode_key(e)))
    shards, load = [[] for _ in range(n)], [0] * n
    for ep in order:
        k = min(range(n), key=lambda i: (load[i], i))
        shards[k].append(ep)
        load[k] += episode_cost(ep)
    return shards


def code_hash(root: str = ROOT) -> str:
    """sha256 over brace/**/*.py and scripts/*.py (path + bytes), to tag results with the code they ran."""
    h = hashlib.sha256()
    files = []
    for sub in ("brace", "scripts"):
        for dp, dn, fn in os.walk(os.path.join(root, sub)):
            dn[:] = sorted(d for d in dn if d != "__pycache__")
            files += [os.path.join(dp, x) for x in fn if x.endswith(".py")]
    for p in sorted(files, key=lambda p: os.path.relpath(p, root).replace("\\", "/")):
        rel = os.path.relpath(p, root).replace("\\", "/")
        h.update(rel.encode() + b"\0")
        with open(p, "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def deterministic_view(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in TIMING_FIELDS}


def canon(v) -> str:
    """Exact, NaN-safe comparison form (json floats are repr round-trip exact; NaN == NaN here)."""
    return json.dumps(v, sort_keys=True)


def same_record(a: dict, b: dict) -> bool:
    return canon(deterministic_view(a)) == canon(deterministic_view(b))
