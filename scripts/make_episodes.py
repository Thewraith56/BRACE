"""Build an episode list (and optionally its shard files) from FAMILIES:SEEDS:CONFIG specs.

    python scripts/make_episodes.py --spec F1,F2,F3,F4:1000-1099:FROZEN --spec G:0-31:FROZEN \
        --out episodes.jsonl [--nshards 5]

--spec (repeatable): families comma-separated; seeds "a-b" (inclusive) or "a,b,c"; config a
reference as in scripts/batch_common.py (e.g. FROZEN, FROZEN-beta0). Specs and --episodes lists
are concatenated and de-duplicated. With --nshards N the cost-balanced split that run_batch.py
computes is also written as <out>_shard_K_of_N.jsonl, with an estimated run time per shard.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.batch_common import episode_cost, read_episodes, resolve, split, write_episodes  # noqa: E402


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def from_spec(spec: str) -> list[dict]:
    fams, seeds, cfg = spec.split(":", 2)
    resolve(cfg)                                   # fail early on an unknown configuration
    return [{"family": f, "seed": s, "config": cfg} for f in fams.split(",") for s in parse_seeds(seeds)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", action="append", default=[], help="FAMILIES:SEEDS:CONFIG (repeatable)")
    ap.add_argument("--episodes", action="append", default=[], help="existing episode list(s) to include")
    ap.add_argument("--out", required=True, help="output episode list (JSONL)")
    ap.add_argument("--nshards", type=int, default=0, help="also write this many shard files")
    ap.add_argument("--workers", type=int, default=4, help="workers per shard, for the time estimate")
    a = ap.parse_args(argv)
    eps, seen = [], set()
    for spec in a.spec:
        eps += from_spec(spec)
    for path in a.episodes:
        eps += read_episodes(path)
    uniq = []
    for ep in eps:
        k = (ep["family"], int(ep["seed"]), str(ep["config"]))
        if k not in seen:
            seen.add(k)
            uniq.append(ep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_episodes(a.out, uniq)
    print(f"{len(uniq)} episodes -> {a.out}")
    if a.nshards:
        stem = os.path.splitext(a.out)[0]
        for k, sh in enumerate(split(uniq, a.nshards)):
            p = f"{stem}_shard_{k}_of_{a.nshards}.jsonl"
            write_episodes(p, sh)
            hours = sum(episode_cost(e) for e in sh) / a.workers / 3600
            print(f"  shard {k}: {len(sh)} episodes, about {hours:.1f} h on {a.workers} workers -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
