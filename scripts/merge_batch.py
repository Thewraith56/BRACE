"""Merge per-episode results from run_batch.py (any number of shard output folders).

    python scripts/merge_batch.py EPISODES.jsonl RESULT_DIR [RESULT_DIR ...] --out MERGED_DIR

Finds every */episodes/*.json under the given folders (nested folders are fine),
de-duplicates by (family, seed, config), and writes to MERGED_DIR:

  runs.jsonl      one record per episode, in the same format as the pipeline's runs.jsonl files
                  (e.g. results/test/runs.jsonl), sorted by config, family, seed
  summary.json    `totals` (scripts/episode.totals)
                  per config and family, pooled per config, and `clean` (zero collisions and
                  E-events) for each
  missing.jsonl   episodes in the list with no result (an episode list: rerun it with run_batch.py)
  report.md       counts, missing, extra and conflicting duplicates, code hashes, versions

Duplicates must agree on every field except timing (wall_s, ms_per_drone_step); a disagreement
is reported as a conflict (both copies listed) and the merge exits with status 2.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.batch_common import (config_ref, episode_key, read_episodes, same_record,  # noqa: E402
                                  write_episodes)


def collect(dirs):
    found = defaultdict(list)  # key -> [(path, payload)]
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "**", "episodes", "*.json"), recursive=True)):
            try:
                with open(p) as f:
                    payload = json.load(f)
                found[episode_key(payload["episode"])].append((p, payload))
            except Exception as e:  # noqa: BLE001
                print(f"skipping unreadable {p}: {e}", file=sys.stderr)
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", help="the full episode list (JSONL)")
    ap.add_argument("dirs", nargs="+", help="shard output folders")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from scripts.episode import clean, totals  # the pipeline's own summaries

    eps = read_episodes(a.episodes)
    wanted = {episode_key(e): e for e in eps}
    found = collect(a.dirs)
    os.makedirs(a.out, exist_ok=True)

    conflicts, chosen = [], {}
    for key, copies in found.items():
        for p, pl in copies[1:]:
            if not same_record(pl["record"], copies[0][1]["record"]):
                conflicts.append((key, [c[0] for c in copies]))
                break
        chosen[key] = copies[0][1]

    missing = [e for k, e in wanted.items() if k not in chosen]
    extra = sorted(k for k in chosen if k not in wanted)
    dups = {k: len(v) for k, v in found.items() if len(v) > 1}

    groups = defaultdict(lambda: defaultdict(list))  # config ref -> family -> records
    for k, e in wanted.items():
        if k in chosen:
            groups[config_ref(e["config"])][e["family"]].append(chosen[k]["record"])
    with open(os.path.join(a.out, "runs.jsonl"), "w") as f:
        for cref in sorted(groups):
            for fam in sorted(groups[cref]):
                for rec in sorted(groups[cref][fam], key=lambda r: r["seed"]):
                    f.write(json.dumps(rec) + "\n")

    summary = {}
    for cref in sorted(groups):
        per = {fam: totals(recs) for fam, recs in sorted(groups[cref].items())}
        for t in per.values():
            t["clean"] = clean(t)
        pooled = totals([r for recs in groups[cref].values() for r in recs])
        pooled["clean"] = clean(pooled)
        summary[cref] = {"families": per, "pooled": pooled}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    write_episodes(os.path.join(a.out, "missing.jsonl"), missing)

    hashes = defaultdict(int)
    versions = defaultdict(int)
    for k in chosen:
        if k in wanted:
            hashes[chosen[k]["meta"].get("code_hash", "?")] += 1
            nm = chosen[k]["meta"].get("numerics", {})
            env = dict(chosen[k]["meta"].get("versions", {}),
                       blas_threads=nm.get("OPENBLAS_NUM_THREADS") or f'default ({nm.get("logical_cpus")})',
                       numpy_blas=nm.get("numpy_blas"), scipy_blas=nm.get("scipy_blas"))
            versions[json.dumps(env, sort_keys=True)] += 1
    lines = ["# Merge report", "",
             f"- episode list: `{a.episodes}` ({len(eps)} episodes)",
             f"- result files found: {sum(len(v) for v in found.values())} ({len(found)} distinct episodes)",
             f"- merged: {len(wanted) - len(missing)} / {len(eps)}",
             f"- missing: {len(missing)} (`missing.jsonl`)",
             f"- extra (not in the list, ignored): {len(extra)}",
             f"- duplicates: {len(dups)} episodes, conflicting: {len(conflicts)}", ""]
    if missing:
        lines += ["## Missing", ""] + [f"- {episode_key(e)}" for e in missing[:200]] + [""]
    if conflicts:
        lines += ["## Conflicting duplicates (deterministic fields differ)", ""]
        lines += [f"- {k}: " + ", ".join(f"`{p}`" for p in ps) for k, ps in conflicts] + [""]
    lines += ["## Code hashes (brace + scripts)", ""] + [f"- `{h}`: {n} episodes" for h, n in hashes.items()]
    if len(hashes) > 1:
        lines += ["", "**Warning: results come from more than one code version.**"]
    lines += ["", "## Environments (versions, BLAS threads and kernels: these decide the last bits)", ""]
    lines += [f"- {n} episodes: `{v}`" for v, n in versions.items()]
    if len(versions) > 1:
        lines += ["", "**Warning: results come from more than one numerical environment; floats may differ in "
                  "the last bits between them.**"]
    lines += ["", "## Summary (collisions / E-events / reached / timed out)", ""]
    for cref, s in summary.items():
        for fam, t in list(s["families"].items()) + [("pooled", s["pooled"])]:
            lines.append(f"- `{cref}` {fam}: {t['episodes']} episodes, {t['drones']} drones, collided "
                         f"{t['collided_agent']} agent / {t['collided_obs']} obstacle, E-events {t['e_events']} "
                         f"(pair {t['pair_e_events']}), reached {t['reached_safely']}, timed out {t['timed_out']}, "
                         f"clean {t['clean']}")
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))
    return 2 if conflicts else 0


if __name__ == "__main__":
    sys.exit(main())
