"""Reproducibility check: run_batch.py results vs stored reference records.

    python scripts/check_batch.py RESULT_DIR REFERENCE.jsonl [--rtol 1e-9]

Every result under RESULT_DIR/**/episodes/*.json is matched to the reference record with the
same (family, seed, config, m, h_sg) and must equal it exactly in every field except the
timing fields (wall_s, ms_per_drone_step). Floats are compared with == by default; with --rtol,
floats may differ by that relative tolerance (other numpy/BLAS builds change the last bits of a
few floats such as grad_h_max and min_clear_obs, never the outcomes). Fields the reference does not
have (added to the record later, e.g. first_reach) are not compared.
Exit status 0 only if every result has a reference and all match.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.batch_common import TIMING_FIELDS, canon, deterministic_view  # noqa: E402


def rkey(r):
    return (r["family"], int(r["seed"]), r.get("config"), r["m"], r["h_sg"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("reference")
    ap.add_argument("--rtol", type=float, default=0.0, help="relative tolerance for floats (default: exact)")
    a = ap.parse_args(argv)
    ref = {}
    for line in open(a.reference):
        if line.strip():
            r = json.loads(line)
            ref[rkey(r)] = r
    files = sorted(glob.glob(os.path.join(a.results, "**", "episodes", "*.json"), recursive=True))
    if not files:
        print("no results found")
        return 1
    ok = True
    for p in files:
        pl = json.load(open(p))
        rec = pl["record"]
        k = rkey(rec)
        if k not in ref:
            print(f"NO REFERENCE  {k}")
            ok = False
            continue
        new, old = deterministic_view(rec), deterministic_view(ref[k])
        def same(x, y):
            if canon(x) == canon(y):
                return True
            if a.rtol and isinstance(x, float) and isinstance(y, float):
                return abs(x - y) <= a.rtol * max(1.0, abs(x), abs(y))
            return False
        diff = sorted(f for f in old if not same(new.get(f, "<absent>"), old[f]))   # fields the reference has
        if diff:
            ok = False
            print(f"MISMATCH      {k}")
            for f in diff:
                print(f"    {f}: new {new.get(f, '<absent>')!r}  stored {old.get(f, '<absent>')!r}")
        else:
            t = {f: (rec.get(f), ref[k].get(f)) for f in TIMING_FIELDS}
            print(f"MATCH         {k}  ({len(new)} fields; timing new/stored {t})")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
