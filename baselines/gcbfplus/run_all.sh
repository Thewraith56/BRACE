#!/bin/bash
# Run pretrained GCBF+ on every comparison set, one at a time (resumable: skips sets with results).
# Needs the pinned GCBF+ environment (requirements-gcbfplus.txt) activated and GCBFPLUS_DIR set
# to a clone of https://github.com/MIT-REALM/gcbfplus. Run from the repository root.
set -e
: "${GCBFPLUS_DIR:?set GCBFPLUS_DIR to your gcbfplus clone}"
mkdir -p results/gcbfplus/logs
for s in G G2 Gsmall Gdense Gscale16 Gscale32 Gscale64; do
  [ -f results/gcbfplus/$s.json ] && continue
  python baselines/gcbfplus/gcbf_sets.py run --set $s 2>&1 | grep -v Warn > results/gcbfplus/logs/$s.log
  tail -1 results/gcbfplus/logs/$s.log
done
