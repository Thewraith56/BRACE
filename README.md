# BRACE: Braking-Backup Certificates on a Shared Evidence Map for Training-Free Drone Swarm Navigation

BRACE steers swarms of acceleration-controlled drones to their goals without collisions and without
any training. Each drone keeps a Bayesian map of obstacles built from its LiDAR and shares map
evidence with nearby drones. A safety filter accepts an action only if braking right after it keeps
the whole braking path inside the map's safe set, with a margin of two standard deviations of map
uncertainty. A sub-goal planner on the same map keeps drones moving around obstacles and out of traps.

BRACE extends UNISON, our earlier method for 2D robots that can stop instantly, to drones that carry
momentum and have bounded thrust.

On GCBF+'s LinearDrone simulator and scene generator, BRACE had 2 collisions among 5056 drones, against
82 for the official pretrained GCBF+ on the same scenes (Fisher p = 3e-22). Both of its collisions were
with obstacles thinner than the LiDAR ray spacing. With 64 drones per scene it had 0 collisions and 0
timeouts, against 39 and 31 for GCBF+. The cost is compute: about 230-390 ms per drone-step in Python
on one CPU core, against 1.2-1.5 ms for GCBF+.

Author: Prajith Saravanan (IIT Madras). The paper draft is in `paper/`.

## Method

| Part | Files | What it does |
|---|---|---|
| Simulator | `brace/env/linear_drone.py`, `brace/env/lidar.py` | GCBF+'s LinearDrone dynamics and 514-ray LiDAR in NumPy, checked against GCBF+'s code |
| Belief map | `brace/map3d.py` | Bayesian linear regression on a 0.1 m lattice of Wendland kernels (support 0.3 m) in information form, with forgetting (tau = 1 s) and local window solves; safety value h = -(mu + beta sigma), beta = 2 |
| Labelling | `brace/labelling3d.py` | An obstacle label at each ray hit, free labels along each ray, no-hit trimming, filtering near hits, and a free label at the drone's own centre |
| Safety filter | `brace/backup.py`, `brace/filter.py` | Braking backup a = -2v whose exact discrete path is checked at 8 samples with a Lipschitz margin (L_h = 35), a commitment rule, and an OSQP QP that falls back to braking |
| Multi-drone | `brace/pairwise.py`, `brace/controller.py` | Map evidence shared within 1 m; pairwise braking-path constraints within 0.375 m, each drone enforcing half |
| Sub-goal layer | `brace/subgoal3d.py` | Candidate sub-goals on two shells, scored on the map, with cruise and recovery modes, revisit and coverage penalties, and a direction commitment when a drone stalls |
| Configuration | `scripts/frozen.py`, `scripts/variants.py` | FROZEN, the evaluated configuration, and the ablation and robustness variants |

## Repository layout

```
brace/                method and simulator
  env/                LinearDrone simulator, LiDAR, scene families F1-F4, scene I/O
  eval/rollout.py     episode runner, with resumable checkpoints for long episodes
notebooks/            CPU notebooks: quickstart and one per reported run
scripts/
  episode.py          run_one(): one evaluation episode -> result record
  frozen.py           the frozen configuration
  variants.py         ablation and robustness variants of FROZEN
  make_episodes.py    build episode lists from specs
  run_batch.py        run an episode list in parallel worker processes, resumable
  merge_batch.py      merge results into runs.jsonl, summary.json and report.md
  check_batch.py      compare results with the stored records
  notebook_helpers.py plan, run, check and merge a reported run (used by the notebooks)
  make_tables.py      rebuild all results tables from the stored records
  profile_controller.py   time per drone-step and where it goes
  diagnose_gsmall.py  logging rerun of the Gsmall failures
  f4_worst_case_time.py   worst-case doorway search time (sets F4's episode length)
  export_gcbf_scenes.py   export GCBF+'s own test scenes (needs GCBF+)
baselines/gcbfplus/   scene-set generation and the official pretrained GCBF+ runs (needs GCBF+)
data/                 GCBF+'s test scenes (set G) and the comparison sets drawn with its generator
results/              per-episode records, summaries and tables of every reported run
docs/protocol.md      evaluation protocol: scene families, seeds, metrics, statistics, runs
tests/                unit tests and the cross-check against GCBF+
paper/                paper draft (PDF and Overleaf source)
```

## Installation

Python 3.10 or newer:

```
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter                    # for the notebooks
python -m pytest tests -q
```

The full test suite takes about 3 minutes. `tests/test_against_gcbfplus.py` is skipped unless GCBF+
is installed (see below).

## Notebooks

Start with `notebooks/00_quickstart.ipynb` (about 10 minutes on 4 cores). It runs the tests and one
episode, then runs four test-set episodes and checks every field of their records against the stored
ones. Finally it rebuilds the results tables.

Notebooks 01 to 06 each rerun one reported run on all CPU cores and check it against the stored
records. Each first prints how many episodes are left and how long they will take on your machine.
Running a notebook again skips finished episodes, so you can stop and continue at any time, or set
`LIMIT` to run a few episodes first. Results go to `runs/<run>/`, which git ignores.

| Notebook | Run | Episodes | CPU time (one core per episode) |
|---|---|---|---|
| `01_test_set` | Pre-registered test set: F1-F4 and GCBF+'s scenes G | 432 | 53 core-hours |
| `02_gcbf_comparison_sets` | G2, Gsmall, Gdense, Gscale16, Gscale32 | 264 | 100 core-hours |
| `03_gscale64` | 64 drones per scene | 20 | 43 core-hours (2-2.5 h per episode) |
| `04_ablations` | Five single-change variants on the test seeds | 2160 | 228 core-hours |
| `05_robustness` | Six degraded-sensing settings | 1992 | 180 core-hours |
| `06_beta0_noise` | beta = 0 under sensor noise | 664 | 61 core-hours |

On 8 cores, the test set takes about 7 hours. A Gscale64 worker needs several GB of RAM, so lower
`WORKERS` in that notebook if memory runs out.

The stored records were made with Python 3.13, numpy 2.4.1, scipy 1.18.0 and osqp 1.1.3, one BLAS
thread per worker. Other versions can change the last bits of a few floats, never the outcomes; the
check allows a relative tolerance of 1e-9 for that.

## Command line

One episode:

```python
from scripts.batch_common import resolve
from scripts.episode import run_one
m, h_sg, sp, _ = resolve("FROZEN")
rec = run_one("F1", 1000, m, h_sg, sp)      # family, seed
print(rec["collided_agent"], rec["collided_obs"], rec["reached_safely"], rec["e_events"])
```

A reported run, for example the test set. The episode list of every run is in
`results/<run>/episodes.jsonl`:

```
python scripts/run_batch.py results/test/episodes.jsonl --out runs/test/batch --workers 0 --blas-threads 1
python scripts/check_batch.py runs/test/batch results/test/runs.jsonl --rtol 1e-9
python scripts/merge_batch.py results/test/episodes.jsonl runs/test/batch --out runs/test/merged
```

`--workers 0` uses all cores. Running `run_batch.py` again resumes. To split a run across machines,
give each machine `--shard K --nshards N` and merge all output folders at the end. For Gscale64,
`--checkpoint-dir DIR --deadline-hours H` saves the state of unfinished episodes at the time limit,
and the next run continues them with an identical result.

New episode lists:

```
python scripts/make_episodes.py --spec F1,F2,F3,F4:1000-1099:FROZEN --spec G:0-31:FROZEN \
    --out runs/test/episodes.jsonl
```

Tables from the stored records:

```
python scripts/make_tables.py        # -> results/tables/*.csv and results/tables/TABLES.md
```

## GCBF+ baseline

The comparison uses the official GCBF+ code ([MIT-REALM/gcbfplus](https://github.com/MIT-REALM/gcbfplus))
and its pretrained LinearDrone model, unchanged. GCBF+ needs an older JAX stack in its own environment:
Python 3.11, jax 0.4.23, flax 0.7.5 and tensorflow-probability 0.23 (`requirements-gcbfplus.txt`).
Current JAX breaks tensorflow-probability. With that environment active and `GCBFPLUS_DIR` pointing to a
clone of the repository:

```
python baselines/gcbfplus/gcbf_sets.py scenes          # regenerate data/gcbf_sets (already included)
bash baselines/gcbfplus/run_all.sh                     # pretrained GCBF+ on all sets -> results/gcbfplus/
python baselines/gcbfplus/summarize.py                 # -> results/gcbfplus/SUMMARY.md
```

## Results

| Run | Folder | Result |
|---|---|---|
| Test set (pre-registered, run once) | `results/test` | 1656 drones, 0 collisions, 0 safety-audit events; reached F1 800/800, F2 99/100, F3 100/100, F4 308/400, G 256/256 |
| GCBF+ comparison | `results/gcbf_sets`, `results/gscale64`, `results/gcbfplus` | 2 vs 82 collisions among 5056 drones; faster on six of seven sets, level on Gscale64 |
| Ablations | `results/ablations` | No collisions in any variant; without the sub-goal layer or the own-centre label, far fewer drones reach their goals |
| Degraded sensing | `results/robustness` | 7536 drones, 0 collisions, 0 safety-audit events |
| beta = 0 under noise | `results/beta0_noise` | No collisions either way; beta = 2 kept 3-4 times more clearance and cut timeouts from 10 to 1 |
| Gsmall diagnosis | `results/gsmall_diagnosis` | The only failures came from obstacles thinner than the LiDAR ray spacing |

Full tables are in `results/tables/TABLES.md`, and known limitations in `docs/protocol.md`.

The code hashes in `results/*/report.md` belong to the code as it was when each run was made, before it
was reorganised into this repository: the package was then called `a3d`, some modules had other names,
and development-only code was still present. The method's logic is unchanged. `tests/test_variants.py`
reruns a FROZEN episode and compares it with its stored record.
