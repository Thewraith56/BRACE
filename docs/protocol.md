# BRACE evaluation protocol

The method's configuration (FROZEN, `scripts/frozen.py`) was fixed on development seeds before any
test episode was run. The test set was then run once. Every evaluation after it changes exactly one
stated thing (`scripts/variants.py`) or uses new scene sets, and never feeds back into the method.

## Simulator

`brace/env/linear_drone.py` reproduces GCBF+'s released LinearDrone code. `tests/test_against_gcbfplus.py`
checks it function by function and over full 256-step rollouts.

- Dynamics: p_dot = v, v_dot = diag(-1.1, -1.1, -6) v + 10 a, |a_k| <= 1, |v_k| <= 0.5 (clipped);
  explicit Euler, dt = 0.03 s. This follows GCBF+'s code, which differs from equation 49 of its paper.
- Drone radius r = 0.05 m. LiDAR: 16 x 32 rays plus straight up and down, range 0.5 m.

## Scene families

| Family | Content | Drones | Steps |
|---|---|---|---|
| F1 | Open space, 8 spheres of radius U[0.075, 0.15] m in a 2 m cube (GCBF+'s distribution, our seeds) | 8 | 256 |
| F2 | Thin poles and bars, radius U[0.01, 0.03] m, through the start-goal segment | 1 | 256 |
| F3 | Cup and U-shaped traps of 0.05 m slabs in front of the goal | 1 | 512 |
| F4 | A wall with one or two 0.5 m doorways; two head-on swapping pairs | 4 | 541 |
| G | GCBF+'s own 32 LinearDrone test scenes (PRNGKey(1234)) | 8 | 256 |
| G2, Gsmall, Gdense, Gscale16/32/64 | New scenes from GCBF+'s own generator (`data/gcbf_sets/MANIFEST.json`) | 8-64 | 256-512 |

The generator parameters are in `brace/env/families.py`, and `tests/test_families.py` pins them. F4's
541 steps are 1.25 x the worst-case time of a drone that searches the wall with no knowledge of the
doorway (432 steps, `scripts/f4_worst_case_time.py`). The Gscale sets keep one drone per m^3 by
scaling the arena (L = 2.52, 3.17, 4.00 m). Gsmall uses 32 obstacles of radius 0.01-0.04 m.

## Seeds

- Development and tuning: F1-F4 seeds 90000-90999; gate: seeds 90000-90019.
- Test: F1-F4 seeds 1000-1099 (F1: 100 episodes x 8 drones; F4: 100 x 4) and G episodes 0-31.
- GCBF+-style sets: episode index e with key jr.split(PRNGKey(k), 1000)[e], k = 5101 (G2),
  5102 (Gsmall), 5103 (Gdense), 5116 / 5132 / 5164 (Gscale16 / 32 / 64).
- Every method and variant runs on exactly the same episodes.

## Metrics (per drone)

- Collided: centre distance < 2r to another drone, or inside an obstacle inflated by r, at any step.
  Drones keep flying after a collision (GCBF+ convention).
- Reached: ever within 2r of the goal. Timed out: never reached and never collided.
- Time to goal: first step within 2r (x 0.03 s for seconds).
- E-event: a committed braking-path point found inside an obstacle inflated by r, checked against
  ground truth after the episode. It is a false-safe certificate.
- Pair-gap step: a step where the reciprocal split of a pairwise constraint did not hold (for
  example, one drone braked as a fallback), so the pairwise safety argument does not cover it.
- Also logged: minimum clearances, braking and QP-infeasible steps, max |grad h| / L_h, and
  controller time per drone-step.

## Statistics

- Collision rates: one-sided 95% Clopper-Pearson upper bounds.
- Collision, reach and timeout counts between two runs: Fisher's exact test.
- Time to goal: paired Wilcoxon signed-rank test, on drones both runs got home safely.
- Trends: Spearman rank correlation.

## Fixed decisions

- Label margin m = 0.025 (smallest of {0.025, 0.05, 0.075, 0.1} with zero collisions and E-events on
  development F1 + F2) and h_sg = 0.1 (best of {0, 0.05, 0.1} on development F3).
- Lipschitz margin L_h = 35, raised only if a violation (|grad h| > L_h) is ever observed. None was.
- The sub-goal layer's settings were tuned on development and tuning seeds only, then frozen.

## Runs after the freeze

| Run | Episodes | Purpose |
|---|---|---|
| gate | F1-F4 seeds 90000-90019 | Pass condition before the test set |
| test | F1-F4 seeds 1000-1099, G 0-31 | Pre-registered test, run once |
| gcbf_sets, gscale64 | G2, Gsmall, Gdense, Gscale16/32/64 | Comparison with GCBF+ on its own generator |
| ablations | Test seeds, 5 variants | beta = 0, no sharing, no own-centre label, no commitment, no sub-goals |
| robustness | F1-F3 + G test seeds, 6 variants | Map every 2nd / 4th scan; range noise 0.005 / 0.01 / 0.02 m; both |
| beta0_noise | Same as robustness, 2 variants | beta = 0 under noise |

All runs used one BLAS thread per process. Each record carries the hash of the code that produced
it. OpenBLAS thread counts change only the last bits of a few floats; outcomes are unaffected.

## Known limitations (found during evaluation)

- Sensing assumption: every obstacle must be hit by at least one LiDAR ray. Obstacles smaller than
  the ray spacing (Gsmall) caused the method's only collisions and E-events
  (`results/gsmall_diagnosis/`).
- F4 doorway search reaches 77% of goals on the test set.
- Compute: about 230-390 ms per drone-step in Python on one CPU core, not real-time; most of it is
  the sub-goal planner's dense map factorisation (`scripts/profile_controller.py`).
