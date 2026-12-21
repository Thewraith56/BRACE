# GCBF+ (pretrained) on the comparison sets

Model: `pretrained/LinearDrone/gcbf+` (GCBF+ code, CPU, pinned environment). Scenes: `data/gcbf_sets/`
(see `MANIFEST.json`) and the original `data/scenes_gcbf_n8_o8_L2_seed1234.npz`. Script:
`baselines/gcbfplus/gcbf_sets.py`. GCBF+ conventions: agents keep flying after a collision; a drone counts as
collided if it ever comes within 2r of another drone or within r of an obstacle surface, finished if it
ever comes within 2r of its goal. Success = finished and never collided; timed out = neither.
Time to goal = first step within 2r of the goal, averaged over finished drones (and over drones that
finished without colliding).

| Set | Scenes | Episodes | Drones | Collided (agent / obs) | Episodes w/ collision | Timed out | Success | Mean time to goal, steps (all / safe) |
|---|---|---|---|---|---|---|---|---|
| G | original GCBF+ test scenes (seed 1234), 8 drones, 8 obstacles, L = 2 | 32 | 256 | 3 (0 / 3) | 3 | 1 | 0.9844 (252/256) | 110.5 / 109.8 |
| G2 | 8 drones, 8 obstacles, L = 2 | 128 | 1024 | 2 (0 / 2) | 2 | 0 | 0.9980 (1022/1024) | 103.7 / 103.7 |
| Gsmall | 8 drones, 32 obstacles r 0.01-0.04 m, L = 2 | 64 | 512 | 13 (0 / 13) | 11 | 0 | 0.9746 (499/512) | 104.4 / 103.9 |
| Gdense | 32 drones, 8 obstacles, L = 2 | 32 | 1024 | 6 (0 / 6) | 5 | 9 | 0.9854 (1009/1024) | 118.8 / 118.5 |
| Gscale16 | 16 drones, 16 obstacles, L = 2.52, 323 steps | 20 | 320 | 4 (0 / 4) | 3 | 0 | 0.9875 (316/320) | 127.6 / 126.9 |
| Gscale32 | 32 drones, 32 obstacles, L = 3.17, 406 steps | 20 | 640 | 15 (2 / 13) | 9 | 1 | 0.9750 (624/640) | 160.3 / 159.3 |
| Gscale64 | 64 drones, 64 obstacles, L = 4.00, 512 steps | 20 | 1280 | 39 (8 / 31) | 19 | 31 | 0.9453 (1210/1280) | 194.0 / 192.3 |

A drone can collide with both a drone and an obstacle, so agent + obs can exceed the collided count.
Time to goal in seconds = steps x 0.03.

Checks: on G the run reproduces the stored GCBF+ flags in the original npz drone for drone and the
stored reference numbers (3 collided, 1 timeout of 256). Every run re-creates each scene from
its PRNG key and asserts it equals the exported npz.

Per-drone records (collided_agent, collided_obs, first_collision, finished, first_reach, timed_out,
min clearances) are in `results/gcbfplus/<set>.json` under `episodes_detail`. Re-run with
`bash baselines/gcbfplus/run_all.sh` (skips sets that have results), then `python baselines/gcbfplus/summarize.py`.
