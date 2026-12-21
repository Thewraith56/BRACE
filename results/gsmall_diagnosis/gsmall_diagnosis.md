# Gsmall collisions: diagnosis (2026-12-10)

Gsmall: 8 drones, 32 spheres of radius 0.01-0.04 m (GCBF+ generator, `data/gcbf_sets/`). The
FROZEN evaluation run had 2 obstacle collisions and 25 E-events in seeds 31, 55 and 61 of 64.
Rerun separately with logging only (`scripts/diagnose_gsmall.py`, BLAS 1 thread, raw data
`gsmall_diagnosis.json`): **the same outcomes as the evaluation run** (seed 31: 1 collision, 12 E-events;
55: 1 and 12; 61: 0 and 1).

| Seed | Drone | Obstacle (radius) | First E-event step | First contact step | Deepest penetration | Scans that hit this obstacle before the first E-event (own / all drones) | Free labels placed inside its C-space ball before (own / all drones) |
|---|---|---|---|---|---|---|---|
| 31 | 5 | #4 (1.27 cm) | 52 | 54 | 0.8 cm | 3 / 4 | 4 / 11 |
| 55 | 0 | #4 (1.18 cm) | 88 | 90 | 4.5 cm | 2 / 5 | 8 / 29 |
| 61 | 5 | #8 (1.23 cm) | 72 | none (0.06 cm clearance) | - | 1 / 3 | 10 / 26 |

**Cause: false free labels next to obstacles thinner than the ray spacing.** In each case the
obstacle is a sphere of about 1.2 cm radius. It had been seen: 3-5 scans had a ray hit it, and
those scans put obstacle labels there. But more scans placed **free labels inside its C-space
ball** (the sphere grown by the drone radius r = 5 cm): 11, 29 and 26 such labels. They come from
rays that passed within 5 cm of the sphere without hitting it. A free label at a point says "the
drone's centre can be here", i.e. a ball of radius r around it is free, but a ray only shows that
the line itself is free. The free-point filter removes free points near hits of the same scan
only, so scans whose rays all missed the sphere are not filtered. With more free than obstacle
evidence, the map called the region free (h > 0), the filter certified braking paths through
it, and the audit shows the committed path entering the obstacle 2 steps before contact.
Over each whole episode, 375-572 free labels landed inside some obstacle's C-space ball.

The map's Lipschitz assumption was not the issue (max |grad h| / L_h 0.64). The labels were wrong.

**What this means.** FROZEN's safety argument assumes the labels are right: free labels only
in free C-space. That holds when obstacles are larger than the gap between neighbouring rays
(about 0.1 m at 0.5 m range), which is true for F1, G and the other GCBF+ sets (radii 7.5-15 cm).
Spheres of 1-4 cm break it. F2's poles (1-3 cm) break it too, in principle; they had no collision
in 140 test and gate episodes, probably because a pole is long and is hit by many rays along its
length, while a small sphere is hit by few.

Not changed (FROZEN stays frozen). Possible fixes, for a decision:
- free labels only up to a range where the ray spacing is below the smallest obstacle diameter
  to be guaranteed (for 1 cm spheres: about 0.1 m, which would make the map nearly blind);
- filter free labels against hits from all recent scans (own and shared), not only the same scan;
- treat obstacle labels as stronger evidence than free labels (asymmetric noise), so a few hits
  outweigh many near-misses;
- state the minimum obstacle size as an assumption of the guarantee and report Gsmall (and F2)
  as outside it.
