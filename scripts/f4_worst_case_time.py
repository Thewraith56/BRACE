"""Worst-case F4 time for a drone that knows nothing about the gap (no simulation).

Path, at cruise speed v_max = 0.5 m/s (the layer's cruise command):
  1. approach: start (x = 0.3) to the wall's map standoff on the straight line to the goal
  2. sweep: along the wall from the hit point W, first the wrong way (straight away from the
     gap) to the arena's edge, then back to the gap centre G
  3. through: from G at the standoff, through the gap to the goal (x = 1.7)
Maximised over the F4 distributions (start / goal y, z in [0.4, 1.6]; gap centre in
[0.5, 1.5]^2; W farther than the gap half-width from G, else it is already in front of the
opening). The drone stops at x = 1 - t/2 - r - 0.1 (0.1 m map standoff; episodes
showed ~0.81). Acceleration and braking are ignored (about 0.1 s each).

    python scripts/f4_worst_case_time.py -> results/f4_worst_case_time.json
"""
import json

import numpy as np

L, V, DT = 2.0, 0.5, 0.03
X_STAND = 1.0 - 0.025 - 0.05 - 0.1
GAP_HALF = 0.25


def main():
    f = (X_STAND - 0.3) / 1.4
    approach = float(np.hypot(X_STAND - 0.3, f * np.hypot(1.2, 1.2)))
    ws = np.linspace(0.4, 1.6, 61)
    gs = np.linspace(0.5, 1.5, 51)
    W = np.stack(np.meshgrid(ws, ws, indexing="ij"), -1).reshape(-1, 1, 2)
    G = np.stack(np.meshgrid(gs, gs, indexing="ij"), -1).reshape(1, -1, 2)
    D = W - G
    n = np.linalg.norm(D, axis=-1, keepdims=True)
    d = D / np.maximum(n, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):  # W == G gives 0/0; masked below
        t = np.where(d > 1e-12, (L - W) / d, np.where(d < -1e-12, (0.0 - W) / d, np.inf))
        tmin = t.min(-1, keepdims=True)
        B = W + tmin * d
    sweep = np.linalg.norm(B - W, axis=-1) + np.linalg.norm(G - B, axis=-1)
    valid = np.abs(D).max(-1) > GAP_HALF
    sweep = np.where(valid, sweep, -np.inf)
    i, j = np.unravel_index(np.argmax(sweep), sweep.shape)
    through = float(np.hypot(1.7 - X_STAND, np.hypot(1.6 - 0.5, 1.6 - 0.5)))
    total = approach + float(sweep[i, j]) + through
    steps = total / V / DT
    out = {"x_standoff": X_STAND, "approach_m": approach, "sweep_m": float(sweep[i, j]),
           "worst_W": W[i, 0].tolist(), "worst_gap": G[0, j].tolist(), "worst_edge_point": B[i, j].tolist(),
           "through_m": through, "total_m": total, "seconds": total / V, "steps": steps,
           "steps_plus_25pct": 1.25 * steps, "episode_steps": int(np.ceil(1.25 * steps))}   # F4 max_step = 541
    json.dump(out, open("results/f4_worst_case_time.json", "w"), indent=1)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
