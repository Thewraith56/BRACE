"""Write results/gcbfplus/SUMMARY.md from results/gcbfplus/*.json (plain Python, no JAX)."""
import json
import os

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "gcbfplus")
ORDER = ["G", "G2", "Gsmall", "Gdense", "Gscale16", "Gscale32", "Gscale64"]
DESC = {
    "G": "original GCBF+ test scenes (seed 1234), 8 drones, 8 obstacles, L = 2",
    "G2": "8 drones, 8 obstacles, L = 2",
    "Gsmall": "8 drones, 32 obstacles r 0.01-0.04 m, L = 2",
    "Gdense": "32 drones, 8 obstacles, L = 2",
    "Gscale16": "16 drones, 16 obstacles, L = 2.52, 323 steps",
    "Gscale32": "32 drones, 32 obstacles, L = 3.17, 406 steps",
    "Gscale64": "64 drones, 64 obstacles, L = 4.00, 512 steps",
}


def main():
    rows = []
    for n in ORDER:
        p = os.path.join(HERE, f"{n}.json")
        if os.path.exists(p):
            with open(p) as f:
                rows.append(json.load(f))
    lines = [
        "# GCBF+ (pretrained) on the comparison sets",
        "",
        "Model: `pretrained/LinearDrone/gcbf+` (GCBF+ code, CPU, pinned environment). Scenes: `data/gcbf_sets/`",
        "(see `MANIFEST.json`) and the original `data/scenes_gcbf_n8_o8_L2_seed1234.npz`. Script:",
        "`baselines/gcbfplus/gcbf_sets.py`. GCBF+ conventions: agents keep flying after a collision; a drone counts as",
        "collided if it ever comes within 2r of another drone or within r of an obstacle surface, finished if it",
        "ever comes within 2r of its goal. Success = finished and never collided; timed out = neither.",
        "Time to goal = first step within 2r of the goal, averaged over finished drones (and over drones that",
        "finished without colliding).",
        "",
        "| Set | Scenes | Episodes | Drones | Collided (agent / obs) | Episodes w/ collision | Timed out | Success | Mean time to goal, steps (all / safe) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mt = r["mean_time_to_goal_steps"]
        ms = r["mean_time_to_goal_steps_safe"]
        lines.append(
            f"| {r['set']} | {DESC[r['set']]} | {r['episodes']} | {r['agents']} | {r['collided_agents']} "
            f"({r['collided_with_agent']} / {r['collided_with_obstacle']}) | {r['episodes_with_collision']} | "
            f"{r['timed_out_agents']} | {r['success_rate']:.4f} ({r['reached_safely']}/{r['agents']}) | "
            f"{mt:.1f} / {ms:.1f} |")
    lines += [
        "",
        "A drone can collide with both a drone and an obstacle, so agent + obs can exceed the collided count.",
        "Time to goal in seconds = steps x 0.03.",
        "",
        "Checks: on G the run reproduces the stored GCBF+ flags in the original npz drone for drone and the",
        "stored reference numbers (3 collided, 1 timeout of 256). Every run re-creates each scene from",
        "its PRNG key and asserts it equals the exported npz.",
        "",
        "Per-drone records (collided_agent, collided_obs, first_collision, finished, first_reach, timed_out,",
        "min clearances) are in `results/gcbfplus/<set>.json` under `episodes_detail`. Re-run with",
        "`bash baselines/gcbfplus/run_all.sh` (skips sets that have results), then `python baselines/gcbfplus/summarize.py`.",
    ]
    with open(os.path.join(HERE, "SUMMARY.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
