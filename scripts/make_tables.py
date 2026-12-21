"""Rebuild every results table from the stored records (no simulation).

    python scripts/make_tables.py      -> results/tables/*.csv and results/tables/TABLES.md

Tables:
  a_vs_gcbfplus.csv     per scene set: collisions (Fisher exact test, Clopper-Pearson 95% upper
                        bound for the method), timeouts, success, mean time to goal on drones both
                        methods got home safely (paired Wilcoxon signed-rank test)
  test.csv              the pre-registered test run, per family
  ablations.csv         each ablation vs FROZEN on the same test seeds (Fisher test on reach)
  robustness.csv        degraded sensing (map every 2nd/4th scan, range noise) vs FROZEN
  beta0_noise.csv       beta = 0 vs FROZEN under the same noise settings
  gscale64_distance.csv Gscale64 time to goal by straight-line start-goal distance
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
from scipy.stats import beta as beta_dist, fisher_exact, spearmanr, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "tables")
SETS = ["G", "G2", "Gsmall", "Gdense", "Gscale16", "Gscale32", "Gscale64"]


def jl(path):
    return [json.loads(line) for line in open(path)]


def cp_upper(k, n, a=0.05):
    """One-sided Clopper-Pearson upper bound."""
    return 1.0 if k >= n else float(beta_dist.ppf(1 - a, k + 1, n - k))


def fisher(k1, n1, k2, n2):
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def per_drone_times(r):
    return r["first_reach"] if r.get("first_reach") is not None else r["time_to_goal_steps"]


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def agg(recs):
    d = {}
    for r in recs:
        x = d.setdefault((r.get("config", "FROZEN"), r["family"]), dict(n=0, reach=0, coll=0, to=0, E=0, t=[], brake=0,
                                                                         steps=0, qp=0, mco=[]))
        x["n"] += r["agents"]
        x["reach"] += r["reached_safely"]
        x["coll"] += r["collided_agent"] + r["collided_obs"]
        x["to"] += r["timed_out"]
        x["E"] += r["e_events"]
        x["t"] += [t for t in r["time_to_goal_steps"] if t is not None and t >= 0]
        x["brake"] += r["brake_steps"]
        x["steps"] += r["drone_steps"]
        x["qp"] += r["qp_infeasible"]
        x["mco"].append(r["min_clear_obs"])
    return d


def row(cfg, fam, x, base=None):
    out = dict(config=cfg, family=fam, drones=x["n"], reached=x["reach"], collisions=x["coll"], timed_out=x["to"],
               e_events=x["E"], mean_time_to_goal=float(np.mean(x["t"])) if x["t"] else None,
               min_clear_obs_m=min(x["mco"]), brake_frac=x["brake"] / x["steps"], qp_infeasible=x["qp"])
    if base is not None:
        out["frozen_reached"] = base["reach"]
        out["p_reach_vs_frozen"] = fisher(x["reach"], x["n"], base["reach"], base["n"])
    return out


def main():
    test = jl(os.path.join(RES, "test", "runs.jsonl"))
    sets = jl(os.path.join(RES, "gcbf_sets", "runs.jsonl")) + jl(os.path.join(RES, "gscale64", "runs.jsonl"))
    A = {}
    for r in test:
        if r["family"] == "G":
            A.setdefault("G", {})[r["seed"]] = r
    for r in sets:
        A.setdefault(r["family"], {})[r["seed"]] = r

    # 1. method vs GCBF+
    rows = []
    for s in SETS:
        g = json.load(open(os.path.join(RES, "gcbfplus", f"{s}.json")))
        a = A[s]
        an = sum(r["agents"] for r in a.values())
        ac = sum(r["collided_agent"] + r["collided_obs"] for r in a.values())
        ato = sum(r["timed_out"] for r in a.values())
        ta, tg = [], []
        for ep in g["episodes_detail"]:
            ra, pd = a[ep["episode"]], ep["per_drone"]
            t_a = per_drone_times(ra)
            for i in range(ep["agents"]):
                ok = pd["finished"][i] and not (pd["collided_agent"][i] or pd["collided_obs"][i])
                if ok and t_a[i] is not None and t_a[i] >= 0:
                    ta.append(t_a[i])
                    tg.append(pd["first_reach"][i])
        ta, tg = np.array(ta), np.array(tg)
        rows.append(dict(set=s, drones=an, a_collisions=ac, gcbf_collisions=g["collided_agents"],
                         p_fisher=fisher(ac, an, g["collided_agents"], g["agents"]), a_cp95_upper=cp_upper(ac, an),
                         a_timeouts=ato, gcbf_timeouts=g["timed_out_agents"], a_success=(an - ac - ato) / an,
                         gcbf_success=g["success_rate"], paired_drones=len(ta), a_mean_steps=float(ta.mean()),
                         gcbf_mean_steps=float(tg.mean()), a_faster_frac=float(np.mean(ta < tg)),
                         p_wilcoxon=float(wilcoxon(ta, tg).pvalue),
                         a_ms_per_drone_step=float(np.mean([r["ms_per_drone_step"] for r in a.values()]))))
    k1 = sum(r["a_collisions"] for r in rows)
    k2 = sum(r["gcbf_collisions"] for r in rows)
    n = sum(r["drones"] for r in rows)
    pooled = dict(set="pooled", drones=n, a_collisions=k1, gcbf_collisions=k2, p_fisher=fisher(k1, n, k2, n),
                  a_cp95_upper=cp_upper(k1, n))
    write("a_vs_gcbfplus.csv", rows)

    # 2. test, ablations, robustness, beta0
    base = agg(test)
    write("test.csv", [row("FROZEN", f, base[("FROZEN", f)]) for f in ("F1", "F2", "F3", "F4", "G")])
    ab = agg(jl(os.path.join(RES, "ablations", "runs.jsonl")))
    write("ablations.csv", [row(c, f, x, base[("FROZEN", f)]) for (c, f), x in sorted(ab.items())])
    rob = agg(jl(os.path.join(RES, "robustness", "runs.jsonl")))
    write("robustness.csv", [row(c, f, x, base[("FROZEN", f)]) for (c, f), x in sorted(rob.items())])
    b0 = agg(jl(os.path.join(RES, "beta0_noise", "runs.jsonl")))
    rows_b0 = []
    for (c, f), x in sorted(b0.items()):
        twin = c.replace("FROZEN-beta0-", "FROZEN-")
        rows_b0.append(row(c, f, x, None) | {"beta2_timed_out": rob[(twin, f)]["to"],
                                             "beta2_min_clear_obs_m": min(rob[(twin, f)]["mco"]),
                                             "beta2_qp_infeasible": rob[(twin, f)]["qp"]})
    write("beta0_noise.csv", rows_b0)
    to0 = sum(x["to"] for x in b0.values())
    to2 = sum(rob[(c.replace("FROZEN-beta0-", "FROZEN-"), f)]["to"] for (c, f) in b0)
    n0 = sum(x["n"] for x in b0.values())

    # 3. Gscale64 by distance
    z = np.load(os.path.join(ROOT, "data", "gcbf_sets", "Gscale64.npz"))
    g = json.load(open(os.path.join(RES, "gcbfplus", "Gscale64.json")))
    L, D = [], []
    bins = [0, 1, 2, 3, 4, 99]
    acc = {b: [[], []] for b in range(5)}
    for ep in g["episodes_detail"]:
        e, pd, ra = ep["episode"], ep["per_drone"], A["Gscale64"][ep["episode"]]
        for i in range(ep["agents"]):
            if pd["finished"][i] and not (pd["collided_agent"][i] or pd["collided_obs"][i]) and ra["first_reach"][i] >= 0:
                dist = float(np.linalg.norm(z["goals"][e, i] - z["starts"][e, i]))
                b = int(np.digitize(dist, bins[1:-1]))
                acc[b][0].append(ra["first_reach"][i])
                acc[b][1].append(pd["first_reach"][i])
                L.append(dist)
                D.append(ra["first_reach"][i] - pd["first_reach"][i])
    labels = ["<1 m", "1-2 m", "2-3 m", "3-4 m", ">4 m"]
    write("gscale64_distance.csv", [dict(distance=labels[b], drones=len(v[0]), a_mean_steps=float(np.mean(v[0])),
                                         gcbf_mean_steps=float(np.mean(v[1])),
                                         a_faster_frac=float(np.mean(np.array(v[0]) < np.array(v[1]))))
                                    for b, v in acc.items()])
    rho = spearmanr(D, L)

    md = ["# Results tables", "", "Generated by `scripts/make_tables.py` from the records in `results/`.", "",
          f"Method vs GCBF+, all seven sets pooled: {k1} vs {k2} collisions in {n} drones each "
          f"(Fisher p = {pooled['p_fisher']:.1e}); method's 95% upper bound {pooled['a_cp95_upper']:.5f} per drone.",
          f"beta = 0 vs FROZEN under noise: {to0} vs {to2} timeouts in {n0} drones "
          f"(Fisher p = {fisher(to0, n0, to2, n0):.3f}).",
          f"Gscale64: Spearman correlation of (method - GCBF+) time to goal with distance = {rho.statistic:.2f} "
          f"(p = {rho.pvalue:.1e}).", ""]
    for name in ("a_vs_gcbfplus", "test", "ablations", "robustness", "beta0_noise", "gscale64_distance"):
        rows = list(csv.DictReader(open(os.path.join(OUT, f"{name}.csv"))))
        md += [f"## {name}", "", "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
        md += ["| " + " | ".join(r.values()) + " |" for r in rows] + [""]
    open(os.path.join(OUT, "TABLES.md"), "w").write("\n".join(md))
    print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
