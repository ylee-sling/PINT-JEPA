"""Cross-seed summary: mean +/- std over seeds, and paired moving-block bootstrap intervals pooled over seeds.

Reads   WORK/seed{S}/results/metrics.json and raw/*.npz   for the seeds given (default: every seed directory found)
Writes  WORK/results_multiseed/summary.json, summary.md
(--set eval_split=val: reads results_val/, writes results_multiseed_val/ -- forecasts scored on the validation years)

Two kinds of uncertainty are reported and must not be confused:
  * "mean +/- std" is the spread ACROSS TRAINING SEEDS (upstream + decoders retrained per seed) of a metric computed on
    the whole evaluation set;
  * the bootstrap interval of a paired contrast A - B resamples blocks of FORECASTS (the same indices for both models and
    for all seeds -- evaluation inits and sampling noise are identical across seeds) and averages the difference over
    seeds inside the statistic, so it measures forecast-sampling uncertainty of the seed-averaged difference.

Usage: python src/aggregate_seeds.py [--seeds 0 1 2]  + common flags
"""
import os, json, glob
import numpy as np
from config import C, script_args, banner
import aggregate as AG

HEAD = ["climens", "d0", "d1", "d2", "conly", "d2_corr", "d2_cdrop", "d3_anchor", "d2_cdrop_iid", "d3_anchor_iid", "d3_anchor_nophys", "d2_cdrop_noctx", "d3_anchor_noctx", "d2cn", "planb"]
PAIRS = [("d2", "d0"), ("d2_corr", "d2"), ("d2_cdrop", "d2_corr"), ("d2_cdrop", "d2"), ("d2_cdrop", "d0"), ("d3_anchor", "d0"), ("d3_anchor", "d2"), ("d3_anchor", "d2_corr"),
         ("d3_anchor", "d2_cdrop"), ("d3_anchor", "climens"), ("d3_anchor", "d3_anchor_iid"), ("d2_cdrop", "d2_cdrop_iid"), ("d3_anchor", "d3_anchor_nophys"),
         ("d2", "conly"), ("d2_corr", "conly"), ("d3_anchor", "conly"), ("conly", "climens"), ("d2", "climens"), ("d2_corr", "climens"), ("d2_cdrop", "climens")]   # v3


def ms(vals, nd=3):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return None
    return dict(mean=round(float(v.mean()), nd), std=round(float(v.std(ddof=1)), nd) if len(v) > 1 else 0.0, n=int(len(v)), values=[round(float(x), nd + 1) for x in v])


def fmt(x, nd=2):
    return "–" if x is None else (f"{x['mean']:.{nd}f} ± {x['std']:.{nd}f}" if x["n"] > 1 else f"{x['mean']:.{nd}f}")


def main(seeds=None):
    if not seeds:
        seeds = sorted(int(os.path.basename(p)[4:]) for p in glob.glob(os.path.join(C.work, "seed*")) if os.path.exists(os.path.join(p, C.res_name, "metrics.json")))
    M = {s: json.load(open(os.path.join(C.work, f"seed{s}", C.res_name, "metrics.json"))) for s in seeds}
    assert M, f"no seed results ({C.res_name}/metrics.json) under {C.work}"
    B = M[seeds[0]]["exp1"]["bins"]
    out = dict(seeds=seeds, eval_split=C.eval_split, bins=B, n_forecasts=M[seeds[0]]["exp1"]["n_forecasts"], data_tier=M[seeds[0]]["data"]["tier"], models={}, swap={}, paired={})
    # ---- mean +/- std across seeds ----
    for j in HEAD:
        if not all(j in M[s]["exp1"]["skill"] for s in seeds):
            continue
        g = lambda f: ms([f(M[s]) for s in seeds])
        o = {b: dict(rmse_T=g(lambda m: m["exp1"]["skill"][j]["bins"][b]["rmse_T"]), crps_T=g(lambda m: m["exp1"]["skill"][j]["bins"][b]["crps_T"]),
                     acc_T=g(lambda m: m["exp1"]["skill"][j]["bins"][b]["acc_T"]), ssr_T=g(lambda m: m["exp1"]["skill"][j]["bins"][b].get("ssr_T"))) for b in B}
        o["lt_acc"], o["lt_rmse"] = g(lambda m: m["exp1"]["skill"][j]["lt_acc"]), g(lambda m: m["exp1"]["skill"][j]["lt_rmse"])
        o["seam_excess"] = g(lambda m: m["exp1"]["seams"].get(j, {}).get("seam_excess"))
        o["hf_power_ratio"] = g(lambda m: m["exp1"]["spatial"].get(j, {}).get("power_ratio_member_k10_32", {}).get(B[-1]))
        # sampler check of the default evaluation sampler, per seed: True / False, or None where the model has no sweep or the check does not apply
        chk = [M[s]["exp1"].get("solver_check", {}).get("models", {}).get(j, {}).get("converged") for s in seeds]
        o["sampler_check"] = dict(converged=sum(c is True for c in chk), checked=sum(c is not None for c in chk), per_seed=chk)
        # checkpoint selection (v3): selected step per seed
        o["selected_step"] = [(M[s].get("decoder_training", {}).get(j, {}).get("selection") or {}).get("selected_step") for s in seeds]
        out["models"][j] = o
    up_sel = [(M[s].get("upstream", {}).get("selection") or {}) for s in seeds]
    out["upstream_selection"] = dict(rule=[u.get("rule", "last") for u in up_sel], selected_step=[u.get("selected_step") for u in up_sel], selected_val=[u.get("selected_val") for u in up_sel])
    for j in sorted({k for s in seeds for k in M[s]["exp3"] if k.startswith("swap_")}):
        if all(j in M[s]["exp3"] for s in seeds):
            g = lambda f: ms([f(M[s]["exp3"][j]) for s in seeds])
            out["swap"][j[5:]] = dict(acc_drop_long=g(lambda x: x[B[-1]]["acc_orig"] - x[B[-1]]["acc_swap"]), l2_div_long_K=g(lambda x: x[B[-1]]["l2_div_ensmean_K"]),
                                      lt_acc_orig=g(lambda x: x["lt_mean_anomaly"]["acc_orig"]), lt_acc_swap=g(lambda x: x["lt_mean_anomaly"]["acc_swap"]),
                                      lt_acc_vs_yearB=g(lambda x: x["lt_mean_anomaly"]["acc_swapped_vs_yearB_truth"]))
    # ---- paired block bootstrap over forecasts, difference averaged over seeds ----
    raw = lambda s, j: os.path.join(C.work, f"seed{s}", C.res_name, "raw", j + ".npz")
    idx = AG.boot_idx(out["n_forecasts"])
    al = np.arange(out["n_forecasts"])
    for a, b in PAIRS:
        if not all(os.path.exists(raw(s, a)) and os.path.exists(raw(s, b)) for s in seeds):
            continue
        Da, Db = [dict(np.load(raw(s, a))) for s in seeds], [dict(np.load(raw(s, b))) for s in seeds]
        res = {}
        for bn, (lo, hi) in C.bins.items():
            sl = slice(lo, hi)
            stats = dict(crps_T=lambda ix: np.mean([da["crps_T"][ix][:, sl].mean() - db["crps_T"][ix][:, sl].mean() for da, db in zip(Da, Db)]),
                         rmse_T=lambda ix: np.mean([np.sqrt(da["mse_T"][ix][:, sl].mean()) - np.sqrt(db["mse_T"][ix][:, sl].mean()) for da, db in zip(Da, Db)]),
                         acc_T=lambda ix: np.mean([da["acc_T"][ix][:, sl].mean() - db["acc_T"][ix][:, sl].mean() for da, db in zip(Da, Db)]))
            res[bn] = {k: dict(diff=AG.r(f(al)), ci95=AG.r(AG.ci(f, idx))) for k, f in stats.items()}
        f = lambda ix: np.mean([da["lt_acc"][ix].mean() - db["lt_acc"][ix].mean() for da, db in zip(Da, Db)])
        res["lt_acc"] = dict(diff=AG.r(f(al)), ci95=AG.r(AG.ci(f, idx)))
        out["paired"][f"{a}_minus_{b}"] = res
    os.makedirs(C.dir_multi, exist_ok=True)
    json.dump(out, open(os.path.join(C.dir_multi, "summary.json"), "w"), indent=1)
    # ---- markdown ----
    us = out["upstream_selection"]
    stp = lambda v: "final" if v is None else str(v)
    L = [f"# Multi-seed summary (seeds {', '.join(map(str, seeds))}; {out['n_forecasts']} {C.split_label} forecasts; data tier: {out['data_tier']})", "",
         "Mean ± standard deviation across training seeds. Units: K.", "",
         f"Evaluation years: {C.split_label}. Upstream checkpoint per seed (select = {', '.join(sorted(set(us['rule'])))}): step " + ", ".join(stp(v) for v in us["selected_step"]) + ".", "",
         "Sampler check: seeds in which the default evaluation sampler agrees with the finest sampler of the sweep; – = not in the sweep. "
         "Selected step: decoder checkpoint used, per seed.", "",
         "| Model | " + " | ".join(f"CRPS {b}" for b in B) + f" | RMSE {B[-1]} | Spread/skill {B[-1]} | ACC of long-window mean | Seam excess | Sampler check | Selected step |", "|---|" + "---|" * (len(B) + 6)]
    for j, o in out["models"].items():
        sc = o["sampler_check"]
        L.append(f"| {j} | " + " | ".join(fmt(o[b]["crps_T"]) for b in B) + f" | {fmt(o[B[-1]]['rmse_T'])} | {fmt(o[B[-1]]['ssr_T'])} | {fmt(o['lt_acc'])} | {fmt(o['seam_excess'])} | "
                 + (f"{sc['converged']}/{sc['checked']}" if sc["checked"] else "–") + " | " + (", ".join(stp(v) for v in o["selected_step"]) if j in M[seeds[0]].get("decoder_training", {}) else "–") + " |")
    if out["swap"]:
        L += ["", "Cross-year same-date latent swap (Experiment 3):", "", f"| Model | ACC drop {B[-1]} | Ensemble-mean divergence {B[-1]} (K) | Long-window ACC own / swapped | Swapped vs. year-B truth |", "|---|---|---|---|---|"]
        for j, o in out["swap"].items():
            L.append(f"| {j} | {fmt(o['acc_drop_long'], 3)} | {fmt(o['l2_div_long_K'])} | {fmt(o['lt_acc_orig'])} / {fmt(o['lt_acc_swap'])} | {fmt(o['lt_acc_vs_yearB'])} |")
    if out["paired"]:
        L += ["", "Paired contrasts A − B (difference averaged over seeds; 95 % moving-block bootstrap over forecasts):", "",
              "| A − B | " + " | ".join(f"ΔCRPS {b}" for b in B) + f" | ΔRMSE {B[-1]} | ΔACC long-window mean |", "|---|" + "---|" * (len(B) + 2)]
        c = lambda x: f"{x['diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
        for k, o in out["paired"].items():
            L.append(f"| {k.replace('_minus_', ' − ')} | " + " | ".join(c(o[b]["crps_T"]) for b in B) + f" | {c(o[B[-1]]['rmse_T'])} | {c(o['lt_acc'])} |")
    open(os.path.join(C.dir_multi, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {C.dir_multi}/summary.json and summary.md")


if __name__ == "__main__":
    a = script_args(__doc__, lambda p: p.add_argument("--seeds", type=int, nargs="*", default=None))
    banner("multi-seed")
    main(a.seeds)
