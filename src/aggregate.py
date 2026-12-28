"""Aggregate raw per-forecast metrics into WORK/seed{S}/results/metrics.json (with paired moving-block bootstrap intervals).
With --set eval_split=val everything is read from and written to results_val/ (forecasts scored on the validation years).

Every *.npz in results/raw is picked up: references, decoder ensembles (any tag, `_noctx`, `@solverJ` sampler variants),
`swap_*` (Experiment 3) and `jsweep_*` (ODE sweeps).

Usage: python src/aggregate.py  + common flags
"""
import os, json, glob, warnings
import numpy as np
from scipy.stats import spearmanr, pearsonr
import sphere as sp
from config import C, script_args, banner

K_HOR, L_BLK, N_BLK = C.k_hor, C.l_blk, C.n_blk
BOUNDARY_TAU = C.boundary_tau
BINS = {k: slice(a, b) for k, (a, b) in C.bins.items()}       # d01_05 / d06_15 / d16_30 for K = 30, L_blk = 5
B_LONG = list(BINS)[-1]
DET = ("clim", "persist", "d0lite", "d0")
ORDER = ["clim", "climens", "persist", "d0lite", "d0", "d1", "zonly", "d2", "conly", "d2_cdrop", "d2_cdrop_noctx", "d3_anchor", "d3_anchor_noctx",
         "d2_cdrop_iid", "d3_anchor_iid", "d3_anchor_nophys", "d2_corr", "d2cn", "d2nophys", "planb"]
CONTRASTS = [("d1", "d0"), ("d2", "d0"), ("d2", "d1"), ("zonly", "d0"), ("d2cn", "d2"), ("d0", "d0lite"), ("d2", "conly"), ("d2", "zonly"), ("planb", "d2"), ("d2nophys", "d2"),
             ("d2_cdrop", "d0"), ("d2_cdrop", "d2"), ("d2_cdrop", "conly"), ("d3_anchor", "d0"), ("d3_anchor", "d2"), ("d3_anchor", "d2_cdrop"), ("d3_anchor", "climens"),
             ("d3_anchor", "d3_anchor_iid"), ("d2_cdrop", "d2_cdrop_iid"), ("d2_corr", "d2"), ("d3_anchor", "d3_anchor_noctx"), ("d2_cdrop", "d2_cdrop_noctx"),
             ("d2_cdrop", "d2_corr"), ("d3_anchor", "d2_corr"), ("d3_anchor", "d2cn"), ("d3_anchor", "d3_anchor_nophys"),
             ("d3_anchor", "d2@heun3"), ("d3_anchor", "d2cn@heun3"), ("d3_anchor", "d2@heun4"), ("d3_anchor", "d0lite"),   # sampler-matched baselines where they were run
             # v3: every flow decoder against the climatological ensemble (the bar for a probabilistic claim) and against the context-only decoder
             ("conly", "climens"), ("d1", "climens"), ("d2", "climens"), ("d2_corr", "climens"), ("d2_cdrop", "climens"),
             ("d1", "conly"), ("d2_corr", "conly"), ("d3_anchor", "conly"), ("d0", "clim")]
rng = np.random.default_rng(0)


def raw_jobs(prefix=None):
    """Names of the raw result files: ensembles / references (prefix None) or `swap_` / `jsweep_` files."""
    names = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(C.dir_raw, "*.npz"))]
    if prefix:
        return sorted(n[len(prefix):] for n in names if n.startswith(prefix))
    names = [n for n in names if not n.startswith(("swap_", "jsweep_"))]
    return [n for n in ORDER if n in names] + sorted(n for n in names if n not in ORDER)


def sweep_tags(js):
    """Sorted sampler keys of a sweep file: Euler 'J<steps>' first, then Heun 'H<steps>'."""
    t = {k.split("_")[0] for k in js if k.endswith("_mse_T")}
    return sorted(t, key=lambda x: (x[0] != "J", int(x[1:])))
warnings.filterwarnings("ignore", message="An input array is constant")


def load(job):
    f = os.path.join(C.dir_raw, job + ".npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def boot_idx(n, block=6, n_boot=None):
    """Moving-block bootstrap indices over eval inits in chronological order (blocks of ~6 weekly inits = 6 weeks)."""
    n_boot, block = n_boot or C.n_boot, min(block, n)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]


def ci(stat, idx):
    v = np.array([stat(ix) for ix in idx])
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def r(x, nd=4):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in np.asarray(x).tolist()]
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def ens_size(d):
    return int(d["rel_n"].shape[1] - 1) if "rel_n" in d else int(d.get("M", 1))


def ssr(var, mse, M):
    return np.sqrt((1 + 1 / M) * var) / np.sqrt(mse)


def core(d, M):
    out = {"rmse_T": r(np.sqrt(d["mse_T"].mean(0))), "acc_T": r(d["acc_T"].mean(0)), "crps_T": r(d["crps_T"].mean(0)),
           "rmse_uv": r(np.sqrt(d["mse_uv"].mean(0)))}
    if M > 1:
        out["ssr_T"] = r(ssr(d["var_T"].mean(0), d["mse_T"].mean(0), M))
        out["spread_T"] = r(np.sqrt(d["var_T"].mean(0)))
    bins = {}
    for b, sl in BINS.items():
        bins[b] = dict(rmse_T=r(np.sqrt(d["mse_T"][:, sl].mean())), acc_T=r(d["acc_T"][:, sl].mean()), crps_T=r(d["crps_T"][:, sl].mean()),
                       rmse_uv=r(np.sqrt(d["mse_uv"][:, sl].mean())))
        if M > 1:
            bins[b]["ssr_T"] = r(ssr(d["var_T"][:, sl].mean(), d["mse_T"][:, sl].mean(), M))
    out["bins"] = bins
    out["lt_rmse"] = r(np.sqrt(d["lt_mse"].mean())); out["lt_acc"] = r(d["lt_acc"].mean())
    out["st_rmse"] = r(np.sqrt(d["st_mse"].mean())); out["st_acc"] = r(d["st_acc"].mean())
    return out


def spatial(d):
    o = {}
    km = 1e6                                                   # report gradients per 1000 km
    o["sge_member_K_per_1000km"] = {b: r(np.sqrt(d["sge2_mem"][:, sl].mean()) * km) for b, sl in BINS.items()}
    o["sge_ensmean_K_per_1000km"] = {b: r(np.sqrt(d["sge2_mean"][:, sl].mean()) * km) for b, sl in BINS.items()}
    o["sle_member_K_per_1000km2"] = {b: r(np.sqrt(d["sle2_mem"][:, sl].mean()) * km ** 2) for b, sl in BINS.items()}
    o["sle_ensmean_K_per_1000km2"] = {b: r(np.sqrt(d["sle2_mean"][:, sl].mean()) * km ** 2) for b, sl in BINS.items()}
    o["grad_ratio_member"] = {b: r(np.sqrt(d["grad2_mem"][:, sl].mean() / d["grad2_true"][:, sl].mean())) for b, sl in BINS.items()}
    o["grad_ratio_ensmean"] = {b: r(np.sqrt(d["grad2_mean"][:, sl].mean() / d["grad2_true"][:, sl].mean())) for b, sl in BINS.items()}
    for band, ks in (("k01_03", slice(1, 4)), ("k04_09", slice(4, 10)), ("k10_32", slice(10, 33))):
        o[f"power_ratio_member_{band}"] = {b: r(d["spec_mem"][:, sl, ks].sum() / d["spec_true"][:, sl, ks].sum()) for b, sl in BINS.items()}
        o[f"power_ratio_ensmean_{band}"] = {b: r(d["spec_mean"][:, sl, ks].sum() / d["spec_true"][:, sl, ks].sum()) for b, sl in BINS.items()}
    o["spectrum_long_member"] = r(d["spec_mem"][:, BINS[B_LONG]].mean((0, 1)), 6)
    o["spectrum_long_ensmean"] = r(d["spec_mean"][:, BINS[B_LONG]].mean((0, 1)), 6)
    o["spectrum_long_truth"] = r(d["spec_true"][:, BINS[B_LONG]].mean((0, 1)), 6)
    o["hf_ratio_member_by_lead"] = r(d["spec_mem"][:, :, 10:].sum((0, 2)) / d["spec_true"][:, :, 10:].sum((0, 2)))
    return o


B_IDX = np.array(BOUNDARY_TAU)
I_IDX = np.array([t for t in range(1, K_HOR) if t not in BOUNDARY_TAU])


def seams(d, idx):
    m2, t2, e2 = d["inc2_mem"], d["inc2_true"], d["incerr2"]
    rat = lambda ix, S: np.sqrt(m2[ix][:, S].mean() / t2[ix][:, S].mean())
    exc = lambda ix: rat(ix, B_IDX) / rat(ix, I_IDX)
    al = np.arange(len(m2))
    return dict(inc_rms_ratio_by_tau=r(np.sqrt(m2.mean(0) / t2.mean(0))), inc_rms_true_K=r(np.sqrt(t2.mean(0))),
                ratio_boundary=r(rat(al, B_IDX)), ratio_interior=r(rat(al, I_IDX)), seam_excess=r(exc(al)), seam_excess_ci95=r(ci(exc, idx)),
                incerr_rmse_boundary_K=r(np.sqrt(e2[:, B_IDX].mean())), incerr_rmse_interior_K=r(np.sqrt(e2[:, I_IDX].mean())),
                incerr_ratio_boundary_over_interior=r(np.sqrt(e2[:, B_IDX].mean() / e2[:, I_IDX].mean())),
                true_inc_rms_boundary_K=r(np.sqrt(t2[:, B_IDX].mean())), true_inc_rms_interior_K=r(np.sqrt(t2[:, I_IDX].mean())),
                sharp_freq_ratio_boundary=r(d["sharp_mem"][:, B_IDX].sum() / max(d["sharp_true"][:, B_IDX].sum(), 1e-12)),
                sharp_freq_ratio_interior=r(d["sharp_mem"][:, I_IDX].sum() / max(d["sharp_true"][:, I_IDX].sum(), 1e-12)),
                inc_rms_ratio_context_to_day1=r(np.sqrt(m2[:, 0].mean() / t2[:, 0].mean())))


def residual_diag(d, M):
    o = {}
    res, err = np.sqrt(d["res2_blk_mem"]), np.sqrt(d["mse_blk_mem"])              # (n, M, N_blk)
    n = res.shape[0]
    o["member_residual_rms_by_block"] = r(res.mean((0, 1))); o["truth_residual_rms_by_block"] = r(np.sqrt(d["res2_blk_true"]).mean(0))
    o["member_residual_rms_by_pair"] = r(d["res_mem"].mean((0, 1))); o["truth_residual_rms_by_pair"] = r(d["res_true"].mean(0))
    if M > 2:
        within = np.array([[spearmanr(res[i, :, b], err[i, :, b]).statistic for b in range(N_BLK)] for i in range(n)])
        o["spearman_within_forecast_across_members_by_block"] = r(np.nanmean(within, 0))
        o["spearman_within_forecast_mean"] = r(np.nanmean(within)); o["spearman_within_forecast_se"] = r(np.nanstd(within.mean(1)) / np.sqrt(n))
        o["spearman_across_forecasts_by_block"] = r([spearmanr(res[:, :, b].mean(1), err[:, :, b].mean(1)).statistic for b in range(N_BLK)])
        o["pearson_pooled"] = r(pearsonr(res.reshape(-1), err.reshape(-1)).statistic); o["spearman_pooled"] = r(spearmanr(res.reshape(-1), err.reshape(-1)).statistic)
        # naive Best-of-M: keep the member with the smallest coupled residual in each (forecast, block)
        sel = res.argmin(1)                                                        # (n, N_blk)
        take = lambda a: np.take_along_axis(a, sel[:, None, :], 1)[:, 0]
        o["best_of_M_by_residual"] = dict(
            rmse_selected_over_mean_member=r(np.sqrt(take(d["mse_blk_mem"]).mean() / d["mse_blk_mem"].mean())),
            rmse_selected_by_block_K=r(np.sqrt(take(d["mse_blk_mem"]).mean(0))), rmse_mean_member_by_block_K=r(np.sqrt(d["mse_blk_mem"].mean((0, 1)))),
            extreme_area_selected_over_mean_member=r(take(d["ext_blk_mem"]).mean() / max(d["ext_blk_mem"].mean(), 1e-12)),
            extreme_area_selected_over_truth=r(take(d["ext_blk_mem"]).mean() / max(d["ext_blk_true"].mean(), 1e-12)),
            extreme_area_mean_member_over_truth=r(d["ext_blk_mem"].mean() / max(d["ext_blk_true"].mean(), 1e-12)),
            abs_z_selected_over_mean_member=r(take(d["absz_blk_mem"]).mean() / d["absz_blk_mem"].mean()))
        # do members with larger extreme-anomaly area carry larger residuals? (within forecast, across members)
        w2 = np.array([[spearmanr(res[i, :, b], d["ext_blk_mem"][i, :, b]).statistic for b in range(N_BLK)] for i in range(n)])
        o["spearman_member_residual_vs_member_extreme_area"] = r(np.nanmean(w2)) if np.isfinite(w2).any() else None
    # truth: residual in the top-5% most extreme (forecast, block) cases vs the rest
    ext = d["ext_blk_true"]; thr = np.quantile(ext, 0.95); top = ext >= thr
    rt = d["res2_blk_true"]
    if top.any() and (~top).any():
        o["truth_residual_rms_top5pct_extreme_blocks"] = r(np.sqrt(rt[top].mean())); o["truth_residual_rms_other_blocks"] = r(np.sqrt(rt[~top].mean()))
        if M > 1:
            o["member_residual_rms_top5pct_extreme_blocks"] = r(np.sqrt(d["res2_blk_mem"].mean(1)[top].mean())); o["member_residual_rms_other_blocks"] = r(np.sqrt(d["res2_blk_mem"].mean(1)[~top].mean()))
            o["member_rmse_top5pct_extreme_blocks_K"] = r(np.sqrt(d["mse_blk_mem"].mean(1)[top].mean())); o["member_rmse_other_blocks_K"] = r(np.sqrt(d["mse_blk_mem"].mean(1)[~top].mean()))
    o["truth_residual_spearman_vs_extreme_area"] = r(spearmanr(np.sqrt(rt).reshape(-1), ext.reshape(-1)).statistic)
    for nm in ("ext", "sharp"):
        rin = d[f"rt2_{nm}_in"].sum() / max(d[f"rt2_{nm}_in_w"].sum(), 1e-12); rout = d[f"rt2_{nm}_out"].sum() / max(d[f"rt2_{nm}_out_w"].sum(), 1e-12)
        o[f"truth_pointwise_residual_rms_inside_{nm}_cells"] = r(np.sqrt(rin)); o[f"truth_pointwise_residual_rms_outside_{nm}_cells"] = r(np.sqrt(rout))
        o[f"truth_pointwise_residual_ratio_{nm}"] = r(np.sqrt(rin / max(rout, 1e-12)))
    return o


def tails(d, M):
    o = {}
    for b, sl in BINS.items():
        o[b] = dict(cold_freq_bias=r(d["cold_freq_mem"][:, sl].sum() / max(d["cold_freq_true"][:, sl].sum(), 1e-12)), warm_freq_bias=r(d["warm_freq_mem"][:, sl].sum() / max(d["warm_freq_true"][:, sl].sum(), 1e-12)),
                    brier_cold=r(d["bs_cold"][:, sl].mean(), 5), brier_warm=r(d["bs_warm"][:, sl].mean(), 5),
                    obs_cold_freq=r(d["cold_freq_true"][:, sl].mean()), obs_warm_freq=r(d["warm_freq_true"][:, sl].mean()))
        pc, pw = d["cold_freq_true"][:, sl].mean(), d["warm_freq_true"][:, sl].mean()
        o[b]["bss_cold"] = r(1 - d["bs_cold"][:, sl].mean() / max(pc * (1 - pc), 1e-12)); o[b]["bss_warm"] = r(1 - d["bs_warm"][:, sl].mean() / max(pw * (1 - pw), 1e-12))
    if M > 1:
        n_, o_ = d["rel_n"].sum(0), d["rel_o"].sum(0)
        o["reliability_cold_all_leads"] = dict(forecast_prob=r(np.arange(M + 1) / M), observed_freq=r(o_ / np.maximum(n_, 1e-12)), weight=r(n_ / n_.sum(), 5))
    return o


def coldwave(d):
    w = max(d["cw_w"].sum(), 1e-12)
    return dict(rmse_event_cells_K=r(np.sqrt(d["cw_se"].sum() / w)), crps_event_cells_K=r(d["cw_crps"].sum() / w),
                drop_amplitude_member_over_truth=r(d["cw_drop_mem"].sum() / min(d["cw_drop_true"].sum(), -1e-12)),
                drop_amplitude_ensmean_over_truth=r(d["cw_drop_mean"].sum() / min(d["cw_drop_true"].sum(), -1e-12)),
                event_prob_on_event_cells=r(d["cw_hit"].sum() / w), event_prob_on_other_cells=r(d["cw_fa"].sum() / d["cw_fa_w"].sum()),
                brier=r(d["cw_bs"].mean(), 5), event_area_fraction=r(d["cw_w"].sum() / (d["cw_w"].sum() + d["cw_fa_w"].sum())))


def main():
    M = {"config": C.public(), "eval_split": C.eval_split}
    D = {j: load(j) for j in raw_jobs()}
    assert D, f"no raw evaluation files in {C.dir_raw}"
    n = len(next(iter(D.values()))["mse_T"])
    idx = boot_idx(n)
    ens = {j: (1 if j in DET else ens_size(D[j])) for j in D}
    al = np.arange(n)

    # ------------------------------------------------ Experiment 1 ------------------------------------------------
    e1 = {"n_forecasts": n, "eval_split": C.eval_split, "ensemble_size": C.m_ens, "ode_solver": C.ode_solver, "ode_steps": C.j_steps, "bins": list(BINS), "boundary_tau": BOUNDARY_TAU}
    # sampler actually used per ensemble job (files written by the v1 code carry no record: Euler, J = 2)
    e1["sampler"] = {j: dict(solver=str(d["solver"]) if "solver" in d else "euler", steps=int(d["J"]) if "J" in d else 2) for j, d in D.items() if ens[j] > 1 and j != "climens"}
    e1["skill"] = {j: core(D[j], ens[j]) for j in D}
    e1["spatial"] = {j: spatial(D[j]) for j in D if j not in ("clim", "persist")}
    e1["seams"] = {j: seams(D[j], idx) for j in D if j not in ("clim",)}
    e1["residual"] = {j: residual_diag(D[j], ens[j]) for j in D if j not in ("clim", "persist")}
    e1["tails"] = {j: tails(D[j], ens[j]) for j in D if j not in ("clim", "persist")}

    def contrast(a, b, key, sl, kind="mean"):
        if kind == "rmse":
            f = lambda ix: np.sqrt(D[a][key][ix][:, sl].mean()) - np.sqrt(D[b][key][ix][:, sl].mean())
        else:
            f = lambda ix: D[a][key][ix][:, sl].mean() - D[b][key][ix][:, sl].mean()
        return dict(diff=r(f(al)), ci95=r(ci(f, idx)))
    cons = {}
    for a, b in CONTRASTS + [(j, j.split("@")[0]) for j in D if "@" in j and j.split("@")[0] in D]:
        if a in D and b in D:
            cons[f"{a}_minus_{b}"] = {bn: dict(crps_T=contrast(a, b, "crps_T", sl), rmse_T=contrast(a, b, "mse_T", sl, "rmse"), acc_T=contrast(a, b, "acc_T", sl)) for bn, sl in BINS.items()}
    e1["paired_bootstrap"] = cons
    if os.path.exists(os.path.join(C.dir_raw, "latency.json")):
        e1["latency"] = json.load(open(os.path.join(C.dir_raw, "latency.json")))
    e1["euler_step_sweep"] = {}
    for name in raw_jobs("jsweep_"):
        js = load(f"jsweep_{name}")
        Mj = int(js["M"]) if "M" in js else C.m_ens
        sw = {"n_forecasts": int(len(js["sub"]))}
        for skey in sweep_tags(js):                             # 'J4' = Euler, 4 steps; 'H3' = Heun, 3 steps
            g = lambda k: js[f"{skey}_{k}"]
            rat = lambda S: np.sqrt(g("inc2_mem")[:, S].mean() / g("inc2_true")[:, S].mean())
            o = {b: dict(rmse_T=r(np.sqrt(g("mse_T")[:, sl].mean())), crps_T=r(g("crps_T")[:, sl].mean()), acc_T=r(g("acc_T")[:, sl].mean()),
                         ssr_T=r(ssr(g("var_T")[:, sl].mean(), g("mse_T")[:, sl].mean(), Mj)),
                         grad_ratio_member=r(np.sqrt(g("grad2_mem")[:, sl].mean() / g("grad2_true")[:, sl].mean())),
                         hf_power_ratio_member=r(g("spec_mem")[:, sl, 10:].sum() / g("spec_true")[:, sl, 10:].sum()),
                         member_residual_rms=r(g("res_mem")[:, :, sl].mean()),
                         cold_freq_bias=r(g("cold_freq_mem")[:, sl].sum() / max(g("cold_freq_true")[:, sl].sum(), 1e-12)),
                         warm_freq_bias=r(g("warm_freq_mem")[:, sl].sum() / max(g("warm_freq_true")[:, sl].sum(), 1e-12))) for b, sl in BINS.items()}
            o["seams"] = dict(ratio_boundary=r(rat(B_IDX)), ratio_interior=r(rat(I_IDX)), seam_excess=r(rat(B_IDX) / rat(I_IDX)),
                              incerr_ratio_boundary_over_interior=r(np.sqrt(g("incerr2")[:, B_IDX].mean() / g("incerr2")[:, I_IDX].mean())),
                              sharp_freq_ratio_boundary=r(g("sharp_mem")[:, B_IDX].sum() / max(g("sharp_true")[:, B_IDX].sum(), 1e-12)),
                              sharp_freq_ratio_interior=r(g("sharp_mem")[:, I_IDX].sum() / max(g("sharp_true")[:, I_IDX].sum(), 1e-12)),
                              inc_rms_ratio_by_tau=r(np.sqrt(g("inc2_mem").mean(0) / g("inc2_true").mean(0))))
            o["lt_mean_anom_acc"] = r(g("lt_acc").mean()); o["lt_mean_anom_rmse_K"] = r(np.sqrt(g("lt_mse").mean()))
            o["spectrum_long_member"] = r(g("spec_mem")[:, BINS[B_LONG]].mean((0, 1)), 6); o["spectrum_long_truth"] = r(g("spec_true")[:, BINS[B_LONG]].mean((0, 1)), 6)
            o["crps_T_by_lead"] = r(g("crps_T").mean(0)); o["rmse_T_by_lead"] = r(np.sqrt(g("mse_T").mean(0)))
            o["ssr_T_by_lead"] = r(ssr(g("var_T").mean(0), g("mse_T").mean(0), Mj))
            o["eval_seconds"] = r(float(g("wall")), 1)
            o["solver"], o["steps"], o["net_evals_per_block"] = ("euler" if skey[0] == "J" else "heun"), int(skey[1:]), int(skey[1:]) * (1 if skey[0] == "J" else 2)
            sw[skey] = o
        e1["euler_step_sweep"][name] = sw
    # Is the default evaluation sampler converged?  Compare it with the finest sampler of each sweep (most network evaluations).
    dkey = ("H" if C.ode_solver == "heun" else "J") + str(C.j_steps)
    chk = {}
    for name, sw in e1["euler_step_sweep"].items():
        keys = [k for k in sw if k != "n_forecasts"]
        if not keys:
            continue
        fin = max(keys, key=lambda k: (sw[k]["net_evals_per_block"], k[0] == "H"))
        o = dict(default=dkey, finest=fin, default_in_sweep=dkey in sw, finest_net_evals_per_block=sw[fin]["net_evals_per_block"])
        if dkey in sw and fin != dkey:
            sd, sf, cd, cf = sw[dkey][B_LONG]["ssr_T"], sw[fin][B_LONG]["ssr_T"], sw[dkey][B_LONG]["crps_T"], sw[fin][B_LONG]["crps_T"]
            o.update(ssr_default=sd, ssr_finest=sf, crps_default=cd, crps_finest=cf, lt_acc_default=sw[dkey]["lt_mean_anom_acc"], lt_acc_finest=sw[fin]["lt_mean_anom_acc"])
            if None not in (sd, sf, cd, cf):
                o["converged"] = bool(abs(sd - sf) <= 0.05 and abs(cd - cf) <= 0.02 * abs(cf))
        chk[name] = o
    e1["solver_check"] = dict(rule=f"|spread/skill difference| <= 0.05 and |CRPS difference| <= 2 % in {B_LONG}, default sampler vs the finest sampler of the sweep", models=chk)
    M["exp1"] = e1

    # ------------------------------------------------ Experiment 2 ------------------------------------------------
    e2 = {"pathways": {"latent_only": "zonly", "weather_only": "conly", "combined": "d2", "v2_latent_only": ["d2_cdrop_noctx", "d3_anchor_noctx"], "v2_combined": ["d2_cdrop", "d3_anchor"]},
          "lt_window_days": [C.lt[0] + 1, C.lt[1]]}
    for j in D:
        if j in ("d0lite",):
            continue
        d = D[j]; b1 = list(BINS)[0]
        e2[j] = dict(cold_wave_first_block=coldwave(d), all_cells_first_block=dict(rmse_T=e1["skill"][j]["bins"][b1]["rmse_T"], crps_T=e1["skill"][j]["bins"][b1]["crps_T"], acc_T=e1["skill"][j]["bins"][b1]["acc_T"]),
                     regime_lt=dict(mean_anom_rmse_K=r(np.sqrt(d["lt_mse"].mean())), mean_anom_acc=r(d["lt_acc"].mean()), daily_crps_K=r(d["lt_crps_daily"].mean()),
                                    daily_rmse_K=r(np.sqrt(d["mse_T"][:, slice(*C.lt)].mean()))))
    cw = lambda j, ix: np.sqrt(D[j]["cw_se"][ix].sum() / max(D[j]["cw_w"][ix].sum(), 1e-12))
    cwc = lambda j, ix: D[j]["cw_crps"][ix].sum() / max(D[j]["cw_w"][ix].sum(), 1e-12)
    lt = lambda j, ix: np.sqrt(D[j]["lt_mse"][ix].mean())
    la = lambda j, ix: D[j]["lt_acc"][ix].mean()
    lc = lambda j, ix: D[j]["lt_crps_daily"][ix].mean()
    e2["ci95"] = {j: dict(cold_wave_rmse=r(ci(lambda ix: cw(j, ix), idx)), cold_wave_crps=r(ci(lambda ix: cwc(j, ix), idx)), regime_rmse=r(ci(lambda ix: lt(j, ix), idx)), regime_acc=r(ci(lambda ix: la(j, ix), idx)))
                  for j in D if j not in ("d0lite", "persist")}
    e2["paired_bootstrap"] = {}
    for a, b in (("conly", "zonly"), ("d2", "conly"), ("d2", "zonly"), ("d3_anchor", "d0"), ("d3_anchor", "d2"), ("d3_anchor", "conly"), ("d2_cdrop", "d2"), ("d2_cdrop", "conly"),
                 ("d3_anchor", "d3_anchor_noctx"), ("d2_cdrop", "d2_cdrop_noctx")):
        if a in D and b in D:
            e2["paired_bootstrap"][f"{a}_minus_{b}"] = {nm: dict(diff=r(f(a, al) - f(b, al)), ci95=r(ci(lambda ix: f(a, ix) - f(b, ix), idx)))
                                                        for nm, f in (("cold_wave_rmse_K", cw), ("cold_wave_crps_K", cwc), ("regime_mean_anom_rmse_K", lt), ("regime_mean_anom_acc", la), ("regime_daily_crps_K", lc))}
    M["exp2"] = e2

    # ------------------------------------------------ Experiment 3 ------------------------------------------------
    e3 = {}
    for name in raw_jobs("swap_"):
        s = load(f"swap_{name}")
        o = {"n_forecasts": int(len(s["partner"])), "mean_contrast_K": r(s["contrast"].mean())}
        for b, sl in BINS.items():
            o[b] = dict(rmse_orig=r(np.sqrt(s["orig_mse_T"][:, sl].mean())), rmse_swap=r(np.sqrt(s["swap_mse_T"][:, sl].mean())),
                        acc_orig=r(s["orig_acc_T"][:, sl].mean()), acc_swap=r(s["swap_acc_T"][:, sl].mean()),
                        crps_orig=r(s["orig_crps_T"][:, sl].mean()), crps_swap=r(s["swap_crps_T"][:, sl].mean()),
                        acc_swapped_vs_yearB_truth=r(s["swapB_acc_T"][:, sl].mean()), acc_orig_vs_yearB_truth=r(s["origB_acc_T"][:, sl].mean()),
                        l2_div_ensmean_K=r(np.sqrt(s["div_mean2"][:, sl].mean())), l2_div_members_K=r(np.sqrt(s["div_mem2"][:, sl].mean())),
                        ens_spread_orig_K=r(np.sqrt(s["orig_var_T"][:, sl].mean())),
                        acc_drop_ci95=r(ci(lambda ix: s["orig_acc_T"][ix][:, sl].mean() - s["swap_acc_T"][ix][:, sl].mean(), idx)),
                        rmse_increase_ci95=r(ci(lambda ix: np.sqrt(s["swap_mse_T"][ix][:, sl].mean()) - np.sqrt(s["orig_mse_T"][ix][:, sl].mean()), idx)))
        o["lt_mean_anomaly"] = dict(acc_orig=r(s["orig_lt_acc"].mean()), acc_swap=r(s["swap_lt_acc"].mean()), rmse_orig=r(np.sqrt(s["orig_lt_mse"].mean())), rmse_swap=r(np.sqrt(s["swap_lt_mse"].mean())),
                                    acc_swapped_vs_yearB_truth=r(s["swapB_lt_acc"].mean()), acc_orig_vs_yearB_truth=r(s["origB_lt_acc"].mean()),
                                    acc_drop_ci95=r(ci(lambda ix: s["orig_lt_acc"][ix].mean() - s["swap_lt_acc"][ix].mean(), idx)))
        o["acc_orig_by_lead"] = r(s["orig_acc_T"].mean(0)); o["acc_swap_by_lead"] = r(s["swap_acc_T"].mean(0))
        o["rmse_orig_by_lead"] = r(np.sqrt(s["orig_mse_T"].mean(0))); o["rmse_swap_by_lead"] = r(np.sqrt(s["swap_mse_T"].mean(0)))
        o["l2_div_ensmean_by_lead_K"] = r(np.sqrt(s["div_mean2"].mean(0))); o["l2_div_members_by_lead_K"] = r(np.sqrt(s["div_mem2"].mean(0)))
        e3[f"swap_{name}"] = o
    # cross-year same-date difference skill (the quantity Plan-B supervises), out of sample on the evaluation years
    from evalcore import EvalSet
    es = EvalSet()                                              # metrics-only mode (CPU)
    truth = (es.truth[:, :, 0] - es.clim[:, 1:, 0]).numpy()
    pairs = [(i, j) for i in range(es.n) for j in range(i + 1, es.n) if es.date[i] == es.date[j]]
    w = sp.area

    def xyear(job):
        f = D[job]["Tm_anom"].astype(np.float32)
        cor = np.zeros((len(pairs), K_HOR)); se = np.zeros((len(pairs), K_HOR))
        for p, (i, j) in enumerate(pairs):
            df, do = f[i] - f[j], truth[i] - truth[j]
            cor[p] = (w * df * do).sum((-2, -1)) / np.sqrt((w * df ** 2).sum((-2, -1)) * (w * do ** 2).sum((-2, -1)) + 1e-12)
            se[p] = (w * (df - do) ** 2).sum((-2, -1))
        return cor, se
    # ---- chain diagnostics: does the autoregressive block chain freeze a pattern?  how far is the ensemble mean from the D0 anchor? ----
    pc = lambda x, y: float(((w * x * y).sum((-2, -1)) / np.sqrt((w * x * x).sum((-2, -1)) * (w * y * y).sum((-2, -1)) + 1e-12)).mean())
    rms = lambda x: float(np.sqrt((w * x * x).sum((-2, -1)).mean()))
    kl = [k for k in range(BINS[B_LONG].start, BINS[B_LONG].stop) if k - L_BLK >= 0]                 # lead indices of the long bin
    tl = [t for t in I_IDX if BINS[B_LONG].start <= t < BINS[B_LONG].stop]                           # interior day pairs of the long bin
    chain = {"truth_lag_block_corr_long": r(pc(truth[:, kl], truth[:, [k - L_BLK for k in kl]])),
             "note": "lag_block_corr: pattern correlation of the ensemble-mean T anomaly at lead k with lead k - l_blk; member_inc_ratio: member day-to-day change / truth (interior pairs)"}
    f0 = D["d0"]["Tm_anom"].astype(np.float32) if "d0" in D else None
    if f0 is not None:
        chain["truth_minus_d0_lag_block_corr_long"] = r(pc((truth - f0)[:, kl], (truth - f0)[:, [k - L_BLK for k in kl]]))
    for job in D:
        if "Tm_anom" not in D[job] or job in ("clim", "climens", "persist"):
            continue
        fj = D[job]["Tm_anom"].astype(np.float32)
        o = dict(ens_mean_lag_block_corr_long=r(pc(fj[:, kl], fj[:, [k - L_BLK for k in kl]])), ens_mean_anomaly_rms_K={b: r(rms(fj[:, sl])) for b, sl in BINS.items()})
        if "inc2_mem" in D[job]:
            o["member_inc_ratio_long"] = r(np.sqrt(D[job]["inc2_mem"][:, tl].mean() / D[job]["inc2_true"][:, tl].mean()))
        if f0 is not None and job not in ("d0", "d0lite"):
            Mj = ens[job]
            o["vs_d0"] = {b: dict(rms_ens_mean_minus_d0_K=r(rms((fj - f0)[:, sl])), sampling_noise_of_mean_K=r(float(np.sqrt(D[job]["var_T"][:, sl].mean() / max(Mj, 1)))),
                                  corr_with_truth_minus_d0=r(pc((fj - f0)[:, sl], (truth - f0)[:, sl])), corr_ens_mean_with_d0=r(pc(fj[:, sl], f0[:, sl]))) for b, sl in BINS.items()}
        chain[job] = o
    M["exp1"]["chain"] = chain
    e3["cross_year_difference"] = {"n_pairs": len(pairs)}
    xy = {}
    for job in D:
        if "Tm_anom" in D[job] and job not in ("climens", "persist", "d0lite"):
            cor, se = xyear(job); xy[job] = (cor, se)
            e3["cross_year_difference"][job] = {b: dict(corr=r(cor[:, sl].mean()), rmse_K=r(np.sqrt(se[:, sl].mean()))) for b, sl in BINS.items()}
            e3["cross_year_difference"][job]["corr_by_lead"] = r(cor.mean(0))
    if "planb" in D and "d2" in D:
        pb, d2 = D["planb"], D["d2"]
        pidx = boot_idx(len(pairs), block=18)
        pl = {"cross_year_diff_corr": {b: dict(diff=r(xy["planb"][0][:, sl].mean() - xy["d2"][0][:, sl].mean()), ci95=r(ci(lambda ix: xy["planb"][0][ix][:, sl].mean() - xy["d2"][0][ix][:, sl].mean(), pidx))) for b, sl in BINS.items()}}
        pl["lt_mean_anom_acc"] = dict(d2=r(d2["lt_acc"].mean()), planb=r(pb["lt_acc"].mean()), diff=r(pb["lt_acc"].mean() - d2["lt_acc"].mean()), ci95=r(ci(lambda ix: pb["lt_acc"][ix].mean() - d2["lt_acc"][ix].mean(), idx)))
        pl["lt_mean_anom_rmse_K"] = dict(d2=r(np.sqrt(d2["lt_mse"].mean())), planb=r(np.sqrt(pb["lt_mse"].mean())), ci95_diff=r(ci(lambda ix: np.sqrt(pb["lt_mse"][ix].mean()) - np.sqrt(d2["lt_mse"][ix].mean()), idx)))
        for b, sl in BINS.items():
            fb = lambda d, k, ix: d[f"{k}_freq_mem"][ix][:, sl].sum() / max(d[f"{k}_freq_true"][ix][:, sl].sum(), 1e-12)
            pl[b] = dict(
                crps=dict(d2=r(d2["crps_T"][:, sl].mean()), planb=r(pb["crps_T"][:, sl].mean()), ci95_diff=r(ci(lambda ix: pb["crps_T"][ix][:, sl].mean() - d2["crps_T"][ix][:, sl].mean(), idx))),
                acc=dict(d2=r(d2["acc_T"][:, sl].mean()), planb=r(pb["acc_T"][:, sl].mean()), ci95_diff=r(ci(lambda ix: pb["acc_T"][ix][:, sl].mean() - d2["acc_T"][ix][:, sl].mean(), idx))),
                ssr=dict(d2=e1["skill"]["d2"]["bins"][b]["ssr_T"], planb=e1["skill"]["planb"]["bins"][b]["ssr_T"]),
                cold_freq_bias=dict(d2=r(fb(d2, "cold", al)), planb=r(fb(pb, "cold", al)), ci95_diff=r(ci(lambda ix: fb(pb, "cold", ix) - fb(d2, "cold", ix), idx))),
                warm_freq_bias=dict(d2=r(fb(d2, "warm", al)), planb=r(fb(pb, "warm", al)), ci95_diff=r(ci(lambda ix: fb(pb, "warm", ix) - fb(d2, "warm", ix), idx))),
                brier_cold=dict(d2=r(d2["bs_cold"][:, sl].mean(), 5), planb=r(pb["bs_cold"][:, sl].mean(), 5), ci95_diff=r(ci(lambda ix: pb["bs_cold"][ix][:, sl].mean() - d2["bs_cold"][ix][:, sl].mean(), idx), 5)),
                brier_warm=dict(d2=r(d2["bs_warm"][:, sl].mean(), 5), planb=r(pb["bs_warm"][:, sl].mean(), 5), ci95_diff=r(ci(lambda ix: pb["bs_warm"][ix][:, sl].mean() - d2["bs_warm"][ix][:, sl].mean(), idx), 5)))
        pl["cold_wave_first_block"] = dict(d2=coldwave(d2), planb=coldwave(pb))
        e3["planb_vs_d2"] = pl
    M["exp3"] = e3

    # ------------------------------------------------ context ------------------------------------------------
    M["data"] = json.load(open(os.path.join(C.dir_prep, "stats.json")))
    M["eval_thresholds"] = {k: r(v) for k, v in es.thresholds.items()}
    up = {}
    f = os.path.join(C.dir_runs, "upstream", "log.json")
    if os.path.exists(f):
        lg = json.load(open(f))
        up["final_train"] = {k: r(v) for k, v in lg[-1].items() if isinstance(v, float)}
        up["val_history"] = [dict(step=x["step"], stage=x["stage"], **{k: r(v) for k, v in x["val"].items()}) for x in lg if "val" in x]
        up["trn_history"] = [dict(step=x["step"], stage=x["stage"], **{k: r(v) for k, v in x["trn"].items()}) for x in lg if "trn" in x]   # same protocol, training windows
        up["train_seconds"] = r(lg[-1]["time"], 1)
    selection = lambda run: (json.load(open(os.path.join(C.dir_runs, run, "config.json"))).get("selection") if os.path.exists(os.path.join(C.dir_runs, run, "config.json")) else None)
    up["selection"] = selection("upstream")                    # None: a v2 checkpoint (final step)
    hf = os.path.join(C.dir_frozen, "latent_health.json")
    if os.path.exists(hf):
        lh = json.load(open(hf))
        if C.eval_split != "test":                                 # a selection run reports nothing that was computed from test-year data
            lh = {k: v for k, v in lh.items() if not (k.startswith("rollout_lead") or k.endswith("_test"))}
            if "latent_error" in lh:
                lh["latent_error"] = {k: v for k, v in lh["latent_error"].items() if k != "test"}
        up["latent_health"] = lh
    S = np.asarray(es.fd.S[es.sel], dtype=np.float32) * es.prep.sig_A
    Sref = es.prep.sref(es.t_all[:, 1:])
    up["seasonal_branch_rmse_vs_Sref_K"] = r(np.sqrt((sp.area * ((S - Sref) ** 2).mean((0, 1))).sum()))
    up["seasonal_branch_rmse_by_lead_K"] = r(np.sqrt((sp.area * ((S - Sref) ** 2).mean(0)).sum((-2, -1))))
    M["upstream"] = up
    dec = {}
    for f in sorted(glob.glob(os.path.join(C.dir_runs, "*", "log.json"))):
        nm = os.path.basename(os.path.dirname(f))
        if nm != "upstream":
            lg = json.load(open(f))
            dec[nm] = dict(steps=lg[-1]["step"] + 1, train_seconds=r(lg[-1]["time"], 1), final={k: r(v) for k, v in lg[-1].items() if isinstance(v, float) and k not in ("lr", "time")},
                           val_history=[[x["step"], r(x["val"])] for x in lg if "val" in x], trn_history=[[x["step"], r(x["trn"])] for x in lg if "trn" in x],
                           selection=selection(nm))
    M["decoder_training"] = dec
    json.dump(M, open(os.path.join(C.dir_res, "metrics.json"), "w"), indent=1)
    print(f"wrote {os.path.join(C.dir_res, 'metrics.json')}")


if __name__ == "__main__":
    script_args(__doc__)
    banner("aggregate")
    main()
