"""Paper tables (LaTeX) for a three-seed run, generated from the light result files that run_all.sh copies (metrics_*, horizons_*,
multiseed_summary*, stage_times_*).  Plain tabular, no extra LaTeX packages.

  python scripts/make_paper_tables.py results_v3 results_v3/paper_tables.tex

Needs the test-year and the validation-year files of seeds 0, 1, 2 (stage_times_seed{S}.tsv copied by hand from work*/seed{S}/logs/)."""
import json, sys, statistics as st
R, OUT = sys.argv[1], sys.argv[2]
SEEDS = (0, 1, 2)
S = {sp: json.load(open(f"{R}/multiseed_summary{'' if sp == 'test' else '_val'}.json")) for sp in ("test", "val")}
M = {sp: [json.load(open(f"{R}/metrics{'' if sp == 'test' else '_val'}_seed{s}.json")) for s in SEEDS] for sp in ("test", "val")}
B = ("d01_05", "d06_15", "d16_30")
NAME = {"climens": "Clim.\\ ensemble", "clim": "Climatology", "persist": "Persistence", "d0": "D0", "d0lite": "D0-lite", "d1": "D1", "d2": "D2", "conly": "C-only",
        "d2_corr": "D2-corr", "d2_cdrop": "D2-cdrop", "d3_anchor": "D3-anchor", "d3_anchor_nophys": "D3-anchor, no phys.", "d2_cdrop_noctx": "D2-cdrop, no ctx.",
        "d3_anchor_noctx": "D3-anchor, no ctx."}
ROWS = ["climens", "d0", "d1", "d2", "conly", "d2_corr", "d2_cdrop", "d3_anchor", "d3_anchor_nophys", "d2_cdrop_noctx", "d3_anchor_noctx"]


def pm(o, nd=2):
    return "--" if o is None or o.get("mean") is None else f"{o['mean']:.{nd}f}\\,$\\pm$\\,{o['std']:.{nd}f}"


def ms(xs, nd=3):
    xs = [x for x in xs if x is not None]
    return "--" if not xs else (f"{st.mean(xs):.{nd}f}" if len(xs) == 1 else f"{st.mean(xs):.{nd}f}\\,$\\pm$\\,{st.stdev(xs):.{nd}f}")


def ci(p, nd=3):
    return f"${p['diff']:+.{nd}f}$ [{p['ci95'][0]:+.{nd}f}, {p['ci95'][1]:+.{nd}f}]"


def prod_table(sp, label):
    s = S[sp]
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         rf"\caption{{Block-flow decoders on the {'test years (2019--2022, 195 forecasts)' if sp == 'test' else 'validation years (2016--2018, 142 forecasts)'}: "
         r"mean $\pm$ s.d.\ over three training seeds; 10 members, Heun 16. CRPS is the fair estimator (D0: MAE). SSR: spread/skill. "
         r"LW-ACC: ACC of the mean anomaly of days 15--30. Seam: boundary/interior day-to-day change relative to the truth (truth = 1). "
         r"Sampler: seeds in which Heun 16 agrees with Heun 32. Units: K.}", rf"\label{{{label}}}",
         r"\begin{tabular}{lccccccc}", r"\hline",
         r"Model & CRPS 1--5 & CRPS 6--15 & CRPS 16--30 & RMSE 16--30 & SSR 16--30 & LW-ACC & Seam \\", r"\hline"]
    for j in ROWS:
        o = s["models"].get(j)
        if o is None:
            continue
        L.append(f"{NAME[j]} & {pm(o['d01_05']['crps_T'])} & {pm(o['d06_15']['crps_T'])} & {pm(o['d16_30']['crps_T'])} & {pm(o['d16_30']['rmse_T'])} & "
                 f"{pm(o['d16_30']['ssr_T']) if j != 'd0' else '--'} & {pm(o['lt_acc'])} & {pm(o['seam_excess'])} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return L


def contrast_table():
    pairs = [("d2_minus_climens", "D2 $-$ clim.\\ ensemble"), ("conly_minus_climens", "C-only $-$ clim.\\ ensemble"), ("d3_anchor_minus_climens", "D3-anchor $-$ clim.\\ ensemble"),
             ("d2_minus_conly", "D2 $-$ C-only"), ("d2_corr_minus_d2", "D2-corr $-$ D2"), ("d3_anchor_minus_d2_cdrop", "D3-anchor $-$ D2-cdrop"),
             ("d2_cdrop_minus_d2_corr", "D2-cdrop $-$ D2-corr"), ("d3_anchor_minus_d3_anchor_nophys", "D3-anchor $-$ no phys.")]
    L = [r"\begin{table}[t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{Paired contrasts A $-$ B of the fair CRPS (K), averaged over seeds, with 95\,\% moving-block bootstrap intervals over forecasts (6-week blocks; "
         r"seed variation not included). Negative: A better. Test years; validation years for days 16--30 in the last column. The pairs isolate the effect of the "
         r"spherical prior (D2-corr $-$ D2), the residual anchor (D3-anchor $-$ D2-cdrop), context dropout (D2-cdrop $-$ D2-corr), the terminal-state physics "
         r"terms (D3-anchor $-$ no phys.) and the latent (D2 $-$ C-only).}", r"\label{tab:v3_contrasts}",
         r"\begin{tabular}{lcccc}", r"\hline", r"A $-$ B & 1--5 & 6--15 & 16--30 & 16--30, validation \\", r"\hline"]
    for k, nm in pairs:
        t, v = S["test"]["paired"][k], S["val"]["paired"][k]
        L.append(f"{nm} & {ci(t['d01_05']['crps_T'])} & {ci(t['d06_15']['crps_T'])} & {ci(t['d16_30']['crps_T'])} & {ci(v['d16_30']['crps_T'])} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return L


def sweep_table():
    keys = ["J2", "J4", "J8", "H2", "H3", "H4", "H8", "H16", "H32"]
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Sampler sweep, days 16--30, test years: spread/skill ratio / fair CRPS (K), mean over three seeds (every second init). "
         r"J$n$: Euler with $n$ steps; H$n$: Heun with $n$ steps. Every decoder was trained with Heun 4 samples in its terminal-state terms, except "
         r"D3-anchor without physics terms, which has no loss through the sampler.}", r"\label{tab:v3_sweep}",
         r"\begin{tabular}{l" + "c" * len(keys) + "}", r"\hline", "Model & " + " & ".join(keys) + r" \\", r"\hline"]
    W = [m["exp1"]["euler_step_sweep"] for m in M["test"]]
    for j in ("d2", "conly", "d1", "d2_corr", "d3_anchor", "d3_anchor_nophys"):
        cells = []
        for k in keys:
            if k in W[0][j]:
                ssr = st.mean(w[j][k]["d16_30"]["ssr_T"] for w in W); crps = st.mean(w[j][k]["d16_30"]["crps_T"] for w in W)
                cells.append(f"{ssr:.2f}/{crps:.2f}")
            else:
                cells.append("--")
        L.append(f"{NAME[j]} & " + " & ".join(cells) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return L


def swap_table():
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Cross-year same-date latent swap and difference skill, test years (mean $\pm$ s.d.\ over seeds). Year A: the year of the forecast; "
         r"year B: the test year on the same date whose 30-day mean anomaly differs most. Columns 2--5: ACC of the days 15--30 mean anomaly. "
         r"Last column: pattern correlation of forecast differences between two years on the same date with the observed differences "
         r"(267 pairs, days 16--30), which removes anything common to the test years, such as the warming offset.}", r"\label{tab:v3_swap}",
         r"\begin{tabular}{lccccc}", r"\hline",
         r"Model & own, vs A & B's latent, vs A & B's latent, vs B & own, vs B & Difference skill \\", r"\hline"]
    for j in ("d0", "d1", "d2", "d2_cdrop", "d3_anchor", "d3_anchor_nophys"):
        Ls = [m["exp3"][f"swap_{j}"]["lt_mean_anomaly"] for m in M["test"]]
        X = [m["exp3"]["cross_year_difference"][j]["d16_30"]["corr"] for m in M["test"]]
        L.append(f"{NAME[j]} & {ms([l['acc_orig'] for l in Ls], 2)} & {ms([l['acc_swap'] for l in Ls], 2)} & {ms([l['acc_swapped_vs_yearB_truth'] for l in Ls], 2)} & "
                 f"{ms([l['acc_orig_vs_yearB_truth'] for l in Ls], 2)} & {ms(X, 3)} \\\\")
    X = [m["exp3"]["cross_year_difference"]["conly"]["d16_30"]["corr"] for m in M["test"]]
    L.append(f"C-only & -- & -- & -- & -- & {ms(X, 3)} \\\\")
    L.append(f"Clim.\\ ensemble & {S['test']['models']['climens']['lt_acc']['mean']:.2f} & -- & -- & -- & -- \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return L


def structure_table():
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Structure of the ensemble members, days 16--30, test years (mean over seeds; truth = 1). Gradient: RMS spatial gradient. "
         r"Power: zonal power spectrum in wavenumber bands. Day-to-day: RMS change between consecutive days inside a block.}", r"\label{tab:v3_structure}",
         r"\begin{tabular}{lccccc}", r"\hline", r"Model & Gradient & Power $k$=1--3 & $k$=4--9 & $k\geq10$ & Day-to-day \\", r"\hline"]
    for j in ("climens", "d0", "d1", "d2", "conly", "d2_corr", "d2_cdrop", "d3_anchor", "d3_anchor_nophys"):
        sp = [m["exp1"]["spatial"][j] for m in M["test"]]
        ch = [m["exp1"]["chain"].get(j, {}).get("member_inc_ratio_long") for m in M["test"]]
        g = lambda k: ms([x[k]["d16_30"] for x in sp], 2)
        L.append(f"{NAME[j]} & {g('grad_ratio_member')} & {g('power_ratio_member_k01_03')} & {g('power_ratio_member_k04_09')} & {g('power_ratio_member_k10_32')} & {ms(ch, 2)} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return L


def horizon_table():
    H = {sp: [json.load(open(f"{R}/horizons{'' if sp == 'test' else '_val'}_seed{s}.json")) for s in SEEDS] for sp in ("test", "val")}
    h0 = H["test"][0]
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Recursive rollout of the frozen upstream beyond the 30-day training horizon, test years (mean over seeds; 184 forecasts). "
         r"RMSE (K) and ACC of daily T2m at four leads; validation years in brackets for 90 days.}", r"\label{tab:v3_horizons}",
         r"\begin{tabular}{lcccccccc}", r"\hline", r"Model & \multicolumn{4}{c}{RMSE} & \multicolumn{4}{c}{ACC} \\",
         r" & 1 d & 7 d & 30 d & 90 d & 1 d & 7 d & 30 d & 90 d \\", r"\hline"]
    return L, H


def main():
    L = ["% Generated by scripts/make_paper_tables.py. Plain tabular, no extra packages.", ""]
    L += prod_table("test", "tab:production") + prod_table("val", "tab:production_val") + contrast_table() + sweep_table() + swap_table() + structure_table()
    hl, H = horizon_table()
    rows = [("climatology", "Climatology"), ("persistence", "Persistence"), ("pint_jepa_lite", "Rollout + lightweight decoder"), ("d0", "Rollout + D0 ($\\leq$ 30 d)")]
    for key, nm in rows:
        r = lambda sp, k, q: [h["models"][key]["at_k_eval"].get(k, {}).get(q) for h in H[sp]] if key in H[sp][0]["models"] else [None]
        cells = []
        for q in ("rmse_T", "acc_T"):
            for k in ("1", "7", "30", "90"):
                v = [x for x in r("test", k, q) if x is not None]
                c = "--" if not v else f"{st.mean(v):.{2 if q == 'rmse_T' else 3}f}"
                if k == "90" and v:
                    vv = [x for x in r("val", k, q) if x is not None]
                    c += f" [{st.mean(vv):.{2 if q == 'rmse_T' else 3}f}]"
                cells.append(c)
        hl.append(f"{nm} & " + " & ".join(cells) + r" \\")
    sb = [[h["seasonal_branch_rmse_vs_Sref_K"][k] for h in H["test"]] for k in ("1", "7", "30", "90")]
    hl += [r"\hline", r"\end{tabular}", r"\par\smallskip Seasonal branch against the harmonic reference: " + ", ".join(f"{st.mean(x):.2f}" for x in sb) + r" K at 1, 7, 30, 90 d.",
           r"\end{table}", ""]
    L += hl + timing_table()
    open(OUT, "w").write("\n".join(L))


def timing_table():
    T = {}
    for s in SEEDS:
        rows = [ln.split("\t") for ln in open(f"{R}/stage_times_seed{s}.tsv").read().split("\n") if ln.strip()]
        T[s] = rows
    up = [M["test"][i]["upstream"]["train_seconds"] / 60 for i in range(3)]
    dec = {j: [M["test"][i]["decoder_training"][j]["train_seconds"] / 60 for i in range(3)] for j in M["test"][0]["decoder_training"]}
    lat = M["test"][0]["exp1"]["latency"]
    L = [r"\begin{table}[t]", r"\centering\footnotesize",
         r"\caption{Measured cost on one NVIDIA L4 (24 GB, bf16), per training seed (mean over three seeds). Decoders were trained two at a time; "
         r"their times are wall times in that setting. Latency: one 30-day forecast with 10 members.}", r"\label{tab:timing}",
         r"\begin{tabular}{lr}", r"\hline", r"Stage & Time \\", r"\hline",
         f"Upstream, 4{{,}}000 steps & {st.mean(up):.1f} min \\\\",
         f"Latent export & {st.mean([float(r[1]) for s in (1, 2) for r in T[s] if r[0] == 'export']) / 60:.1f} min \\\\",
         f"Eight decoders, 10{{,}}000 steps each & {st.mean([sum(float(r[1]) for r in T[s] if r[0] == 'decoders' and float(r[1]) > 100) for s in SEEDS]) / 3600:.1f} h \\\\"]
    for j in ("d0", "d2", "conly", "d3_anchor", "d3_anchor_nophys"):
        L.append(f"\\quad {NAME[j]} & {st.mean(dec[j]):.1f} min \\\\")
    ev_val = [sum(float(r[1]) for r in T[s][:next(i for i, r in enumerate(T[s]) if r[0] == 'decoders' and float(r[1]) < 100)] if r[0] == 'eval') for s in SEEDS]
    ev_test = [sum(float(r[1]) for r in T[s][next(i for i, r in enumerate(T[s]) if r[0] == 'decoders' and float(r[1]) < 100):] if r[0] == 'eval') for s in SEEDS]
    L += [f"Evaluation, validation years (142 forecasts, all jobs) & {st.mean(ev_val) / 60:.0f} min \\\\",
          f"Evaluation, test years (195 forecasts, all jobs) & {st.mean(ev_test) / 60:.0f} min \\\\", r"\hline",
          f"Latency: upstream rollout, 30 days & {lat['upstream_rollout_ms']:.0f} ms \\\\", f"\\quad D0 & {lat['d0_ms']:.1f} ms \\\\",
          f"\\quad D2, Heun 4 / 16 / 32 & {lat['d2_heun_J4_M10_ms'] / 1000:.2f} / {lat['d2_heun_J16_M10_ms'] / 1000:.2f} / {lat['d2_heun_J32_M10_ms'] / 1000:.2f} s \\\\",
          f"\\quad D3-anchor, Heun 4 / 16 / 32 & {lat['d3_anchor_heun_J4_M10_ms'] / 1000:.2f} / {lat['d3_anchor_heun_J16_M10_ms'] / 1000:.2f} / {lat['d3_anchor_heun_J32_M10_ms'] / 1000:.2f} s \\\\",
          r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return L


main()
