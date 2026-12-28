"""Figures from WORK/seed{S}/results/metrics.json (static PNG, light surface).

  exp1_block_flow_overview.png   (a) skill by lead  (b) spatial power spectrum  (c) block-boundary seams  (d) residual vs error
  exp2_exp3_hypotheses.png       pathway attribution (Hypothesis 01), cross-year latent swap + Plan-B check (Hypothesis 02)

Colour follows the entity everywhere (validated categorical slots; adjacent pairs checked for colour-vision deficiency):
  D0 blue, D1 orange, D2 aqua, latent-only yellow, weather-only magenta, Plan-B green, D3-anchor violet, D2-cdrop red;
  truth and highlights = ink, references = grey.  D3-anchor is drawn wherever its results exist.

Usage: python src/make_figures.py  + common flags
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from config import C, script_args

COL = dict(d0="#257de0", d1="#f47230", d2="#00b894", zonly="#f2a600", conly="#ee7fac", planb="#008a17", d3_anchor="#6a4ce2", d2_cdrop="#ec4647",
           truth="#191919", ref="#9c9c9c")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = dict(d0="D0 deterministic", d1="D1 independent block-FM", d2="D2 conditioned block-FM", zonly="latent only (Z)", conly="preceding weather only (C)", planb="D2 + Plan-B",
            d3_anchor="D3 anchored residual block-FM", d2_cdrop="D2 + context dropout")
SHORT = dict(d0="D0", d1="D1", d2="D2", d3_anchor="D3", d2_cdrop="D2-cdrop", planb="Plan-B")
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "font.family": "DejaVu Sans"})
DASH, DOT, DASHDOT = (0, (4, 2)), (0, (1, 1.5)), (0, (6, 2, 1.5, 2))


def title(ax, main, sub):
    ax.set_title(main, pad=22)
    ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", fontsize=9, color=INK2, va="bottom", ha="left")


def F(v, spec=".2f"):
    """Format a metric that may be missing (None / NaN) in degenerate runs such as the smoke test."""
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def nz(v):
    return np.nan if v is None else v


def days(b):
    """'d16_30' -> 'days 16-30'."""
    a, e = b[1:].split("_")
    return f"days {int(a)}-{int(e)}"


def sampler(e, j):
    """'Heun J = 3' / 'Euler J = 2' for an ensemble job."""
    s = e.get("sampler", {}).get(j)
    return f"{s['solver'].capitalize()} J = {s['steps']}" if s else ""


def high_j(sw, name):
    """Best-resolved Euler entry of the ODE sweep of `name` ('J8'), or None."""
    js = sorted(int(k[1:]) for k in sw.get(name, {}) if k.startswith("J") and k[1:].isdigit() and int(k[1:]) > 2)
    return (f"J{js[-1]}", js[-1]) if js else (None, None)


def fig1(M, raw_dir, out):
    e = M["exp1"]; K = M["config"]["k_hor"]; BT = e["boundary_tau"]; B1, B2, B3 = e["bins"]
    lead = np.arange(1, K + 1)
    sw = e.get("euler_step_sweep", {})
    series = [j for j in ("d0", "d1", "d2", "d3_anchor") if j in e["skill"]]
    flows = [j for j in series if j != "d0"]
    kh, jh = high_j(sw, "d2")
    n_sw = sw.get("d2", {}).get("n_forecasts")
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 10.2))
    # (a) RMSE and CRPS by lead
    ax = axs[0, 0]
    for b in BT:
        ax.axvline(b + 0.5, color=GRID, lw=1.2, zorder=0)
    ax.plot(lead, e["skill"]["clim"]["rmse_T"], color=COL["ref"], lw=1.5, ls=":")
    ax.text(K + 0.3, e["skill"]["clim"]["rmse_T"][-1], "climatology\nRMSE", fontsize=8.5, color=INK2, va="center")
    if "climens" in e["skill"]:
        ax.plot(lead, e["skill"]["climens"]["crps_T"], color=COL["ref"], lw=1.5, ls=DASH)
        ax.text(K + 0.3, e["skill"]["climens"]["crps_T"][-1], "climatological\nensemble CRPS", fontsize=8.5, color=INK2, va="center")
    if kh:
        ax.plot(lead, sw["d2"][kh]["crps_T_by_lead"], color=COL["d2"], lw=1.3, ls=DOT)
    for j in series:
        ax.plot(lead, e["skill"][j]["rmse_T"], color=COL[j], lw=2)
        ax.plot(lead, e["skill"][j]["crps_T"], color=COL[j], lw=2, ls=DASH)
    ax.set_xlim(1, K); ax.set_xlabel("lead day"); ax.set_ylabel("T2m error (K)")
    h = [Line2D([], [], color=COL[j], lw=2, label=NAME[j] + (f" ({sampler(e, j)})" if sampler(e, j) else "")) for j in series]
    h += [Line2D([], [], color=INK2, lw=2, label="ensemble-mean RMSE"), Line2D([], [], color=INK2, lw=2, ls=DASH, label="CRPS (MAE for D0)")]
    if kh:
        h.append(Line2D([], [], color=COL["d2"], lw=1.3, ls=DOT, label=f"D2 CRPS at Euler J = {jh} ({n_sw} forecasts)"))
    ax.legend(handles=h, loc="lower right", fontsize=8.5, ncol=1)
    b3 = e["skill"]
    title(ax, "a  Skill by lead day", f"CRPS {days(B3)}: " + ", ".join(f"{SHORT[j]} {F(b3[j]['bins'][B3]['crps_T'])}" for j in series) + " K;  spread/skill "
          + ", ".join(f"{SHORT[j]} {F(b3[j]['bins'][B3].get('ssr_T'))}" for j in flows))
    # (b) zonal power spectrum, long leads
    ax = axs[0, 1]; k = np.arange(1, 33); s = e["spatial"]
    ax.loglog(k, np.array(s[series[0]]["spectrum_long_truth"])[1:], color=COL["truth"], lw=2, label="verifying truth")
    for j in series:
        ax.loglog(k, np.array(s[j]["spectrum_long_member"])[1:], color=COL[j], lw=2, label=NAME["d0"] if j == "d0" else f"{SHORT[j]} single member, {sampler(e, j)}")
    if kh:
        ax.loglog(k, np.array(sw["d2"][kh]["spectrum_long_member"])[1:], color=COL["d2"], lw=1.5, ls=DASH, label=f"D2 single member, Euler J = {jh}")
    cj = "d2_corr" if "d2_corr" in sw else "d2cn"                # vanilla D2 with a correlated prior: v2 spherical prior, else the v1 kernel
    kc, jc = high_j(sw, cj)
    if kc:
        ax.loglog(k, np.array(sw[cj][kc]["spectrum_long_member"])[1:], color=COL["d2"], lw=1.5, ls=DASHDOT,
                  label=f"D2 with the {'spherical' if cj == 'd2_corr' else 'v1'} correlated prior, Euler J = {jc}")
    ax.set_xlabel("zonal wavenumber (30-60 deg latitude bands)"); ax.set_ylabel("T2m anomaly power (K$^2$)")
    ax.legend(loc="lower left", fontsize=8.5)
    hf = lambda j: s[j]["power_ratio_member_k10_32"][B3]
    title(ax, f"b  Spatial power spectrum at {days(B3)}", "member / truth power at k>=10:  " + ", ".join(f"{SHORT[j]} {F(hf(j))}" for j in series))
    # (c) day-to-day increments: model / truth RMS by tau
    ax = axs[1, 0]; tau = np.arange(1, K); sm = e["seams"]
    for b in BT:
        ax.axvline(b, color=GRID, lw=6, zorder=0)
    ax.axhline(1.0, color=INK2, lw=1)
    for j in series:
        ax.plot(tau, np.array(sm[j]["inc_rms_ratio_by_tau"])[1:], color=COL[j], lw=2, marker="o", ms=3.5, label=f"{SHORT[j]}" + (f", {sampler(e, j)}" if sampler(e, j) else ""))
    for j in ("d1", "d2"):
        kj, jj = high_j(sw, j)
        if kj and j in series:
            ax.plot(tau, np.array(sw[j][kj]["seams"]["inc_rms_ratio_by_tau"])[1:], color=COL[j], lw=1.5, ls=DASH, label=f"{SHORT[j]}, Euler J = {jj}")
    ax.set_xlim(1, K - 1); ax.set_xlabel(r"day $\tau$ to $\tau$+1  (grey bars: block boundaries)")
    ax.set_ylabel("RMS day-to-day T2m change, model / truth")
    ax.set_ylim(0, 1.36 * max(1.12, ax.get_ylim()[1]))                                 # headroom for the legend above the data
    ax.legend(loc="upper right", fontsize=8.5, ncol=3, columnspacing=1.2, handlelength=1.8)
    title(ax, "c  Block-boundary seams", "boundary / interior excess: " + ", ".join(f"{SHORT[j]} {F(sm[j]['seam_excess'])} [{F(sm[j]['seam_excess_ci95'][0])}, {F(sm[j]['seam_excess_ci95'][1])}]" for j in series))
    # (d) member residual vs member error, block level (primary flow decoder: D3 if present, else D2, else D1)
    pj = next((j for j in ("d3_anchor", "d2", "d1") if j in series), None)
    ax = axs[1, 1]
    if pj is None:
        ax.axis("off")
        fig.tight_layout(h_pad=2.2, w_pad=2.0)
        fig.savefig(os.path.join(out, "exp1_block_flow_overview.png"), dpi=C.fig_dpi, facecolor="white")
        plt.close(fig)
        return
    d = np.load(os.path.join(raw_dir, f"{pj}.npz"))
    res, err, ext = np.sqrt(d["res2_blk_mem"]), np.sqrt(d["mse_blk_mem"]), d["ext_blk_true"]
    top = ext >= np.quantile(ext, 0.95)
    rs = np.random.default_rng(0); sub = rs.random(res.shape) < 0.35
    m_other = sub & ~top[:, None, :]
    ax.scatter(res[m_other], err[m_other], s=5, color=COL["ref"], alpha=0.35, linewidths=0, label="all (forecast, block, member) samples")
    ax.scatter(res[np.broadcast_to(top[:, None, :], res.shape)], err[np.broadcast_to(top[:, None, :], err.shape)], s=14, color=INK, alpha=0.8, edgecolors="white", linewidths=0.4,
               label="top-5% extreme verifying blocks")
    ax.set_xlabel("member coupled residual, RMS of normalised $R_{st}$ (truth = 1)"); ax.set_ylabel("member T2m RMSE over the block (K)")
    ax.legend(loc="upper right", fontsize=8.5, markerscale=1.6)
    rd = e["residual"][pj]
    title(ax, f"d  Physics residual vs forecast error ({SHORT[pj]} members)",
          f"Spearman within a forecast {F(rd.get('spearman_within_forecast_mean'), '+.2f')}, pooled {F(rd.get('spearman_pooled'), '+.2f')};  "
          f"truth $R_{{st}}$ {F(rd.get('truth_pointwise_residual_ratio_sharp'))}x in sharp-change cells")
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(os.path.join(out, "exp1_block_flow_overview.png"), dpi=C.fig_dpi, facecolor="white")
    plt.close(fig)


def fig2(M, out):
    e1, e2, e3 = M["exp1"], M["exp2"], M["exp3"]
    K = M["config"]["k_hor"]; B1, B2, B3 = e1["bins"]; lt0, lt1 = e2["lt_window_days"]; Me = e1["ensemble_size"]
    fig = plt.figure(figsize=(13.5, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[1.35, 1.0], hspace=0.66, wspace=0.22)
    # ---- left: pathway attribution (bar order chosen so that adjacent colours stay distinguishable) ----
    ax = fig.add_subplot(gs[:, 0])
    groups = [("cold_wave_first_block", "rmse_event_cells_K", "cold_wave_rmse", f"Short-term cold wave\n{days(B1)}, sharp-cooling cells"),
              ("regime_lt", "mean_anom_rmse_K", "regime_rmse", f"Long-term regime\ndays {lt0}-{lt1} mean anomaly")]
    order = [j for j in ("zonly", "conly", "d0", "d2", "d3_anchor") if j in e2]
    w = 0.8 / max(len(order), 4) - 0.02
    lab_p = dict(d0="latent only, deterministic decoder (D0)", zonly="latent pathway only (Z$_b$), block-FM", conly="preceding weather only (C$_{b-1}$), block-FM",
                 d2="combined (Z$_b$ + C$_{b-1}$), block-FM = D2", d3_anchor="D0 anchor + residual block-FM = D3")
    top = 1.0
    for g, (sec, key, cik, lab) in enumerate(groups):
        ref = nz(e2["clim"][sec][key]) or np.nan
        for p, j in enumerate(order):
            v = nz(e2[j][sec][key]) / ref; lo, hi = np.array([nz(c) for c in e2["ci95"][j][cik]]) / ref
            if not np.isfinite(v):
                continue
            lo, hi = (lo if np.isfinite(lo) else v), (hi if np.isfinite(hi) else v)
            x = g + (p - (len(order) - 1) / 2) * (w + 0.02)
            ax.bar(x, v, w, color=COL[j], label=lab_p[j] if g == 0 else None)
            ax.errorbar(x, v, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], color=INK, lw=1, capsize=3)
            ax.text(x, max(hi, v) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
            top = max(top, hi, v)
    ax.axhline(1.0, color=INK2, lw=1); ax.text(-0.53, 1.005, "climatology", fontsize=8.5, color=INK2, va="bottom", ha="left")
    ax.set_xticks([0, 1]); ax.set_xticklabels([g[3] for g in groups]); ax.set_ylabel("T2m RMSE relative to climatology (lower is better)")
    ax.set_ylim(0, top + 0.50); ax.set_xlim(-0.55, 1.55); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5, ncol=1)
    title(ax, "Hypothesis 01  Which pathway carries which horizon?", f"same {C.split_label} cases, M = {Me}; whiskers: 95% block-bootstrap intervals")
    # ---- right top: latent swap ----
    ax = fig.add_subplot(gs[0, 1]); lead = np.arange(1, K + 1)
    sw_series = [j for j in ("d0", "d2", "d3_anchor", "planb") if e3.get(f"swap_{j}") is not None]
    for j in sw_series:
        s = e3[f"swap_{j}"]
        ax.plot(lead, s["acc_orig_by_lead"], color=COL[j], lw=2); ax.plot(lead, s["acc_swap_by_lead"], color=COL[j], lw=2, ls=DASH)
    ax.axhline(0, color=INK2, lw=1); ax.set_xlim(1, K); ax.set_xlabel("lead day"); ax.set_ylabel("anomaly correlation (ACC)")
    h = [Line2D([], [], color=COL[j], lw=2, label=SHORT[j] if j != "planb" else "D2 + Plan-B") for j in sw_series]
    h += [Line2D([], [], color=INK2, lw=2, label="own-year latent (year A)"), Line2D([], [], color=INK2, lw=2, ls=DASH, label="swapped latent (same date, year B)")]
    ax.legend(handles=h, loc="upper right", fontsize=8.5, ncol=2)
    sub = "ACC drop when Z is swapped, " + days(B3) + ": " + ", ".join(f"{SHORT[j]} {F(nz(e3['swap_' + j][B3]['acc_orig']) - nz(e3['swap_' + j][B3]['acc_swap']), '+.3f')}"
                                                                    for j in sw_series if j != "planb") + "  (C$_0$, date, noise fixed)"
    title(ax, "Hypothesis 02  Cross-year same-date latent swap", sub)
    # ---- right bottom: Plan-B calibration check (only when Plan-B was run) ----
    ax = fig.add_subplot(gs[1, 1]); pl = e3.get("planb_vs_d2")
    if pl is not None:
        items = [("cold tail\nfrequency", "cold_freq_bias"), ("warm tail\nfrequency", "warm_freq_bias"), ("spread / skill", "ssr")]
        xs, top = [], 1.0
        for bi, bn in enumerate((B1, B3)):
            for g, (lab, key) in enumerate(items):
                x0 = bi * 3.6 + g
                for p, j in enumerate(("d2", "planb")):
                    v = pl[bn][key][j]
                    v = 0.0 if v is None or not np.isfinite(v) else v
                    ax.bar(x0 + (p - 0.5) * 0.36, v, 0.34, color=COL[j], label=NAME[j] if (g == 0 and bi == 0) else None)
                    ax.text(x0 + (p - 0.5) * 0.36, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
                    top = max(top, v)
                xs.append((x0, f"{lab}\n{days(bn)}"))
        ax.axhline(1.0, color=INK2, lw=1)
        ax.set_xticks([x for x, _ in xs]); ax.set_xticklabels([t for _, t in xs], fontsize=8)
        ax.set_ylabel("model / observed  (ideal = 1)"); ax.set_ylim(0, top + 0.45); ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", fontsize=8.5, ncol=2)
        cx = pl["cross_year_diff_corr"][B3]
        title(ax, "Plan-B adoption check: extreme-tail calibration", f"cross-year difference corr., {days(B3)}: Plan-B - D2 = {F(cx['diff'], '+.3f')} [{F(cx['ci95'][0], '+.3f')}, {F(cx['ci95'][1], '+.3f')}]")
    else:
        # spread / skill and tail-frequency calibration of the flow decoders instead
        t = e1["tails"]; series = [j for j in ("d2", "d3_anchor") if j in t and j in e1["skill"]]
        items = [("cold tail\nfrequency", lambda j, b: t[j][b]["cold_freq_bias"]), ("warm tail\nfrequency", lambda j, b: t[j][b]["warm_freq_bias"]),
                 ("spread / skill", lambda j, b: e1["skill"][j]["bins"][b].get("ssr_T"))]
        xs, top = [], 1.0
        for bi, bn in enumerate((B1, B3)):
            for g, (lab, fn) in enumerate(items):
                x0 = bi * 3.6 + g
                for p, j in enumerate(series):
                    v = fn(j, bn); v = 0.0 if v is None or not np.isfinite(v) else v
                    xb = x0 + (p - (len(series) - 1) / 2) * 0.36
                    ax.bar(xb, v, 0.34, color=COL[j], label=NAME[j] if (g == 0 and bi == 0) else None)
                    ax.text(xb, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
                    top = max(top, v)
                xs.append((x0, f"{lab}\n{days(bn)}"))
        ax.axhline(1.0, color=INK2, lw=1)
        ax.set_xticks([x for x, _ in xs]); ax.set_xticklabels([t_ for _, t_ in xs], fontsize=8)
        ax.set_ylabel("model / observed  (ideal = 1)"); ax.set_ylim(0, top + 0.45); ax.grid(axis="x", visible=False)
        if series:
            ax.legend(loc="upper right", fontsize=8.5, ncol=2)
        title(ax, "Calibration: tail frequencies and spread / skill", "ensemble tail-event frequency relative to observed, and spread / skill ratio")
    fig.savefig(os.path.join(out, "exp2_exp3_hypotheses.png"), dpi=C.fig_dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    M = json.load(open(os.path.join(C.dir_res, "metrics.json")))
    fig1(M, C.dir_raw, C.dir_res); fig2(M, C.dir_res)
    print(f"figures written to {C.dir_res}")


if __name__ == "__main__":
    script_args(__doc__)
    main()
