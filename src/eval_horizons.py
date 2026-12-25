"""Extended deterministic rollout evaluation at the PINT-JEPA horizons (preprint Table 3): K_eval = 1, 7, 30, 90 (, 365) days.

The frozen upstream is rolled out recursively to max(K_eval) days from inits of the evaluation split (test years, or the
validation years with --set eval_split=val) that leave room for the whole rollout inside that split.  Every lead is decoded frame-wise with the upstream's lightweight decoder -- the one decoder without
a lead-time input, hence defined at any lead -- and scored against the training climatology and persistence.
Where a matched D0 checkpoint exists it is scored too, up to the training horizon k_hor (its lead embedding ends there).

Leads beyond k_hor are pure extrapolation of the recursive predictor: the model was trained on k_hor-day rollouts only.

Outputs (WORK/seed{S}/results/, or results_val/):  horizons.json (scores at K_eval and full per-lead curves),  horizons.md (table).
Usage: python src/eval_horizons.py [--k_eval 1 7 30 90 365] [--stride 7]  + common flags
"""
import os, json, warnings
import numpy as np
import torch
import sphere as sp
from config import C, mkdirs, banner, script_args
from data import Prep, DeviceData
from physics import Physics
from upstream import load_upstream


def wm(x, w):
    return (x * w).sum(dim=(-2, -1))


@torch.no_grad()
def main(k_eval=None, stride=7, verbose=True):
    k_eval = sorted(set(int(k) for k in (k_eval or C.k_eval)))
    Kmax, d = k_eval[-1], C.device
    prep = Prep(); phys_cpu = Physics(prep, "cpu"); dd = DeviceData(prep, d)
    a, b = prep.stats["splits"][C.eval_split]
    t0s = np.arange(a + C.l_ctx - 1, b - Kmax, stride)
    assert len(t0s) > 0, f"the {C.split_label} split ({b - a} days) is too short for a {Kmax}-day rollout after a {C.l_ctx}-day context"
    up = load_upstream()
    d0, norm = None, None
    f_d0, f_norm = os.path.join(C.dir_runs, "d0", "model.pt"), os.path.join(C.dir_frozen, "latent_norm.npz")
    if os.path.exists(f_d0) and os.path.exists(f_norm):
        from train_decoder import load_decoder
        d0 = load_decoder("d0", prep); z = np.load(f_norm)
        norm = (torch.as_tensor(z["mean_z"], device=d), float(z["gamma"]))
    area = torch.as_tensor(sp.area, dtype=torch.float32)
    acc = {}

    def add(name, T, u, v, Tt, ut, vt, clT, leads):
        """Accumulate per-forecast scores; T, u, v: (B, L, H, W) on the CPU for the lead indices `leads`."""
        fa, oa = T - clT, Tt - clT
        o = dict(mse_T=wm((T - Tt) ** 2, area), mae_T=wm((T - Tt).abs(), area), mse_uv=0.5 * (wm((u - ut) ** 2, area) + wm((v - vt) ** 2, area)),
                 cov=wm(fa * oa, area), vf=wm(fa ** 2, area), vo=wm(oa ** 2, area))
        for k, x in o.items():
            acc.setdefault(name, {}).setdefault(k, np.zeros((0, Kmax)))
            full = np.full((x.shape[0], Kmax), np.nan); full[:, leads] = x.numpy()
            acc[name][k] = np.concatenate([acc[name][k], full])

    bs = max(1, min(C.eval_bs, 4096 // Kmax + 1))
    for s in range(0, len(t0s), bs):
        t0n = t0s[s:s + bs]; B = len(t0n)
        t0 = dd.idx(t0n)
        t_ctx = t0[:, None] - torch.arange(C.l_ctx - 1, -1, -1, device=d)[None, :]
        zh = up.rollout(dd.X[t_ctx], t0, Kmax)                                         # (B, Kmax, N, D) float32, recursive
        ys, ss = [], []
        for c in range(0, Kmax, 32):                                                   # decode in lead chunks
            y, s_ = up.decode(zh[:, c:c + 32]); ys.append(y.float().cpu()); ss.append(s_.float().cpu())
        y, s_hat = torch.cat(ys, 1), torch.cat(ss, 1)
        t_all = t0n[:, None] + np.arange(0, Kmax + 1)[None, :]
        tt = torch.from_numpy(t_all[:, 1:])
        f = torch.from_numpy(np.asarray(prep.fields[t_all.reshape(-1)]).reshape(B, Kmax + 1, 3, sp.H, sp.W))
        Tt, ut, vt = f[:, 1:, 0], f[:, 1:, 1], f[:, 1:, 2]
        cl = torch.from_numpy(np.stack([prep.clim(t_all, c) for c in range(3)], 2))    # (B, Kmax+1, 3, H, W)
        clT, all_leads = cl[:, 1:, 0], np.arange(Kmax)
        T, u, v = phys_cpu.to_phys(y, s_hat * phys_cpu.sig_A, tt)
        add("pint_jepa_lite", T, u, v, Tt, ut, vt, clT, all_leads)
        add("climatology", cl[:, 1:, 0], cl[:, 1:, 1], cl[:, 1:, 2], Tt, ut, vt, clT, all_leads)
        pers = cl[:, 1:] + (f[:, :1] - cl[:, :1])                                      # anomaly persistence
        add("persistence", pers[:, :, 0], pers[:, :, 1], pers[:, :, 2], Tt, ut, vt, clT, all_leads)
        # seasonal branch against the harmonic reference
        Sref = torch.from_numpy(prep.sref(t_all[:, 1:]))
        acc.setdefault("_season", []).append(wm((s_hat * phys_cpu.sig_A - Sref) ** 2, area).numpy())
        if d0 is not None:
            Kd = min(C.k_hor, Kmax)
            Zn = (zh[:, :Kd] - norm[0]) / norm[1]
            yd = d0.forecast(Zn, up.dec.seasonal(zh[:, :Kd].flatten(0, 1)).reshape(B, Kd, sp.H, sp.W), t0).cpu()
            Td, ud, vd = phys_cpu.to_phys(yd, s_hat[:, :Kd] * phys_cpu.sig_A, tt[:, :Kd])
            add("d0", Td, ud, vd, Tt[:, :Kd], ut[:, :Kd], vt[:, :Kd], clT[:, :Kd], np.arange(Kd))
        if verbose and s % (10 * bs) == 0:
            print(f"   horizons: {s}/{len(t0s)}", flush=True)

    r = lambda x, nd=4: None if not np.isfinite(x) else round(float(x), nd)
    out = dict(k_eval=k_eval, k_train=C.k_hor, n_forecasts=int(len(t0s)), init_stride_days=stride, eval_split=C.eval_split, split_days=[int(a), int(b)], tier=prep.stats["tier"],
               note=f"leads > {C.k_hor} extrapolate the recursive predictor beyond its training horizon", models={})
    warnings.simplefilter("ignore", RuntimeWarning)                                  # all-NaN columns: D0 beyond its training horizon
    mse_c = np.nanmean(acc["climatology"]["mse_T"], 0)
    for name, m in acc.items():
        if name.startswith("_"):
            continue
        mse = np.nanmean(m["mse_T"], 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            accT = np.nanmean(m["cov"] / np.sqrt(m["vf"] * m["vo"] + 1e-12), 0) if name != "climatology" else np.zeros(Kmax)
            curves = dict(rmse_T=np.sqrt(mse), mae_T=np.nanmean(m["mae_T"], 0), acc_T=accT, rmse_uv=np.sqrt(np.nanmean(m["mse_uv"], 0)), skill_vs_clim=1 - mse / mse_c)
        out["models"][name] = {"at_k_eval": {str(k): {q: r(c[k - 1]) for q, c in curves.items()} for k in k_eval if np.isfinite(curves["rmse_T"][k - 1])},
                               "by_lead": {q: [r(x) for x in c] for q, c in curves.items()}}
    season = np.sqrt(np.concatenate(acc["_season"]).mean(0))
    out["seasonal_branch_rmse_vs_Sref_K"] = {str(k): r(season[k - 1]) for k in k_eval}
    mkdirs()
    json.dump(out, open(os.path.join(C.dir_res, "horizons.json"), "w"), indent=1)
    label = dict(climatology="Climatology", persistence="Persistence", pint_jepa_lite="PINT-JEPA rollout + lightweight decoder", d0=f"PINT-JEPA rollout + matched D0 (leads <= {C.k_hor})")
    cell = lambda name, k, q, nd: "–" if str(k) not in out["models"][name]["at_k_eval"] else format(out["models"][name]["at_k_eval"][str(k)][q], f".{nd}f")
    lines = [f"# Horizon evaluation ({C.split_label} split, {out['n_forecasts']} forecasts, data tier: {out['tier']}, seed {C.seed})", "",
             f"Recursive latent rollout of the frozen upstream; leads beyond {C.k_hor} days extrapolate past the training horizon.", "",
             "| Model | " + " | ".join(f"RMSE {k} d (K)" for k in k_eval) + " | " + " | ".join(f"ACC {k} d" for k in k_eval) + " |", "|---|" + "---|" * (2 * len(k_eval))]
    for name in ("climatology", "persistence", "pint_jepa_lite", "d0"):
        if name in out["models"]:
            lines.append(f"| {label[name]} | " + " | ".join(cell(name, k, "rmse_T", 2) for k in k_eval) + " | " + " | ".join(cell(name, k, "acc_T", 3) for k in k_eval) + " |")
    lines += ["", "Seasonal branch RMSE against the harmonic reference S_ref (K): " + ", ".join(f"{k} d: {out['seasonal_branch_rmse_vs_Sref_K'][str(k)]:.2f}" for k in k_eval), ""]
    open(os.path.join(C.dir_res, "horizons.md"), "w").write("\n".join(lines))
    if verbose:
        print("\n".join(lines))
    return out


if __name__ == "__main__":
    def build(p):
        p.add_argument("--k_eval", type=int, nargs="+", default=None, help="evaluation horizons in days (default: preset k_eval)")
        p.add_argument("--stride", type=int, default=7, help="days between inits")
    a = script_args(__doc__, build)
    banner("horizons")
    main(a.k_eval, a.stride)
