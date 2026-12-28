"""Evaluation set, forecast generators and per-forecast metrics (physical units, area-weighted).

The evaluation years are those of the config field eval_split: the test years (default) or, with --set eval_split=val,
the validation years.  The validation years are the place to choose step budgets, samplers and variants; nothing in
this module reads a test-year field when eval_split=val.
Evaluation inits are date-aligned across the evaluation years (the same calendar dates in every year) so that the
cross-year same-date latent swap (Experiment 3) can be run on exactly the forecasts used in Experiments 1-2.

Device split: forecasts are GENERATED on the compute device (bf16 trunks under --amp bf16); the ensembles are then moved
to the CPU as float32 and every metric, spherical derivative and physics residual is computed there in float32.
Sampling noise is drawn on the CPU from per-init seeds (common random numbers, identical on every device).
"""
import os
import numpy as np
import torch
import sphere as sp
from config import C
from data import Prep, DeviceData, harm_basis
from physics import Physics
from decoders import L_BLK, N_BLK, K_HOR
from train_decoder import FrozenData, load_decoder, resolve

BOUNDARY_TAU = C.boundary_tau               # increment tau -> tau+1 crosses a block boundary (tau = last day of a block)
LT, ST = slice(*C.lt), slice(0, L_BLK)      # "long-term regime" window (days 15-30 for K = 30) and the first block
MID = (np.abs(sp.lat_deg) >= 30) & (np.abs(sp.lat_deg) <= 60)


class EvalSet:
    def __init__(self, prep=None, device=None):
        """device=None -> metrics-only mode (no data on a compute device; used by aggregate.py)."""
        self.prep = prep or Prep(); p = self.prep
        self.split = C.eval_split                                                   # test | val
        self.phys = Physics(p, "cpu")                                               # metrics: CPU, float32
        self.device = torch.device(device) if device is not None else None
        if self.device is not None:
            self.dd = DeviceData(p, self.device)
            self.fd = FrozenData(p, self.dd, Physics(p, self.device), self.split)
        else:
            self.dd, self.fd = None, FrozenData(p, None, None, self.split)
        self._d0 = None                                                             # frozen D0 (anchor of D3), loaded on first use
        # ---- date-aligned inits: every date_stride-th calendar date, kept where >= 2 evaluation years provide it ----
        t0_all = self.fd.t0
        if len(t0_all) > 1 and int(np.diff(t0_all).max()) != 1:
            raise SystemExit(f"evaluation on the {C.split_label} years needs frozen latents at every init day, but {C.dir_frozen}/t0_{self.split}.npy "
                             f"has a stride of {int(np.diff(t0_all).max())} days (exported by the v2 code, or with --set val_stride > 1).\n"
                             f"  Re-export them: delete {C.dir_frozen}/latent_health.json and rerun run_all.sh (only the export stage is redone), "
                             f"or run  python src/export_latents.py  with the flags of this run.")
        cd, yr, ncal = p.caldate[t0_all], p.year[t0_all], p.stats["ncal"]
        grid = set(((int(cd[cd >= 0][0]) + C.date_stride * np.arange(int(np.ceil(ncal / C.date_stride)))) % ncal).tolist())
        on = np.array([c in grid for c in cd])
        n_years_with = {c: len(set(yr[on & (cd == c)].tolist())) for c in grid}
        self.sel = np.array([i for i in range(len(t0_all)) if on[i] and n_years_with[int(cd[i])] >= 2])
        assert len(self.sel) > 0, f"no date-aligned evaluation inits (the {C.split_label} split needs >= 2 years that are long enough for this context / horizon)"
        self.date, self.year = cd[self.sel], yr[self.sel]
        self.t0 = t0_all[self.sel]
        self.n = len(self.sel)
        tt = self.t0[:, None] + np.arange(1, K_HOR + 1)[None, :]
        self.t_all = np.concatenate([self.t0[:, None], tt], 1)                       # (n, K+1) days 0..K
        f = np.asarray(p.fields[self.t_all.reshape(-1)]).reshape(self.n, K_HOR + 1, 3, sp.H, sp.W)
        self.truth = torch.from_numpy(f[:, 1:].copy())                              # (n, K, 3, H, W) physical
        self.obs0 = torch.from_numpy(f[:, 0].copy())                                # (n, 3, H, W)
        self.clim = torch.from_numpy(np.stack([p.clim(self.t_all, c) for c in range(3)], 2))   # (n, K+1, 3, H, W)
        # ---- train-only event thresholds ----
        a, b = p.stats["splits"]["train"]
        ttr = np.arange(a, b)
        Atr = np.asarray(p.fields[a:b, 0]) - p.clim(ttr, 0)
        Xh = harm_basis(ttr.astype(np.float64), 1)
        self.var_coef = np.linalg.lstsq(Xh, (Atr ** 2).reshape(len(ttr), -1).astype(np.float64), rcond=None)[0]
        sig_tr = self.sig_loc(ttr)
        z = Atr / sig_tr
        wsub = np.broadcast_to(sp.area, z.shape)
        def wq(x, q):
            o = np.argsort(x.reshape(-1)); cw = np.cumsum(wsub.reshape(-1)[o]); return float(x.reshape(-1)[o][np.searchsorted(cw, q * cw[-1])])
        self.q_cold, self.q_warm, self.q_abs = wq(z[::3], 0.05), wq(z[::3], 0.95), wq(np.abs(z[::3]), 0.95)
        d1 = np.abs(np.diff(Atr, axis=0)) / sig_tr[:-1]
        self.q_sharp = wq(d1[::3], 0.99)
        win = np.lib.stride_tricks.sliding_window_view(Atr, L_BLK + 1, axis=0)       # (n-L, H, W, L+1)
        d5 = (win[..., 1:].min(-1) - win[..., 0]) / sig_tr[:-L_BLK]
        self.q_cw = wq(d5[::3], 0.05)
        self.sig0 = torch.from_numpy(self.sig_loc(self.t0)).float()                  # (n, H, W) local anomaly std at init
        self.sig = torch.from_numpy(self.sig_loc(self.t_all.reshape(-1)).reshape(self.n, K_HOR + 1, sp.H, sp.W)).float()
        self.thresholds = dict(q_cold=self.q_cold, q_warm=self.q_warm, q_abs=self.q_abs, q_sharp=self.q_sharp, q_cw=self.q_cw)

    def sig_loc(self, t):
        v = (harm_basis(np.asarray(t, dtype=np.float64), 1) @ self.var_coef).reshape(len(t), sp.H, sp.W)
        return np.sqrt(np.clip(v, 0.05, None)).astype(np.float32)

    # ---- inputs for the decoders (compute device) ----
    def latents(self, i, src=None):
        """Frozen latent rollout and seasonal branch for eval indices i (Z optionally taken from other inits `src`)."""
        return self.fd.latents(self.sel[i] if src is None else src, self.sel[i])

    def c0(self, i):
        return self.fd.c0(self.sel[i])

    def t0_dev(self, i):
        return self.dd.idx(self.t0[i])

    def anchor(self, Z, S, i):
        """Frozen D0 point forecast (B, K, 3, H, W) in normalised units for latents Z, seasonal branch S and eval inits i."""
        if self._d0 is None:
            self._d0 = load_decoder("d0", self.prep)
        return self._d0.forecast(Z, S, self.t0_dev(i))

    def noise(self, i, M):
        """Common random numbers: the same white noise for the same init across all models, conditioning variants and devices."""
        w = torch.cat([torch.randn(M, N_BLK, 3 * L_BLK, sp.H, sp.W, generator=torch.Generator().manual_seed(10_000 + int(k))) for k in i])
        return w.to(self.device)

    def to_phys(self, ens, S, i):
        """ens (B, M, K, 3, H, W) normalised, S (B, K, H, W) [sig_A units], eval indices i -> T, u, v (B, M, K, H, W) physical, CPU float32."""
        ens, S = ens.float().cpu(), S.float().cpu()
        return self.phys.to_phys(ens, (S * self.phys.sig_A)[:, None], torch.from_numpy(self.t_all[i][:, None, 1:]))


def load_model(tag, prep):
    return load_decoder(tag, prep)


@torch.no_grad()
def run_d0(model, es, i, z_src=None):
    Z, S = es.latents(i, z_src)
    B, d = len(i), Z.device
    lead = torch.arange(1, K_HOR + 1, device=d).repeat(B)
    t_day = (es.t0_dev(i)[:, None] + torch.arange(1, K_HOR + 1, device=d)[None, :]).flatten()
    y = model(Z.flatten(0, 1), S.flatten(0, 1), lead, t_day).reshape(B, 1, K_HOR, 3, sp.H, sp.W)
    return es.to_phys(y, S, i)


@torch.no_grad()
def run_flow(model, es, i, M=None, J=None, solver=None, drop_c0=False, drop_ctx=False, z_src=None):
    """Ensemble forecast with the model's sampler (defaults: config ode_solver / j_steps).  z_src: take the latents (and,
    for D3, the anchor computed from them) from other inits -- the cross-year swap; S_hat, C_0, date and noise stay."""
    M = M or C.m_ens
    Z, S = es.latents(i, z_src)
    anchor = es.anchor(Z, S, i) if model.anchor else None
    ens = model.sample_forecast(Z, S, es.c0(i), es.t0_dev(i), M=M, J=J, solver=solver, noise=es.noise(i, M), drop_c0=drop_c0, drop_ctx=drop_ctx, anchor=anchor)
    return es.to_phys(ens, S, i)


def wm(x, w):
    return (x * torch.as_tensor(w, dtype=x.dtype)).sum(dim=(-2, -1))


def zonal_spec(a):
    """Zonal power spectrum of anomalies averaged over mid-latitude rows: (..., H, W) -> (..., W//2+1)."""
    F_ = torch.fft.rfft(a[..., torch.from_numpy(MID), :], dim=-1)
    return (F_.real ** 2 + F_.imag ** 2).mean(dim=-2) / sp.W ** 2


@torch.no_grad()
def metrics(es, i, T, u, v, full=True):
    """Per-forecast metrics for eval indices i.  T, u, v: (B, M, K, H, W) physical ensembles on the CPU (M = 1 for deterministic)."""
    ph, area, ws = es.phys, sp.area, sp.w_safe
    B, M = T.shape[:2]
    tr = es.truth[i]; Tt, ut, vt = tr[:, :, 0], tr[:, :, 1], tr[:, :, 2]
    cl = es.clim[i]; clT = cl[:, 1:, 0]
    sig = es.sig[i]
    o = {}
    Tm = T.mean(1)
    o["mse_T"] = wm((Tm - Tt) ** 2, area)
    fa, oa = Tm - clT, Tt - clT
    o["acc_T"] = wm(fa * oa, area) / torch.sqrt(wm(fa ** 2, area) * wm(oa ** 2, area) + 1e-12)
    o["mse_uv"] = 0.5 * (wm((u.mean(1) - ut) ** 2, area) + wm((v.mean(1) - vt) ** 2, area))
    mae = wm((T - Tt[:, None]).abs(), area).mean(1)
    if M > 1:
        srt = torch.sort(T, dim=1).values
        coef = (2 * torch.arange(M) - M + 1).float().view(1, M, 1, 1, 1)
        o["crps_T"] = mae - wm((srt * coef).sum(1), area) / (M * (M - 1))
        o["var_T"] = wm(T.var(dim=1, unbiased=True), area)
    else:
        o["crps_T"] = mae; o["var_T"] = torch.zeros_like(mae)
    o["mse_mem"] = wm((T - Tt[:, None]) ** 2, area)                                   # (B, M, K)
    # time-mean anomaly skill: second half of the horizon ("lt", days 15-30 for K = 30) and the first block ("st")
    for nm, sl in (("lt", LT), ("st", ST)):
        f_, o_ = fa[:, sl].mean(1), oa[:, sl].mean(1)
        o[f"{nm}_mse"] = wm((f_ - o_) ** 2, area)
        o[f"{nm}_acc"] = wm(f_ * o_, area) / torch.sqrt(wm(f_ ** 2, area) * wm(o_ ** 2, area) + 1e-12)
        o[f"{nm}_crps_daily"] = o["crps_T"][:, sl].mean(1)
    if not full:
        return {k: x.numpy() for k, x in o.items()}
    # ---- spatial fidelity: member 0 (a single realisation), ensemble mean, truth ----
    am, a0 = Tm - clT, T[:, 0] - clT
    sge, sle = ph.sge_sle(T[:, 0], Tt); o["sge2_mem"], o["sle2_mem"] = sge, sle
    sge, sle = ph.sge_sle(Tm, Tt); o["sge2_mean"], o["sle2_mean"] = sge, sle
    for nm, a_ in (("mem", a0), ("mean", am), ("true", oa)):
        gx, gy = sp.grad_h(a_)
        o[f"grad2_{nm}"] = wm(gx ** 2 + gy ** 2, ws)
        o[f"spec_{nm}"] = zonal_spec(a_)
    # ---- day-to-day increments (seams): sequence [obs day 0, days 1..K] ----
    T0 = es.obs0[i][:, 0]
    seq = torch.cat([T0[:, None, None].expand(B, M, 1, sp.H, sp.W), T], 2)
    inc = seq[:, :, 1:] - seq[:, :, :-1]                                            # (B, M, K, H, W), index tau = 0..K-1
    seq_t = torch.cat([T0[:, None], Tt], 1); inc_t = seq_t[:, 1:] - seq_t[:, :-1]
    clinc = cl[:, 1:, 0] - cl[:, :-1, 0]
    o["inc2_mem"] = wm(inc ** 2, area).mean(1); o["inc2_true"] = wm(inc_t ** 2, area)
    o["incerr2"] = wm((inc - inc_t[:, None]) ** 2, area).mean(1)
    thr = es.q_sharp * sig[:, :-1]
    o["sharp_mem"] = wm(((inc - clinc[:, None]).abs() > thr[:, None]).float(), area).mean(1)
    o["sharp_true"] = wm(((inc_t - clinc).abs() > thr).float(), area)
    # ---- coupled residual, member level, K day pairs (pair tau = days tau -> tau+1) ----
    tfull = torch.from_numpy(es.t_all[i])
    u0, v0 = es.obs0[i][:, 1], es.obs0[i][:, 2]
    useq = torch.cat([u0[:, None, None].expand(B, M, 1, sp.H, sp.W), u], 2); vseq = torch.cat([v0[:, None, None].expand(B, M, 1, sp.H, sp.W), v], 2)
    R = ph.couple_residual(seq, useq, vseq, tfull[:, None].expand(B, M, K_HOR + 1))
    o["res_mem"] = torch.sqrt(wm(R ** 2, ws))                                         # (B, M, K)
    Rt = ph.couple_residual(seq_t, torch.cat([u0[:, None], ut], 1), torch.cat([v0[:, None], vt], 1), tfull)
    o["res_true"] = torch.sqrt(wm(Rt ** 2, ws))
    # ---- extremes: standardised anomalies ----
    zt = oa / sig[:, 1:]; zm = (T - clT[:, None]) / sig[:, None, 1:]
    cold_t, warm_t, ext_t = (zt < es.q_cold).float(), (zt > es.q_warm).float(), (zt.abs() > es.q_abs).float()
    pc, pw_ = (zm < es.q_cold).float().mean(1), (zm > es.q_warm).float().mean(1)
    o["cold_freq_mem"], o["cold_freq_true"] = wm(pc, area), wm(cold_t, area)
    o["warm_freq_mem"], o["warm_freq_true"] = wm(pw_, area), wm(warm_t, area)
    o["bs_cold"], o["bs_warm"] = wm((pc - cold_t) ** 2, area), wm((pw_ - warm_t) ** 2, area)
    # reliability table for the cold event (probability bins 0, 1/M, ..., 1), accumulated with area weights
    aw = torch.as_tensor(area, dtype=torch.float32)
    bins = torch.round(pc * M).long()
    rel_n = torch.zeros(B, M + 1); rel_o = torch.zeros(B, M + 1)
    for k in range(M + 1):
        mk = (bins == k).float() * aw
        rel_n[:, k] = mk.sum(dim=(1, 2, 3)); rel_o[:, k] = (mk * cold_t).sum(dim=(1, 2, 3))
    o["rel_n"], o["rel_o"] = rel_n, rel_o
    # truth residual inside vs outside extreme / sharp-change cells (pairs use target-day flags)
    wsf = torch.as_tensor(ws, dtype=torch.float32)
    sharp_t = ((inc_t - clinc).abs() > thr).float()
    for nm, fl in (("ext", ext_t), ("sharp", sharp_t)):
        o[f"rt2_{nm}_in"] = (Rt ** 2 * fl * wsf).sum(dim=(-2, -1)); o[f"rt2_{nm}_in_w"] = (fl * wsf).sum(dim=(-2, -1))
        o[f"rt2_{nm}_out"] = (Rt ** 2 * (1 - fl) * wsf).sum(dim=(-2, -1)); o[f"rt2_{nm}_out_w"] = ((1 - fl) * wsf).sum(dim=(-2, -1))
    # ---- block-level member diagnostics for the Best-of-M guardrail ----
    blk = lambda x: x.reshape(x.shape[:-1] + (N_BLK, L_BLK)).mean(-1)
    o["res2_blk_mem"] = blk(wm(R ** 2, ws)); o["mse_blk_mem"] = blk(o["mse_mem"])
    o["ext_blk_mem"] = blk(wm((zm.abs() > es.q_abs).float(), area)); o["ext_blk_true"] = blk(wm(ext_t, area))
    o["absz_blk_mem"] = blk(wm(zm.abs(), area)); o["absz_blk_true"] = blk(wm(zt.abs(), area))
    o["res2_blk_true"] = blk(wm(Rt ** 2, ws))
    # ---- Experiment 2: sharp-cooling (cold-wave onset) cells within the first block ----
    A0 = T0 - cl[:, 0, 0]
    drop_t = (oa[:, :L_BLK] - A0[:, None]).min(1).values / es.sig0[i]
    ev = (drop_t < es.q_cw).float()
    drop_m = ((T[:, :, :L_BLK] - clT[:, None, :L_BLK]) - A0[:, None, None]).min(2).values / es.sig0[i][:, None]       # (B, M, H, W)
    drop_mean = (am[:, :L_BLK] - A0[:, None]).min(1).values / es.sig0[i]
    wev = ev * aw
    o["cw_w"] = wev.sum(dim=(-2, -1))
    o["cw_se"] = (((Tm[:, :L_BLK] - Tt[:, :L_BLK]) ** 2).mean(1) * wev).sum(dim=(-2, -1))
    crps_map = (T[:, :, :L_BLK] - Tt[:, None, :L_BLK]).abs().mean(1)
    if M > 1:
        crps_map = crps_map - (srt[:, :, :L_BLK] * coef).sum(1) / (M * (M - 1))
    o["cw_crps"] = (crps_map.mean(1) * wev).sum(dim=(-2, -1))
    o["cw_drop_true"] = (drop_t * wev).sum(dim=(-2, -1)); o["cw_drop_mem"] = (drop_m.mean(1) * wev).sum(dim=(-2, -1)); o["cw_drop_mean"] = (drop_mean * wev).sum(dim=(-2, -1))
    pe = (drop_m < es.q_cw).float().mean(1)
    o["cw_hit"] = (pe * wev).sum(dim=(-2, -1))
    o["cw_fa"] = (pe * (1 - ev) * aw).sum(dim=(-2, -1)); o["cw_fa_w"] = ((1 - ev) * aw).sum(dim=(-2, -1))
    o["cw_bs"] = wm((pe - ev) ** 2, area)
    return {k: x.numpy() for k, x in o.items()}


def run_all(es, fn, batch=None, full=True, log=None):
    """Apply a forecast generator fn(index array) -> (T, u, v) to all eval inits and stack the metrics."""
    acc, batch = {}, batch or C.eval_bs
    for s in range(0, es.n, batch):
        i = np.arange(s, min(s + batch, es.n))
        m = metrics(es, i, *fn(i), full=full)
        for k, x in m.items():
            acc.setdefault(k, []).append(x)
        if log and s % (batch * 5) == 0:
            print(f"   {log}: {s}/{es.n}", flush=True)
    return {k: np.concatenate(x) for k, x in acc.items()}
