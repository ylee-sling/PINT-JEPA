"""Freeze the upstream PINT-JEPA, standardise its latents (VPA Section 4.5) and export frozen rollouts for the decoders.

Exports per split (memory-mapped .npy, float16):
  Z_{split}.npy   (n, K, N, D)   latent rollout Z_hat_{t+1:t+K}, standardised  z~ = (z - mean_Z) / gamma*
  S_{split}.npy   (n, K, H, W)   frozen deterministic seasonal branch S_hat = D^S_psi(Z_hat), in units of sig_A
  t0_{split}.npy  (n,)           init day indices
gamma* = sqrt(mean_j Var(Z_j) + eps) and mean_Z come from TRAIN rollouts only (every 8th init, first pass).
The validation split is exported at every init day (val_stride = 1; v2 wrote every third), which the evaluation on the
validation years (--set eval_split=val) needs.
Latent health (effective rank, 95% covariance rank; VPA Section 6.5.4 / Phys-JEPA Table 7) is logged to latent_health.json.
Latent error by split (v3, key "latent_error"): the rollout is scored against the EMA target encoder and, through the
lightweight decoder, against the fields, on 256 inits each of the training, validation and test years.  The decoders are
trained on training-year latents and used on the others, so the gap between "train" (in sample) and "val" is the
train/inference mismatch of their conditioning.

Usage: python src/export_latents.py  + common flags (see config.py)
"""
import os, json, time
import numpy as np
import torch
import sphere as sp
from config import C, mkdirs, banner, script_args
from data import Prep, DeviceData
from upstream import load_upstream, NTOK


def rank_stats(X):
    """X: (n, D) -> effective rank exp(H(p)) of the covariance spectrum (Roy & Vetterli) and #PCs for 95% variance."""
    X = X - X.mean(0, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(np.cov(X.T.astype(np.float64))), 0, None)[::-1]
    p = ev / ev.sum()
    erank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    r95 = int(np.searchsorted(np.cumsum(p), 0.95) + 1)
    return dict(effective_rank=erank, cov_rank_95=r95, mean_var=float(ev.mean()), dim=int(X.shape[1]))


def rollouts(model, dd, t0s, bs):
    """Yield (offset, Z_hat (b, K, N, D), S_hat (b, K, H, W)) for init days t0s, computed on the device."""
    for i in range(0, len(t0s), bs):
        t0 = dd.idx(t0s[i:i + bs])
        t_ctx = t0[:, None] - torch.arange(C.l_ctx - 1, -1, -1, device=dd.device)[None, :]
        zh = model.rollout(dd.X[t_ctx], t0, C.k_hor)
        yield i, zh, model.dec.seasonal(zh.flatten(0, 1)).reshape(len(t0), C.k_hor, sp.H, sp.W)


@torch.no_grad()
def latent_error(model, dd, prep, t0s, bs):
    """Per-lead errors of the frozen upstream for init days t0s:
      jepa_mse_by_lead   latent rollout vs EMA target encoder (raw latent units, mean over tokens and dimensions)
      target_latent_var  variance of the target latents across the inits (mean over leads, tokens, dimensions)
      T_mse_by_lead      area-weighted squared error of the lightweight decoder for T, in units of sig_A^2
      data_mse_by_lead   the same averaged over (T, u, v): the `data` loss of upstream.py, by lead"""
    K, d = C.k_hor, dd.device
    area = torch.as_tensor(sp.area, dtype=torch.float32, device=d)                    # sums to one
    lead = torch.arange(1, K + 1, device=d)
    back = torch.arange(C.l_ctx - 1, -1, -1, device=d)
    se = torch.zeros(K, dtype=torch.float64, device=d); eT = torch.zeros_like(se); eD = torch.zeros_like(se)
    s1, s2, n = 0.0, 0.0, 0
    for i in range(0, len(t0s), bs):
        t0 = dd.idx(t0s[i:i + bs])
        t_fut = t0[:, None] + lead[None, :]
        x_fut = dd.X[t_fut]
        zh = model.rollout(dd.X[t0[:, None] - back[None, :]], t0, K)
        zt = model.encode(x_fut.flatten(0, 1), ema=True).reshape(zh.shape)
        se += ((zh - zt) ** 2).mean(dim=(2, 3)).sum(0).double()
        s1 = s1 + zt.double().sum(0); s2 = s2 + (zt.double() ** 2).sum(0); n += len(t0)
        y_hat, s_hat = model.decode(zh)
        s_ref = torch.from_numpy(prep.sref(t_fut.cpu().numpy())).to(d) / prep.sig_A
        y = x_fut[:, :, 1:]
        e_T = ((y_hat[:, :, 0] + s_hat) - (y[:, :, 0] + s_ref)) ** 2
        eT += (e_T * area).sum(dim=(-2, -1)).sum(0).double()
        eD += (((e_T + (y_hat[:, :, 1] - y[:, :, 1]) ** 2 + (y_hat[:, :, 2] - y[:, :, 2]) ** 2) / 3) * area).sum(dim=(-2, -1)).sum(0).double()
    var = ((s2 / n - (s1 / n) ** 2).clamp_min(0) * (n / max(n - 1, 1))).mean()
    lst = lambda x: [float(v) for v in (x / n).cpu()]
    o = dict(n_inits=int(n), jepa_mse_by_lead=lst(se), target_latent_var=float(var), T_mse_by_lead=lst(eT), data_mse_by_lead=lst(eD))
    o["by_bin"] = {b: {k: float(np.mean(o[f"{k}_by_lead"][lo:hi])) for k in ("jepa_mse", "T_mse", "data_mse")} for b, (lo, hi) in C.bins.items()}
    return o


@torch.no_grad()
def main():
    mkdirs()
    OUT = C.dir_frozen
    prep = Prep(); dd = DeviceData(prep, C.device)
    model = load_upstream()
    D = C.d_lat
    splits = dict(train=prep.windows("train", C.train_stride), val=prep.windows("val", C.val_stride), test=prep.windows("test", 1))
    t_start = time.time()

    # ---- pass 1: VPA-style latent scale normalisation, statistics from TRAIN rollouts only ----
    s1 = torch.zeros(D, dtype=torch.float64, device=C.device); s2 = torch.zeros_like(s1); cnt = 0
    for _, zh, _ in rollouts(model, dd, splits["train"][::8], C.export_bs):
        z = zh.reshape(-1, D).double()
        s1 += z.sum(0); s2 += (z ** 2).sum(0); cnt += z.shape[0]
    mean_z = (s1 / cnt); var_j = (s2 / cnt - mean_z ** 2).clamp_min(0)
    gamma = float(torch.sqrt(var_j.mean() + 1e-4))
    mean_f = mean_z.float()
    np.savez(os.path.join(OUT, "latent_norm.npz"), mean_z=mean_f.cpu().numpy(), gamma=gamma)

    # ---- pass 2: export standardised rollouts and the frozen seasonal branch ----
    for name, t0s in splits.items():
        Z = np.lib.format.open_memmap(os.path.join(OUT, f"Z_{name}.npy"), mode="w+", dtype=np.float16, shape=(len(t0s), C.k_hor, NTOK, D))
        S = np.lib.format.open_memmap(os.path.join(OUT, f"S_{name}.npy"), mode="w+", dtype=np.float16, shape=(len(t0s), C.k_hor, sp.H, sp.W))
        for i, zh, s in rollouts(model, dd, t0s, C.export_bs):
            Z[i:i + len(zh)] = ((zh - mean_f) / gamma).half().cpu().numpy()
            S[i:i + len(zh)] = s.half().cpu().numpy()
        Z.flush(); S.flush(); del Z, S
        np.save(os.path.join(OUT, f"t0_{name}.npy"), t0s)
        print(f"[export] {name}: {len(t0s)} inits ({time.time() - t_start:.0f}s)", flush=True)

    # ---- latent representation health ----
    sd = torch.sqrt(var_j)
    health = dict(gamma_star=gamma, per_dim_std_min=float(sd.min()), per_dim_std_max=float(sd.max()))
    rng = np.random.default_rng(0)
    tr = prep.windows("train"); pick = np.sort(rng.choice(tr, min(256, len(tr)), replace=False))
    x = dd.X[dd.idx(pick)]
    z_enc = model.encode(x).cpu().numpy(); z_ema = model.encode(x, ema=True).cpu().numpy()
    health["encoder_online_tokens"] = rank_stats(z_enc.reshape(-1, D))
    health["encoder_ema_tokens"] = rank_stats(z_ema.reshape(-1, D))
    health["encoder_online_frame_mean"] = rank_stats(z_enc.mean(1))
    Zt = np.load(os.path.join(OUT, "Z_test.npy"), mmap_mode="r")
    ii = np.sort(rng.choice(Zt.shape[0], min(256, Zt.shape[0]), replace=False))
    for k in C.leads((1, 5, 10, 15, 20, 30)):
        zk = np.asarray(Zt[ii, k - 1], dtype=np.float32)
        health[f"rollout_lead{k:02d}_tokens"] = rank_stats(zk.reshape(-1, D))
        health[f"rollout_lead{k:02d}_frame_mean"] = rank_stats(zk.mean(1))
    # predicted-vs-target error by lead on training (in-sample), validation and test inits
    le = {}
    for name in ("train", "val", "test"):
        w = prep.windows(name)
        le[name] = latent_error(model, dd, prep, np.sort(rng.choice(w, min(256, len(w)), replace=False)), min(64, C.export_bs))
    le["val_over_train"] = {b: {k: (le["val"]["by_bin"][b][k] / le["train"]["by_bin"][b][k] if le["train"]["by_bin"][b][k] > 0 else None) for k in ("jepa_mse", "T_mse", "data_mse")}
                            for b in C.bins}
    health["latent_error"] = le
    health["jepa_mse_by_lead_test"] = le["test"]["jepa_mse_by_lead"]                  # v2 keys, kept for older readers
    health["target_latent_var_test"] = le["test"]["target_latent_var"]
    json.dump(health, open(os.path.join(OUT, "latent_health.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in health.items() if k not in ("jepa_mse_by_lead_test", "latent_error")}, indent=1))
    for line in latent_error_table(le):
        print("[export] " + line, flush=True)
    print(f"[export] done {time.time() - t_start:.0f}s", flush=True)


def latent_error_table(le, splits=("train", "val", "test")):
    """Text lines: latent error and decoded T error by lead bin for each split, and the validation / training ratio."""
    B = list(C.bins)
    L = ["upstream error by lead bin (" + " | ".join(B) + "); train = in sample:"]
    for name in splits:
        if name in le:
            o = le[name]
            L.append(f"  {name:<5s} latent (jepa) " + " ".join(f"{o['by_bin'][b]['jepa_mse']:.3f}" for b in B) + f"   target var {o['target_latent_var']:.3f}"
                     + "   decoded T (sig_A^2) " + " ".join(f"{o['by_bin'][b]['T_mse']:.3f}" for b in B) + f"   n = {o['n_inits']}")
    r = le.get("val_over_train")
    if r and "val" in splits:
        f = lambda x: "n/a" if x is None else f"{x:.2f}"
        L.append("  val / train:  latent " + " ".join(f(r[b]["jepa_mse"]) for b in B) + "   decoded T " + " ".join(f(r[b]["T_mse"]) for b in B)
                 + "   (1 = the decoders see the same latent quality in training and at inference)")
    return L


if __name__ == "__main__":
    script_args(__doc__)
    banner("export")
    main()
