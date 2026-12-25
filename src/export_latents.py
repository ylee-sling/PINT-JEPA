"""Freeze the upstream PINT-JEPA, standardise its latents (VPA Section 4.5) and export frozen rollouts for the decoders.

Exports per split (memory-mapped .npy, float16):
  Z_{split}.npy   (n, K, N, D)   latent rollout Z_hat_{t+1:t+K}, standardised  z~ = (z - mean_Z) / gamma*
  S_{split}.npy   (n, K, H, W)   frozen deterministic seasonal branch S_hat = D^S_psi(Z_hat), in units of sig_A
  t0_{split}.npy  (n,)           init day indices
gamma* = sqrt(mean_j Var(Z_j) + eps) and mean_Z come from TRAIN rollouts only (every 8th init, first pass).
Latent health (effective rank, 95% covariance rank; VPA Section 6.5.4 / Phys-JEPA Table 7) is logged to latent_health.json.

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
def main():
    mkdirs()
    OUT = C.dir_frozen
    prep = Prep(); dd = DeviceData(prep, C.device)
    model = load_upstream()
    D = C.d_lat
    splits = dict(train=prep.windows("train", C.train_stride), val=prep.windows("val", 3), test=prep.windows("test", 1))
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
    # predicted-vs-target latent error by lead (JEPA loss on test, raw latent units)
    t0s = splits["test"][ii[:128]]
    t0 = dd.idx(t0s)
    zh = model.rollout(dd.X[t0[:, None] - torch.arange(C.l_ctx - 1, -1, -1, device=dd.device)[None, :]], t0, C.k_hor)
    zt = model.encode(dd.X[t0[:, None] + torch.arange(1, C.k_hor + 1, device=dd.device)[None, :]].flatten(0, 1), ema=True).reshape(zh.shape)
    health["jepa_mse_by_lead_test"] = [float(v) for v in ((zh - zt) ** 2).mean(dim=(0, 2, 3))]
    health["target_latent_var_test"] = float(zt.var(dim=0).mean())
    json.dump(health, open(os.path.join(OUT, "latent_health.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in health.items() if k != "jepa_mse_by_lead_test"}, indent=1))
    print(f"[export] done {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    script_args(__doc__)
    banner("export")
    main()
