"""Inference-only diagnostic of a trained flow decoder: is its spread limited by the ODE solver or by the context chain?

On every DIAG_STRIDE-th evaluation init (default 8) the same weights and the same noise are sampled with
  heun3_ctx              Heun, 3 steps, boundary context at every block
  heun3_noctx            Heun, 3 steps, no boundary context at any block
  heun3_ctx_block1_only  Heun, 3 steps, boundary context at block 1 only
  heun8_ctx              Heun, 8 steps (16 network evaluations per block)
  euler2_ctx             Euler, 2 steps
and scored next to the frozen D0 anchor.  For every variant the forecast is decomposed into anchor + residual: RMS of the
ensemble-mean residual, of the member residuals, and the pattern correlation of the ensemble-mean residual with truth - anchor.
This is the script behind Section 4 of results/SANDBOX_VERIFICATION_REPORT.md (run there with the sandbox preset).

Usage:  python scripts/diag_sampler_context.py --preset l4 --device cuda --seed 0          (decoder: env DIAG_TAG, default d3_anchor;
        DIAG_STRIDE=4 DIAG_VARIANTS=heun3_ctx,heun8_ctx python scripts/diag_sampler_context.py ...   to change the subset / variants)
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, torch
import sphere as sp
from config import C
from evalcore import EvalSet, load_model, metrics, wm
from decoders import L_BLK, N_BLK, K_HOR

TAG = os.environ.get("DIAG_TAG", "d3_anchor"); STRIDE = int(os.environ.get("DIAG_STRIDE", "8"))
es = EvalSet(device=C.device); model = load_model(TAG, es.prep); M = C.m_ens
sub = np.arange(0, es.n, STRIDE)
area = torch.as_tensor(sp.area)


@torch.no_grad()
def sample(Z, S, C0, t0, noise, anchor, ctx_mask, J, solver):
    B, dev = Z.shape[0], Z.device
    rep = lambda a: a.repeat_interleave(M, dim=0)
    Zr, Sr, t0r = rep(Z), rep(S), rep(t0)
    Ar = rep(anchor) if model.anchor else None
    Cp = rep(C0) - Ar[:, 0] if model.anchor else rep(C0)
    noise = model.prior_noise(noise)
    out = []
    for b in range(N_BLK):
        sl = slice(b * L_BLK, (b + 1) * L_BLK)
        cmask = torch.full((B * M,), float(ctx_mask[b]), device=dev); blk = torch.full((B * M,), b, dtype=torch.long, device=dev)
        Ab = Ar[:, sl].reshape(B * M, 3 * L_BLK, sp.H, sp.W) if model.anchor else None
        xb = model.sample_block(noise[:, b], Zr[:, sl], Sr[:, sl], Cp, cmask, blk, t0r + b * L_BLK + 1, J, solver, Ab).reshape(B * M, L_BLK, 3, sp.H, sp.W)
        Cp = xb[:, -1]
        out.append(xb + Ar[:, sl] if model.anchor else xb)
    return torch.cat(out, 1).reshape(B, M, K_HOR, 3, sp.H, sp.W)


VARIANTS = {"heun3_ctx": ([1] * N_BLK, 3, "heun"), "heun3_noctx": ([0] * N_BLK, 3, "heun"), "heun3_ctx_block1_only": ([1] + [0] * (N_BLK - 1), 3, "heun"),
            "heun8_ctx": ([1] * N_BLK, 8, "heun"), "euler2_ctx": ([1] * N_BLK, 2, "euler")}
if os.environ.get("DIAG_VARIANTS"):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ["DIAG_VARIANTS"].split(",")}
acc = {k: {} for k in list(VARIANTS) + ["anchor"]}
t_start = time.time()
for s in range(0, len(sub), 4):
    i = sub[s:s + 4]
    Z, S = es.latents(i); C0 = es.c0(i); t0 = es.t0_dev(i); noise = es.noise(i, M)
    A = es.anchor(Z, S, i)                                                       # (B, K, 3, H, W) normalised
    Ta, ua, va = es.to_phys(A[:, None], S, i)
    truth = es.truth[i][:, :, 0]; clT = es.clim[i][:, 1:, 0]
    m = metrics(es, i, Ta, ua, va, full=True)
    for k in ("mse_T", "acc_T", "crps_T", "var_T", "lt_acc", "lt_mse", "inc2_mem", "inc2_true"):
        acc["anchor"].setdefault(k, []).append(m[k])
    for name, (cm, J, solver) in VARIANTS.items():
        ens = sample(Z, S, C0, t0, noise, A, cm, J, solver)
        T, u, v = es.to_phys(ens, S, i)
        m = metrics(es, i, T, u, v, full=True)
        for k in ("mse_T", "acc_T", "crps_T", "var_T", "lt_acc", "lt_mse", "inc2_mem", "inc2_true", "grad2_mem", "grad2_true", "spec_mem", "spec_true", "res_mem", "res_true"):
            acc[name].setdefault(k, []).append(m[k])
        Rm = T.mean(1) - Ta[:, 0]                                                 # ensemble-mean residual (K)
        Rt = truth - Ta[:, 0]                                                    # truth - anchor
        Rmem = T - Ta                                                            # member residuals
        acc[name].setdefault("rm2", []).append(wm(Rm ** 2, area).numpy()); acc[name].setdefault("rt2", []).append(wm(Rt ** 2, area).numpy())
        acc[name].setdefault("rmem2", []).append(wm(Rmem ** 2, area).mean(1).numpy())
        acc[name].setdefault("rm_rt", []).append((wm(Rm * Rt, area) / torch.sqrt(wm(Rm ** 2, area) * wm(Rt ** 2, area) + 1e-12)).numpy())
        acc[name].setdefault("anc2", []).append(wm((Ta[:, 0] - clT) ** 2, area).numpy())
    print(f"  {s + len(i)}/{len(sub)}  {time.time() - t_start:.0f}s", flush=True)

B_ = {k: slice(a, b) for k, (a, b) in C.bins.items()}
BT = np.array(C.boundary_tau); IT = np.array([t for t in range(1, K_HOR) if t not in C.boundary_tau])
print(f"\n{TAG}: {len(sub)} forecasts, M = {M}")
print(f"{'variant':24s} | RMSE " + " ".join(B_) + " | CRPS ... | ACC ... | SSR ... | lt_acc | seam | grad_ratio d16-30 | HF d16-30 | res_mem/true")
for name, d in acc.items():
    d = {k: np.concatenate(v) for k, v in d.items()}
    row = f"{name:24s} | " + " ".join(f"{np.sqrt(d['mse_T'][:, sl].mean()):.2f}" for sl in B_.values()) + " | " + " ".join(f"{d['crps_T'][:, sl].mean():.2f}" for sl in B_.values())
    row += " | " + " ".join(f"{d['acc_T'][:, sl].mean():.3f}" for sl in B_.values())
    row += " | " + " ".join(f"{np.sqrt((1 + 1 / M) * d['var_T'][:, sl].mean() / d['mse_T'][:, sl].mean()):.2f}" for sl in B_.values()) + f" | {d['lt_acc'].mean():.3f}"
    rat = lambda S: np.sqrt(d["inc2_mem"][:, S].mean() / d["inc2_true"][:, S].mean())
    row += f" | {rat(BT) / rat(IT):.2f}"
    if "grad2_mem" in d:
        sl = list(B_.values())[-1]
        row += f" | {np.sqrt(d['grad2_mem'][:, sl].mean() / d['grad2_true'][:, sl].mean()):.2f} | {d['spec_mem'][:, sl, 10:].sum() / d['spec_true'][:, sl, 10:].sum():.2f} | {d['res_mem'].mean() / d['res_true'].mean():.2f}"
    print(row)
    if "rm2" in d:
        print(f"{'':24s}   residual decomposition by bin:  " + "  ".join(
            f"[{b}] RMS ens-mean residual {np.sqrt(d['rm2'][:, sl].mean()):.2f} K, member residual {np.sqrt(d['rmem2'][:, sl].mean()):.2f} K, truth-anchor {np.sqrt(d['rt2'][:, sl].mean()):.2f} K, "
            f"corr(ens-mean residual, truth-anchor) {d['rm_rt'][:, sl].mean():+.3f}, anchor anomaly RMS {np.sqrt(d['anc2'][:, sl].mean()):.2f} K" for b, sl in B_.items()))
