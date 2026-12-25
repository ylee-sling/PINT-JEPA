"""Upstream PINT-JEPA backbone (preprint Section 2) + lightweight jointly-trained physical decoder.

  E_theta : patch-based spatial context encoder with spherical (sin lat, cos lat, sin lon, cos lon) positional embedding (Eqs. 9-14)
  T_eta   : temporal context module with annual calendar embedding, P = 365.25 (Eqs. 15-19)
  P_phi   : Transformer JEPA latent predictor, recursive rollout Z_{t+k} = P(Z_{t+k-1}, c_{t+k}) (Eqs. 20-26)
  E_bar   : EMA target encoder, stop-gradient (Eqs. 27-29)
  D_psi   : lightweight frame-wise physical-state decoder with a separate seasonal branch D^S (Eq. 31, 39)

Objective (Eq. 55-57), progressive 3-stage schedule (Section 2.9):
  L = L_JEPA + lam_d (L_data + lam_season L_season) + lam_t L_temp + lam_s L_spat + lam_st L_couple (+ lam_MH L_MH)

Mixed precision (--amp bf16):
  bf16     online encoder and EMA target encoder (patchify + MLP)
  float32  GRU temporal context, latent rollout, lightweight decoder / seasonal branch, every loss
The rollout stays in float32 because its output feeds the seasonal branch, whose second time-difference is compared
with sigma_temp ~ 2e-3 K/day^2.  Measured on the trained sandbox model (CPU bf16, 96 validation windows): L_temp 0.734
in float32, 0.737 with this policy, 4.98 with `--set amp_predictor=true` (context block + rollout under bf16).

Checkpoint selection (v3): every `up_val_every` steps the model is scored on a fixed set of validation windows (all of
them by default) and, with the same protocol, on `gap_n` training windows (logged as TRN next to VAL: the train-validation
gap of the latent error `jepa` and of the data loss).  With select=best, model.pt is the check with the lowest validation
data loss among those of stage `up_best_stage` or later; with select=last it is the final step.  See selection.py.

Usage: python src/upstream.py [--steps N] [--bs B] [--lr LR]  + common flags (--seed S, ...; see config.py)
"""
import math, time, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sphere as sp
from config import C, amp_ctx, fp32_ctx, f32, angle, num, mkdirs, banner, script_args
from data import Prep, DeviceData
from physics import Physics
from selection import Best, finish

PATCH = C.patch
NTOK_H, NTOK_W, NTOK = C.ntok_h, C.ntok_w, C.ntok


def token_coords():
    lat = sp.lat.reshape(NTOK_H, PATCH[0]).mean(1); lon = sp.lon.reshape(NTOK_W, PATCH[1]).mean(1)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    return torch.tensor(np.stack([np.sin(LAT), np.cos(LAT), np.sin(LON), np.cos(LON)], -1).reshape(NTOK, 4), dtype=torch.float32)


def cal_feat(t):
    """Annual calendar features [sin(2 pi t / P), cos(2 pi t / P)] for absolute day index t (phase in float64)."""
    a = angle(t)
    return torch.stack([torch.sin(a), torch.cos(a)], dim=-1).float()


class Block(nn.Module):
    """Pre-LN Transformer block (Eqs. 23-25): MHSA + MLP."""
    def __init__(self, d, heads, ratio=2):
        super().__init__()
        self.n1, self.n2, self.h = nn.LayerNorm(d), nn.LayerNorm(d), heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ratio * d), nn.GELU(), nn.Linear(ratio * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))


class Encoder(nn.Module):
    def __init__(self, in_ch=4, d=None):
        super().__init__()
        d = d or C.d_lat
        self.proj = nn.Conv2d(in_ch, d, PATCH, stride=PATCH)
        self.pos = nn.Linear(4, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.LayerNorm(d)
        self.register_buffer("coords", token_coords())

    def forward(self, x):                                   # x: (B, 4, H, W) -> (B, N, D)
        z = self.proj(x).flatten(2).transpose(1, 2) + self.pos(self.coords)
        return self.out(z + self.mlp(z))


class TemporalContext(nn.Module):
    def __init__(self, d=None):
        super().__init__()
        d = d or C.d_lat
        self.time = nn.Linear(2, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.mix = nn.Linear(2 * d, d)
        self.block = Block(d, C.heads)
        self.out = nn.LayerNorm(d)

    def forward(self, z, t):                                # z: (B, L, N, D) float32, t: (B, L) absolute day index
        B, L, N, D = z.shape
        with fp32_ctx():                                    # the recurrent summary always runs in float32 (cuDNN RNN)
            zt = z + self.time(cal_feat(t))[:, :, None, :]
            h = self.gru(zt.transpose(1, 2).reshape(B * N, L, D))[1][0].reshape(B, N, D)
            x = z[:, -1] + self.mix(torch.cat([h, zt.mean(1)], -1))
        return self.out(self.block(x))


class Predictor(nn.Module):
    def __init__(self, d=None, depth=None):
        super().__init__()
        d = d or C.d_lat
        self.cal = nn.Linear(2, d)
        self.blocks = nn.ModuleList([Block(d, C.heads) for _ in range(depth or C.pred_depth)])
        self.out = nn.LayerNorm(d)

    def forward(self, z, t_next):                           # one latent step: z (B,N,D), t_next (B,)
        h = z + self.cal(cal_feat(t_next))[:, None, :]
        for b in self.blocks:
            h = b(h)
        return self.out(h)


class LiteDecoder(nn.Module):
    """Lightweight frame-wise decoder D_psi: each token linearly emits its own patch plus a halo; overlapping patches are
    blended with a triangular partition-of-unity window (periodic in longitude), so decoded fields are continuous across
    patch edges and spatial-derivative losses are well defined.  Separate seasonal branch D^S_psi.  Always float32."""
    HALO = (PATCH[0] // 2, PATCH[1] // 2)

    def __init__(self, d=None):
        super().__init__()
        d = d or C.d_lat
        self.kh, self.kw = PATCH[0] + 2 * self.HALO[0], PATCH[1] + 2 * self.HALO[1]
        self.head = nn.Linear(d, 3 * self.kh * self.kw)
        self.bias = nn.Parameter(torch.zeros(NTOK, 3 * self.kh * self.kw))            # per-location bias (static geography)
        # seasonal branch D^S: location-specific linear read-out (weights untied across token positions), because the seasonal
        # amplitude/phase pattern inside a patch is a property of the location, not of the weather state
        self.ws = nn.Parameter(torch.randn(NTOK, self.kh * self.kw, d) * 0.02)
        self.bs = nn.Parameter(torch.zeros(NTOK, self.kh * self.kw))
        tri = lambda k: 1.0 - (torch.arange(k) + 0.5 - k / 2).abs() / (k / 2)
        win = (tri(self.kh)[:, None] * tri(self.kw)[None, :]).reshape(-1)
        self.register_buffer("win", win)
        self.register_buffer("norm", self._fold(win[None, :, None].expand(1, -1, NTOK).clone(), 1))

    def _fold(self, x, c):                                  # x: (B, c*kh*kw, N) -> (B, c, H, W) overlap-add
        hh, hw = self.HALO
        y = F.fold(x, (sp.H + 2 * hh, sp.W + 2 * hw), (self.kh, self.kw), stride=PATCH)
        y = torch.cat([y[..., hw:2 * hw] + y[..., -hw:], y[..., 2 * hw:-2 * hw], y[..., -2 * hw:-hw] + y[..., :hw]], dim=-1)
        return y[..., hh:-hh, :]

    def _emit(self, x, c):                                  # x: (B, N, c*kh*kw) per-token patches -> (B, c, H, W)
        B = x.shape[0]
        x = x.reshape(B, NTOK, c, self.kh * self.kw) * self.win
        return self._fold(x.permute(0, 2, 3, 1).reshape(B, c * self.kh * self.kw, NTOK), c) / self.norm

    def seasonal(self, z):                                  # D^S_psi: (B, N, D) -> (B, H, W)  [S / sig_A]
        with fp32_ctx():
            z = f32(z)
            return self._emit(torch.einsum("bnd,npd->bnp", z, self.ws) + self.bs, 1)[:, 0]

    def forward(self, z):                                   # -> y (B, 3, H, W) = [A/sig_A, u', v'], S (B, H, W)
        with fp32_ctx():
            z = f32(z)
            return self._emit(self.head(z) + self.bias, 3), self.seasonal(z)


class PintJepa(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.ctx, self.pred, self.dec = Encoder(), TemporalContext(), Predictor(), LiteDecoder()
        self.enc_ema = Encoder()
        self.enc_ema.load_state_dict(self.enc.state_dict())
        for p in self.enc_ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def ema_update(self, tau):
        for pe, p in zip(self.enc_ema.parameters(), self.enc.parameters()):
            pe.mul_(tau).add_(p.detach(), alpha=1 - tau)

    def encode(self, x, ema=False):
        """Frame encoder: bf16 trunk under --amp bf16, float32 tokens out.  x: (B, 4, H, W) -> (B, N, D)."""
        with amp_ctx():
            z = (self.enc_ema if ema else self.enc)(x)
        return z.float()

    def rollout(self, x_ctx, t0, K):
        """x_ctx: (B, L, 4, H, W) context frames ending at init day t0 (B,). Returns Z_hat (B, K, N, D) in float32."""
        B, L = x_ctx.shape[:2]
        z = self.encode(x_ctx.flatten(0, 1)).reshape(B, L, NTOK, -1)
        t_ctx = t0[:, None] - torch.arange(L - 1, -1, -1, device=t0.device)[None, :]
        with (amp_ctx() if C.amp_predictor else fp32_ctx()):
            zh = self.ctx(z, t_ctx)                          # Z_hat_t = H_t (Eq. 20)
            out = []
            for k in range(1, K + 1):
                zh = self.pred(zh, t0 + k)
                out.append(zh)
        return torch.stack(out, 1).float()

    def decode(self, zh):                                   # zh (B, K, N, D) -> y (B,K,3,H,W), S (B,K,H,W)
        B, K = zh.shape[:2]
        y, s = self.dec(zh.flatten(0, 1))
        return y.reshape(B, K, 3, sp.H, sp.W), s.reshape(B, K, sp.H, sp.W)


def batch_from(dd, phys, t0, K):
    """Assemble a batch on the device for init days t0 (numpy int array or tensor).
    -> x_ctx (B,L,4,H,W), x_fut (B,K,4,H,W), y (B,K,3,H,W) = [A/sig_A, u', v'], s_ref (B,K,H,W) [sig_A units], t0 (B,), t_fut (B,K)."""
    t0 = dd.idx(t0)
    t_ctx = t0[:, None] - torch.arange(C.l_ctx - 1, -1, -1, device=dd.device)[None, :]
    t_fut = t0[:, None] + torch.arange(1, K + 1, device=dd.device)[None, :]
    x_fut = dd.X[t_fut]
    return dd.X[t_ctx], x_fut, x_fut[:, :, 1:], phys.sref(t_fut) / phys.sig_A, t0, t_fut


def losses(model, phys, batch, lam, K):
    x_ctx, x_fut, y, s_ref, t0, t_fut = batch
    B = x_ctx.shape[0]
    zh = model.rollout(x_ctx, t0, K)
    with torch.no_grad():
        z_tgt = model.encode(x_fut.flatten(0, 1), ema=True).reshape(B, K, NTOK, -1)
    per_k = ((zh - z_tgt) ** 2).mean(dim=(0, 2, 3))            # (K,)
    l_jepa = per_k.mean()
    y_hat, s_hat = model.decode(zh)
    area = phys.area1                                          # mean-one area weights
    # T error in anomaly units: (T_hat - T)/sig_A = (S_hat + A_hat) - (S_ref + A)
    eT = (y_hat[:, :, 0] + s_hat) - (y[:, :, 0] + s_ref)
    l_data = ((eT ** 2 + (y_hat[:, :, 1] - y[:, :, 1]) ** 2 + (y_hat[:, :, 2] - y[:, :, 2]) ** 2) / 3 * area).mean()
    l_season = (((s_hat - s_ref) ** 2) * area).mean()
    out = dict(jepa=l_jepa, data=l_data, season=l_season)
    if not torch.is_grad_enabled():                            # validation only: T loss (anomaly units) at selected leads
        for k in C.leads((1, 3, 5, 10, 15, 30)):
            if k <= K:
                out[f"T_lead{k:02d}"] = ((eT[:, k - 1] ** 2) * area).mean()
    total = l_jepa + lam["d"] * (l_data + lam["season"] * l_season)
    n_p = min(B, C.n_phys)                                     # physics regularisers on a sub-batch
    S_K = s_hat[:n_p] * phys.sig_A
    if lam["t"] > 0:
        out["temp"] = phys.temp_loss(S_K); total = total + lam["t"] * out["temp"]
    if lam["s"] > 0 or lam["st"] > 0:
        Th, uh, vh = phys.to_phys(y_hat[:n_p], S_K, t_fut[:n_p])
        Tt, ut, vt = phys.to_phys(y[:n_p], s_ref[:n_p] * phys.sig_A, t_fut[:n_p])
    if lam["s"] > 0:
        out["spat"] = phys.spat_loss(torch.stack([Th, uh, vh], 2), torch.stack([Tt, ut, vt], 2)); total = total + lam["s"] * out["spat"]
    if lam["st"] > 0:
        out["couple"] = phys.couple_loss(Th, uh, vh, t_fut[:n_p]); total = total + lam["st"] * out["couple"]
    if lam["mh"] > 0:
        idx = [k - 1 for k in (1, 7, 15, 30) if k <= K]
        out["mh"] = per_k[idx].mean(); total = total + lam["mh"] * out["mh"]
    out["total"] = total
    return out


def n_windows(prep, split="val", n=None):
    """Number of windows validate() scores: n (default: config val_n) capped at the split size; 0 = every window."""
    n, tot = (C.val_n if n is None else n), len(prep.windows(split))
    return tot if not n else min(n, tot)


@torch.no_grad()
def validate(model, phys, dd, prep, K=None, n=None, seed=0, bs=32, split="val"):
    """Losses at the full horizon on a FIXED set of windows of `split` (the same windows at every call)."""
    K = K or C.k_hor
    model.eval()
    wv = prep.windows(split); rng = np.random.default_rng(seed)
    n = n_windows(prep, split, n)
    idx = np.sort(rng.choice(wv, n, replace=False))
    agg = {}
    for i in range(0, n, bs):
        o = losses(model, phys, batch_from(dd, phys, idx[i:i + bs], K), dict(d=1, season=1, t=1, s=1, st=1, mh=0), K)
        for k_, v in o.items():
            agg[k_] = agg.get(k_, 0.0) + num(v) * len(idx[i:i + bs]) / n
    model.train()
    return agg


def load_upstream():
    model = PintJepa()
    model.load_state_dict(torch.load(os.path.join(C.dir_runs, "upstream", "model.pt"), map_location="cpu"))
    model.to(C.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def schedule(step, steps):
    """Progressive 3-stage schedule (Section 2.9) -> stage, rollout horizon K, loss weights."""
    s1, s2 = int(0.3 * steps), int(0.65 * steps)               # stage boundaries
    warm = max(1, int(0.15 * steps))
    lam_max = dict(t=0.01, s=0.1, st=0.05, mh=0.5)
    stage = 1 if step < s1 else (2 if step < s2 else 3)
    K = max(C.l_blk, C.k_hor // 2) if stage == 1 else C.k_hor  # progressively extended rollout horizon
    lam = dict(d=1.0, season=1.0, t=0.0, s=0.0, st=0.0, mh=0.0)
    if stage >= 2:
        r = min(1.0, (step - s1 + 1) / warm)                   # linear warm-up (Eq. 67)
        lam["t"], lam["s"] = lam_max["t"] * r, lam_max["s"] * r
    if stage == 3:
        r3 = min(1.0, (step - s2 + 1) / warm)
        lam["st"], lam["mh"] = lam_max["st"] * r3, lam_max["mh"]
    return stage, K, lam


def train(steps=None, bs=None, lr=None):
    steps, bs, lr, seed = steps or C.up_steps, bs or C.up_bs, lr or C.up_lr, C.seed
    torch.manual_seed(seed); np.random.seed(seed)
    out = os.path.join(C.dir_runs, "upstream"); os.makedirs(out, exist_ok=True)
    prep = Prep(); phys = Physics(prep, C.device); dd = DeviceData(prep, C.device)
    model = PintJepa().to(C.device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    wtr = prep.windows("train")
    rng = np.random.default_rng(seed)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ve = C.up_val_every or 6 * C.log_every                     # validation interval (steps)
    n_val, n_gap = n_windows(prep, "val"), (n_windows(prep, "train", C.gap_n) if C.gap_n else 0)
    print(f"[upstream] trainable params {n_par:,}  train inits {len(wtr)}  steps {steps}  batch {bs}  context {C.l_ctx} d  horizon {C.k_hor} d", flush=True)
    print(f"[upstream] validation every {ve} steps on {n_val} validation windows" + (f" and {n_gap} training windows (TRN)" if n_gap else "") +
          f";  select={C.select}" + (f" (lowest validation data loss from stage {C.up_best_stage} on)" if C.select == "best" else " (final step)"), flush=True)
    log, best = [], Best()
    t_start = time.time()
    for step in range(steps):
        stage, K, lam = schedule(step, steps)
        cur_lr = lr * min(1.0, (step + 1) / C.up_warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        t0 = rng.choice(wtr, bs, replace=len(wtr) < bs)
        o = losses(model, phys, batch_from(dd, phys, t0, K), lam, K)
        opt.zero_grad(set_to_none=True)
        o["total"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.ema_update(0.99 + 0.009 * step / steps)
        if step % C.log_every == 0 or step == steps - 1:
            rec = dict(step=step, stage=stage, K=K, lr=cur_lr, time=time.time() - t_start, **{k: num(v.detach()) for k, v in o.items()})
            if not math.isfinite(rec["total"]):
                raise SystemExit(f"[upstream] non-finite loss at step {step}: {rec}")
            if step % ve == 0 or step == steps - 1:
                rec["val"] = validate(model, phys, dd, prep)
                if n_gap:                                              # the same protocol on fixed TRAINING windows: in-sample reference
                    rec["trn"] = validate(model, phys, dd, prep, n=C.gap_n, seed=1, split="train")
                if stage >= C.up_best_stage or step == steps - 1:      # checks that may be selected (the final step always is one)
                    best.offer(step, rec["val"]["data"], model, stage=stage)
            log.append(rec)
            eta = (time.time() - t_start) / (step + 1) * (steps - step - 1) / 60
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k not in ("val", "trn")}) + f"  eta {eta:.1f} min" +
                  (("  VAL " + " ".join(f"{k}={v:.3f}" for k, v in rec["val"].items() if k not in ("total", "mh"))) if "val" in rec else "") +
                  (("  TRN " + " ".join(f"{k}={rec['trn'][k]:.3f}" for k in ("jepa", "data"))) if "trn" in rec else ""), flush=True)
    sel = finish(out, model, best, steps - 1, log[-1]["val"]["data"], "validation data loss", "upstream",
                 val_windows=n_val, candidates_from_stage=C.up_best_stage, selected_stage=best.info.get("stage") if (C.select == "best" and best.state is not None) else stage)
    json.dump(log, open(os.path.join(out, "log.json"), "w"))
    json.dump(dict(C.public(), steps=steps, selection=sel), open(os.path.join(out, "config.json"), "w"), indent=1)
    model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location="cpu"))      # return the selected weights
    return model


if __name__ == "__main__":
    def build(p):
        p.add_argument("--steps", type=int, default=None); p.add_argument("--bs", type=int, default=None)
        p.add_argument("--lr", type=float, default=None)
    a = script_args(__doc__, build)
    mkdirs(); banner("upstream")
    train(a.steps, a.bs, a.lr)
