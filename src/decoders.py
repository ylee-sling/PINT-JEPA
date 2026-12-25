"""Decoders operating on FROZEN PINT-JEPA latent rollouts (Block-Flow technical note, Part I; v2 architectures).

All decoders share one backbone (`BlockUNet`):

  D0         deterministic frame-wise decoder     U_hat_{t+k} = D(Z_{t+k}, S_hat_{t+k})              capacity-matched PINT-JEPA baseline; frozen anchor of D3
  D1         independent block flow matching      Y_b ~ p(Y_b | Z_b, S_hat_b [, C_0 if b = 1])       fresh noise per block
  D2         conditioned block flow matching      Y_b ~ p(Y_b | Z_b, S_hat_b, C_{b-1})               v1 architecture (single additive Z injection)
  D2-cdrop   D2 + block-level context dropout + FiLM latent conditioning at every U-Net block + spherical correlated prior
  D3-anchor  D0-anchored residual block flow      Y_b = sg(Y_det_b(Z_b)) + R_b,  R_b ~ p(R_b | Z_b, S_hat_b, Y_det_b, dC_{b-1})
             dC_{b-1} = previous block's terminal departure from the anchor (= the generated residual of that day);
             at block 1: dC_0 = C_0 - Y_det_{t+1}, the observed state's departure from the anchor's first forecast day
             (the frozen D0 has no lead-0 output).
  Z-only     D1 evaluated with C_0 masked at block 1;   C-only  conditioned block FM with Z_b masked.

Target per block (L_blk days): Y_b = (A_b, u_b, v_b) in normalised units, A = (T - mu)/sig_A - S_hat, so that
T_hat = mu + S_hat + A_hat (note Eq. 4).  Flow time rho in [0,1] and physical day t are separate axes: the network only
ever sees rho as a scalar embedding; physical-time and spatial derivatives are applied exclusively to rho = 1 outputs.

Noise priors:  'iid' (N(0, I); alias 'white'),  'sphere' (v2: isotropic on the sphere, exact unit variance per cell),
               'colored' (v1: index-space Gaussian smoothing; kept so that v1 checkpoints stay reproducible).
ODE solvers:   'euler' (1 network evaluation per step),  'heun' (explicit trapezoid / RK2, 2 evaluations per step).

Mixed precision (--amp bf16): the U-Net trunk (16 x 32 and 8 x 16 stages) runs under bf16 autocast; the thin
full-resolution output stage, the ODE state, the noise prior and the flow-matching target stay in float32.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sphere as sp
from config import C, amp_ctx, fp32_ctx, angle

L_BLK, N_BLK, K_HOR = C.l_blk, C.n_blk, C.k_hor
EMB_IN = 16 + 8 + 2 + 2          # rho Fourier features, lead Fourier features, calendar, [z-flag, c-flag]
RZ_H, RZ_W = 8 // C.ntok_h, 16 // C.ntok_w      # token grid -> 8 x 16 bottleneck
PRIORS = {"iid": "iid", "white": "iid", "sphere": "sphere", "colored": "colored"}


def pad_sphere(x, p):
    """Periodic padding in longitude, edge replication in latitude (dtype-agnostic: plain cat / expand)."""
    x = torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)
    return torch.cat([x[..., :1, :].expand(-1, -1, p, -1), x, x[..., -1:, :].expand(-1, -1, p, -1)], dim=-2)


def up2(x, rh=2, rw=2):
    """Nearest-neighbour upsampling (dtype-agnostic)."""
    return x.repeat_interleave(rh, dim=-2).repeat_interleave(rw, dim=-1)


class CConv(nn.Module):
    """Convolution with periodic longitude padding and replicate latitude padding."""
    def __init__(self, cin, cout, k=3, stride=1):
        super().__init__()
        self.conv, self.p = nn.Conv2d(cin, cout, k, stride=stride), k // 2

    def forward(self, x):
        return self.conv(pad_sphere(x, self.p) if self.p else x)


class ResBlock(nn.Module):
    """GroupNorm residual block with a scalar embedding and, when zc > 0, spatial FiLM modulation by the latent feature
    map (h <- GN(x) * (1 + gamma(Z)) + beta(Z); gamma, beta are zero-initialised, so training starts from the v1 block)."""
    def __init__(self, c, emb, zc=0):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.c1, self.c2 = CConv(c, c), CConv(c, c)
        self.e = nn.Linear(emb, c)
        if zc:
            self.zf = nn.Conv2d(zc, 2 * c, 1)
            nn.init.zeros_(self.zf.weight); nn.init.zeros_(self.zf.bias)

    def forward(self, x, e, zmap=None):
        h = self.n1(x)
        if zmap is not None:
            g, b = self.zf(zmap).chunk(2, dim=1)
            h = h * (1 + g) + b
        h = self.c1(F.silu(h)) + self.e(e)[:, :, None, None]
        return x + self.c2(F.silu(self.n2(h)))


class BlockUNet(nn.Module):
    """Small U-Net working at 16x32 and 8x16 with a thin full-resolution output stage.
    n_days: physical days handled per call (L_blk for block decoders, 1 for the frame-wise D0).
    zcond:  'add'  v1: the per-day token latents are projected (1x1 conv over all days x D channels) and added once at
                   the 8 x 16 bottleneck;
            'film' v2: the same per-day spatial projection (two layers) is additionally used to modulate EVERY residual
                   block at both scales (spatial FiLM), so the latent can steer all layers of the vector field.
    extra_ch: additional full-resolution conditioning channels (the D0 anchor forecast for D3)."""
    def __init__(self, n_days, x_ch, c_ch, out_ch, n_static=6, extra_ch=0, zcond="add"):
        super().__init__()
        c1, c2, emb, zdim = C.c1, C.c2, C.emb, C.d_lat
        self.film = zcond == "film"
        zc = c2 if self.film else 0
        fr_in = x_ch + n_days + c_ch + n_static + extra_ch
        self.stem = CConv(fr_in * 4, c1)
        self.rb1 = ResBlock(c1, emb, zc)
        self.down = CConv(c1, c2, stride=2)
        self.zproj = nn.Conv2d(n_days * zdim, c2, 1)
        if self.film:
            self.zmix = nn.Conv2d(c2, c2, 1)
        self.rb2a, self.rb2b = ResBlock(c2, emb, zc), ResBlock(c2, emb, zc)
        self.merge = nn.Conv2d(c1 + c2, c1, 1)
        self.rb3 = ResBlock(c1, emb, zc)
        self.head = CConv(c1, 64)
        self.fin1, self.fin2 = CConv(16 + fr_in, 32), CConv(32, out_ch)
        self.emb = nn.Sequential(nn.Linear(EMB_IN, emb), nn.SiLU(), nn.Linear(emb, emb))
        nn.init.zeros_(self.fin2.conv.weight); nn.init.zeros_(self.fin2.conv.bias)

    def forward(self, fr, z, e):
        """fr: (B, fr_in, H, W) full-resolution inputs; z: (B, n_days, N, D) latent tokens; e: (B, EMB_IN).  Returns float32."""
        B = fr.shape[0]
        fr = fr.float()
        with amp_ctx():                                                               # ---- trunk: bf16 under --amp bf16 ----
            e = self.emb(e)
            zf = self.zproj(z.permute(0, 1, 3, 2).reshape(B, -1, C.ntok_h, C.ntok_w))   # per-day spatial projection of the tokens
            if self.film:
                zf = self.zmix(F.silu(zf))
            z8 = up2(zf, RZ_H, RZ_W)                                                  # 8 x 16
            z8f, z16f = (z8, up2(z8)) if self.film else (None, None)
            h1 = self.rb1(self.stem(F.pixel_unshuffle(fr, 2)), e, z16f)               # 16 x 32
            h2 = self.down(h1) + z8                                                   # 8 x 16
            h2 = self.rb2b(self.rb2a(h2, e, z8f), e, z8f)
            h = self.rb3(self.merge(torch.cat([h1, up2(h2)], 1)), e, z16f)
            h = F.pixel_shuffle(self.head(h), 2)                                      # (B, 16, 32, 64)
        with fp32_ctx():                                                              # ---- output stage: always float32 ----
            return self.fin2(F.silu(self.fin1(torch.cat([h.float(), fr], 1))))


def fourier(x, n):
    """x in [0,1] (B,) -> (B, n) sinusoidal features."""
    f = (2.0 ** torch.arange(n // 2, device=x.device)) * math.pi
    a = x[:, None] * f[None, :]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


# ---------------------------------------------------------------------------------------------------------------------
#  Spherical correlated prior:  xi = N (I - eta Lap_S2)^(-m) W,   W = spherical white noise,   Var(xi) = 1 at every cell
# ---------------------------------------------------------------------------------------------------------------------
def sphere_prior_operator(len_km=None, m=None):
    """Latitude matrices G_k (W/2+1, H, H), one per zonal wavenumber, such that  xi_hat_k = G_k w_hat_k  maps i.i.d. unit
    grid noise w to a Gaussian field that is (i) isotropic in physical distance on the sphere, (ii) periodic in longitude,
    (iii) regular at the poles and (iv) of EXACT unit variance at every grid cell.

    Construction: spherical white noise has variance 1/area per cell, so W = w / sqrt(area).  It is smoothed with m
    implicit steps of the discrete Laplace-Beltrami operator of sphere.py, (I - eta Lap)^(-m), eta = len^2.  The operator
    is diagonal in zonal wavenumber (FFT along longitude) and tridiagonal in latitude (flux form, zero flux at the poles),
    so each wavenumber is an H x H solve.  Because the zonal eigenvalue carries 1/cos^2(lat), short zonal waves are
    removed towards the poles, where grid cells are physically small.  The exact per-latitude variance is then divided out."""
    len_km, m = len_km or C.prior_len_km, m or C.prior_m
    eta = (len_km * 1e3) ** 2
    H, W, R = sp.H, sp.W, sp.R_EARTH
    c, ch = sp.coslat, sp._coslat_half
    D = np.zeros((H, H))                                    # meridional flux form of lap_s2
    for i in range(H):
        if i + 1 < H:
            D[i, i + 1] += ch[i + 1]; D[i, i] -= ch[i + 1]
        if i >= 1:
            D[i, i - 1] += ch[i]; D[i, i] -= ch[i]
    D = D / (sp.DLAT ** 2 * c[:, None] * R ** 2)
    k = np.arange(W // 2 + 1)
    lam = -(2.0 - 2.0 * np.cos(2 * np.pi * k / W)) / sp.DLON ** 2       # eigenvalues of the periodic second difference
    s = 1.0 / np.sqrt(sp.area[:, 0] * H * W)                # spherical white noise: 1 / sqrt(mean-one area)
    G = np.stack([np.linalg.matrix_power(np.linalg.inv(np.eye(H) - eta * (D + np.diag(lam[kk] / (R ** 2 * c ** 2)))), m) for kk in k]) * s[None, None, :]
    mult = np.full(W // 2 + 1, 2.0); mult[0] = mult[-1] = 1.0           # multiplicity of |k| in the full spectrum
    var = (mult[:, None] * (G ** 2).sum(-1)).sum(0) / W     # exact variance per latitude row
    return G / np.sqrt(var)[None, :, None]


def sphere_smooth(w, G):
    """Apply the spherical prior operator to white noise w (..., H, W); G: (W/2+1, H, H) complex tensor."""
    f = torch.fft.rfft(w, dim=-1, norm="ortho")                         # (..., H, W/2+1)
    f = torch.einsum("kij,...jk->...ik", G, f)
    return torch.fft.irfft(f, n=sp.W, dim=-1, norm="ortho")


class DecoderBase(nn.Module):
    def __init__(self, prep):
        super().__init__()
        LAT, LON = np.meshgrid(sp.lat, sp.lon, indexing="ij")
        amp = np.sqrt(prep.a1 ** 2 + prep.b1 ** 2)
        st = np.stack([np.sin(LAT), np.cos(LAT), np.sin(LON), np.cos(LON), (prep.mu - prep.mu.mean()) / (prep.mu.std() + 1e-12), (amp - amp.mean()) / (amp.std() + 1e-12)])
        self.register_buffer("static", torch.tensor(st, dtype=torch.float32))

    def feats(self, rho, lead, t_first, zflag, cflag):
        a = angle(t_first)
        cal = torch.stack([torch.sin(a), torch.cos(a)], -1).float()
        return torch.cat([fourier(rho, 16), fourier(lead.float() / K_HOR, 8), cal, zflag[:, None], cflag[:, None]], -1)


class D0Decoder(DecoderBase):
    """Capacity-matched deterministic frame-wise decoder (no stochastic input, no C)."""
    anchor = False

    def __init__(self, prep):
        super().__init__(prep)
        self.net = BlockUNet(n_days=1, x_ch=0, c_ch=0, out_ch=3)

    def forward(self, z, S, lead, t_day):
        """z: (B, N, D), S: (B, H, W), lead: (B,) lead day 1..K, t_day: (B,) absolute day -> y (B, 3, H, W)."""
        B = z.shape[0]
        fr = torch.cat([S[:, None], self.static[None].expand(B, -1, -1, -1)], 1)
        one, zero = torch.ones(B, device=z.device), torch.zeros(B, device=z.device)
        return self.net(fr, z[:, None], self.feats(zero, lead, t_day, one, zero))

    @torch.no_grad()
    def forecast(self, Z, S, t0, chunk=None):
        """Point forecast for whole rollouts: Z (B, K, N, D), S (B, K, H, W), t0 (B,) -> (B, K, 3, H, W) float32.
        Used as the frozen anchor of D3 (no gradient ever flows into D0)."""
        B, K, d, chunk = Z.shape[0], Z.shape[1], Z.device, chunk or C.chunk
        lead = torch.arange(1, K + 1, device=d).repeat(B)
        t_day = (t0[:, None] + torch.arange(1, K + 1, device=d)[None, :]).flatten()
        z, s = Z.flatten(0, 1), S.flatten(0, 1)
        out = [self(z[a:a + chunk], s[a:a + chunk], lead[a:a + chunk], t_day[a:a + chunk]) for a in range(0, B * K, chunk)]
        return torch.cat(out).reshape(B, K, 3, sp.H, sp.W).float()


class FlowDecoder(DecoderBase):
    """Block conditional flow matching decoder.
      c_rule  'all' (context at every block: D2, D2-cdrop, D3, C-only) or 'first' (context only at block 1: D1)
      use_z   False -> C-only
      prior   'iid' | 'sphere' | 'colored'
      zcond   'add' (v1) | 'film' (v2)
      anchor  True -> the network generates the residual around the frozen D0 forecast, which it also sees as input"""
    def __init__(self, prep, c_rule="all", use_z=True, prior="iid", zcond="add", anchor=False):
        super().__init__(prep)
        self.c_rule, self.use_z, self.prior, self.anchor = c_rule, use_z, PRIORS[prior], anchor
        self.net = BlockUNet(n_days=L_BLK, x_ch=3 * L_BLK, c_ch=4, out_ch=3 * L_BLK, extra_ch=3 * L_BLK if anchor else 0, zcond=zcond)
        if self.prior == "colored":                                                  # v1 kernels (index space)
            g = lambda sig, r: torch.exp(-0.5 * (torch.arange(-r, r + 1).float() / sig) ** 2)
            klat, klon = g(1.5, 4), g(1.6, 5)
            klat, klon = klat / klat.pow(2).sum().sqrt(), klon / klon.pow(2).sum().sqrt()   # unit output variance for white input
            self.register_buffer("klat", klat.view(1, 1, -1, 1), persistent=False); self.register_buffer("klon", klon.view(1, 1, 1, -1), persistent=False)
        if self.prior == "sphere":
            self.register_buffer("G", torch.tensor(sphere_prior_operator(), dtype=torch.complex64), persistent=False)

    def prior_noise(self, w):
        """Map white noise w (..., 3*L_blk, H, W) to the model's source distribution (identity for the iid prior).
        Correlated priors: AR(1) across the physical days of the block (lag-1 correlation prior_phi), then a spatial
        correlation -- 'sphere': (I - eta Lap_S2)^(-m) on spherical white noise, exact unit variance at every cell;
        'colored' (v1): separable Gaussian kernel in index space.  Always float32."""
        if self.prior == "iid":
            return w
        phi = C.prior_phi if self.prior == "sphere" else 0.7
        with fp32_ctx():
            sh = w.shape
            e = w.float().reshape(-1, L_BLK, 3, sp.H, sp.W)
            days = [e[:, 0]]
            for d in range(1, L_BLK):
                days.append(phi * days[-1] + math.sqrt(1 - phi ** 2) * e[:, d])
            x = torch.stack(days, 1)
            if self.prior == "sphere":
                return sphere_smooth(x, self.G).reshape(sh)
            x = x.reshape(-1, 1, sp.H, sp.W)
            x = F.conv2d(torch.cat([x[..., -5:], x, x[..., :5]], dim=-1), self.klon)                     # periodic in longitude
            x = F.conv2d(torch.cat([x[..., 1:5, :].flip(-2), x, x[..., -5:-1, :].flip(-2)], dim=-2), self.klat)   # reflect in latitude
            return x.reshape(sh)

    def velocity(self, x, rho, z, S, C_prev, cmask, blk, t_first, anchor=None):
        """x: (B, 3*L_blk, H, W) state at flow time rho (B,); z: (B, L_blk, N, D); S: (B, L_blk, H, W);
        C_prev: (B, 3, H, W) boundary context (preceding physical fields; for D3 their departure from the anchor), ignored
        where cmask = 0 (the network sees the has-context flag both as a channel and in the embedding);
        blk: (B,) block index; t_first: (B,) absolute day of the block's first day;
        anchor: (B, 3*L_blk, H, W) frozen D0 forecast of the block (D3 only).  Returns the float32 velocity."""
        B = x.shape[0]
        cm = cmask.float()[:, None, None, None]
        parts = [x, S, C_prev * cm, cm.expand(B, 1, sp.H, sp.W), self.static[None].expand(B, -1, -1, -1)]
        if self.anchor:
            parts.append(anchor)
        zflag = torch.full((B,), 1.0 if self.use_z else 0.0, device=x.device)
        if not self.use_z:
            z = torch.zeros_like(z)
        return self.net(torch.cat(parts, 1), z, self.feats(rho, blk * L_BLK + 1, t_first, zflag, cmask.float()))

    def sample_block(self, noise, z, S, C_prev, cmask, blk, t_first, J=None, solver=None, anchor=None):
        """Integrate dX/drho = f(X, rho | Z_b, S_b, C_{b-1}[, anchor]) from rho = 0 to 1 in J steps (note Eq. 3).
        J defaults to the evaluation setting (config j_steps); training passes config j_train.
        'euler': X <- X + h f(X, rho).   'heun': predictor X~ = X + h k1, corrector X <- X + h (k1 + f(X~, rho + h)) / 2.
        The state X stays in float32 throughout.  For D3 the result is the residual R_b (add the anchor outside)."""
        J, solver = J or C.j_steps, solver or C.ode_solver
        f = lambda xx, r: self.velocity(xx, torch.full((xx.shape[0],), r, device=xx.device), z, S, C_prev, cmask, blk, t_first, anchor)
        x, h = noise.float(), 1.0 / J
        for j in range(J):
            k1 = f(x, j * h)
            if solver == "heun":
                x = x + 0.5 * h * (k1 + f(x + h * k1, (j + 1) * h))
            else:
                x = x + h * k1
        return x

    @torch.no_grad()
    def sample_forecast(self, Z, S, C0, t0, M=10, J=None, solver=None, noise=None, drop_c0=False, drop_ctx=False, chunk=None, anchor=None):
        """Z: (B, K, N, D) frozen latent rollout, S: (B, K, H, W) frozen seasonal branch, C0: (B, 3, H, W) observed fields at init,
        t0: (B,) init day, anchor: (B, K, 3, H, W) frozen D0 forecast (D3 only).
        Returns ensemble (B, M, K, 3, H, W) in normalised units.  Every member carries its own boundary context.
        drop_c0: mask the observed context at block 1 (D1 -> latent-only);  drop_ctx: mask the context at every block."""
        B, dev, chunk = Z.shape[0], Z.device, chunk or C.chunk
        rep = lambda a: a.repeat_interleave(M, dim=0)
        Zr, Sr, t0r = rep(Z), rep(S), rep(t0)
        Ar = rep(anchor).reshape(B * M, K_HOR, 3, sp.H, sp.W) if self.anchor else None
        Cp = rep(C0) - Ar[:, 0] if self.anchor else rep(C0)          # D3: departure of the observation from the anchor's first day
        if noise is None:
            noise = torch.randn(B * M, N_BLK, 3 * L_BLK, sp.H, sp.W, device=dev)
        noise = self.prior_noise(noise)                     # `noise` is always white on input (common random numbers across models)
        out = []
        for b in range(N_BLK):
            sl = slice(b * L_BLK, (b + 1) * L_BLK)
            keep_c = (not drop_ctx) and (self.c_rule == "all" or (b == 0 and not drop_c0))
            cmask = torch.full((B * M,), 1.0 if keep_c else 0.0, device=dev)
            blk = torch.full((B * M,), b, dtype=torch.long, device=dev)
            Ab = Ar[:, sl].reshape(B * M, 3 * L_BLK, sp.H, sp.W) if self.anchor else None
            xb = torch.cat([self.sample_block(noise[i:i + chunk, b], Zr[i:i + chunk, sl], Sr[i:i + chunk, sl], Cp[i:i + chunk], cmask[i:i + chunk],
                                              blk[i:i + chunk], t0r[i:i + chunk] + b * L_BLK + 1, J, solver, Ab[i:i + chunk] if self.anchor else None)
                            for i in range(0, B * M, chunk)])
            xb = xb.reshape(B * M, L_BLK, 3, sp.H, sp.W)
            Cp = xb[:, -1]                                  # next boundary context: terminal state (D2) / terminal residual (D3)
            out.append(xb + Ar[:, sl] if self.anchor else xb)
        return torch.cat(out, 1).reshape(B, M, K_HOR, 3, sp.H, sp.W)


def block_to_days(x):
    """(B, 3*L_blk, H, W) -> (B, L_blk, 3, H, W)."""
    return x.reshape(x.shape[0], L_BLK, 3, sp.H, sp.W)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
