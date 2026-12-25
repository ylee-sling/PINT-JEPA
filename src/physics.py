"""Physics-informed residuals and losses in inverse-normalised physical units (preprint Sections 2.6-2.7).

All residuals are divided by characteristic scales sigma_j estimated on the training split (Eq. 58).
Units: temperature K, time days (so tendencies are K/day), wind m/s, distances m.

IMPORTANT (Block-Flow note, rule on time axes): every function here differentiates along the PHYSICAL day axis and
the horizontal sphere only.  None of them is ever called on flow-matching states at rho < 1.

Precision: every public method runs in float32 whatever the caller does -- reduced-precision tensor arguments are
promoted and autocast is switched off inside (decorator `fp32`); calendar phases are computed in float64.
"""
import functools
import numpy as np
import torch
import sphere as sp
from config import C, LOWP, fp32_ctx, angle

EPS = 1e-8


def fp32(fn):
    @functools.wraps(fn)
    def wrap(self, *args):
        args = [a.float() if (torch.is_tensor(a) and a.dtype in LOWP) else a for a in args]
        with fp32_ctx():
            return fn(self, *args)
    return wrap


class Physics:
    def __init__(self, prep, device, beta_lap=0.5):
        s = prep.stats
        self.device = torch.device(device)
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        self.mu, self.a1, self.b1 = f(prep.mu), f(prep.a1), f(prep.b1)
        self.q = f(prep.q)                                        # (3,H,W) harmonic forcing coefficients [K/day]
        self.kappa_day = s["kappa"] * sp.DAY                      # m^2/day
        self.inv_tau = s["inv_tau"]                               # 1/day
        self.sig_st = s["sig_st"]
        self.sig_grad, self.sig_lap = f(s["sig_grad"]), f(s["sig_lap"])
        self.sig_temp = s["sig_temp"]
        self.sig_A = s["sig_A"]
        self.sig_w = f(prep.sig_w)
        self.clim_w = f(prep.clim_coef[1:]).reshape(2, 7, sp.H, sp.W)   # wind climatology harmonics (train only)
        self.w_safe, self.area = f(sp.w_safe), f(sp.area)
        self.area1 = self.area * (sp.H * sp.W)                    # mean-one area weights
        self.beta_lap = beta_lap

    # ---- unit transforms -------------------------------------------------------------------------------------
    @fp32
    def sref(self, t):
        """S_ref(x,t) in K for absolute day index tensor t (...,) -> (..., H, W)."""
        a = angle(t)
        return torch.sin(a).float()[..., None, None] * self.a1 + torch.cos(a).float()[..., None, None] * self.b1

    @fp32
    def wind_clim(self, t):
        """Train climatology of (u, v) at absolute day index tensor t (...,) -> (..., 2, H, W)."""
        a = angle(t)
        basis = torch.stack([torch.ones_like(a)] + [fn(h * a) for h in (1, 2, 3) for fn in (torch.sin, torch.cos)], -1).float()   # (..., 7)
        return torch.einsum("...k,ckhw->...chw", basis, self.clim_w)

    @fp32
    def to_phys(self, y_norm, S_K, t):
        """y_norm (..., 3, H, W) = [A/sig_A, u', v'], S_K (..., H, W) seasonal field in K, t (...,) day index
        -> T [K], u, v [m/s]:  T = mu + S + sig_A A,  wind = climatology(x, t) + sig_w * anomaly."""
        T = self.mu + S_K + y_norm[..., 0, :, :] * self.sig_A
        wc = self.wind_clim(t)
        u = y_norm[..., 1, :, :] * self.sig_w[0] + wc[..., 0, :, :]
        v = y_norm[..., 2, :, :] * self.sig_w[1] + wc[..., 1, :, :]
        return T, u, v

    # ---- coupled advection-diffusion residual (Eqs. 51-54) --------------------------------------------------------
    @fp32
    def couple_residual(self, T, u, v, t):
        """Normalised residual between consecutive physical days.
        T,u,v: (..., K, H, W) physical units; t: (..., K) absolute day index.  Returns (..., K-1, H, W).
        R = dT/dt + <v.grad T> - kappa <lap T> - Q,   Q = q0 + q1 sin(wt) + q2 cos(wt) - (T - mu - S_ref)/tau_r,
        with <.> the average of the two days (trapezoid in physical time)."""
        gx, gy = sp.grad_h(T)
        adv = (u * gx + v * gy) * sp.DAY
        lap = sp.lap_s2(T) * self.kappa_day
        A = T - self.mu - self.sref(t)
        rhs = -adv + lap - self.inv_tau * A
        am = angle(0.5 * (t[..., 1:] + t[..., :-1]).to(torch.float64))
        Q = self.q[0] + torch.sin(am).float()[..., None, None] * self.q[1] + torch.cos(am).float()[..., None, None] * self.q[2]
        R = (T[..., 1:, :, :] - T[..., :-1, :, :]) - 0.5 * (rhs[..., 1:, :, :] + rhs[..., :-1, :, :]) - Q
        return R / (self.sig_st + EPS)

    @fp32
    def couple_loss(self, T, u, v, t):
        R = self.couple_residual(T, u, v, t)
        return (R ** 2 * self.w_safe).sum(dim=(-2, -1)).mean()

    # ---- spatial structural consistency (Eqs. 44-49) ----------------------------------------------------------------
    @fp32
    def spat_loss(self, pred, true):
        """pred/true: (..., 3, H, W) physical fields (T, u, v). Gradient + Laplacian mismatch, normalised per channel."""
        d = pred - true
        gx, gy = sp.grad_h(d)
        lg = ((gx ** 2 + gy ** 2) / (self.sig_grad[:, None, None] ** 2) * self.w_safe).sum(dim=(-2, -1)).mean()
        lp = sp.lap_s2(d)
        ll = ((lp ** 2) / (self.sig_lap[:, None, None] ** 2) * self.w_safe).sum(dim=(-2, -1)).mean()
        return lg + self.beta_lap * ll

    # ---- temporal harmonic prior on the seasonal branch (Eqs. 40-43) ---------------------------------------------------
    @fp32
    def temp_loss(self, S_K):
        """S_K: (..., K, H, W) predicted seasonal component in K along physical days (K >= 3)."""
        d2 = S_K[..., 2:, :, :] - 2 * S_K[..., 1:-1, :, :] + S_K[..., :-2, :, :]
        R = (d2 + C.omega ** 2 * S_K[..., 1:-1, :, :]) / (self.sig_temp + EPS)
        return (R ** 2 * self.area).sum(dim=(-2, -1)).mean()

    # ---- evaluation metrics (SGE / SLE, Eqs. 116-117), physical units -------------------------------------------------
    @fp32
    def sge_sle(self, pred_T, true_T):
        d = pred_T - true_T
        gx, gy = sp.grad_h(d)
        sge = ((gx ** 2 + gy ** 2) * self.w_safe).sum(dim=(-2, -1))
        sle = (sp.lap_s2(d) ** 2 * self.w_safe).sum(dim=(-2, -1))
        return sge, sle                                           # squared; take sqrt of means outside
