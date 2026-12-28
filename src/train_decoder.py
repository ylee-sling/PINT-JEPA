"""Train decoders on frozen latent rollouts.

Usage: python src/train_decoder.py NAME [--prior {iid,corr}] [--steps N]  + common flags (--seed S, ...)

  NAME   d0 | d1 | d2 | conly | d2_cdrop | d3_anchor | d2cn | d2nophys | planb
  --prior iid|corr   override the variant's noise prior for the iid-vs-correlated ablation; the run is then stored under
                     NAME_iid / NAME_corr (the same tag can be passed directly as NAME, e.g. d3_anchor_iid).
  Suffix _nophys on any flow variant (e.g. d3_anchor_nophys) trains it without the terminal-state physics terms.

Flow-matching objective (VPA Eqs. 13-14, linear path, velocity target Y - xi):
    X_rho = rho Y + (1 - rho) xi,   L_FM = E || f(X_rho, rho | Z_b, S_b, C_{b-1}) - (Y - xi) ||^2
D3-anchor trains the same objective on the residual R_b = Y_b - sg(Y_det_b) around the frozen D0 forecast; the boundary
context is the preceding day's departure from the anchor.  No loss term regresses a sample onto the mean, so the
residual variance is not penalised.
Context dropout (D2-cdrop p = 0.30, D3-anchor p = 0.20): the boundary context of a block is zeroed together with its
has-context flag, which forces the vector field to build the block from (Z_b, S_b[, anchor]) alone.
Terminal-state physics (rho = 1 ONLY): on a sub-batch the ODE sample X_1 (config j_train steps) is generated with gradients, the FULL
state is reconstructed (anchor + residual for D3), inverse-normalised to physical units, and L_spat / L_couple are
evaluated on it -- including the day pair that straddles the block boundary (context day -> first generated day).
No spatial or physical-time derivative ever touches X_rho, rho < 1.
Exposure-bias mitigation for conditioned models: scheduled sampling (generated context mixed in with probability p_gen)
plus small Gaussian noise on the context.
Plan-B (note Section 6C, off by default): cross-year same-date difference supervision on terminal samples sharing noise.

Checkpoint selection (v3): every 5 x log_every steps the EMA weights are scored on a fixed set of `dec_val_n` validation
blocks (D0: data MSE; flow decoders: flow-matching loss with fixed noise and stratified flow times) and, with the same
protocol, on `gap_n` training blocks (logged as "trn": in-sample latents versus the out-of-sample ones of "val").  With
select=best, model.pt is the check with the lowest validation loss; with select=last it is the final step (selection.py).

Data flow: the frozen latents Z and the frozen seasonal branch S are memory-mapped float16 files on disk; every other
quantity of a batch is assembled by indexing tensors that live on the compute device.
"""
import os, json, time, math, copy
import numpy as np
import torch
import torch.nn as nn
import sphere as sp
from config import C, num, mkdirs, banner, script_args
from data import Prep, DeviceData
from physics import Physics
from decoders import D0Decoder, FlowDecoder, block_to_days, n_params, L_BLK, N_BLK
from selection import Best, finish

CFG = dict(
    d0=dict(kind="det"),
    d1=dict(kind="flow", c_rule="first", use_z=True, phys=(0.02, 0.02), planb=0.0),
    d2=dict(kind="flow", c_rule="all", use_z=True, phys=(0.02, 0.02), planb=0.0),
    conly=dict(kind="flow", c_rule="all", use_z=False, phys=(0.02, 0.02), planb=0.0),
    # ---- v2 ----
    d2_cdrop=dict(kind="flow", c_rule="all", use_z=True, phys=(0.02, 0.02), planb=0.0, prior="sphere", zcond="film", p_drop="p_cdrop"),
    d3_anchor=dict(kind="flow", c_rule="all", use_z=True, phys=(0.02, 0.02), planb=0.0, prior="sphere", zcond="film", p_drop="p_adrop", anchor=True),
    # ---- ablations / legacy ----
    d2nophys=dict(kind="flow", c_rule="all", use_z=True, phys=(0.0, 0.0), planb=0.0),
    d2cn=dict(kind="flow", c_rule="all", use_z=True, phys=(0.02, 0.02), planb=0.0, prior="colored"),     # v1 correlated prior (index-space kernel)
    planb=dict(kind="flow", c_rule="all", use_z=True, phys=(0.02, 0.02), planb=0.25),                     # rejected in the sandbox pre-screening; off by default
)
PRIOR_SUFFIX = {"iid": "iid", "corr": "sphere"}
SUFFIX = {"iid": dict(prior="iid"), "corr": dict(prior="sphere"), "nophys": dict(phys=(0.0, 0.0))}


def resolve(tag):
    """Run tag -> (variant name, decoder config).  Suffixes on any flow variant: _iid / _corr override the noise prior,
    _nophys switches the terminal-state physics terms off; they can be combined (d3_anchor_iid_nophys)."""
    base, over = tag, {}
    while base not in CFG:
        head, _, suf = base.rpartition("_")
        if not head or suf not in SUFFIX:
            raise SystemExit(f"unknown decoder '{tag}' (variants: {', '.join(CFG)}; optional suffixes _iid, _corr, _nophys)")
        base, over = head, {**SUFFIX[suf], **over}
    cfg = dict(CFG[base])
    if over and cfg["kind"] != "flow":
        raise SystemExit(f"'{tag}': suffixes apply to flow decoders only")
    cfg.update(over)
    return base, cfg


def make_tag(name, prior=None):
    """Canonical run tag for a variant and an optional --prior override (no suffix when it equals the variant default)."""
    base, cfg = resolve(name)
    if prior is None or base != name:
        return name
    default = "iid" if cfg.get("prior", "iid") in ("iid", "white") else "corr"
    return name if prior == default else f"{name}_{prior}"


def build_model(tag, prep):
    _, cfg = resolve(tag)
    if cfg["kind"] == "det":
        return D0Decoder(prep)
    return FlowDecoder(prep, cfg["c_rule"], cfg["use_z"], cfg.get("prior", "iid"), cfg.get("zcond", "add"), cfg.get("anchor", False))


def load_decoder(tag, prep):
    """Trained decoder (EMA weights) on the compute device, in eval mode."""
    m = build_model(tag, prep)
    f = os.path.join(C.dir_runs, tag, "model.pt")
    if not os.path.exists(f):
        raise SystemExit(f"decoder '{tag}' has not been trained for seed {C.seed} ({f} is missing)")
    sd = torch.load(f, map_location="cpu")
    m.load_state_dict({k: v for k, v in sd.items() if k not in ("klat", "klon", "G")})      # prior operators are constants, not weights
    return m.to(C.device).eval()


class FrozenData:
    """Frozen latent rollouts + frozen seasonal branch (float16 memmaps) and device-side targets for one split."""
    def __init__(self, prep, dd, phys, split=None, arrays=None):
        self.prep, self.dd, self.phys, self.d0 = prep, dd, phys, None
        if arrays is None:
            self.Z = np.load(os.path.join(C.dir_frozen, f"Z_{split}.npy"), mmap_mode="r")
            self.S = np.load(os.path.join(C.dir_frozen, f"S_{split}.npy"), mmap_mode="r")
            self.t0 = np.load(os.path.join(C.dir_frozen, f"t0_{split}.npy"))
        else:
            self.Z, self.S, self.t0 = arrays
        assert self.Z.shape[1:] == (C.k_hor, C.ntok, C.d_lat), f"frozen latents {self.Z.shape} do not match the preset (K, N, D) = {(C.k_hor, C.ntok, C.d_lat)}"
        self.pos = {int(t): i for i, t in enumerate(self.t0)}
        self.n = len(self.t0)

    def attach_d0(self, d0):
        """Frozen deterministic decoder used as the anchor of D3 (evaluated on the fly, never trained here)."""
        self.d0 = d0.eval()
        for p in self.d0.parameters():
            p.requires_grad_(False)
        return self

    def dev(self, a):
        """numpy float16 -> float32 tensor on the device (the cast happens on the device)."""
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.dd.device).float()

    def norm_fields(self, t):
        """[(T - mu)/sig_A, u', v'] for a day-index tensor t (any shape) -> (..., 3, H, W)."""
        x = self.dd.X[t]
        return torch.cat([x[..., 1:2, :, :] + (self.phys.sref(t) / self.phys.sig_A)[..., None, :, :], x[..., 2:, :, :]], dim=-3)

    def c0(self, rows):
        """Observed physical context at the init day: [(T - mu - S_ref)/sig_A, u', v'] -> (n, 3, H, W)."""
        return self.dd.X[self.dd.idx(self.t0[np.asarray(rows)])][:, 1:]

    def latents(self, z_rows, s_rows=None):
        """Full-horizon Z (n, K, N, D) for inits z_rows and S (n, K, H, W) for inits s_rows (default: the same inits)."""
        z_rows = np.asarray(z_rows); s_rows = z_rows if s_rows is None else np.asarray(s_rows)
        return self.dev(self.Z[z_rows]), self.dev(self.S[s_rows])

    @torch.no_grad()
    def _d0(self, z, S, lead, t_day):
        """Frozen D0 on frames: z (n, N, D), S (n, H, W), lead (n,), t_day (n,) -> (n, 3, H, W) float32, no gradient."""
        assert self.d0 is not None, "this decoder needs the frozen D0 anchor: train d0 first (runs/d0/model.pt)"
        return torch.cat([self.d0(z[a:a + C.chunk], S[a:a + C.chunk], lead[a:a + C.chunk], t_day[a:a + C.chunk]) for a in range(0, z.shape[0], C.chunk)]).float()

    def block_batch(self, idx, blk, anchor=False):
        """Batch of blocks.  Keys: z (n,L,N,D), S (n,L,H,W), Y (n,3L,H,W) targets relative to the frozen seasonal branch,
        C (n,3,H,W) preceding physical day in the same units, S_C its seasonal field, t_first, blk; with anchor=True also
        A (n,3L,H,W) frozen D0 forecast of the block and A_prev (n,3,H,W) the anchor at the preceding day (for block 1,
        where D0 has no lead-0 output, the anchor's first forecast day)."""
        idx, blk = np.asarray(idx), np.asarray(blk)
        n, L, d = len(idx), L_BLK, self.dd.device
        z = self.dev(np.stack([self.Z[i, b * L:(b + 1) * L] for i, b in zip(idx, blk)]))
        S = self.dev(np.stack([self.S[i, b * L:(b + 1) * L] for i, b in zip(idx, blk)]))
        S_prev = self.dev(np.stack([self.S[i, b * L - 1] if b > 0 else np.zeros((sp.H, sp.W), np.float16) for i, b in zip(idx, blk)]))
        t0, blk_t = self.dd.idx(self.t0[idx]), self.dd.idx(blk)
        t_first = t0 + blk_t * L + 1
        days = t_first[:, None] + torch.arange(L, device=d)[None, :]
        Y = self.norm_fields(days)                                                     # (n, L, 3, H, W)
        Y = torch.cat([Y[:, :, :1] - S[:, :, None], Y[:, :, 1:]], dim=2)               # anomaly relative to the frozen seasonal branch
        S_C = torch.where((blk_t > 0)[:, None, None], S_prev, self.phys.sref(t0) / self.phys.sig_A)
        Cf = self.norm_fields(t_first - 1)                                              # preceding physical day
        Cf = torch.cat([Cf[:, :1] - S_C[:, None], Cf[:, 1:]], dim=1)
        out = dict(z=z, S=S, Y=Y.reshape(n, 3 * L, sp.H, sp.W), C=Cf, S_C=S_C, t_first=t_first, blk=blk_t, idx=idx)
        if anchor:
            lead = blk_t[:, None] * L + 1 + torch.arange(L, device=d)[None, :]
            A = self._d0(z.flatten(0, 1), S.flatten(0, 1), lead.flatten(), days.flatten()).reshape(n, L, 3, sp.H, sp.W)
            z_prev = self.dev(np.stack([self.Z[i, b * L - 1] if b > 0 else np.zeros((C.ntok, C.d_lat), np.float16) for i, b in zip(idx, blk)]))
            Ap = self._d0(z_prev, S_prev, (blk_t * L).clamp_min(1), t_first - 1)
            out["A"] = A.reshape(n, 3 * L, sp.H, sp.W)
            out["A_prev"] = torch.where((blk_t > 0)[:, None, None, None], Ap, A[:, 0])
        return out


def terminal_terms(model, phys, bp, cmask, noise, J=None, solver=None):
    """Generate rho = 1 samples with gradients, rebuild the full state and evaluate physics terms in physical units (float32).
    bp["C_in"] is the network's boundary context (for D3 the departure from the anchor); bp["C"] is the full preceding state."""
    d, anc = noise.device, model.anchor
    x1 = model.sample_block(noise, bp["z"], bp["S"], bp["C_in"], cmask, bp["blk"], bp["t_first"], J, solver, bp["A"] if anc else None)
    yd = block_to_days(x1 + bp["A"] if anc else x1)                                   # full state: anchor + residual for D3
    S_K = bp["S"] * phys.sig_A
    t5 = bp["t_first"][:, None] + torch.arange(L_BLK, device=d)[None, :]
    Th, uh, vh = phys.to_phys(yd, S_K, t5)
    Tt, ut, vt = phys.to_phys(block_to_days(bp["Y"]), S_K, t5)
    l_spat = phys.spat_loss(torch.stack([Th, uh, vh], 2), torch.stack([Tt, ut, vt], 2))
    # coupled residual over [context day, L_blk generated days]; the first pair straddles the block boundary
    Tc, uc, vc = phys.to_phys(bp["C"][:, None], bp["S_C"][:, None] * phys.sig_A, bp["t_first"][:, None] - 1)
    t6 = bp["t_first"][:, None] - 1 + torch.arange(L_BLK + 1, device=d)[None, :]
    R = phys.couple_residual(torch.cat([Tc, Th], 1), torch.cat([uc, uh], 1), torch.cat([vc, vh], 1), t6)     # (n, L_blk, H, W)
    pair_w = torch.cat([cmask[:, None].float(), torch.ones(R.shape[0], L_BLK - 1, device=d)], dim=1)         # straddling pair only where the model saw the context
    l_couple = ((R ** 2 * phys.w_safe).sum(dim=(-2, -1)) * pair_w).sum() / pair_w.sum()
    return yd, l_spat, l_couple


def sample_blocks(rng, n, c_rule):
    if c_rule == "first":                                    # D1: oversample block 1 so that half can be trained without C_0 (Z-only regime)
        return np.where(rng.random(n) < 1 / 3, 0, rng.integers(1, N_BLK, n))
    return rng.integers(0, N_BLK, n)


def make_stepper(tag, prep, phys, tr, seed=0):
    """-> (model on the device, step(frac) -> (total loss tensor, dict of detached loss tensors))."""
    (_, cfg), d = resolve(tag), C.device
    rng = np.random.default_rng(seed)
    model = build_model(tag, prep).to(d)
    det = cfg["kind"] == "det"
    anc = cfg.get("anchor", False)
    p_drop = float(getattr(C, cfg["p_drop"])) if cfg.get("p_drop") else 0.0
    wlat = torch.tensor((sp.coslat + 0.2) / (sp.coslat + 0.2).mean(), dtype=torch.float32, device=d)[:, None]
    area1, ar, shape = phys.area1, torch.arange(L_BLK, device=d), (3 * L_BLK, sp.H, sp.W)
    ctx = (lambda b: b["C"] - b["A_prev"]) if anc else (lambda b: b["C"])          # network boundary context
    tgt = (lambda b: b["Y"] - b["A"]) if anc else (lambda b: b["Y"])               # flow target (residual for D3; the anchor carries no gradient)
    keep = lambda n: torch.as_tensor((rng.random(n) >= p_drop).astype(np.float32), device=d)   # block-level context dropout

    def partner(i):
        """Same calendar date in a different training year (Plan-B)."""
        t = int(tr.t0[i]); y = int(prep.year[t])
        cands = [tr.pos[int(q)] for q in prep.same_date(t, prep.train_years[prep.train_years != y]) if int(q) in tr.pos]
        return int(rng.choice(cands)) if cands else int(rng.integers(0, tr.n))

    def step_det(frac):
        nb = C.d0_bs
        b = tr.block_batch(rng.integers(0, tr.n, nb), rng.integers(0, N_BLK, nb))
        lead = (b["blk"][:, None] * L_BLK + 1 + ar).flatten()
        t5 = b["t_first"][:, None] + ar[None, :]
        yh = model(b["z"].flatten(0, 1), b["S"].flatten(0, 1), lead, t5.flatten()).reshape(nb, L_BLK, 3, sp.H, sp.W)
        yt = block_to_days(b["Y"])
        l_data = (((yh - yt) ** 2) * area1).mean()
        S_K = b["S"] * phys.sig_A
        Th, uh, vh = phys.to_phys(yh, S_K, t5); Tt, ut, vt = phys.to_phys(yt, S_K, t5)
        l_spat = phys.spat_loss(torch.stack([Th, uh, vh], 2), torch.stack([Tt, ut, vt], 2))
        l_couple = phys.couple_loss(Th, uh, vh, t5)
        total = l_data + 0.1 * l_spat + 0.05 * l_couple        # same physics weights as the upstream objective
        return total, dict(data=l_data.detach(), spat=l_spat.detach(), couple=l_couple.detach())

    def step_flow(frac):
        c_rule, bs, rec = cfg["c_rule"], C.dec_bs, {}
        idx, blk = rng.integers(0, tr.n, bs), sample_blocks(rng, bs, c_rule)
        b = tr.block_batch(idx, blk, anc)
        Cc, Yt = ctx(b), tgt(b)
        if c_rule == "all":
            cmask = keep(bs)
            p_gen = 0.5 * float(np.clip((frac - 0.3) / 0.4, 0, 1))                    # scheduled sampling ramp
            sel = (blk > 0) & (rng.random(bs) < p_gen)
            if sel.any():
                ns = int(sel.sum())
                pb_ = tr.block_batch(idx[sel], blk[sel] - 1, anc)
                with torch.no_grad():                                                 # the model's own sample of the preceding block
                    xg = model.sample_block(model.prior_noise(torch.randn(ns, *shape, device=d)), pb_["z"], pb_["S"], ctx(pb_), torch.ones(ns, device=d),
                                            pb_["blk"], pb_["t_first"], J=C.j_train, anchor=pb_["A"] if anc else None)
                Cc = Cc.index_copy(0, tr.dd.idx(np.nonzero(sel)[0]), block_to_days(xg)[:, -1])   # generated state (D2) / generated residual (D3)
            rec["p_gen"] = p_gen
            Cc = Cc + 0.05 * torch.randn_like(Cc)
        else:
            cmask = torch.as_tensor(((blk == 0) & (rng.random(bs) < 0.5)).astype(np.float32), device=d)
        x0 = model.prior_noise(torch.randn_like(Yt)); rho = torch.rand(bs, device=d)
        x = rho[:, None, None, None] * Yt + (1 - rho[:, None, None, None]) * x0       # flow-matching path and target: float32
        v = model.velocity(x, rho, b["z"], b["S"], Cc, cmask, b["blk"], b["t_first"], b["A"] if anc else None)
        l_fm = (((v - (Yt - x0)) ** 2) * wlat).mean()
        total = l_fm; rec["fm"] = l_fm.detach()
        (ws, wst), wpb, n_term = cfg["phys"], cfg["planb"], C.n_term
        if n_term >= 2 and (ws > 0 or wst > 0 or wpb > 0):
            h = n_term // 2
            ia, blk_p = rng.integers(0, tr.n, h), sample_blocks(rng, h, c_rule)
            if wpb > 0:                                      # Plan-B: same calendar date, different training year, shared noise
                ib = np.array([partner(i) for i in ia]); noise = torch.randn(h, *shape, device=d).repeat(2, 1, 1, 1)
            else:
                ib = rng.integers(0, tr.n, h); noise = torch.randn(2 * h, *shape, device=d)
            bp = tr.block_batch(np.concatenate([ia, ib]), np.concatenate([blk_p, blk_p]), anc)
            cm_p = keep(2 * h) if c_rule == "all" else (bp["blk"] == 0).float()
            bp["C_in"] = ctx(bp)
            yd, l_spat, l_couple = terminal_terms(model, phys, bp, cm_p, model.prior_noise(noise), J=C.j_train)
            total = total + ws * l_spat + wst * l_couple
            rec.update(spat=l_spat.detach(), couple=l_couple.detach())
            if wpb > 0:
                err = yd[:, :, 0] - block_to_days(bp["Y"])[:, :, 0]               # (T_hat - T)/sig_A per sample (mu and S_hat cancel)
                l_pb = (((err[:h] - err[h:]) ** 2) * area1).mean()                # ||(T^A_hat - T^B_hat) - (T^A - T^B)||_A^2 / sig_A^2
                total = total + wpb * l_pb; rec["planb"] = l_pb.detach()
        return total, rec

    return model, (step_det if det else step_flow)


def make_val(tag, prep, phys, data, n=None, seed=123):
    """-> (val_loss(model), number of blocks).  val_loss scores a model on a FIXED set of blocks of `data` (a FrozenData split),
    identical at every call: data MSE for D0; flow-matching loss with fixed noise and stratified flow times for the flow
    decoders.  The blocks are drawn once, without replacement, from all (init, block) pairs: n of them (default: config
    dec_val_n), or every block for n = 0."""
    (_, cfg), d = resolve(tag), C.device
    anc, det = cfg.get("anchor", False), cfg["kind"] == "det"
    tot = data.n * N_BLK
    n = C.dec_val_n if n is None else n
    n = tot if not n else min(n, tot)
    vrng = np.random.default_rng(seed)
    pick = np.sort(vrng.choice(tot, n, replace=False))
    v_idx, v_blk = pick // N_BLK, pick % N_BLK
    v_rho = ((np.arange(n) + vrng.random(n)) / n)[vrng.permutation(n)].astype(np.float32)        # one flow time per stratum of (0, 1)
    wlat = torch.tensor((sp.coslat + 0.2) / (sp.coslat + 0.2).mean(), dtype=torch.float32, device=d)[:, None]
    ar = torch.arange(L_BLK, device=d)
    bs = C.d0_bs if det else C.dec_bs

    @torch.no_grad()
    def val_loss(m):
        m.eval()
        g = torch.Generator().manual_seed(1)                                                  # the same noise at every call
        total = 0.0
        for a in range(0, n, bs):
            vb = data.block_batch(v_idx[a:a + bs], v_blk[a:a + bs], anc)
            nb = len(v_idx[a:a + bs])
            if det:
                yh = m(vb["z"].flatten(0, 1), vb["S"].flatten(0, 1), (vb["blk"][:, None] * L_BLK + 1 + ar).flatten(), (vb["t_first"][:, None] + ar).flatten())
                v = (((yh.reshape(nb, L_BLK, 3, sp.H, sp.W) - block_to_days(vb["Y"])) ** 2) * phys.area1).mean()
            else:
                rho = torch.as_tensor(v_rho[a:a + bs], device=d)
                cm = torch.ones(nb, device=d) if cfg["c_rule"] == "all" else (vb["blk"] == 0).float()
                Yt = vb["Y"] - vb["A"] if anc else vb["Y"]
                Cc = vb["C"] - vb["A_prev"] if anc else vb["C"]
                vn = m.prior_noise(torch.randn(nb, 3 * L_BLK, sp.H, sp.W, generator=g).to(d))
                x = rho[:, None, None, None] * Yt + (1 - rho[:, None, None, None]) * vn
                v = (((m.velocity(x, rho, vb["z"], vb["S"], Cc, cm, vb["blk"], vb["t_first"], vb["A"] if anc else None) - (Yt - vn)) ** 2) * wlat).mean()
            total += num(v) * nb / n
        m.train()
        return total
    return val_loss, n


def train(tag, steps=None):
    name, cfg = resolve(tag)
    steps, seed = steps or C.dec_steps, C.seed
    lr, warm = C.dec_lr, C.dec_warm
    torch.manual_seed(seed)
    out = os.path.join(C.dir_runs, tag); os.makedirs(out, exist_ok=True)
    prep = Prep(); phys = Physics(prep, C.device); dd = DeviceData(prep, C.device)
    tr, va = FrozenData(prep, dd, phys, "train"), FrozenData(prep, dd, phys, "val")
    if cfg.get("anchor"):
        d0 = load_decoder("d0", prep)                                                 # frozen anchor
        tr.attach_d0(d0); va.attach_d0(d0)
    model, step_fn = make_stepper(tag, prep, phys, tr, seed)
    val_loss, n_val = make_val(tag, prep, phys, va)
    trn_loss, n_gap = make_val(tag, prep, phys, tr, n=C.gap_n, seed=321) if C.gap_n else (None, 0)   # same protocol, in-sample latents
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    flow = cfg["kind"] == "flow"
    print(f"[{tag}] params {n_params(model):,}  train inits {tr.n}  val inits {va.n}  steps {steps}  batch {C.dec_bs if flow else C.d0_bs}"
          + (f"  prior {model.prior}  training-time sampler {C.ode_solver} J={C.j_train}  context dropout {getattr(C, cfg['p_drop']) if cfg.get('p_drop') else 0.0}" if flow else ""), flush=True)
    crit = "validation flow-matching loss" if flow else "validation data MSE"
    print(f"[{tag}] validation every {5 * C.log_every} steps on {n_val} validation blocks" + (f" and {n_gap} training blocks (trn)" if n_gap else "") +
          f";  select={C.select}" + (f" (lowest {crit})" if C.select == "best" else " (final step)"), flush=True)
    log, best, t_start = [], Best(), time.time()
    f_ckpt = os.path.join(out, "ckpt.pt")
    for step in range(steps):
        cur_lr = lr * min(1.0, (step + 1) / warm) * (0.06 + 0.94 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        total, rec = step_fn(step / steps)
        opt.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            dcy = min(0.995, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.mul_(dcy).add_(p.detach(), alpha=1 - dcy)
        if step % C.log_every == 0 or step == steps - 1:
            rec = {k: num(v) for k, v in rec.items()}
            rec.update(step=step, lr=cur_lr, time=time.time() - t_start, total=num(total.detach()))
            if not math.isfinite(rec["total"]):
                raise SystemExit(f"[{tag}] non-finite loss at step {step}: {rec}")
            if step % (5 * C.log_every) == 0 or step == steps - 1:
                rec["val"] = val_loss(ema)
                if trn_loss is not None:
                    rec["trn"] = trn_loss(ema)
                best.offer(step, rec["val"], ema)
                torch.save(ema.state_dict(), f_ckpt)                               # crash insurance; model.pt is written only at the end
            log.append(rec)
            eta = (time.time() - t_start) / (step + 1) * (steps - step - 1) / 60
            print(f"[{tag}] " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}) + f"  eta {eta:.1f} min", flush=True)
    sel = finish(out, ema, best, steps - 1, log[-1]["val"], crit, tag, drop=(f_ckpt,), val_blocks=n_val)
    json.dump(log, open(os.path.join(out, "log.json"), "w"))
    json.dump(dict(config=C.public(), variant=name, decoder=cfg, seed=seed, steps=steps, selection=sel), open(os.path.join(out, "config.json"), "w"), indent=1)


if __name__ == "__main__":
    def build(p):
        p.add_argument("name", help="decoder variant or run tag (see the module docstring)")
        p.add_argument("--prior", choices=sorted(PRIOR_SUFFIX), default=None, help="override the variant's noise prior (ablation)")
        p.add_argument("--steps", type=int, default=None)
    a = script_args(__doc__, build)
    tag = make_tag(a.name, a.prior)
    mkdirs(); banner(f"train {tag}")
    train(tag, a.steps)
