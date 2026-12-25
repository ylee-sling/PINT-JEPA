"""Single source of truth for sizes, paths, device and numerical precision.

Every script accepts the same common flags (each also has an environment-variable form):

  --preset {l4,sandbox,smoke}      size preset, default l4                               PJ_PRESET
  --device {auto,cuda,cuda:N,cpu}  auto = cuda when available                            PJ_DEVICE
  --amp {auto,bf16,none}           auto = bf16 on CUDA, none on CPU                      PJ_AMP
  --work DIR                       output root (layout below), default <repo>/work       PJ_WORK
  --data_dir DIR                   raw-data cache, default <repo>/data                   PJ_DATA_DIR
  --seed S                         run seed: upstream, decoders, WORK/seed{S}/           PJ_SEED
  --ode_solver {euler,heun}        ODE solver of the flow decoders (preset default: heun)
  --j_steps J                      ODE steps of the evaluation sampler (l4 default: 8; heun = 2 network evaluations per step);
                                   the training-time samples use the config field j_train (l4 default: 4)
  --set key=value                  override any preset field (repeatable)                PJ_SET="k=v;k=v"

Two fields set the protocol of a run (v3):
  --set select=best|last           which checkpoint a training run leaves in model.pt: the one with the lowest validation
                                   loss (default) or the final step (the v2 behaviour)
  --set eval_split=test|val        the years on which Experiments 1-3 and the horizon evaluation are scored.  val = the
                                   validation years; use it to choose step budgets, samplers and variants, so that the
                                   test years are scored once, with the configuration already fixed

Layout:  <repo>/data/                      raw-data cache shared by every run: era5_daily_32x64.pt, synthetic_18y.npz
                                           (the smoke preset uses WORK/data instead, so a smoke test never touches real data)
         WORK/prep/                        split + train-only statistics, shared by all seeds
         WORK/seed{S}/runs|frozen|logs     everything that depends on the seed
         WORK/seed{S}/results/             evaluation on the test years        (eval_split=val: results_val/)
         WORK/results_multiseed/           cross-seed summary (aggregate_seeds.py; eval_split=val: results_multiseed_val/)

Precision policy (see README, "Mixed precision"):
  * `amp_ctx()`  marks the regions that may run under bf16 autocast (network trunks);
  * `fp32_ctx()` marks regions that must run in float32 whatever the caller does (GRU, output heads, the Euler state,
    every spherical derivative and physics residual);
  * calendar phases are evaluated in float64 (`angle`) so that omega * t is exact for any day index.
"""
import os, sys, argparse, contextlib, dataclasses, math
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOWP = (torch.bfloat16, torch.float16)


@dataclasses.dataclass
class Cfg:
    preset: str = "l4"
    # ---- data ------------------------------------------------------------------------------------------------
    data: str = "auto"            # auto (ERA5 cache if present, else synthetic) | era5 | synthetic | dummy (smoke test only)
    n_years: int = 18             # synthetic tiers: number of model years
    train_years: int = 12         # synthetic tiers: chronological split, test = remaining years
    val_years: int = 2
    year_len: int = 365           # synthetic tiers: days per model year (day-index calendar)
    p_year: float = 365.25        # period of the calendar embedding and of the harmonic prior [days]
    era5_first: int = 1979        # ERA5 tier: preprint Table 2 (train 1979-2015, val 2016-2018, test 2019-2022)
    era5_train_end: int = 2015
    era5_val_end: int = 2018
    era5_last: int = 2022
    # ---- horizons --------------------------------------------------------------------------------------------
    l_ctx: int = 90               # historical context [days] (preprint Table 3)
    k_hor: int = 30               # forecast horizon [days]
    l_blk: int = 5                # block length of the block-flow decoders [days]
    # ---- upstream PINT-JEPA ----------------------------------------------------------------------------------
    patch: tuple = (4, 8)         # lat x lon cells per token -> 8 x 8 = 64 tokens
    d_lat: int = 192
    heads: int = 6
    pred_depth: int = 4
    up_steps: int = 12000
    up_bs: int = 32
    up_lr: float = 5e-4
    up_warm: int = 500
    n_phys: int = 32              # samples per batch on which the physics regularisers are evaluated
    amp_predictor: bool = False   # True: also run the context block + latent rollout under bf16 (L_temp 0.73 -> 5.0 on the sandbox model)
    up_val_every: int = 300       # upstream validation interval in steps (a multiple of log_every; 0 = 6 x log_every, the v2 interval)
    up_best_stage: int = 3        # select=best: earliest stage of the 3-stage schedule a best checkpoint may come from
                                  # (3 = every loss term is switched on; 1 = any validation check)
    # ---- decoders --------------------------------------------------------------------------------------------
    c1: int = 128                 # U-Net width at 16 x 32
    c2: int = 256                 # U-Net width at 8 x 16
    emb: int = 256
    dec_steps: int = 10000
    dec_bs: int = 64              # blocks per step (flow decoders)
    d0_bs: int = 32               # blocks per step (deterministic D0; each block = l_blk frames)
    n_term: int = 16              # terminal-state (rho = 1) physics sub-batch
    dec_lr: float = 5e-4
    dec_warm: int = 500
    p_cdrop: float = 0.30         # d2_cdrop: block-level context dropout probability during training
    p_adrop: float = 0.20         # d3_anchor: dropout probability of the residual boundary context
    # ---- model selection (v3) --------------------------------------------------------------------------------
    select: str = "best"          # best: model.pt = the checkpoint with the lowest validation loss (upstream: validation data loss over
                                  # all leads, checks from stage up_best_stage on; D0: validation data MSE; flow decoders: validation
                                  # flow-matching loss) | last: model.pt = the final step (v2)
    gap_n: int = 512              # training windows (upstream) / blocks (decoders) re-scored at every validation check with the
                                  # validation protocol, to log the train-validation gap; 0 = off
    # ---- noise prior and ODE solver --------------------------------------------------------------------------
    prior_len_km: float = 700.0   # spherical prior: length scale sqrt(eta) of (I - eta Lap_S2)^(-m) [km]; 700 km -> ~0.89 correlation at 625 km
    prior_m: int = 2              # spherical prior: number of implicit Laplace-Beltrami smoothing steps
    prior_phi: float = 0.7        # lag-1 correlation of the prior across the physical days of a block
    ode_solver: str = "heun"      # euler | heun (RK2); used for training-time terminal samples and as evaluation default
    j_train: int = 4              # ODE steps of the training-time samples (terminal-state physics, scheduled sampling)
    # ---- evaluation ------------------------------------------------------------------------------------------
    eval_split: str = "test"      # test | val: years scored by Experiments 1-3 and the horizon evaluation (val -> results_val/)
    m_ens: int = 10
    j_steps: int = 8              # ODE steps of the EVALUATION sampler (heun: 2 network evaluations per step).  The sandbox showed that
                                  # Heun J = 3 is far from converged (spread/skill 0.28 vs 0.71 at J = 4 and 0.89 at J = 8, same weights)
    date_stride: int = 7          # calendar-date stride of the date-aligned evaluation inits
    eval_bs: int = 16             # forecasts per evaluation batch
    chunk: int = 320              # members per sampling call
    n_boot: int = 2000
    js_d2: tuple = (1, 2, 4, 8)   # step sweep, Euler
    js_heun: tuple = (2, 3, 4, 8, 16)   # step sweep, Heun (the last entry is the convergence reference of aggregate.py)
    js_d1: tuple = (2, 8)
    k_eval: tuple = (1, 7, 30, 90)    # horizons of the extended deterministic rollout evaluation (eval_horizons.py)
    js_stride: int = 2            # every js_stride-th evaluation init enters the sweeps
    export_bs: int = 128
    train_stride: int = 1         # export every train_stride-th training init (2 halves the size of the frozen-latent files)
    val_stride: int = 1           # export every val_stride-th validation init (v2: 3).  eval_split=val needs 1
    log_every: int = 100
    val_n: int = 0                # upstream validation windows per check; 0 = every window of the validation years (v2: 96)
    dec_val_n: int = 2048         # decoder validation blocks per check, fixed for the whole run; 0 = every block (v2: 64)
    lat_reps: int = 7             # repetitions per latency measurement (median)
    fig_dpi: int = 150

    # ---- derived ---------------------------------------------------------------------------------------------
    @property
    def n_blk(self):
        return self.k_hor // self.l_blk

    @property
    def ntok_h(self):
        return 32 // self.patch[0]

    @property
    def ntok_w(self):
        return 64 // self.patch[1]

    @property
    def ntok(self):
        return self.ntok_h * self.ntok_w

    @property
    def omega(self):
        return 2 * math.pi / self.p_year

    @property
    def bins(self):
        """Lead-time bins as python slices bounds: first block, up to half the horizon, second half."""
        e = [(0, self.l_blk), (self.l_blk, self.k_hor // 2), (self.k_hor // 2, self.k_hor)]
        return {f"d{a + 1:02d}_{b:02d}": (a, b) for a, b in e}

    @property
    def lt(self):                 # "long-term regime" window: second half of the horizon (days 15-30 for K = 30)
        return (self.k_hor // 2 - 1, self.k_hor)

    @property
    def boundary_tau(self):       # increment tau -> tau + 1 crosses a block boundary
        return [self.l_blk * b for b in range(1, self.n_blk)]

    def leads(self, cand):
        return [k for k in cand if k <= self.k_hor]

    def public(self):
        d = dataclasses.asdict(self)
        d.update(n_blk=self.n_blk, ntok=self.ntok, bins=self.bins, lt=list(self.lt), boundary_tau=self.boundary_tau, seed=getattr(self, "seed", 0))
        return d

    def check(self):
        assert self.k_hor % self.l_blk == 0 and self.n_blk >= 2, "k_hor must be a multiple of l_blk (>= 2 blocks)"
        assert 32 % self.patch[0] == 0 and 64 % self.patch[1] == 0, "patch must tile the 32 x 64 grid"
        assert 8 % self.ntok_h == 0 and 16 % self.ntok_w == 0, "token grid must divide the 8 x 16 U-Net bottleneck (patch >= (4, 4))"
        assert self.patch[0] % 2 == 0 and self.patch[1] % 2 == 0, "patch sides must be even (overlap-add halo = patch / 2)"
        assert self.d_lat % self.heads == 0 and self.c1 % 8 == 0 and self.c2 % 8 == 0
        assert self.k_hor // 2 > self.l_blk, "horizon too short for the three lead-time bins"
        assert self.ode_solver in ("euler", "heun"), "ode_solver must be euler or heun"
        assert self.j_steps >= 1 and self.j_train >= 1
        assert self.select in ("best", "last"), "select must be best or last"
        assert self.eval_split in ("test", "val"), "eval_split must be test or val"
        assert self.up_best_stage in (1, 2, 3), "up_best_stage must be 1, 2 or 3"
        assert self.up_val_every >= 0 and self.up_val_every % self.log_every == 0, "up_val_every must be a multiple of log_every (validation runs on log steps)"
        assert self.val_stride >= 1 and self.val_n >= 0 and self.dec_val_n >= 0 and self.gap_n >= 0


PRESETS = {
    # what the NVIDIA L4 run uses.  Step counts / widths were sized by estimate (no GPU was available when this was written).
    "l4": {},
    # exactly the configuration that was trained and evaluated in the 2-core CPU sandbox (reference numbers in README)
    "sandbox": dict(data="synthetic", l_ctx=30, d_lat=96, heads=4, pred_depth=2, up_steps=1500, up_bs=16, up_lr=1e-3, up_warm=100, n_phys=8,
                    c1=64, c2=128, emb=128, dec_steps=1200, dec_bs=16, d0_bs=6, n_term=6, dec_lr=8e-4, dec_warm=100,
                    eval_bs=8, chunk=80, js_d2=(1, 2, 4, 8), js_heun=(2, 3, 4), js_stride=4, export_bs=64, log_every=50, ode_solver="euler", j_steps=2, j_train=2,
                    select="last", up_val_every=0, gap_n=0, val_n=96, dec_val_n=64, val_stride=3),          # the v2 protocol, as it was run
    # seconds-long sanity run on tiny dummy data: 2 optimisation steps per model, every pipeline stage
    "smoke": dict(data="dummy", n_years=7, train_years=3, val_years=2, year_len=48, p_year=48.0, l_ctx=6, k_hor=15, d_lat=16, heads=2, pred_depth=1,
                  up_steps=2, up_bs=4, up_warm=1, n_phys=2, c1=8, c2=16, emb=16, dec_steps=2, dec_bs=4, d0_bs=2, n_term=2, dec_warm=1,
                  m_ens=3, date_stride=24, eval_bs=4, chunk=12, n_boot=20, js_d2=(1, 2), js_heun=(2,), js_d1=(2,), js_stride=2, export_bs=64, log_every=1,
                  val_n=8, dec_val_n=8, gap_n=8, up_val_every=0, lat_reps=1, fig_dpi=60, j_steps=2, j_train=2, k_eval=(1, 7, 20)),
}


def common_parser():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--preset", default=os.environ.get("PJ_PRESET", "l4"), choices=sorted(PRESETS))
    p.add_argument("--device", default=os.environ.get("PJ_DEVICE", "auto"), help="auto | cuda | cuda:N | cpu")
    p.add_argument("--amp", default=os.environ.get("PJ_AMP", "auto"), choices=["auto", "bf16", "none"])
    p.add_argument("--work", default=os.environ.get("PJ_WORK", os.path.join(ROOT, "work")))
    p.add_argument("--data_dir", default=os.environ.get("PJ_DATA_DIR"), help="raw-data cache; default <repo>/data (smoke preset: WORK/data)")
    p.add_argument("--seed", type=int, default=int(os.environ.get("PJ_SEED", "0")), help="run seed; outputs go to WORK/seed{S}/")
    p.add_argument("--ode_solver", choices=["euler", "heun"], default=None, help="ODE solver of the flow decoders (same as --set ode_solver=...)")
    p.add_argument("--j_steps", type=int, default=None, help="ODE steps J of the evaluation sampler (same as --set j_steps=...)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a preset field, e.g. --set dec_steps=20000")
    return p


def _coerce(field, text):
    t = field.type if isinstance(field.type, type) else {"int": int, "float": float, "str": str, "bool": bool, "tuple": tuple}[field.type]
    if t is bool:
        return text.lower() in ("1", "true", "yes", "on")
    if t is tuple:
        return tuple(int(x) for x in text.replace("x", ",").split(",") if x)
    return t(text)


def _build():
    a, _ = common_parser().parse_known_args()
    c = Cfg(preset=a.preset, **PRESETS[a.preset])
    fields = {f.name: f for f in dataclasses.fields(Cfg)}
    for kv in [s for s in os.environ.get("PJ_SET", "").split(";") if s] + a.set:
        k, v = kv.split("=", 1)
        if k not in fields:
            raise SystemExit(f"--set: unknown config field '{k}' (known: {', '.join(sorted(fields))})")
        setattr(c, k, _coerce(fields[k], v))
    if a.ode_solver:
        c.ode_solver = a.ode_solver
    if a.j_steps:
        c.j_steps = a.j_steps
    c.check()
    # ---- device ----
    name = a.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but torch.cuda.is_available() is False "
                         "(check the NVIDIA driver and that the installed torch wheel is a CUDA build: python -c 'import torch; print(torch.__version__, torch.version.cuda)')")
    c.device = torch.device(name)
    c.dev_type = c.device.type
    # ---- mixed precision ----
    amp = a.amp
    if amp == "auto":
        amp = "bf16" if c.dev_type == "cuda" else "none"
    if amp == "bf16" and c.dev_type == "cuda" and not torch.cuda.is_bf16_supported():
        print("[config] this GPU does not support bfloat16 natively -> falling back to float32", flush=True)
        amp = "none"
    if c.dev_type not in ("cuda", "cpu"):
        amp = "none"
    c.amp = amp
    if c.dev_type == "cuda":
        # TF32 stays OFF on purpose, so that "float32" regions are true float32: the latent rollout and the seasonal
        # read-out feed a second time-difference (L_temp) whose scale is ~2e-3 K/day^2, and the float32 output stage of
        # the decoders feeds the spatial and coupled residuals.  (bf16 autocast regions are unaffected.)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if "NTHREADS" in os.environ:
        torch.set_num_threads(int(os.environ["NTHREADS"]))
    # ---- paths ----
    c.work, c.seed = os.path.abspath(a.work), int(a.seed)
    c.dir_prep = os.path.join(c.work, "prep")                                                        # shared by all seeds
    c.dir_data = os.path.abspath(a.data_dir) if a.data_dir else os.path.join(c.work if c.preset == "smoke" else ROOT, "data")
    c.dir_seed = os.path.join(c.work, f"seed{c.seed}")                                               # seed-specific
    c.dir_runs, c.dir_frozen, c.dir_logs = (os.path.join(c.dir_seed, s) for s in ("runs", "frozen", "logs"))
    c.era5_file = os.path.join(c.dir_data, "era5_daily_32x64.pt")
    c.era5_legacy = os.path.join(c.dir_data, "era5_daily_5.625deg.npz")                              # v1 file name, still read
    set_eval_split(c, c.eval_split)
    return c


def res_name(split):
    """Name of the per-seed results folder for an evaluation split: results (test years) / results_val (validation years)."""
    return "results" if split == "test" else f"results_{split}"


def set_eval_split(c, split):
    """Point the evaluation outputs of config `c` at the folders of `split` (test | val)."""
    assert split in ("test", "val"), "eval_split must be test or val"
    c.eval_split, c.res_name = split, res_name(split)
    c.split_label = "test" if split == "test" else "validation"
    c.dir_res = os.path.join(c.dir_seed, c.res_name)
    c.dir_raw = os.path.join(c.dir_res, "raw")
    c.dir_multi = os.path.join(c.work, "results_multiseed" + ("" if split == "test" else f"_{split}"))


C = _build()


def mkdirs():
    for d in (C.dir_data, C.dir_prep, C.dir_frozen, C.dir_runs, C.dir_res, C.dir_raw, C.dir_logs):
        os.makedirs(d, exist_ok=True)


def script_args(description, build=None):
    """Parse a script's own arguments on top of the common flags."""
    p = argparse.ArgumentParser(description=description, parents=[common_parser()], formatter_class=argparse.RawDescriptionHelpFormatter)
    if build:
        build(p)
    return p.parse_args()


def banner(stage):
    if C.dev_type == "cuda":
        i = C.device.index or 0
        dev = f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 2 ** 30:.0f} GB)"
    else:
        dev = f"{C.dev_type} ({torch.get_num_threads()} threads)"
    print(f"[{stage}] preset={C.preset}  seed={C.seed}  device={dev}  amp={C.amp}  torch={torch.__version__}  work={C.work}", flush=True)


def amp_ctx():
    """Region that may run under bfloat16 autocast (network trunks only)."""
    if C.dev_type not in ("cuda", "cpu"):
        return contextlib.nullcontext()
    return torch.autocast(device_type=C.dev_type, dtype=torch.bfloat16, enabled=C.amp == "bf16")


def fp32_ctx():
    """Region that must run in float32 even when the caller is inside an autocast region."""
    if C.dev_type not in ("cuda", "cpu"):
        return contextlib.nullcontext()
    return torch.autocast(device_type=C.dev_type, enabled=False)


def f32(x):
    return x.float() if x.dtype in LOWP else x


def angle(t, harmonic=1):
    """Calendar phase harmonic * omega * t in float64 (exact for any integer or half-integer day index)."""
    return (harmonic * C.omega) * t.to(torch.float64)


def sync():
    if C.dev_type == "cuda":
        torch.cuda.synchronize()


def num(x):
    """Tensor -> python float for logging (NaN on the shape-only 'meta' device)."""
    return float("nan") if (torch.is_tensor(x) and x.device.type == "meta") else float(x)
