"""Helper for run_all.sh and scripts/: configuration values, data tier, checkpoint step counts, timing projection.

  python src/runinfo.py get FIELD [FIELD ...]     print config values (after --preset / --set), space separated
  python src/runinfo.py tier                      data tier recorded in WORK/prep/stats.json ("none" if not prepared)
  python src/runinfo.py steps RUN                 optimisation steps of the checkpoint WORK/seed{S}/runs/RUN ("none" if absent,
                                                  "unknown" if the checkpoint carries no step count)
  python src/runinfo.py select RUN                selection rule model.pt of that run was saved with: best | last ("none" if absent;
                                                  checkpoints written by the v2 code are final-step checkpoints: last)
  python src/runinfo.py ckpt RUN                  both of the above on one line: "<steps> <select>"
  python src/runinfo.py disk                      GB of frozen-latent files one seed needs (after the data stage)
  python src/runinfo.py timing [--seeds N]        steps/s of every trained model of this seed and the projected duration of
                                                  the full preset (reads runs/*/log.json and logs/stage_times.tsv)
+ common flags (--preset, --work, --seed, --set ...)
"""
import os, sys, json
from config import C, script_args


def ckpt_steps(run):
    f = os.path.join(C.dir_runs, run, "config.json")
    if not os.path.exists(os.path.join(C.dir_runs, run, "model.pt")):
        return None
    if not os.path.exists(f):
        return "unknown"                                             # checkpoint without a recorded step count
    c = json.load(open(f))
    return c.get("steps", c.get("up_steps", "unknown"))


def ckpt_select(run):
    if not os.path.exists(os.path.join(C.dir_runs, run, "model.pt")):
        return None
    f = os.path.join(C.dir_runs, run, "config.json")
    return (json.load(open(f)).get("selection") or {}).get("rule", "last") if os.path.exists(f) else "last"


def timing(n_seeds):
    """Projection of the production run from a short run of the whole pipeline (scripts/timing_check.sh)."""
    rows = []
    for run in sorted(os.listdir(C.dir_runs)) if os.path.isdir(C.dir_runs) else []:
        f = os.path.join(C.dir_runs, run, "log.json")
        if not os.path.exists(f):
            continue
        log = json.load(open(f))
        if len(log) < 3:
            continue
        a, b = log[len(log) // 5], log[-1]                           # skip the first fifth (warm-up, lazy initialisation)
        rate = (b["step"] - a["step"]) / max(b["time"] - a["time"], 1e-9)
        n_full = C.up_steps if run == "upstream" else C.dec_steps    # step counts of the preset (+ --set overrides) = the production run
        rows.append((run, b["step"] + 1, rate, n_full))
    if not rows:
        raise SystemExit(f"no training logs under {C.dir_runs}")
    wall, f = {}, os.path.join(C.dir_logs, "stage_times.tsv")
    if os.path.exists(f):
        for line in open(f):
            k, v = line.rstrip("\n").split("\t")
            wall.setdefault(k, float(v))                             # first entry = the run that actually did the work (resumes append more)
    up = [r for r in rows if r[0] == "upstream"]
    dec = [r for r in rows if r[0] != "upstream"]
    # training stages: measured stage wall time (includes the parallel training of several decoders) scaled to the full step count;
    # fall back to steps / (steps per second) when a stage time is missing
    t_up = wall["upstream"] * up[0][3] / up[0][1] if (up and "upstream" in wall) else sum(r[3] / r[2] for r in up)
    t_dec = wall["decoders"] * dec[0][3] / max(r[1] for r in dec) if (dec and "decoders" in wall) else sum(r[3] / r[2] for r in dec)
    fixed = {k: wall[k] for k in ("export", "eval", "horizons", "aggregate") if k in wall}
    print(f"\nTiming of preset '{C.preset}' measured in {C.dir_seed}\n")
    print(f"{'model':<18s}{'steps run':>10s}{'steps/s':>10s}{'full steps':>12s}")
    for run, n, rate, n_full in rows:
        print(f"{run:<18s}{n:>10d}{rate:>10.2f}{n_full:>12d}")
    print(f"\n{'stage':<18s}{'measured':>12s}{'projected':>12s}")
    if "upstream" in wall:
        print(f"{'upstream':<18s}{wall['upstream'] / 60:>8.1f} min{t_up / 60:>8.1f} min")
    if "decoders" in wall:
        print(f"{'decoders (all)':<18s}{wall['decoders'] / 60:>8.1f} min{t_dec / 60:>8.1f} min")
    for k, v in fixed.items():
        print(f"{k:<18s}{v / 60:>8.1f} min{v / 60:>8.1f} min")
    per_seed = t_up + t_dec + sum(fixed.values())
    print(f"\nprojected for one seed:  {per_seed / 3600:.1f} h   (upstream {t_up / 3600:.1f} h, decoders {t_dec / 3600:.1f} h, other stages {sum(fixed.values()) / 3600:.1f} h)")
    print(f"projected for {n_seeds} seeds:   {n_seeds * per_seed / 3600:.1f} h")
    print("Training stages are scaled linearly from the measured stage time to the full step count, so the projection holds for the\n"
          "same DECODERS and PARALLEL settings as this timing run.  Evaluation, export and horizon stages do not depend on the step\n"
          "count; their times are the measured ones.  Start-up costs are included in the scaling, so the projection errs on the long side.")
    json.dump(dict(preset=C.preset, models=[dict(model=r[0], steps_run=r[1], steps_per_s=r[2], full_steps=r[3]) for r in rows], stage_seconds=wall,
                   projected_seconds=dict(upstream=t_up, decoders=t_dec, **fixed), projected_one_seed_h=per_seed / 3600, projected_h=n_seeds * per_seed / 3600, n_seeds=n_seeds),
              open(os.path.join(C.dir_seed, "timing.json"), "w"), indent=1)


def disk_gb():
    """Size of the float16 frozen-latent files of one seed: Z (n, K, N, D) + S (n, K, H, W) for train / val / test."""
    from data import Prep
    prep = Prep()
    n = len(prep.windows("train", C.train_stride)) + len(prep.windows("val", C.val_stride)) + len(prep.windows("test", 1))
    return n * C.k_hor * (C.ntok * C.d_lat + 32 * 64) * 2 / 2 ** 30


if __name__ == "__main__":
    def build(p):
        p.add_argument("cmd", choices=["get", "tier", "steps", "select", "ckpt", "disk", "timing"]); p.add_argument("args", nargs="*"); p.add_argument("--seeds", type=int, default=3)
    a = script_args(__doc__, build)
    if a.cmd == "get":
        print(" ".join(str(getattr(C, k)) for k in a.args))
    elif a.cmd == "tier":
        f = os.path.join(C.dir_prep, "stats.json")
        print(json.load(open(f))["tier"] if os.path.exists(f) else "none")
    elif a.cmd == "disk":
        print(f"{disk_gb():.1f}")
    elif a.cmd == "steps":
        print(ckpt_steps(a.args[0]) if ckpt_steps(a.args[0]) is not None else "none")
    elif a.cmd == "select":
        print(ckpt_select(a.args[0]) or "none")
    elif a.cmd == "ckpt":
        print(ckpt_steps(a.args[0]) if ckpt_steps(a.args[0]) is not None else "none", ckpt_select(a.args[0]) or "none")
    else:
        timing(a.seeds)
