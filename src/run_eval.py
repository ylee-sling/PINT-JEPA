"""Evaluation jobs.   Usage: python src/run_eval.py JOB [JOB ...]  + common flags      -> WORK/seed{S}/results/raw/JOB.npz
(scored on the test years; with --set eval_split=val on the validation years -> WORK/seed{S}/results_val/raw/JOB.npz)

  clim, persist, d0lite, d0          deterministic references;  climens = climatological ensemble (same dates, training years)
  <tag>                              block-flow ensemble of a trained decoder (d1, d2, conly, d2_cdrop, d3_anchor, d2cn, ...,
                                     also prior ablations such as d3_anchor_iid); M members, config ode_solver / j_steps,
                                     common random numbers
  zonly                              d1 with the observed context masked at block 1 (latent pathway only)
  <tag>_noctx                        a context-dropout model (d2_cdrop, d3_anchor) sampled without any boundary context
  <tag>@<solver><J>                  the same ensemble with another sampler on the full evaluation set, e.g. d2@heun3, d3_anchor@euler2
  swap_<tag>                         cross-year same-date latent swap (Experiment 3); <tag> may be d0 or any flow decoder
  jsweep_<tag>                       ODE sweep: Euler J in js_d2 and Heun J in js_heun, on every js_stride-th eval init
  latency                            wall-clock decoding time per forecast
"""
import os, re, json, time
import numpy as np
import torch
import sphere as sp
from config import C, sync, mkdirs, banner, script_args
from evalcore import EvalSet, load_model, run_d0, run_flow, run_all, metrics, wm
from train_decoder import resolve
from decoders import N_BLK, K_HOR

DET_JOBS = ("clim", "climens", "persist", "d0lite", "d0")


def save(job, d):
    os.makedirs(C.dir_raw, exist_ok=True)
    np.savez_compressed(os.path.join(C.dir_raw, job + ".npz"), **d)
    print(f"[{job}] saved ({len(d)} arrays)", flush=True)


def contrast_partner(es):
    """For each eval init: the same calendar date in the evaluation year whose verifying horizon-mean anomaly differs most."""
    A = (es.truth[:, :, 0] - es.clim[:, 1:, 0]).mean(1).numpy()                       # (n, H, W)
    part = np.full(es.n, -1); score = np.zeros(es.n)
    for i in range(es.n):
        cand = np.where((es.date == es.date[i]) & (es.year != es.year[i]))[0]
        d = [np.sqrt((sp.area * (A[i] - A[j]) ** 2).sum()) for j in cand]
        part[i] = cand[int(np.argmax(d))]; score[i] = max(d)
    return part, score


def with_anom(es, fn, store):
    """Wrap a generator so that the ensemble-mean T anomaly of every forecast is kept (float16) for cross-year analyses."""
    def g(i):
        T, u, v = fn(i)
        store.append((T.mean(1) - es.clim[i][:, 1:, 0]).numpy().astype(np.float16))
        return T, u, v
    return g


def upstream_rollout(up, es, i, K=None):
    t0 = es.t0_dev(i)
    t_ctx = t0[:, None] - torch.arange(C.l_ctx - 1, -1, -1, device=t0.device)[None, :]
    return up.rollout(es.dd.X[t_ctx], t0, K or K_HOR)


def job_det(es, job):
    if job == "clim":
        fn = lambda i: tuple(es.clim[i][:, None, 1:, c] for c in range(3))
    elif job == "persist":
        fn = lambda i: tuple((es.clim[i][:, 1:, c] + (es.obs0[i][:, c] - es.clim[i][:, 0, c])[:, None])[:, None] for c in range(3))
    elif job == "climens":
        # probabilistic climatology: the same calendar days taken from the last (up to) ten TRAINING years (a fair CRPS / spread reference)
        yrs = es.prep.train_years[-10:]
        def fn(i):
            t = es.t_all[i][:, 1:]
            tj = np.stack([es.prep.same_date(t, y) for y in yrs], 1)                              # (B, M, K)
            assert (tj >= 0).all(), "climatological ensemble: a calendar date is missing in a training year"
            f = torch.from_numpy(np.asarray(es.prep.fields[tj.reshape(-1)]).reshape(tj.shape + (3, sp.H, sp.W)))
            return f[..., 0, :, :], f[..., 1, :, :], f[..., 2, :, :]
    elif job == "d0lite":
        from upstream import load_upstream
        up = load_upstream()
        @torch.no_grad()
        def fn(i):
            zh = upstream_rollout(up, es, i)                       # recomputed from the frozen upstream for the date-aligned inits
            y, s = up.decode(zh)
            return es.to_phys(y[:, None], s, i)
    else:
        model = load_model("d0", es.prep)
        fn = lambda i: run_d0(model, es, i)
    store = []
    out = run_all(es, with_anom(es, fn, store))
    out["Tm_anom"] = np.concatenate(store)
    save(job, out)


_SAMPLER = re.compile(r"^(?P<tag>.+?)@(?P<solver>euler|heun)(?P<J>\d+)$")


def flow_job_spec(job):
    """job name -> (decoder tag, sampling options)."""
    kw = {}
    m = _SAMPLER.match(job)
    if m:
        job, kw = m["tag"], dict(solver=m["solver"], J=int(m["J"]))
    if job == "zonly":
        return "d1", dict(kw, drop_c0=True)
    if job.endswith("_noctx"):
        return job[:-len("_noctx")], dict(kw, drop_ctx=True)
    return job, kw


def job_flow(es, job):
    tag, kw = flow_job_spec(job)
    model = load_model(tag, es.prep)
    store = []
    t = time.time()
    out = run_all(es, with_anom(es, lambda i: run_flow(model, es, i, **kw), store), log=job)
    out["Tm_anom"] = np.concatenate(store)
    out["wall"] = np.array(time.time() - t); out["M"] = np.array(C.m_ens)
    out["J"] = np.array(kw.get("J", C.j_steps)); out["solver"] = np.array(kw.get("solver", C.ode_solver))
    save(job, out)


def job_swap(es, job):
    tag = job.split("_", 1)[1]
    part, score = contrast_partner(es)
    model = load_model(tag, es.prep)
    det = resolve(tag)[1]["kind"] == "det"
    acc = {}
    for s in range(0, es.n, C.eval_bs):
        i = np.arange(s, min(s + C.eval_bs, es.n)); j = part[i]
        if det:
            To, uo, vo = run_d0(model, es, i)
            Ts, us, vs = run_d0(model, es, i, z_src=es.sel[j])
        else:
            To, uo, vo = run_flow(model, es, i)
            Ts, us, vs = run_flow(model, es, i, z_src=es.sel[j])                          # Z (and the D3 anchor) from year B; S_hat, C_0, date, noise from year A
        mo = metrics(es, i, To, uo, vo, full=False); ms = metrics(es, i, Ts, us, vs, full=False)
        mb = metrics(es, j, Ts, us, vs, full=False)                                       # swapped forecast scored against year-B truth
        mob = metrics(es, j, To, uo, vo, full=False)                                      # original forecast scored against year-B truth (reference)
        d = dict(div_mean2=wm((To.mean(1) - Ts.mean(1)) ** 2, sp.area).numpy(), div_mem2=wm((To - Ts) ** 2, sp.area).mean(1).numpy())
        for t_, m in (("orig", mo), ("swap", ms), ("swapB", mb), ("origB", mob)):
            for k in ("mse_T", "acc_T", "crps_T", "var_T", "lt_mse", "lt_acc", "st_mse", "st_acc"):
                d[f"{t_}_{k}"] = m[k]
        for k, x in d.items():
            acc.setdefault(k, []).append(x)
        if s % (5 * C.eval_bs) == 0:
            print(f"   {job}: {s}/{es.n}", flush=True)
    out = {k: np.concatenate(x) for k, x in acc.items()}
    out["partner"], out["contrast"] = part, score
    save(job, out)


JS_KEYS = ("mse_T", "crps_T", "var_T", "acc_T", "grad2_mem", "grad2_true", "spec_mem", "spec_true", "inc2_mem", "inc2_true", "incerr2", "sharp_mem", "sharp_true",
           "res_mem", "cold_freq_mem", "cold_freq_true", "warm_freq_mem", "warm_freq_true", "lt_mse", "lt_acc")


def sweep_plan(tag):
    """[(key prefix, solver, J)]: 'J4' = Euler with 4 steps, 'H3' = Heun with 3 steps (6 network evaluations)."""
    eul = C.js_d1 if tag == "d1" else C.js_d2
    return [(f"J{J}", "euler", J) for J in eul] + [(f"H{J}", "heun", J) for J in C.js_heun]


def job_jsweep(es, job):
    """ODE sweep: do a higher-order solver or more steps change spread, sharpness and seams?"""
    tag = job.split("_", 1)[1]
    model = load_model(tag, es.prep)
    sub = np.arange(0, es.n, C.js_stride)
    out = {"sub": sub, "M": np.array(C.m_ens)}
    for key, solver, J in sweep_plan(tag):
        acc = {}; t = time.time()
        for s in range(0, len(sub), C.eval_bs):
            i = sub[s:s + C.eval_bs]
            m = metrics(es, i, *run_flow(model, es, i, J=J, solver=solver), full=True)
            for k in JS_KEYS:
                acc.setdefault(k, []).append(m[k])
        for k, x in acc.items():
            out[f"{key}_{k}"] = np.concatenate(x)
        out[f"{key}_wall"] = np.array(time.time() - t)
        print(f"   {job} {solver} J={J} done ({time.time() - t:.0f}s)", flush=True)
    save(job, out)


def job_latency(es):
    """Median wall-clock per K-day forecast (single init), measured on the compute device with explicit synchronisation.
    Flow decoders: Euler and Heun at the sweep step counts, M = 1 and M = m_ens; D3 timings include its D0 anchor."""
    from upstream import load_upstream
    up = load_upstream()
    i = np.array([min(5, es.n - 1)])

    def med(f, n=None, warm=None):
        n = n or C.lat_reps; warm = min(2, n - 1) if warm is None else warm
        for _ in range(warm):
            f()
        ts = []
        for _ in range(n):
            sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t)
        return float(np.median(ts) * 1e3)
    out = {}
    with torch.no_grad():
        out["upstream_rollout_ms"] = med(lambda: upstream_rollout(up, es, i))
        zh = upstream_rollout(up, es, i)
        out["d0lite_decode_ms"] = med(lambda: up.decode(zh))
        Z, S = es.latents(i); C0 = es.c0(i); t0 = es.t0_dev(i)
        if os.path.exists(os.path.join(C.dir_runs, "d0", "model.pt")):
            d0 = load_model("d0", es.prep)
            out["d0_ms"] = med(lambda: d0.forecast(Z, S, t0)); out["d0_net_evals"] = K_HOR
        for tag in ("d2", "d2_cdrop", "d3_anchor"):
            if not os.path.exists(os.path.join(C.dir_runs, tag, "model.pt")):
                continue
            m = load_model(tag, es.prep)
            for key, solver, J in sweep_plan(tag):
                for M in (1, C.m_ens):
                    noise = es.noise(i, M)
                    fn = (lambda: m.sample_forecast(Z, S, C0, t0, M=M, J=J, solver=solver, noise=noise, anchor=es.anchor(Z, S, i))) if m.anchor else \
                         (lambda: m.sample_forecast(Z, S, C0, t0, M=M, J=J, solver=solver, noise=noise))
                    out[f"{tag}_{solver}_J{J}_M{M}_ms"] = med(fn)
                    out[f"{tag}_{solver}_J{J}_net_evals"] = N_BLK * J * (2 if solver == "heun" else 1) + (K_HOR if m.anchor else 0)
    out.update(device=str(C.device), amp=C.amp, threads=torch.get_num_threads(), ensemble_size=C.m_ens)
    json.dump(out, open(os.path.join(C.dir_raw, "latency.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def run_job(es, job):
    t = time.time()
    if job in DET_JOBS:
        job_det(es, job)
    elif job.startswith("swap_"):
        job_swap(es, job)
    elif job.startswith("jsweep_"):
        job_jsweep(es, job)
    elif job == "latency":
        job_latency(es)
    else:
        resolve(flow_job_spec(job)[0])                         # raises a clear error for unknown names
        job_flow(es, job)
    print(f"[{job}] {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    a = script_args(__doc__, lambda p: p.add_argument("jobs", nargs="+"))
    mkdirs(); banner("eval")
    es = EvalSet(device=C.device)
    print(f"eval inits ({C.split_label} years):", es.n, "thresholds:", {k: round(v, 3) for k, v in es.thresholds.items()}, flush=True)
    for job in a.jobs:
        run_job(es, job)
