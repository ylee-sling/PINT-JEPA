"""Sanity smoke test: every pipeline stage on tiny dummy data (1 epoch = 2 batches per model).

  python src/smoke_test.py                         about 15 s on a 2-core CPU: data -> upstream -> export -> d0, d2, d2_cdrop,
                                                   d3_anchor -> evaluation (ensembles, swap, ODE sweep) -> horizon hook ->
                                                   aggregate -> multi-seed summary -> figures -> the evaluation stages once
                                                   more on the validation years (eval_split=val); checkpoint selection is
                                                   checked along the way; add --device cuda / --amp bf16
  python src/smoke_test.py --full                  the same with every decoder variant and every evaluation job (about 3x longer)
  python src/smoke_test.py --audit                 shape + device-placement audit of the L4-size models on torch's shape-only
                                                   "meta" device: no data, no arithmetic, runs without a GPU.  Any tensor
                                                   created on the wrong device raises.  Covers l_ctx = 90, every decoder, both
                                                   ODE solvers and the 365-day rollout.  (--preset sandbox|smoke to audit those)
  python src/smoke_test.py --era5-format           the full smoke pipeline routed through the validated ERA5 cache format and
                                                   the real calendar (leap years, date alignment); slower (~1 min)
Options: --full  all decoder variants and jobs;  --keep  keep the temporary work directory;  -v  show the full stage logs.
"""
import sys, os, time, io, contextlib, tempfile, shutil

_own = {"--audit", "--era5-format", "--full", "--keep", "-v"}
OPT = {o for o in sys.argv[1:] if o in _own}
sys.argv = [a for a in sys.argv if a not in _own]
_has = lambda flag: any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:])
if not _has("--preset") and "PJ_PRESET" not in os.environ:
    sys.argv += ["--preset", "l4" if "--audit" in OPT else "smoke"]
if "--audit" in OPT:
    sys.argv += ["--device", "meta"]
TMP = None
if not _has("--work") and "PJ_WORK" not in os.environ:
    TMP = tempfile.mkdtemp(prefix="pintjepa_smoke_")
    sys.argv += ["--work", TMP]
if "--era5-format" in OPT:
    sys.argv += ["--set", "data=era5", "--set", "p_year=365.25", "--set", "era5_first=2001", "--set", "era5_train_end=2003", "--set", "era5_val_end=2005", "--set", "era5_last=2008"]

import numpy as np
import torch
from config import C, mkdirs, banner, amp_ctx, set_eval_split

T0 = time.time()
if "--full" in OPT:
    SMOKE_DECODERS = ["d0", "d1", "d2", "conly", "d2_corr", "d2_cdrop", "d3_anchor", "d3_anchor_iid", "d3_anchor_nophys", "d2cn", "planb"]   # d0 first: it is the anchor of d3
    SMOKE_JOBS = ["clim", "climens", "persist", "d0lite", "d0", "d1", "zonly", "d2", "conly", "d2_corr", "d2_cdrop", "d2_cdrop_noctx", "d3_anchor", "d3_anchor_noctx", "d3_anchor_iid",
                  "d3_anchor_nophys", "d2cn", "planb", "d2@euler2", "swap_d0", "swap_d2", "swap_d3_anchor", "swap_d3_anchor_nophys", "swap_planb", "jsweep_d1", "jsweep_d2", "jsweep_conly",
                  "jsweep_d2_corr", "jsweep_d3_anchor", "jsweep_d3_anchor_nophys", "latency"]
else:
    SMOKE_DECODERS = ["d0", "d2", "d2_cdrop", "d3_anchor"]
    SMOKE_JOBS = ["clim", "climens", "d0", "d2", "d2_cdrop", "d3_anchor", "d3_anchor_noctx", "d2@euler2", "swap_d3_anchor", "jsweep_d3_anchor"]
VAL_JOBS = ["clim", "climens", "d0", "d2", "d3_anchor", "swap_d2", "jsweep_d3_anchor"]      # evaluation on the validation years (eval_split=val)


@contextlib.contextmanager
def stage(name):
    """Run a stage quietly; print one line with its wall time; on failure show the captured log."""
    buf, t = io.StringIO(), time.time()
    try:
        if "-v" in OPT:
            yield
        else:
            with contextlib.redirect_stdout(buf):
                yield
    except BaseException:
        sys.stdout.write(buf.getvalue())
        print(f"\nFAILED in stage: {name}\n")
        raise
    print(f"  ok  {name:<52s}{time.time() - t:6.2f} s", flush=True)


def write_dummy_era5():
    """Dummy fields in the ERA5 cache format with real dates 2001-01-01 ... 2008-12-31 (two leap years; 3 / 2 / 3 years)."""
    import datagen
    from data import save_era5
    assert os.path.abspath(C.dir_data).startswith(os.path.abspath(C.work) + os.sep), "the dummy ERA5 file must never be written into the real data cache"
    os.makedirs(C.dir_data, exist_ok=True)
    dates = np.arange("2001-01-01", "2009-01-01", dtype="datetime64[D]")
    T, U, V, _ = datagen.dummy(len(dates), 365.25)
    save_era5(C.era5_file, T, U, V, dates, source="smoke-test dummy data", synthetic=True)      # synthetic=True: skip the real-geography checks


def run_smoke():
    import json
    import sphere as sp, data, upstream as U, export_latents, train_decoder as TD, run_eval, aggregate, aggregate_seeds, eval_horizons, make_figures, digest
    import selection as SEL
    from data import Prep, DeviceData, calendar
    from physics import Physics
    from decoders import block_to_days, sphere_prior_operator, FlowDecoder, L_BLK, N_BLK
    from evalcore import EvalSet
    mkdirs()
    K, d = C.k_hor, C.device

    with stage("spherical operators, prior and ODE solvers vs analytic results"):
        sp.self_test()
        yr, cd, base, ncal = calendar(1461, np.arange("2019-01-01", "2023-01-01", dtype="datetime64[D]"))
        assert (base, ncal, int(yr[-1])) == (2019, 365, 3) and cd[365 + 59] == -1 and cd[365 + 60] == 59 and cd[-1] == 364 and cd[58] == 58, "calendar"
        # spherical prior: exact unit variance at every latitude (row norms of the per-wavenumber operator)
        G = sphere_prior_operator()
        mult = np.full(G.shape[0], 2.0); mult[0] = mult[-1] = 1.0
        var = (mult[:, None] * (G ** 2).sum(-1)).sum(0) / sp.W
        assert np.abs(var - 1).max() < 1e-9, f"spherical prior variance {var.min()} ... {var.max()}"

    with stage("checkpoint selection: best / last, files, record"):
        tmp = os.path.join(C.work, "selection_test"); os.makedirs(tmp, exist_ok=True)
        lin = torch.nn.Linear(2, 1)
        w_at = {}
        def run(vals, rule):                                    # offer the weights of steps 0.. with these validation losses, then finish
            b = SEL.Best()
            for st, v in enumerate(vals):
                with torch.no_grad():
                    lin.weight.fill_(float(st))
                w_at[st] = float(st)
                b.offer(st, v, lin)
            with contextlib.redirect_stdout(io.StringIO()):
                rec = SEL.finish(tmp, lin, b, len(vals) - 1, vals[-1], "validation loss", "test", rule=rule, drop=(os.path.join(tmp, "ckpt.pt"),))
            got = float(torch.load(os.path.join(tmp, "model.pt"))["weight"][0, 0])
            return rec, got, os.path.exists(os.path.join(tmp, "model_last.pt"))
        open(os.path.join(tmp, "ckpt.pt"), "w").write("x")
        rec, got, has_last = run([3.0, 1.0, 2.0], "best")                                    # minimum in the middle
        assert (rec["selected_step"], rec["best_step"], rec["last_step"], got, has_last) == (1, 1, 2, 1.0, True) and rec["selected_val"] == 1.0 and rec["last_val"] == 2.0
        assert not os.path.exists(os.path.join(tmp, "ckpt.pt")), "the crash-insurance checkpoint must be removed after a finished run"
        assert float(torch.load(os.path.join(tmp, "model_last.pt"))["weight"][0, 0]) == 2.0, "model_last.pt must hold the final-step weights"
        rec, got, has_last = run([3.0, 1.0, 2.0], "last")                                    # select=last keeps the final step and records the best
        assert (rec["selected_step"], rec["best_step"], got, has_last) == (2, 1, 2.0, False)
        rec, got, has_last = run([3.0, 2.0, 1.0], "best")                                    # best is the final step: one file
        assert (rec["selected_step"], got, has_last) == (2, 2.0, False)
        rec, got, has_last = run([1.0, 1.0, float("nan")], "best")                           # ties keep the earlier check; NaN is never selected
        assert (rec["selected_step"], got, has_last, rec["last_val"], rec["first_candidate_step"]) == (0, 0.0, True, None, 0)
        # the same with the real upstream module: the kept copy must not follow later updates, and both files must load back
        up = U.PintJepa(); b = SEL.Best()
        w0 = {k: v.clone() for k, v in up.state_dict().items()}
        b.offer(5, 1.0, up, stage=3)
        with torch.no_grad():
            for p in up.parameters():
                p.add_(1.0)
        assert not b.offer(9, 2.0, up, stage=3) and b.first == 5
        with contextlib.redirect_stdout(io.StringIO()):
            rec = SEL.finish(tmp, up, b, 9, 2.0, "validation data loss", "test", rule="best")
        chk = U.PintJepa(); chk.load_state_dict(torch.load(os.path.join(tmp, "model.pt"), map_location="cpu"))
        assert rec["selected_step"] == 5 and all(torch.equal(v, w0[k]) for k, v in chk.state_dict().items()), "model.pt must hold the weights of the selected step"
        chk.load_state_dict(torch.load(os.path.join(tmp, "model_last.pt"), map_location="cpu"))
        assert all(torch.equal(v, up.state_dict()[k]) for k, v in chk.state_dict().items()) and not torch.equal(chk.enc.proj.weight, w0["enc.proj.weight"])
        shutil.rmtree(tmp)

    with stage("data pipeline (tiny dummy data, train-only stats)"):
        if "--era5-format" in OPT:
            write_dummy_era5()
        st = data.prepare()
        prep = Prep()
        for s in ("train", "val", "test"):
            w, (a, b) = prep.windows(s), prep.stats["splits"][s]
            assert len(w) > 0 and w.min() - C.l_ctx + 1 >= a and w.max() + K <= b - 1, "window crosses a split boundary"
        t = prep.windows("train")[3]
        q = prep.same_date(t, 1)
        assert q >= 0 and prep.caldate[q] == prep.caldate[t] and prep.year[q] == 1, "same-date lookup"

    with stage("upstream: shapes, units, gradients, precision"):
        phys, dd = Physics(prep, d), DeviceData(prep, d)
        model = U.PintJepa().to(d)
        t0 = prep.windows("train")[[0, 7, 20, 41]]
        b = U.batch_from(dd, phys, t0, K)
        x_ctx, x_fut, y, s_ref, t0_t, t_fut = b
        assert x_ctx.shape == (4, C.l_ctx, 4, 32, 64) and y.shape == (4, K, 3, 32, 64) and s_ref.shape == (4, K, 32, 64)
        seen = {}
        hooks = [model.enc.mlp.register_forward_hook(lambda m, i, o: seen.__setitem__("enc_trunk", o.dtype)),
                 model.pred.blocks[0].mlp.register_forward_hook(lambda m, i, o: seen.__setitem__("rollout", o.dtype))]
        o = U.losses(model, phys, b, dict(d=1, season=1, t=0.1, s=0.1, st=0.05, mh=0.5), K)
        o["total"].backward()
        [h.remove() for h in hooks]
        assert all(v.dtype == torch.float32 and bool(torch.isfinite(v)) for v in o.values()), "upstream losses must be finite float32"
        assert seen["enc_trunk"] == (torch.bfloat16 if C.amp == "bf16" else torch.float32), f"encoder trunk dtype {seen['enc_trunk']} under amp={C.amp}"
        assert seen["rollout"] == (torch.bfloat16 if (C.amp == "bf16" and C.amp_predictor) else torch.float32), "latent rollout precision policy"
        gn = {k: float(sum((p.grad ** 2).sum() for p in getattr(model, k).parameters() if p.grad is not None)) ** 0.5 for k in ("enc", "ctx", "pred", "dec")}
        assert all(v > 0 for v in gn.values()), f"a module receives no gradient: {gn}"
        assert all(p.grad is None for p in model.enc_ema.parameters()), "EMA target encoder must not receive gradients"
        # inverse transform reproduces the raw fields; the harmonic residual vanishes on S_ref
        Tt, ut, vt = phys.to_phys(y, s_ref * phys.sig_A, t_fut)
        raw = torch.from_numpy(np.asarray(prep.fields[t_fut.cpu().numpy().reshape(-1)])).reshape(4, K, 3, 32, 64).to(d)
        err = max(float((Tt - raw[:, :, 0]).abs().max()), float((ut - raw[:, :, 1]).abs().max()), float((vt - raw[:, :, 2]).abs().max()))
        assert err < 2e-3, f"inverse normalisation error {err}"
        assert float(phys.temp_loss(s_ref * phys.sig_A)) < 1e-3, "harmonic residual on S_ref"
        assert float(phys.spat_loss(torch.stack([Tt, ut, vt], 2), torch.stack([Tt, ut, vt], 2))) == 0.0
        # physics stays float32 even when called with reduced-precision inputs inside an autocast region
        with amp_ctx():
            r = phys.couple_residual(Tt.to(torch.bfloat16), ut.to(torch.bfloat16), vt.to(torch.bfloat16), t_fut)
        assert r.dtype == torch.float32 and r.shape == (4, K - 1, 32, 64)
        with torch.no_grad():                                   # stage-I horizon
            K1 = max(C.l_blk, K // 2)
            U.losses(model, phys, U.batch_from(dd, phys, t0, K1), dict(d=1, season=1, t=0, s=0, st=0, mh=0), K1)
        print(f"inverse-transform max abs err {err:.1e}; grad norms {gn}")

    def check_run(run, crit):
        """Files and selection record of a finished training run."""
        out = os.path.join(C.dir_runs, run)
        cfg, log = json.load(open(os.path.join(out, "config.json"))), json.load(open(os.path.join(out, "log.json")))
        sel = cfg["selection"]
        assert sel["rule"] == C.select and sel["criterion"] == crit and sel["last_step"] == cfg["steps"] - 1 and 0 <= sel["selected_step"] <= sel["last_step"], sel
        assert os.path.exists(os.path.join(out, "model.pt")) and not os.path.exists(os.path.join(out, "ckpt.pt"))
        assert os.path.exists(os.path.join(out, "model_last.pt")) == (sel["selected_step"] != sel["last_step"]), "model_last.pt exists exactly when model.pt is not the final step"
        assert "val" in log[-1] and ("trn" in log[-1]) == (C.gap_n > 0), "every run validates at its final step (and scores the training subset when gap_n > 0)"
        # the weights in model.pt must reproduce the validation loss recorded for the selected step (and model_last.pt the final one)
        def val_of(fname):
            if run == "upstream":
                m = U.PintJepa(); m.load_state_dict(torch.load(os.path.join(out, fname), map_location="cpu"))
                return U.validate(m.to(d), phys, dd, prep)["data"]
            va = TD.FrozenData(prep, dd, phys, "val")
            if TD.resolve(run)[1].get("anchor"):
                va.attach_d0(TD.load_decoder("d0", prep))
            m = TD.build_model(run, prep)
            m.load_state_dict({k: v for k, v in torch.load(os.path.join(out, fname), map_location="cpu").items() if k not in ("klat", "klon", "G")})
            return TD.make_val(run, prep, phys, va)[0](m.to(d))
        tol = 2e-2 if C.amp == "bf16" else 1e-5
        assert abs(val_of("model.pt") - sel["selected_val"]) <= tol * max(1.0, abs(sel["selected_val"])), f"{run}: model.pt does not reproduce the selected validation loss"
        if sel["selected_step"] != sel["last_step"]:
            assert abs(val_of("model_last.pt") - sel["last_val"]) <= tol * max(1.0, abs(sel["last_val"])), f"{run}: model_last.pt does not reproduce the final validation loss"
        return sel

    with stage(f"upstream training: 1 epoch = {C.up_steps} batches, selection"):
        U.train()
        sel = check_run("upstream", "validation data loss")
        assert sel["val_windows"] == U.n_windows(prep, "val") and sel["candidates_from_stage"] == C.up_best_stage

    with stage("freeze + export latents (rank diagnostics, latent error by split)"):
        export_latents.main()
        lh = json.load(open(os.path.join(C.dir_frozen, "latent_health.json")))
        le = lh["latent_error"]
        assert all(len(le[k]["jepa_mse_by_lead"]) == K and len(le[k]["T_mse_by_lead"]) == K and le[k]["n_inits"] > 0 for k in ("train", "val", "test"))
        assert lh["jepa_mse_by_lead_test"] == le["test"]["jepa_mse_by_lead"] and set(le["val_over_train"]) == set(C.bins)
        assert all(np.isfinite(v) for k in ("train", "val", "test") for v in le[k]["jepa_mse_by_lead"] + le[k]["data_mse_by_lead"])
        assert len(np.load(os.path.join(C.dir_frozen, "t0_val.npy"))) == len(prep.windows("val", C.val_stride)), "validation latents: every val_stride-th init"
        # the validation `data` loss of the selected upstream, recomputed from the per-lead errors of all validation windows
        le_all = export_latents.latent_error(U.load_upstream(), dd, prep, prep.windows("val"), C.export_bs)
        v_all = U.validate(U.load_upstream(), phys, dd, prep, n=0)
        assert abs(np.mean(le_all["data_mse_by_lead"]) - v_all["data"]) < 1e-4 * max(1.0, v_all["data"]), "latent_error and validate disagree on the data loss"
        assert abs(np.mean(le_all["jepa_mse_by_lead"]) - v_all["jepa"]) < 1e-4 * max(1.0, v_all["jepa"]), "latent_error and validate disagree on the latent error"

    with stage("decoder d0 (anchor)   1 epoch = 2 batches, selection"):
        TD.train("d0")
        check_run("d0", "validation data MSE")

    with stage("decoders: shapes, units, precision, anchor, dropout, solvers"):
        tr = TD.FrozenData(prep, dd, phys, "train")
        bb = tr.block_batch([0, 1, 2, 3], [0, 1, N_BLK - 1, 1])
        assert bb["z"].shape == (4, L_BLK, C.ntok, C.d_lat) and bb["Y"].shape == (4, 3 * L_BLK, 32, 64) and bb["C"].shape == (4, 3, 32, 64)
        t5 = bb["t_first"][:, None] + torch.arange(L_BLK, device=d)[None, :]
        Tr, ur, vr = phys.to_phys(block_to_days(bb["Y"]), bb["S"] * phys.sig_A, t5)       # T = mu + S_hat + sig_A A  (note Eq. 4)
        raw = torch.from_numpy(np.asarray(prep.fields[t5.cpu().numpy().reshape(-1)])).reshape(4, L_BLK, 3, 32, 64).to(d)
        err = float((Tr - raw[:, :, 0]).abs().max())
        assert err < 2e-3, f"block target inverse transform error {err}"
        assert float((bb["C"][0] - dd.X[int(tr.t0[0]), 1:]).abs().max()) < 1e-5, "C_0 must be the observed normalised state at the init day"
        # --- D2 (v1 architecture): precision policy and gradients ---
        m2, step = TD.make_stepper("d2", prep, phys, tr)
        seen = {}
        h = m2.net.rb1.register_forward_hook(lambda m, i, o: seen.__setitem__("trunk", o.dtype))
        total, rec = step(0.9)
        h.remove()
        total.backward()
        assert seen["trunk"] == (torch.bfloat16 if C.amp == "bf16" else torch.float32), f"U-Net trunk dtype {seen['trunk']} under amp={C.amp}"
        assert total.dtype == torch.float32 and all(p.grad is not None for p in m2.parameters()), "every decoder parameter must receive a gradient"
        ens = m2.sample_forecast(*tr.latents([0, 1]), tr.c0([0, 1]), dd.idx(tr.t0[[0, 1]]), M=3)
        assert ens.shape == (2, 3, K, 3, 32, 64) and ens.dtype == torch.float32 and bool(torch.isfinite(ens).all())
        # --- ODE solvers on a linear field with known answers: dx/drho = c(rho) x, c = (2 rho - 1) / (2 rho^2 - 2 rho + 1) (unit Gaussian -> unit Gaussian) ---
        x0 = torch.randn(3, 3 * L_BLK, 32, 64, device=d)
        orig = m2.velocity
        m2.velocity = lambda x, rho, *a, **k: ((2 * rho - 1) / (2 * rho ** 2 - 2 * rho + 1))[:, None, None, None] * x
        gain = lambda solver, J: float((m2.sample_block(x0, None, None, None, None, None, None, J, solver) / x0).mean())
        ge, gh, g1 = gain("euler", 2), gain("heun", 2), gain("euler", 1)
        m2.velocity = orig
        assert abs(g1) < 1e-6 and abs(ge - 0.5) < 1e-5 and abs(gh - 0.9375) < 1e-5, f"ODE solvers: euler J=1 {g1}, euler J=2 {ge} (0.5), heun J=2 {gh} (0.9375)"
        # --- D3 anchor: frozen D0, residual target, boundary context, sampling = anchor + residual ---
        d0 = TD.load_decoder("d0", prep); tr.attach_d0(d0)
        ba = tr.block_batch([0, 1, 2, 3], [0, 1, N_BLK - 1, 1], True)
        assert ba["A"].shape == (4, 3 * L_BLK, 32, 64) and not ba["A"].requires_grad
        assert float((ba["A_prev"][0] - block_to_days(ba["A"])[0, 0]).abs().max()) == 0.0, "block 1: the anchor at the context day is its first forecast day"
        m3, step3 = TD.make_stepper("d3_anchor", prep, phys, tr)
        assert m3.anchor and m3.prior == "sphere" and m3.net.film, "d3_anchor = residual flow + spherical prior + FiLM latent conditioning"
        Z2, S2 = tr.latents([0, 1]); t02 = dd.idx(tr.t0[[0, 1]])
        A2 = d0.forecast(Z2, S2, t02)
        e0 = m3.sample_forecast(Z2, S2, tr.c0([0, 1]), t02, M=2, noise=torch.zeros(4, N_BLK, 3 * L_BLK, 32, 64, device=d), anchor=A2)
        assert float((e0 - A2[:, None]).abs().max()) < 1e-5, "an untrained residual flow with zero noise must return the anchor exactly"
        total3, rec3 = step3(0.9)
        total3.backward()
        assert all(p.grad is not None for p in m3.parameters()) and all(p.grad is None for p in d0.parameters()), "gradients: residual flow yes, frozen D0 anchor no"
        with torch.no_grad():                                   # context dropout: with has_context = 0 the context must not matter
            for p in m3.parameters():
                p.add_(0.01 * torch.randn_like(p))
            args = (torch.randn(4, 3 * L_BLK, 32, 64, device=d), torch.rand(4, device=d), ba["z"], ba["S"])
            off = torch.zeros(4, device=d)
            v1 = m3.velocity(*args, ba["C"], off, ba["blk"], ba["t_first"], ba["A"]); v2 = m3.velocity(*args, torch.randn_like(ba["C"]), off, ba["blk"], ba["t_first"], ba["A"])
            v3 = m3.velocity(*args, torch.randn_like(ba["C"]), 1 - off, ba["blk"], ba["t_first"], ba["A"])
        assert float((v1 - v2).abs().max()) == 0.0 and float((v1 - v3).abs().max()) > 0.0, "context masking"
        mc, _ = TD.make_stepper("d2_cdrop", prep, phys, tr)
        assert mc.prior == "sphere" and mc.net.film and not mc.anchor and TD.make_tag("d3_anchor", "iid") == "d3_anchor_iid" and TD.make_tag("d2", "corr") == "d2_corr"
        w = mc.prior_noise(torch.randn(64, 3 * L_BLK, 32, 64, device=d))
        assert w.dtype == torch.float32 and abs(float(w.var()) - 1.0) < 0.05, f"spherical prior sample variance {float(w.var()):.3f}"

    for name in SMOKE_DECODERS[1:]:
        with stage(f"decoder {name:<14s} 1 epoch = {C.dec_steps} batches"):
            TD.train(name)
            check_run(name, "validation flow-matching loss")
    with stage("decoder validation: fixed blocks, fixed noise, train subset"):
        va = TD.FrozenData(prep, dd, phys, "val")
        m2 = TD.load_decoder("d2", prep)
        vl, nv = TD.make_val("d2", prep, phys, va)
        assert nv == min(C.dec_val_n or va.n * N_BLK, va.n * N_BLK) and vl(m2) == vl(m2), "the validation loss must be deterministic"
        vl_all, n_all = TD.make_val("d2", prep, phys, va, n=0)
        assert n_all == va.n * N_BLK and np.isfinite(vl_all(m2))
        tl, nt = TD.make_val("d2", prep, phys, tr, n=C.gap_n, seed=321)
        assert nt == min(C.gap_n, tr.n * N_BLK) and np.isfinite(tl(m2))

    with stage("evaluation: references, ensembles, swaps, ODE sweeps"):
        es = EvalSet(prep, device=d)
        for job in SMOKE_JOBS:
            run_eval.run_job(es, job)
        n_eval = es.n

    with stage(f"extended rollout evaluation, K_eval = {list(C.k_eval)}"):
        hz = eval_horizons.main(verbose=False)
        assert set(hz["models"]) >= {"climatology", "persistence", "pint_jepa_lite", "d0"}

    with stage("aggregate -> metrics.json, multi-seed summary"):
        aggregate.main()
        aggregate_seeds.main([C.seed])

    with stage("figures (2 PNG) + text digest"):
        make_figures.main()
        digest.main()
        for f in ("metrics.json", "exp1_block_flow_overview.png", "exp2_exp3_hypotheses.png", "horizons.json", "horizons.md"):
            assert os.path.getsize(os.path.join(C.dir_res, f)) > 500, f
        assert os.path.getsize(os.path.join(C.dir_multi, "summary.md")) > 200
        Mt = json.load(open(os.path.join(C.dir_res, "metrics.json")))
        assert Mt["eval_split"] == "test" and Mt["upstream"]["selection"]["rule"] == C.select and all(v["selection"] for v in Mt["decoder_training"].values())

    with stage("evaluation on the validation years (eval_split=val)"):
        test_dir, test_multi = C.dir_res, C.dir_multi
        listing = lambda: sorted((os.path.join(r, f), os.path.getmtime(os.path.join(r, f))) for d_ in (test_dir, test_multi) for r, _, fs in os.walk(d_) for f in fs)
        before = listing()
        set_eval_split(C, "val")
        try:
            mkdirs()
            assert C.dir_res.endswith("results_val") and C.dir_raw.startswith(C.dir_res) and C.dir_multi.endswith("results_multiseed_val")
            ev = EvalSet(prep, device=d)
            a, b = prep.stats["splits"]["val"]
            assert ev.split == "val" and ev.n > 0 and ev.t_all.min() >= a and ev.t_all.max() < b, "validation forecasts must verify inside the validation years"
            assert len(set(ev.year.tolist())) >= 2, "date-aligned validation inits need at least two validation years"
            for job in VAL_JOBS:
                run_eval.run_job(ev, job)
            hv = eval_horizons.main(verbose=False)
            assert hv["eval_split"] == "val" and hv["split_days"] == [a, b]
            aggregate.main(); aggregate_seeds.main([C.seed]); make_figures.main()
            with open(os.path.join(C.dir_res, "digest.txt"), "w") as fh, contextlib.redirect_stdout(fh):
                digest.main()
            Mv = json.load(open(os.path.join(C.dir_res, "metrics.json")))
            assert Mv["eval_split"] == "val" and Mv["exp1"]["n_forecasts"] == ev.n and "swap_d2" in Mv["exp3"]
            txt = open(os.path.join(C.dir_res, "digest.txt")).read()
            assert "EVALUATION SPLIT: validation years" in txt and "  val " in txt and "  test " not in txt, "the digest of a validation run prints train and validation latent errors only"
            assert "validation forecasts" in open(os.path.join(C.dir_multi, "summary.md")).read()
            n_val_eval = ev.n
        finally:
            set_eval_split(C, "test")
        assert listing() == before, "the validation evaluation must not touch the test-year results"
    return st["tier"], n_eval, n_val_eval


def fake_prep(n_years=6, n_train=4):
    """A Prep-like object with the right shapes and no data (for the device audit)."""
    from data import Prep, calendar
    n = n_years * C.year_len
    p = Prep.__new__(Prep)
    yr, cd, base, ncal = calendar(n)
    p.year, p.caldate = yr, cd
    p.day_at = -np.ones((n_years, ncal), dtype=np.int64); p.day_at[yr, cd] = np.arange(n)
    p.stats = dict(n_days=n, splits=dict(train=(0, n_train * C.year_len), val=(n_train * C.year_len, (n_train + 1) * C.year_len), test=((n_train + 1) * C.year_len, n)),
                   sig_A=3.0, mu_T=280.0, sig_T=15.0, sig_u=2.0, sig_v=2.0, kappa=1e6, inv_tau=0.1, sig_st=0.7, sig_grad=[1e-6] * 3, sig_lap=[1e-12] * 3, sig_temp=2e-3,
                   n_train_years=n_train, ncal=ncal)
    p.mu = np.full((32, 64), 280.0); p.a1 = np.ones((32, 64)); p.b1 = np.ones((32, 64)) * 0.5
    p.clim_coef = np.zeros((3, 7, 32 * 64)); p.q = np.zeros((3, 32, 64)); p.fields, p.meta = None, {}
    p._scalars()
    return p


def run_audit():
    """Trace every training / sampling graph on the shape-only 'meta' device with the selected preset's sizes."""
    import upstream as U, train_decoder as TD
    from export_latents import rollouts
    from data import DeviceData
    from physics import Physics
    from decoders import D0Decoder
    d, K = C.device, C.k_hor
    assert d.type == "meta"
    prep = fake_prep()
    phys = Physics(prep, d)
    dd = DeviceData(prep, d, X=torch.empty(prep.n, 4, 32, 64, device=d))
    y0 = C.year_len
    t0 = np.array([y0 * y + C.l_ctx + 10 + j for y in range(4) for j in range(2)])           # 8 inits, same dates in 4 training years
    k_long = max(365, max(C.k_eval))

    with stage(f"upstream  (d={C.d_lat}, depth={C.pred_depth}, context {C.l_ctx} d, batch {C.up_bs}, rollouts {K} and {k_long} d)"):
        model = U.PintJepa().to(d)
        tb = np.resize(t0, C.up_bs)
        for Kc in (max(C.l_blk, K // 2), K):
            o = U.losses(model, phys, U.batch_from(dd, phys, tb, Kc), dict(d=1, season=1, t=0.01, s=0.1, st=0.05, mh=0.5), Kc)
            o["total"].backward()
        with torch.no_grad():
            U.losses(model, phys, U.batch_from(dd, phys, tb, K), dict(d=1, season=1, t=1, s=1, st=1, mh=0), K)
            i, zh, s = next(rollouts(model, dd, t0, 4))
            assert zh.shape == (4, K, C.ntok, C.d_lat) and s.shape == (4, K, 32, 64)
            t4 = dd.idx(t0[:4])                                                               # extended rollout of the horizon hook (K_eval up to 365)
            zl = model.rollout(dd.X[t4[:, None] - torch.arange(C.l_ctx - 1, -1, -1, device=d)[None, :]], t4, k_long)
            yl, sl = model.decode(zl[:, -32:])
            assert zl.shape == (4, k_long, C.ntok, C.d_lat) and yl.shape == (4, 32, 3, 32, 64)
        n_up = sum(p.numel() for p in model.parameters() if p.requires_grad)

    Z = np.zeros((len(t0), K, C.ntok, C.d_lat), np.float16); S = np.zeros((len(t0), K, 32, 64), np.float16)
    tr = TD.FrozenData(prep, dd, phys, arrays=(Z, S, t0)).attach_d0(D0Decoder(prep).to(d))
    n_dec, rows = {}, np.arange(4)
    for name in ["d0", "d1", "d2", "conly", "d2_corr", "d2_cdrop", "d3_anchor", "d3_anchor_iid", "d3_anchor_nophys", "d2cn", "planb"]:
        cfg = TD.resolve(name)[1]
        with stage(f"decoder {name:<14s} (U-Net {C.c1}/{C.c2}, batch {C.d0_bs if name == 'd0' else C.dec_bs}" + (", euler + heun" if cfg["kind"] == "flow" else "") + ")"):
            m, step = TD.make_stepper(name, prep, phys, tr)
            n_dec[name] = sum(p.numel() for p in m.parameters())
            for frac in (0.0, 0.95):                              # without and with scheduled sampling
                total, rec = step(frac)
                total.backward()
            TD.make_val(name, prep, phys, tr)[0](m)                 # validation protocol (v3: chunks of fixed blocks)
            Zr, Sr = tr.latents(rows); t0r = dd.idx(tr.t0[rows])
            if cfg["kind"] == "flow":
                anchor = tr.d0.forecast(Zr, Sr, t0r) if m.anchor else None
                for solver, J in (("euler", 2), ("heun", C.j_steps)):
                    ens = m.sample_forecast(Zr, Sr, tr.c0(rows), t0r, M=C.m_ens, J=J, solver=solver, drop_c0=(name == "d1"), drop_ctx=(name == "d2_cdrop"), anchor=anchor)
                    assert ens.shape == (4, C.m_ens, K, 3, 32, 64)
            else:
                assert m.forecast(Zr, Sr, t0r).shape == (4, K, 3, 32, 64)
    return n_up, n_dec


if __name__ == "__main__":
    ok = False
    try:
        if "--audit" in OPT:
            print(f"device-placement + shape audit on the 'meta' device   preset={C.preset}  torch={torch.__version__}")
            n_up, n_dec = run_audit()
            print(f"AUDIT PASSED in {time.time() - T0:.1f} s  --  upstream {n_up / 1e6:.2f} M params; decoders " + ", ".join(f"{k} {v / 1e6:.2f} M" for k, v in n_dec.items()))
        else:
            banner("smoke")
            tier, n_eval, n_val_eval = run_smoke()
            print(f"SMOKE TEST PASSED in {time.time() - T0:.1f} s  (device={C.device}, amp={C.amp}, solver={C.ode_solver} J={C.j_steps}, select={C.select}, data tier={tier}, "
                  f"{len(SMOKE_DECODERS)} decoders, {len(SMOKE_JOBS)} evaluation jobs on {n_eval} test forecasts + {len(VAL_JOBS)} on {n_val_eval} validation forecasts, zero errors)")
        ok = True
    finally:
        if TMP and "--keep" not in OPT:
            shutil.rmtree(TMP, ignore_errors=True)
        elif TMP:
            print("work directory kept:", TMP)
    sys.exit(0 if ok else 1)
