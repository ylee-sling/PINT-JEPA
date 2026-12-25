"""Print a compact text digest of WORK/seed{S}/results/metrics.json (the numbers to quote in a report).
With --set eval_split=val: the digest of results_val/metrics.json (forecasts scored on the validation years).

Usage: python src/digest.py  + common flags
"""
import os, json
from config import C, script_args


def main():
    M = json.load(open(os.path.join(C.dir_res, "metrics.json")))
    e1, e2, e3 = M["exp1"], M["exp2"], M["exp3"]
    B = e1["bins"]
    f = lambda x, n=2: "  n/a" if x is None else f"{x:.{n}f}"

    split = M.get("eval_split", "test")
    print(f"== EVALUATION SPLIT: {'validation' if split == 'val' else split} years ==" + ("   (selection run: no forecast below is scored against the test years)" if split == "val" else ""))
    print("\n== DATA / UPSTREAM ==")
    d = M["data"]; print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k not in ("splits",)})
    u = M["upstream"]
    if u.get("val_history"):
        print("upstream final val:", u["val_history"][-1]); print("seasonal RMSE K:", u["seasonal_branch_rmse_vs_Sref_K"], "train s:", u["train_seconds"])
    sel = u.get("selection")
    if sel:
        print(f"upstream checkpoint (select={sel['rule']}): step {sel['selected_step']} of {sel['last_step'] + 1}, {sel['criterion']} {f(sel['selected_val'], 4)}"
              f" | lowest {f(sel['best_val'], 4)} at step {sel['best_step']} (checks from stage {sel.get('candidates_from_stage')} on) | final step {f(sel['last_val'], 4)}"
              + ("   <-- the first eligible check: the validation loss rises through the final stage; the step budget is probably too long"
                 if sel.get("first_candidate_step") == sel["best_step"] != sel["last_step"] else ""))
    else:
        print("upstream checkpoint: final step (v2 run, no selection record)")
    if u.get("val_history") and u.get("trn_history"):                 # train-validation gap of the upstream over training (same protocol on both)
        tr = {x["step"]: x for x in u["trn_history"]}
        rows = [(x["step"], tr[x["step"]], x) for x in u["val_history"] if x["step"] in tr]
        m = min(8, len(rows))                                          # up to eight evenly spaced checks, the last one included
        rows = [rows[i] for i in sorted({round(i * (len(rows) - 1) / max(m - 1, 1)) for i in range(m)})]
        print("upstream train / validation by step (latent error jepa | data loss):",
              "; ".join(f"{st}: {f(a['jepa'], 3)}/{f(b['jepa'], 3)} | {f(a['data'], 3)}/{f(b['data'], 3)}" for st, a, b in rows))
    lh = u.get("latent_health")
    if lh:
        print("gamma*", round(lh["gamma_star"], 3), {k: (round(v["effective_rank"], 2), v["cov_rank_95"]) for k, v in lh.items() if isinstance(v, dict) and "effective_rank" in v})
        le = lh.get("latent_error")
        if le:                                                         # v3: in-sample (train) versus out-of-sample latent quality, by lead bin
            from export_latents import latent_error_table
            print("\n".join(latent_error_table(le, ("train", "val") if split == "val" else ("train", "val", "test"))))
        elif "jepa_mse_by_lead_test" in lh:                            # latents exported by the v2 code
            print("jepa mse by lead:", [round(v, 3) for v in lh["jepa_mse_by_lead_test"][::max(1, len(lh["jepa_mse_by_lead_test"]) // 6)]], "target var", round(lh["target_latent_var_test"], 3))
    print("decoder training:", {k: (v["steps"], v["train_seconds"], v["val_history"][-1] if v["val_history"] else None) for k, v in M["decoder_training"].items()})
    print("decoder checkpoints (selected step | validation loss at the selected and at the final step | the same protocol on training blocks, at the same two steps):")
    for k, v in M["decoder_training"].items():
        sd, trn = v.get("selection"), {int(st): x for st, x in v.get("trn_history") or []}
        if sd:
            print(f"  {k:16s} select={sd['rule']}: step {sd['selected_step']} of {sd['last_step'] + 1} | val {f(sd['selected_val'], 4)}, final {f(sd['last_val'], 4)}"
                  f" | trn {f(trn.get(sd['selected_step']), 4)}, final {f(trn.get(sd['last_step']), 4)}"
                  + ("   <-- step 0: training never improved on the initial model on the validation years" if sd["best_step"] == 0 and sd["last_step"] > 0 else ""))
        else:
            print(f"  {k:16s} final step (v2 run, no selection record) | val {f(v['val_history'][-1][1] if v['val_history'] else None, 4)}")

    print("\n== samplers ==", e1.get("sampler"), "| default:", e1.get("ode_solver"), e1.get("ode_steps"))
    print("\n== EXP1 skill (RMSE / CRPS / ACC / SSR by bin) ==")
    for j, s in e1["skill"].items():
        print(f"{j:9s}", " | ".join(f"{b}: {f(s['bins'][b]['rmse_T'])} {f(s['bins'][b]['crps_T'])} {f(s['bins'][b]['acc_T'])} {f(s['bins'][b].get('ssr_T'))}" for b in B),
              f"| lt_acc {f(s['lt_acc'])} lt_rmse {f(s['lt_rmse'])} | uv rmse {B[0]} {f(s['bins'][B[0]]['rmse_uv'])}")
    print("lead-1 RMSE:", {j: s["rmse_T"][0] for j, s in e1["skill"].items()})
    print("\n== EXP1 spatial (first / last bin) ==")
    for j, s in e1["spatial"].items():
        print(f"{j:9s} grad ratio mem {f(s['grad_ratio_member'][B[0]])}/{f(s['grad_ratio_member'][B[-1]])} ensmean {f(s['grad_ratio_ensmean'][B[-1]])} | HF k>=10 mem {f(s['power_ratio_member_k10_32'][B[0]])}/{f(s['power_ratio_member_k10_32'][B[-1]])}"
              f" k4-9 {f(s['power_ratio_member_k04_09'][B[-1]])} k1-3 {f(s['power_ratio_member_k01_03'][B[-1]])} | SGE mem {f(s['sge_member_K_per_1000km'][B[-1]])} ensmean {f(s['sge_ensmean_K_per_1000km'][B[-1]])}"
              f" | SLE mem {f(s['sle_member_K_per_1000km2'][B[-1]])} ensmean {f(s['sle_ensmean_K_per_1000km2'][B[-1]])}")
    print("\n== EXP1 seams ==")
    for j, s in e1["seams"].items():
        print(f"{j:9s} ratio B {f(s['ratio_boundary'])} I {f(s['ratio_interior'])} excess {f(s['seam_excess'])} CI {s['seam_excess_ci95']} | incerr B {f(s['incerr_rmse_boundary_K'])} I {f(s['incerr_rmse_interior_K'])} ratio {f(s['incerr_ratio_boundary_over_interior'])}"
              f" | sharp B {f(s['sharp_freq_ratio_boundary'])} I {f(s['sharp_freq_ratio_interior'])} | ctx->d1 {f(s['inc_rms_ratio_context_to_day1'])}")
    print("\n== EXP1 residual ==")
    for j, s in e1["residual"].items():
        keys = ("spearman_within_forecast_mean", "spearman_within_forecast_se", "spearman_pooled", "pearson_pooled", "spearman_member_residual_vs_member_extreme_area", "member_residual_rms_top5pct_extreme_blocks",
                "member_residual_rms_other_blocks", "member_rmse_top5pct_extreme_blocks_K", "member_rmse_other_blocks_K")
        print(f"{j:9s}", {k: s[k] for k in keys if k in s}, "\n          res by block mem/true:", s["member_residual_rms_by_block"], s["truth_residual_rms_by_block"], "\n          bestofM:", s.get("best_of_M_by_residual"))
    if "d2" in e1["residual"]:
        print("truth:", {k: v for k, v in e1["residual"]["d2"].items() if k.startswith("truth_")})
    print("\n== EXP1 tails ==")
    for j, s in e1["tails"].items():
        print(f"{j:9s}", " | ".join(f"{b}: cold {f(s[b]['cold_freq_bias'])} warm {f(s[b]['warm_freq_bias'])} BSS c {f(s[b]['bss_cold'], 3)} w {f(s[b]['bss_warm'], 3)}" for b in B))
    print("\n== EXP1 bootstrap ==")
    for k, v in e1["paired_bootstrap"].items():
        print(f"{k:18s}", " | ".join(f"{b}: crps {f(v[b]['crps_T']['diff'], 3)} {v[b]['crps_T']['ci95']} rmse {f(v[b]['rmse_T']['diff'], 3)} {v[b]['rmse_T']['ci95']} acc {f(v[b]['acc_T']['diff'], 3)} {v[b]['acc_T']['ci95']}" for b in B))
    print("\n== latency ==", e1.get("latency"))
    print("\n== ODE sweep (J<n> = Euler n steps, H<n> = Heun n steps) ==")
    for name, sw in e1.get("euler_step_sweep", {}).items():
        for J, o in sw.items():
            if J == "n_forecasts":
                continue
            print(f"{name:5s} {J:3s}", " | ".join(f"{b}: rmse {f(o[b]['rmse_T'])} crps {f(o[b]['crps_T'])} ssr {f(o[b]['ssr_T'])} grad {f(o[b]['grad_ratio_member'])} hf {f(o[b]['hf_power_ratio_member'])} res {f(o[b]['member_residual_rms'])} cold {f(o[b]['cold_freq_bias'])}" for b in B),
                  f"| seam B {f(o['seams']['ratio_boundary'])} I {f(o['seams']['ratio_interior'])} exc {f(o['seams']['seam_excess'])} sharpB {f(o['seams']['sharp_freq_ratio_boundary'])} sharpI {f(o['seams']['sharp_freq_ratio_interior'])}"
                  f" | lt_acc {f(o['lt_mean_anom_acc'])} lt_rmse {f(o['lt_mean_anom_rmse_K'])} | {o['eval_seconds']}s")
    sc = e1.get("solver_check", {}).get("models", {})
    if sc:
        print("\n== solver convergence (default evaluation sampler vs the finest sampler of the sweep; rule:", e1["solver_check"]["rule"], ") ==")
        for name, o in sc.items():
            if "ssr_default" in o:
                flag = "converged" if o.get("converged") else "NOT CONVERGED -> raise --j_steps (results at the default sampler are dominated by discretisation error)"
                print(f"{name:10s} {o['default']}: ssr {f(o['ssr_default'])} crps {f(o['crps_default'])} lt_acc {f(o['lt_acc_default'], 3)} | {o['finest']}: ssr {f(o['ssr_finest'])} crps {f(o['crps_finest'])} lt_acc {f(o['lt_acc_finest'], 3)} | {flag}")
            else:
                print(f"{name:10s} default sampler {o['default']} is {'the finest sampler of' if o['default_in_sweep'] else 'not part of'} the sweep (finest: {o['finest']})")
    ch = e1.get("chain")
    if ch:
        print("\n== chain diagnostics (long bin) ==  truth lag-block pattern corr:", ch.get("truth_lag_block_corr_long"), "| truth - d0:", ch.get("truth_minus_d0_lag_block_corr_long"))
        for j, o in ch.items():
            if not isinstance(o, dict):
                continue
            line = f"{j:16s} ens-mean lag-block corr {f(o['ens_mean_lag_block_corr_long'])} | member day-to-day change / truth {f(o.get('member_inc_ratio_long'))}"
            if "vs_d0" in o:
                v = o["vs_d0"][B[-1]]
                line += f" | ens mean - d0: {f(v['rms_ens_mean_minus_d0_K'])} K (sampling noise {f(v['sampling_noise_of_mean_K'])} K), corr with truth - d0 {f(v['corr_with_truth_minus_d0'], 3)}, corr(ens mean, d0) {f(v['corr_ens_mean_with_d0'], 3)}"
            print(line)
    print("\n== EXP2 ==")
    for j in e2:
        if isinstance(e2[j], dict) and "cold_wave_first_block" in e2[j]:
            print(f"{j:8s}", e2[j]["cold_wave_first_block"], "\n         all cells, first block:", e2[j]["all_cells_first_block"], "regime:", e2[j]["regime_lt"])
    print("CI:", e2["ci95"]); print("paired:", json.dumps(e2["paired_bootstrap"]))
    print("\n== EXP3 ==")
    for k, v in e3.items():
        if k.startswith("swap_"):
            print(k, "contrast", v["mean_contrast_K"], "n", v["n_forecasts"])
            for b in B:
                print("   ", b, v[b])
            print("    lt mean:", v["lt_mean_anomaly"])
    print("cross-year:", {k: ({b: v[b] for b in B} if isinstance(v, dict) else v) for k, v in e3["cross_year_difference"].items()})
    print("planb vs d2:", json.dumps(e3.get("planb_vs_d2"), indent=0)[:6000])


if __name__ == "__main__":
    script_args(__doc__)
    main()
