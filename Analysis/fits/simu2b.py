"""Check a simu2b (associative recognition, Osth design) parameter set: run CMR-IA, compare HR and FAR by lag with the data, test the FAR-lag slope, and plot threshold diagnostics."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp
import CMR_IA as cmr
from CMR_IA.fitting import FLAT_WEIGHT, _simu2b_flat, _simu2b_stats
import common

# Inputs (read only) and the HR weight of the fitting objective
DATA_DIR = common.ANALYSIS_DIR / "simu2b_recog_assoc_conti" / "data"
HR_W = 5
LAGS = np.arange(1, 6)


# Per-session HR, overall FAR and FAR by lag from P(yes), as in simu2b_main
def session_rates(df):
    df = df.assign(old=(df["type"] == "intact").astype(int))
    df["correct"] = np.where(df["old"] == 1, df["p_yes"], 1 - df["p_yes"])
    acc = df.groupby(["session", "type"]).correct.mean().unstack()
    rates = pd.DataFrame({"hr": acc["intact"], "far": 1 - acc["rearranged"]}).reset_index()
    lag = df.query("type == 'rearranged'").groupby(["session", "lag"]).correct.mean().reset_index()
    lag["far"] = 1 - lag["correct"]
    return rates, lag


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("2b")
    outdir, params, names, over = common.setup_run("2b", args, optional=("c_start_assoc", "thresh_rate"), legacy=dict(thresh_ref=1, thresh_noise=0))
    df_study = pd.read_parquet(DATA_DIR / "simu2b_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu2b_test.parquet")
    sem_mat = np.load(DATA_DIR / "simu2b_smat.npy")
    gt = json.loads((DATA_DIR / "simu2b_gt.json").read_text())
    n_subj = df_test["session"].nunique()

    # Run the model (or load the saved result)
    keys = ["session", "list", "itemno1", "itemno2"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_norm_recog_multi_sess(params, df_study, df_test, sem_mat, design="Osth").merge(df_test, on=keys), args.rerun)
    err_flat = FLAT_WEIGHT * _simu2b_flat(df_simu, gt)
    err_fit = _simu2b_stats(df_simu, gt, resp="p_yes")[-1] + err_flat

    # Model rates, data targets (SEM = SD / sqrt(n subjects)) and the FAR-lag slope per session
    rates, lag = session_rates(df_simu)
    far_lag = common.mean_sem(lag, ["lag"], "far").set_index("lag").reindex(LAGS)
    hr_gt, hr_sd, far_gt, far_sd = gt["hr"], gt["hr_std"], np.array(gt["far"]), np.array(gt["far_std"])
    slopes = pd.Series({s: np.polyfit(d["lag"], d["far"], 1)[0] for s, d in lag.groupby("session")})
    t_res = ttest_1samp(slopes, 0)

    # Weighted residuals against the fitting targets
    z = [np.sqrt(HR_W) * (rates.hr.mean() - hr_gt) / hr_sd] + list((far_lag["mean"].to_numpy() - far_gt) / far_sd)
    zlab = [f"hr (x{HR_W})"] + [f"far lag {l}" for l in LAGS]
    stats = {"params": {k: params[k] for k in names}, "overrides": over, "err": float(np.sum(np.square(z))), "err_fit": err_fit, "err_flat": err_flat,
             "hr_model": rates.hr.mean(), "hr_gt": hr_gt, "far_overall_model": rates.far.mean(), "far_lag_model": far_lag["mean"].to_numpy(), "far_lag_gt": far_gt,
             "far_lag_slope_mean": float(slopes.mean()), "far_lag_slope_sem": float(slopes.sem()), "far_lag_slope_t": float(t_res.statistic), "far_lag_slope_p": float(t_res.pvalue)}
    print(f"err = {stats['err']:.4f} (fitting objective: {err_fit:.4f}, with flatness {err_flat:.4f}); FAR-lag slope {slopes.mean():.4f}, t = {t_res.statistic:.2f}, p = {t_res.pvalue:.3g}")

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    ax = axes[0, 0]
    ax.bar([-0.18], [rates.hr.mean()], 0.35, yerr=[rates.hr.sem()], color=common.MODEL_C, capsize=4, label="model")
    ax.bar([0.18], [hr_gt], 0.35, yerr=[hr_sd / np.sqrt(n_subj)], color="white", edgecolor=common.DATA_C, capsize=4, label="data")
    ax.bar([0.82], [rates.far.mean()], 0.35, yerr=[rates.far.sem()], color=common.MODEL_C, capsize=4)
    ax.set(xticks=[0, 1], xticklabels=["HR", "FAR (all lags)"], ylabel='P("yes")', ylim=(0, 1), title="overall (FAR data: no overall target)")
    ax.legend(fontsize=9)
    ax = axes[0, 1]
    common.plot_model_data(ax, LAGS, far_lag["mean"], far_lag["sem"], far_gt, far_sd / np.sqrt(n_subj))
    ax.set(xlabel="lag", ylabel="FAR (rearranged)", xticks=LAGS, title=f"FAR by lag; model slope {slopes.mean():.4f} (t = {t_res.statistic:.2f}, p = {t_res.pvalue:.2g})")
    ax.legend(fontsize=9)
    common.plot_residuals(axes[0, 2], zlab, z)
    ax = axes[1, 0]
    rear = df_simu.query("type == 'rearranged'")
    m = rear.groupby(["session", "lag"]).csim.mean().reset_index()
    m = common.mean_sem(m, ["lag"], "csim")
    ax.errorbar(m["lag"], m["mean"], m["sem"], fmt="-o", color="C3", capsize=3, label="rearranged csim")
    ax.axhline(df_simu.query("type == 'intact'").csim.mean(), color="C2", label="intact csim (mean)")
    ax.axhline(df_simu.crit.mean(), color="k", ls="--", label="criterion (mean)")
    ax.set(xlabel="lag", ylabel="csim", xticks=LAGS, title="csim of rearranged pairs by lag")
    ax.legend(fontsize=9)
    ax = axes[1, 1]
    for lab, t, c in [("intact", "intact", "C2"), ("rearranged", "rearranged", "C3")]:
        ax.hist(df_simu.query(f"type == '{t}'").eval("csim - crit"), bins=100, density=True, alpha=0.5, color=c, label=lab)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="csim - criterion", ylabel="density", title=f"margin to the noise-free criterion (thresh_sigma = {params['thresh_sigma']:.3g})")
    ax.legend(fontsize=9)
    common.param_text(axes[1, 2], params, names, over, f"err = {err_fit:.4f} (flatness {err_flat:.4f})\nmodel: ± SEM over sessions\ndata: ± SD/sqrt({n_subj})")
    fig.suptitle(f"simu2b  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim and threshold over the test
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    for lab, t, c in [("intact csim", "intact", "C2"), ("rearranged csim", "rearranged", "C3")]:
        ax.plot(df_simu.query(f"type == '{t}'").groupby("trial").csim.mean(), color=c, label=lab)
    ax.plot(df_simu.groupby("trial").crit.mean(), color="k", label="criterion (noise-free)")
    ax.set(xlabel="test trial", ylabel="mean over sessions and lists", title="csim and criterion by test trial")
    ax.legend(fontsize=9)
    ax = axes[1]
    human = pd.read_csv(DATA_DIR / "exp1.csv").query("phase == 'test' and RT > 0.5 and subj in @df_test.subj.unique()")
    human = human.assign(yes=(human["correct"] == (human["type"] == "intact")).astype(float))
    for lab, t, c in [("HR", "intact", "C2"), ("FAR", "rearranged", "C3")]:
        ax.plot(df_simu.query(f"type == '{t}'").groupby("trial").p_yes.mean(), color=c, label=f"model {lab}")
        ax.plot(human.query(f"type == '{t}'").groupby("trial").yes.mean(), color=c, ls="--", label=f"data {lab}")
    ax.set(xlabel="test trial", ylabel='P("yes")', title="yes rate by test trial (data: RT > 0.5 s)")
    ax.legend(fontsize=9)
    fig.suptitle(f"simu2b  {common.run_title(outdir)}  diagnostics")
    fig.tight_layout()
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, stats)
