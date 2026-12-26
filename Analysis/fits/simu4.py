"""Check a simu4 or simu4lsa (item recognition, word-frequency effect; 4lsa has the LSA matrix and no criteria shift) parameter set: run CMR-IA, compare HR and FAR by word frequency with the data, and plot the criteria shift, the elevated attention and threshold diagnostics."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import CMR_IA as cmr
from CMR_IA._core import prep_sem_mat
from CMR_IA.fitting import FLAT_WEIGHT, _simu4_flat, _simu4_stats
import common

# Inputs (read only) and the two response kinds
DATA_DIR = common.ANALYSIS_DIR / "simu4_recog_wfe" / "data"
KINDS = {"HR": (True, "C2"), "FAR": (False, "C3")}


# Mean and SEM over sessions of one column, per old/new and quantile
def by_quantile(df, col):
    per_sess = df.groupby(["session", "old", "quantile"])[col].mean().reset_index()
    return common.mean_sem(per_sess, ["old", "quantile"], col).set_index(["old", "quantile"])


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("4")
    simu = "4lsa" if args.run.startswith("4lsa") else "4"  # runs of 4lsa are in fits/simu4lsa
    outdir, params, names, over = common.setup_run(simu, args)
    df_study = pd.read_parquet(DATA_DIR / "simu4_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu4_test.parquet")
    sem_mat = np.load(DATA_DIR / ("simu4_smat_lsa.npy" if simu == "4lsa" else "simu4_smat.npy"))
    df_word = pd.read_parquet(DATA_DIR / "simu4_word_freq.parquet")
    gt = json.loads((DATA_DIR / "simu4_gt.json").read_text())

    # Run the model (or load the saved result)
    keys = ["session", "list", "itemno1", "itemno2"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_norm_recog_multi_sess(params, df_study, df_test, sem_mat).merge(df_test, on=keys), args.rerun)
    hr, far, err_freq = _simu4_stats(df_simu, gt, resp="p_yes")
    err_flat = FLAT_WEIGHT * _simu4_flat(df_simu, gt)
    err_fit = err_freq + err_flat

    # Criteria shift and attention factor of each word, as in _core.pyx
    sem_mean = prep_sem_mat(sem_mat)[1]
    df_word["gain"] = np.maximum(1 + params["c_s"] * (sem_mean - sem_mean.mean()), 0)
    df_word["att"] = np.clip(params["psi_s"] * sem_mean + params["psi_c"], 0, 1 / params["gamma_fc"])

    # Weighted residuals against the fitting targets
    z = np.r_[(hr - np.array(gt["hr"])) / np.array(gt["hr_std"]), (far - np.array(gt["far"])) / np.array(gt["far_std"])]
    zlab = [f"{k} {f}" for k in ("hr", "far") for f in gt["word_freq"]]
    stats = {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "err_freq": err_freq, "err_flat": err_flat,
             "hr_model": hr, "hr_gt": gt["hr"], "far_model": far, "far_gt": gt["far"], "rmse": float(np.sqrt(np.mean(np.r_[hr - gt["hr"], far - gt["far"]] ** 2))),
             "gain_quantile": df_word.groupby("quantile").gain.mean().to_numpy(), "att_quantile": df_word.groupby("quantile").att.mean().to_numpy()}
    err_text = f"err = {err_fit:.2f}\n  HR and FAR by frequency {err_freq:.2f}\n  flatness {err_flat:.2f}\nRMSE of the rates = {stats['rmse']:.4f}"
    print(err_text)

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    rates = by_quantile(df_simu, "p_yes")
    for ax, (lab, (o, c)) in zip(axes[0], KINDS.items()):
        k = lab.lower()
        common.plot_model_data(ax, gt["word_freq"], rates.loc[o]["mean"], rates.loc[o]["sem"], gt[k], gt[f"{k}_std"], c)
        ax.set(xscale="log", xlabel="word frequency", ylabel=f'P("yes" | {"old" if o else "new"})', title=lab)
        ax.legend(fontsize=9)
    common.plot_residuals(axes[0, 2], zlab, z)
    ax = axes[1, 0]
    csim = by_quantile(df_simu, "csim")
    crit = df_simu.groupby("quantile").crit.mean()
    for lab, (o, c) in KINDS.items():
        ax.plot(gt["word_freq"], csim.loc[o]["mean"], "-o", color=c, label=f"{'old' if o else 'new'} csim")
    ax.plot(gt["word_freq"], crit, "k--", label="criterion (mean)")
    ax.set(xscale="log", yscale="log", xlabel="word frequency", ylabel="csim (log scale)", title="csim and criterion by frequency")
    ax.legend(fontsize=9)
    ax = axes[1, 1]
    ax.plot(gt["word_freq"], stats["gain_quantile"], "-o", color="k", label="criteria shift (factor)")
    ax.plot(gt["word_freq"], stats["att_quantile"], "-o", color="C4", label="attention factor")
    ax.set(xscale="log", xlabel="word frequency", ylabel="mean over words", title="criteria shift and elevated attention")
    ax.legend(fontsize=9)
    common.param_text(axes[1, 2], params, names, over, err_text + f"\n\nsemantic matrix: {'LSA' if simu == '4lsa' else 'w2v'}\nmodel: ± SEM over sessions\ndata: ± SD of the targets")
    fig.suptitle(f"simu{simu}  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, criterion and rates over the test. The criterion is the start -> plateau curve, before the criteria
    # shift of each word (crit / gain, thresh_ref 2); the mean of crit itself is jagged, because the words differ between positions
    shifted = params["thresh_ref"] == 2 and params["c_s"] != 0
    gain = df_word.set_index("itemno").gain.reindex(df_simu["itemno1"]).to_numpy() if shifted else 1.0
    curve = (df_simu["crit"] / np.where(gain > 0, gain, np.nan)).groupby(df_simu["position"]).mean()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for lab, (o, c) in KINDS.items():
        g = df_simu[df_simu["old"] == o].groupby("position")
        axes[0].plot(g.csim.mean(), color=c, label=f"{'old' if o else 'new'} csim")
        axes[1].plot(g.p_yes.mean(), color=c, label=f"model {lab}")
    axes[0].plot(curve, color="k", label="criterion (noise-free" + (", before the criteria shift)" if shifted else ")"))
    axes[0].set(xlabel="test position", ylabel="mean over sessions", yscale="log", title="csim and criterion by test position")
    axes[1].set(xlabel="test position", ylabel='P("yes")', ylim=(0, 1), title="yes rate by test position (no data)")
    for ax in axes:
        ax.legend(fontsize=9)
    fig.suptitle(f"simu{simu}  {common.run_title(outdir)}  diagnostics")
    fig.tight_layout()
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, stats)
