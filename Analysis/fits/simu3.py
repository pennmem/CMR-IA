"""Check a simu3 (item and associative continuous recognition, Hockley design) parameter set: run CMR-IA, compare HR, FAR and d' by study-test lag with the data, and plot threshold diagnostics."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import CMR_IA as cmr
from CMR_IA.fitting import FLAT_WEIGHT, SIMU3_FIRST_POS, _simu3_cut, _simu3_flat, _simu3_stats
import common

# Inputs (read only) and the I_far weight of the fitting objective
DATA_DIR = common.ANALYSIS_DIR / "simu3_recog_forget" / "data"
I_FAR_W = 5
LAGS = np.array([2, 4, 6, 8, 16])
TYPES = {"single_old": ("item old", "C2"), "single_new": ("item new", "C3"), "pair_old": ("pair intact", "C0"), "pair_new": ("pair rearranged", "C1")}
KINDS = {"item": ["single_old", "single_new"], "pair": ["pair_old", "pair_new"]}


# Penalties of the fitting objective (a trend against the expected forgetting pattern adds 1 each)
def penalties(I_hr, A_hr, A_far):
    checks = {"I_hr rises with lag": np.any(np.diff(I_hr) > 0), "A_hr rises with lag": np.any(np.diff(A_hr) > 0),
              "A_far rises with lag": np.any(np.diff(A_far) > 0), "I_hr < A_hr": np.any(I_hr < A_hr)}
    return [k for k, v in checks.items() if v]


# d' from mean rates. The per-session +0.5 / +1 correction of simu3_main is not used: with about 8 trials per cell it
# pulls d' toward 0, and P(yes) never reaches 0 or 1
def dprime(hr, far):
    return norm.ppf(hr) - norm.ppf(far)


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("3")
    outdir, params, names, over = common.setup_run("3", args, legacy=dict(thresh_ref=1, thresh_window=16, thresh_noise=0))
    df_test = pd.read_parquet(DATA_DIR / "simu3_test.parquet")
    sem_mat = np.load(common.ANALYSIS_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy")
    gt = json.loads((DATA_DIR / "simu3_gt.json").read_text())

    # Run the model (or load the saved result); score it after the first positions as the objective does; keep test trials only
    keys = ["session", "position", "study_itemno1", "study_itemno2", "test_itemno1", "test_itemno2"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_conti_recog_multi_sess(params, df_test, sem_mat, design="Hockley").merge(df_test, on=keys), args.rerun)
    df_all, df_simu = df_simu[df_simu["type"] != "study"].copy(), _simu3_cut(df_simu)
    df = df_simu[df_simu["type"] != "study"].copy()
    I_hr, I_far, A_hr, A_far, sse = _simu3_stats(df_simu, gt, resp="p_yes")
    pen = penalties(I_hr, A_hr, A_far)

    # Flatness of the yes rates over the session positions (not in the loss of list-reference fits)
    flatness = float(_simu3_flat(df_simu))
    err_flat = FLAT_WEIGHT * flatness if params["thresh_ref"] != 1 else 0.0
    err_fit = sse + len(pen) + err_flat

    # Model rates (mean and SEM over sessions) and data targets
    rate = common.mean_sem(df.groupby(["session", "type", "lag"]).p_yes.mean().reset_index(), ["type", "lag"], "p_yes")
    get = lambda tab, col, val, c="mean": tab[tab[col] == val].set_index("lag").reindex(LAGS)[c].to_numpy()
    data = {"I_hr": np.array(gt["I_hr"]), "I_far": gt["I_far"], "A_hr": np.array(gt["A_hr"]), "A_far": 1 - np.array(gt["A_cr"]),
            "I_dprime": np.array(gt["I_dprime"]), "A_dprime": np.array(gt["A_dprime"])}

    # d' of the model and of the data rates (the published d' are means over subjects, so they can be higher)
    dp = {"I": dprime(I_hr, I_far), "A": dprime(A_hr, A_far)}
    dp_rates = {"I": dprime(data["I_hr"], data["I_far"]), "A": dprime(data["A_hr"], data["A_far"])}

    # Residuals of the fitted points (I_far weighted as in the objective) and stats
    z = np.r_[I_hr - data["I_hr"], np.sqrt(I_FAR_W) * (I_far - data["I_far"]), A_hr - data["A_hr"], A_far - data["A_far"]]
    zlab = [f"I_hr lag {l}" for l in LAGS] + [f"I_far (x{I_FAR_W})"] + [f"A_hr lag {l}" for l in LAGS] + [f"A_far lag {l}" for l in LAGS]
    stats = {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "sse": sse, "err_flat": err_flat, "flatness": flatness, "penalties": pen,
             "I_hr_model": I_hr, "I_hr_gt": data["I_hr"], "I_far_model": I_far, "I_far_gt": data["I_far"], "A_hr_model": A_hr, "A_hr_gt": data["A_hr"],
             "A_far_model": A_far, "A_far_gt": data["A_far"], "I_dprime_model": dp["I"], "I_dprime_gt": data["I_dprime"], "I_dprime_gt_rates": dp_rates["I"],
             "A_dprime_model": dp["A"], "A_dprime_gt": data["A_dprime"], "A_dprime_gt_rates": dp_rates["A"]}
    print(f"err = {err_fit:.4f} (sse {sse:.4f}, flatness {err_flat:.4f}, penalties: {', '.join(pen) if pen else 'none'})")

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    ax = axes[0, 0]
    common.plot_model_data(ax, LAGS, I_hr, get(rate, "type", "single_old", "sem"), data["I_hr"], None, color="C2", label="item HR")
    common.plot_model_data(ax, LAGS, A_hr, get(rate, "type", "pair_old", "sem"), data["A_hr"], None, color="C0", label="pair HR")
    common.plot_model_data(ax, LAGS, A_far, get(rate, "type", "pair_new", "sem"), data["A_far"], None, color="C1", label="pair FAR")
    common.plot_model_data(ax, LAGS, get(rate, "type", "single_new"), get(rate, "type", "single_new", "sem"), None, None, color="C3", label="item FAR")
    ax.axhline(data["I_far"], color="C3", ls="--", lw=1.2, label="data item FAR (one value)")
    ax.set(xlabel="study-test lag", ylabel='P("yes")', xticks=LAGS, ylim=(0, 1), title="yes rates by lag")
    ax.legend(fontsize=8, ncol=2)
    ax = axes[0, 1]
    for k, lab, c in [("I", "items", "C2"), ("A", "pairs", "C0")]:
        common.plot_model_data(ax, LAGS, dp[k], None, data[f"{k}_dprime"], None, color=c, label=lab)
        ax.plot(LAGS, dp_rates[k], ":", color=c, lw=1.5, label=f"data {lab}, from mean rates")
    ax.set(xlabel="study-test lag", ylabel="d'", xticks=LAGS, title="d' by lag (not fitted)")
    ax.legend(fontsize=9)
    ax = axes[0, 2]
    common.plot_residuals(ax, zlab, z)
    ax.set(ylabel="model - data", title=f"residuals, sse = {sse:.4f}" + (f"; penalties +{len(pen)}: {', '.join(pen)}" if pen else "; no penalty"))
    ax = axes[1, 0]
    m = common.mean_sem(df.groupby(["session", "type", "lag"]).csim.mean().reset_index(), ["type", "lag"], "csim")
    for t, (lab, c) in TYPES.items():
        ax.errorbar(LAGS, get(m, "type", t), get(m, "type", t, "sem"), fmt="-o", color=c, capsize=3, label=lab)
    for kind, ls in [("item", "--"), ("pair", ":")]:
        ax.axhline(df[df["type"].isin(KINDS[kind])].crit.mean(), color="k", ls=ls, label=f"{kind} criterion (mean)")
    ax.set(xlabel="study-test lag", ylabel="csim", xticks=LAGS, title="csim by type and lag")
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1, 1]
    for t, (lab, c) in TYPES.items():
        ax.hist(df[df["type"] == t].eval("csim - crit"), bins=100, density=True, histtype="step", lw=1.5, color=c, label=lab)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="csim - criterion", ylabel="density", title=f"margin to the noise-free criterion (thresh_sigma = {params['thresh_sigma']:.3g})")
    ax.legend(fontsize=9)
    common.param_text(axes[1, 2], params, names, over, f"err = {err_fit:.4f} (flatness {err_flat:.4f})\nmodel: ± SEM over sessions\ndata: digitized means (no SEM)\nscored after the first {SIMU3_FIRST_POS} positions")
    fig.suptitle(f"simu3  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, criterion and P(yes) over the whole session, with a line where the scoring starts (moving mean of 20 positions; the model has no trial-level data to compare)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for row, (kind, types) in enumerate(KINDS.items()):
        sub = df_all[df_all["type"].isin(types)]
        ax = axes[row, 0]
        for t in types:
            ax.plot(sub[sub["type"] == t].groupby("position").csim.mean().rolling(20, center=True, min_periods=5).mean(), color=TYPES[t][1], label=f"{TYPES[t][0]} csim")
        ax.plot(sub.groupby("position").crit.mean().rolling(20, center=True, min_periods=5).mean(), color="k", label="criterion")
        ax.set(xlabel="position", ylabel="mean over sessions", title=f"{kind} probes: csim and criterion by position")
        ax.legend(fontsize=9)
        ax = axes[row, 1]
        for t in types:
            ax.plot(sub[sub["type"] == t].groupby("position").p_yes.mean().rolling(20, center=True, min_periods=5).mean(), color=TYPES[t][1], label=TYPES[t][0])
        ax.set(xlabel="position", ylabel='P("yes")', ylim=(0, 1), title=f"{kind} probes: P(yes) by position")
        ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.axvline(SIMU3_FIRST_POS - 0.5, color="gray", ls=":")
    fig.suptitle(f"simu3  {common.run_title(outdir)}  diagnostics (20-position moving means)")
    fig.tight_layout()
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, stats)
