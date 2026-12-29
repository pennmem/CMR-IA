"""Check a simu2 (continuous item recognition, Schwartz design) parameter set: run CMR-IA, compare the ROC and zROC of adjacent and remote old items with the data, and plot threshold diagnostics."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import ndtr
import CMR_IA as cmr
from CMR_IA.fitting import FLAT_WEIGHT, SIMU2_SWEEP, _simu2_flat, _simu2_overall, _simu2_prev, _simu2_quarters, _simu2_stats
import common

# Inputs (read only) and the grid of the ad hoc plotting criterion
DATA_DIR = common.ANALYSIS_DIR / "simu2_recog_conti" / "data"
PLOT_GRID = np.arange(0, 2.0001, 0.005)
CONDS = {"a": ("adjacent (lag 1)", "C0"), "r": ("remote (lag > 10)", "C1")}


# Lag condition per trial as in _simu2_stats: old items by |lag| (1 adjacent, > 10 remote), and a new item
# right after an old one takes that item's condition; level is old/new x condition (e.g. "old_a")
def add_levels(df):
    df = df.copy()
    lag = df["old_lag"].to_numpy()
    cond = np.where(lag == -999, "", np.where(np.abs(lag) == 1, "a", np.where(np.abs(lag) > 10, "r", "")))
    old = df["old"].to_numpy().astype(bool)
    carry = (df["recog_pos"].to_numpy() > 1) & ~old & np.r_[False, old[:-1]]
    cond = np.where(carry, np.concatenate([[""], cond[:-1]]), cond)
    df["cond"] = cond
    df["level"] = np.where(cond == "", "", np.char.add(np.where(old, "old_", "new_"), cond))
    return df


# P(yes) with the criterion scaled by k, at the noise SD of each trial (column sd)
def p_yes_at(df, k):
    margin, sd = df["csim"].to_numpy() - k * df["crit"].to_numpy(), df["sd"].to_numpy()
    return np.where(sd > 0, ndtr(margin / np.where(sd > 0, sd, 1)), margin > 0)


# Ad hoc criterion for the plots of fits without c_thresh_itm: the k whose pooled HR and FAR are closest to the data
def plot_criterion(df_simu, df_test):
    old = df_simu["old"].to_numpy().astype(bool)
    hr_d, far_d = df_test.loc[df_test["old"] == 1, "yes"].mean(), df_test.loc[df_test["old"] == 0, "yes"].mean()
    dist = []
    for k in PLOT_GRID:
        p = p_yes_at(df_simu, k)
        dist.append((p[old].mean() - hr_d) ** 2 + (p[~old].mean() - far_d) ** 2)
    return float(PLOT_GRID[int(np.argmin(dist))])


# Yes rate per session for each level, then mean and SEM over sessions
def level_rates(df, resp):
    per_sess = df[df["level"] != ""].groupby(["session", "level"])[resp].mean().reset_index()
    return common.mean_sem(per_sess, ["level"], resp).set_index("level")


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("2")
    outdir, params, names, over = common.setup_run("2", args, optional=("c_thresh_itm",), legacy=dict(thresh_ref=1, thresh_noise=0))
    df_study = pd.read_parquet(DATA_DIR / "simu2_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu2_test.parquet")
    sem_mat = np.load(DATA_DIR / "simu2_smat.npy")
    gt = json.loads((DATA_DIR / "simu2_gt.json").read_text())
    sigma = params["thresh_sigma"]

    # Run the model (or load the saved result)
    keys = ["session", "list", "itemno1", "itemno2"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_norm_recog_multi_sess(params, df_study, df_test, sem_mat).merge(df_test, on=keys), args.rerun)

    # Sweep of the criterion itself under thresh_ref 2, and noise SD per trial (fixed, relative to the criterion or to csim)
    curve, noise = params["thresh_ref"] == 2, int(params["thresh_noise"])
    new_loss = params["thresh_ref"] != 1  # list-reference fits used the quarters and no flatness
    c_thresh = 1.0 if curve else params["c_thresh_itm"]
    df_simu["sd"] = sigma * (1.0 if noise == 0 else df_simu["crit" if noise == 1 else "csim"].abs())
    hr_a, hr_r, err_roc = _simu2_stats(df_simu, gt, sigma, c_thresh, noise)
    hr_interp = {"a": hr_a, "r": hr_r}

    # Model ROC from a sweep of the reference (crit / c_thresh_itm) with threshold noise, zROC, and the data points
    df = add_levels(df_simu)
    sub = df[df["level"] != ""]
    roc = cmr.analysis.compute_roc(sub.assign(ref=sub["crit"] / c_thresh), thresh_arr=SIMU2_SWEEP, thresh_col="ref", sd=sub["sd"].to_numpy())
    with np.errstate(divide="ignore"):
        zroc = cmr.analysis.compute_zroc(roc)
    data_pts = {k: (np.array(gt[f"far_{k}"]), np.array(gt[f"hr_{k}"])) for k in CONDS}

    # zROC slopes: model over the data FAR range, data from its five points
    slopes = {}
    for k in CONDS:
        far_d, hr_d = data_pts[k]
        zf, zh = zroc[f"z_new_{k}"].to_numpy(), zroc[f"z_old_{k}"].to_numpy()
        sel = (zf >= norm.ppf(far_d.min())) & (zf <= norm.ppf(far_d.max())) & np.isfinite(zh)
        slopes[k] = (np.polyfit(zf[sel], zh[sel], 1)[0], np.polyfit(norm.ppf(far_d), norm.ppf(hr_d), 1)[0])

    # Criterion of the plots (the fitted one, or an ad hoc k x crit for fits without c_thresh_itm), and yes rates per level
    k_plot = 1.0 if "c_thresh_itm" in names else plot_criterion(df_simu, df_test)
    df_simu["p_yes_k"] = df["p_yes_k"] = p_yes_at(df_simu, k_plot)
    rates_k, rates_m, rates_d = level_rates(df, "p_yes_k"), level_rates(df, "p_yes"), level_rates(add_levels(df_test), "yes")

    # HR and FAR per test quarter at that criterion, and the total loss
    quarters = {"model": _simu2_quarters(df_simu, "p_yes_k"), "data": _simu2_quarters(df_simu, "yes")}
    err_q = float(sum(np.sum((m - d) ** 2) for m, d in zip(quarters["model"], quarters["data"])))

    # Flatness of HR and FAR over the test positions (not in the loss of list-reference fits)
    flatness = float(_simu2_flat(df_simu, "p_yes_k"))
    err_flat = FLAT_WEIGHT * flatness if new_loss else 0.0

    # Overall HR and FAR, and the total loss (list-reference fits used the quarters instead)
    err_all = float(_simu2_overall(df_simu, "p_yes_k")[0])
    err_fit = err_roc + (err_all if new_loss else err_q) + err_flat

    # Previous-probe effect: FAR after an old probe minus FAR after a new probe (not in the loss of list-reference fits)
    err_prev, prev_model, prev_data = _simu2_prev(df_simu, "p_yes_k")
    err_fit += err_prev if new_loss else 0.0

    # Residuals of the ROC points (HR at the data FARs) and stats
    resid = np.r_[hr_interp["a"] - data_pts["a"][1], hr_interp["r"] - data_pts["r"][1]]
    rlab = [f"{k} far {f:.2f}" for k in CONDS for f in data_pts[k][0]]
    stats = {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "err_roc": err_roc, "err_overall": err_all, "err_quarters": err_q, "err_flat": err_flat, "flatness": flatness, "err_prev": err_prev, "prev_effect_model": prev_model, "prev_effect_data": prev_data, "penalty": err_roc - float(np.sum(resid ** 2)),
             "hr_quarters_model": quarters["model"][0], "hr_quarters_data": quarters["data"][0], "far_quarters_model": quarters["model"][1], "far_quarters_data": quarters["data"][1],
             "hr_a_model": hr_interp["a"], "hr_a_gt": data_pts["a"][1], "hr_r_model": hr_interp["r"], "hr_r_gt": data_pts["r"][1],
             "zroc_slope_a_model": slopes["a"][0], "zroc_slope_a_data": slopes["a"][1], "zroc_slope_r_model": slopes["r"][0], "zroc_slope_r_data": slopes["r"][1],
             "plot_k": k_plot, "yes_rate_model_k": rates_k["mean"].to_dict(), "yes_rate_model": rates_m["mean"].to_dict(), "yes_rate_data": rates_d["mean"].to_dict()}
    print(f"err = {err_fit:.4f} (ROC {err_roc:.4f} incl. penalty {stats['penalty']:.2f}, overall rates {err_all:.4f}, quarters {err_q:.4f}, flatness {err_flat:.4f}, previous probe {err_prev:.4f}: effect {prev_model:+.3f}, target 0, data {prev_data:+.3f}); zROC slope a {slopes['a'][0]:.2f} (data {slopes['a'][1]:.2f}), r {slopes['r'][0]:.2f} (data {slopes['r'][1]:.2f}); plot criterion k = {k_plot:.3f}")

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
    for k, (lab, c) in CONDS.items():
        ax.plot(roc[f"new_{k}"], roc[f"old_{k}"], color=c, lw=2, label=f"model {lab}")
        ax.plot(*data_pts[k], "--s", color=c, mfc="white", ms=6, lw=1.2, label=f"data {lab}")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="FAR", ylabel="HR", title="ROC")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[0, 1]
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.axvline(0, color="gray", ls=":", lw=1)
    for k, (lab, c) in CONDS.items():
        zf, zh = zroc[f"z_new_{k}"], zroc[f"z_old_{k}"]
        keep = (zf.abs() < 2.5) & (zh.abs() < 2.5)
        ax.plot(zf[keep], zh[keep], color=c, lw=2, label=f"model, slope {slopes[k][0]:.2f}")
        ax.plot(norm.ppf(data_pts[k][0]), norm.ppf(data_pts[k][1]), "--s", color=c, mfc="white", ms=6, lw=1.2, label=f"data, slope {slopes[k][1]:.2f}")
    ax.set(xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), aspect="equal", xlabel="z(FAR)", ylabel="z(HR)", title="zROC (slopes over the data FAR range)")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[0, 2]
    common.plot_residuals(ax, rlab, resid)
    ax.set(ylabel="model HR - data HR", title=f"ROC residuals at the data FARs, err = {err_roc:.4f}" + (f" (incl. penalty {stats['penalty']:.1f})" if stats["penalty"] > 0 else ""))
    ax.axhline(0, color="gray", lw=0.8)
    ax = axes[1, 0]
    order = ["old_a", "old_r", "new_a", "new_r"]
    x = np.arange(len(order))
    ax.bar(x - 0.27, rates_k.loc[order, "mean"], 0.27, yerr=rates_k.loc[order, "sem"], color=common.MODEL_C, capsize=3, label="model" if k_plot == 1 else f"model, k = {k_plot:.3g}")
    if k_plot != 1:
        ax.bar(x, rates_m.loc[order, "mean"], 0.27, yerr=rates_m.loc[order, "sem"], color=common.MODEL_C, alpha=0.4, capsize=3, label="model, k = 1")
    ax.bar(x + 0.27, rates_d.loc[order, "mean"], 0.27, yerr=rates_d.loc[order, "sem"], color="white", edgecolor=common.DATA_C, capsize=3, label="data")
    ax.set(xticks=x, xticklabels=["HR adj", "HR rem", "FAR after adj", "FAR after rem"], ylabel='P("yes")', ylim=(0, 1), title="P(yes) by level (" + ("fitted criterion)" if k_plot == 1 else "ad hoc k x criterion)"))
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for lab, q, c in [("old", "old", "C2"), ("new", "~old", "C3")]:
        ax.hist(df_simu.query(q).eval("csim - @k_plot * crit"), bins=100, density=True, alpha=0.5, color=c, label=lab)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="csim - k x crit", ylabel="density", title=f"margin to the plot criterion (k = {k_plot:.3g}, thresh_sigma = {sigma:.3g})")
    ax.legend(fontsize=9)
    common.param_text(axes[1, 2], params, names, over, f"err = {err_fit:.4f} (ROC {err_roc:.4f}, overall rates {err_all:.4f}, flatness {err_flat:.4f},\n  previous probe {err_prev:.4f}: effect {prev_model:+.3f}, target 0, data {prev_data:+.3f})\nmodel ROC: sweep of the " + ("criterion" if curve else "reference csim") + "\nwith Gaussian threshold noise\nbars: ± SEM over sessions")
    fig.suptitle(f"simu2  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, criterion and yes rates over the test
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    ax = axes[0]
    for lab, q, c in [("old csim", "old", "C2"), ("new csim", "~old", "C3")]:
        ax.plot(df_simu.query(q).groupby("recog_pos").csim.mean(), color=c, label=lab)
    ax.plot(df_simu.groupby("recog_pos").crit.mean() * k_plot, color="k", label=f"criterion x k ({k_plot:.3g})")
    ax.set(xlabel="test position", ylabel="mean over sessions and lists", title="csim and criterion by test position")
    ax.legend(fontsize=9)
    ax = axes[1]
    for lab, q, c in [("HR", "old", "C2"), ("FAR", "~old", "C3")]:
        ax.plot(df_simu.query(q).groupby("recog_pos").p_yes_k.mean(), color=c, label=f"model {lab}")
        ax.plot(df_test.query(q).groupby("recog_pos").yes.mean(), color=c, ls="--", label=f"data {lab}")
    ax.set(xlabel="test position", ylabel='P("yes")', title=f"yes rate by test position (model at k = {k_plot:.3g})")
    ax.legend(fontsize=9)
    ax = axes[2]
    for i, (lab, c) in enumerate([("HR", "C2"), ("FAR", "C3")]):
        common.plot_model_data(ax, np.arange(1, 5), quarters["model"][i], None, quarters["data"][i], None, color=c, label=lab)
    ax.set(xlabel="test quarter", ylabel='P("yes")', xticks=np.arange(1, 5), ylim=(0, 1), title=f"HR and FAR per test quarter, err = {err_q:.4f}")
    ax.legend(fontsize=9)
    fig.suptitle(f"simu2  {common.run_title(outdir)}  diagnostics")
    fig.tight_layout()
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, stats)
