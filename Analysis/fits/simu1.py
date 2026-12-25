"""Check a simu1 (continuous item recognition, Experiment 1) parameter set: run CMR-IA, compare HR, FAR, d' and Az by lag and similarity with the data, and plot threshold diagnostics."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import ndtr
import CMR_IA as cmr
from CMR_IA.fitting import _simu1_stats
import common

# Inputs (read only) and analysis settings
DATA_DIR = common.ANALYSIS_DIR / "simu1_recog_recsim" / "data"
EXP1_AZ = common.ANALYSIS_DIR / "exp1_recog_recsim" / "data" / "exp1_Az.csv"
LAG_BINS = [0, 2, 3, 4, 5]
LAG_DISP = np.ceil(np.e ** np.array(LAG_BINS))
SIMS = {"0-1": ("low sim", "C0"), ">=2": ("high sim", "C1")}
AZ_T = np.linspace(0.9, 1.1, 7)


# Similarity level, log-lag bin membership (with local FAR carry-over) and the first-20 cut, as in simu1_main
def prepare(df):
    df = df.copy()
    n = len(df)
    dummies = df["category_label"].str.get_dummies()
    dummies.columns = ["cl_" + c for c in dummies.columns]
    roll = pd.concat([df, dummies], axis=1).groupby("session").rolling(9, min_periods=1, on="position")[list(dummies.columns)].sum().reset_index()
    roll = df[["session", "position"]].merge(roll, on=["session", "position"])
    code = np.array([list(dummies.columns).index("cl_" + c) for c in df["category_label"]])
    df["roll_cat_len"] = roll[list(dummies.columns)].to_numpy()[np.arange(n), code] - 1
    df["sim"] = np.where(df["roll_cat_len"] >= 2, ">=2", "0-1")
    with np.errstate(divide="ignore"):
        log_lag = np.log(df["lag"].to_numpy())
    bins = pd.cut(log_lag, np.arange(np.max(log_lag) + 1), labels=False, right=False).astype(float)
    bins = np.where(bins == 1, 0, np.where(bins > 5, 5, bins))
    old = df["old"].to_numpy().astype(bool)
    pos = df["position"].to_numpy()
    prev_bin = np.where(np.r_[False, old[:-1]] & ~old & (pos > 0), np.r_[np.nan, bins[:-1]], np.nan)
    next_bin = np.where(np.r_[old[1:], False] & ~old & (pos < pos.max()), np.r_[bins[1:], np.nan], np.nan)
    for b in LAG_BINS:
        df[f"lag_bin_{b}"] = (bins == b) | (prev_bin == b) | (next_bin == b)
    return df.query("position >= 20").copy()


# Per-session HR, FAR and d' (adjusted rates) for each similarity level and lag bin, from a response column
def session_rates(df, resp):
    parts = []
    for b in LAG_BINS:
        t = df[df[f"lag_bin_{b}"]].groupby(["session", "old", "sim"])[resp].agg(["mean", "sum", "count"]).reset_index()
        t["bin"] = b
        parts.append(t)
    t = pd.concat(parts)
    t["adj"] = (t["sum"] + 0.5) / (t["count"] + 1)
    t = t.pivot_table(index=["session", "sim", "bin"], columns="old", values=["mean", "adj"])
    t.columns = [("hr" if o else "far") + ("_adj" if v == "adj" else "") for v, o in t.columns]
    t = t.reset_index()
    t["dprime"] = norm.ppf(t["hr_adj"]) - norm.ppf(t["far_adj"])
    return t


# Per-session Az from a sweep of the reference (crit / c_thresh_itm) with constant Gaussian threshold noise, as simu2
def session_az(df, c_thresh, sigma):
    rows = []
    for b in LAG_BINS:
        d = df[df[f"lag_bin_{b}"]]
        key, inv = np.unique(np.column_stack([d["session"].to_numpy(), (d["sim"] == ">=2").to_numpy()]), axis=0, return_inverse=True)
        old = d["old"].to_numpy().astype(bool)
        margin = d["csim"].to_numpy()[:, None] - AZ_T[None, :] * (d["crit"].to_numpy() / c_thresh)[:, None]
        above = ndtr(margin / sigma) if sigma > 0 else (margin > 0).astype(float)
        n_old = np.bincount(inv, weights=old, minlength=len(key))
        n_new = np.bincount(inv, weights=~old, minlength=len(key))
        hr = np.stack([np.bincount(inv, weights=above[:, j] * old, minlength=len(key)) for j in range(len(AZ_T))], 1)
        fa = np.stack([np.bincount(inv, weights=above[:, j] * ~old, minlength=len(key)) for j in range(len(AZ_T))], 1)
        zh = norm.ppf((hr + 0.5) / (n_old[:, None] + 1))
        zf = norm.ppf((fa + 0.5) / (n_new[:, None] + 1))
        zf_c = zf - zf.mean(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = (zf_c * (zh - zh.mean(1, keepdims=True))).sum(1) / (zf_c ** 2).sum(1)
            az = norm.cdf((zh.mean(1) - slope * zf.mean(1)) / np.sqrt(1 + slope ** 2))
        az[(n_old == 0) | (n_new == 0) | (fa.min(1) == fa.max(1))] = np.nan  # no FAR change over the sweep: the zROC line is undefined
        rows.append(pd.DataFrame({"session": key[:, 0], "sim": np.where(key[:, 1] == 1, ">=2", "0-1"), "bin": b, "Az": az}))
    return pd.concat(rows)


# Curve of one statistic for one similarity level, in lag-bin order
def curve(tab, sim, col="mean"):
    return tab[tab["sim"] == sim].set_index("bin").reindex(LAG_BINS)[col].to_numpy()


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("1")
    outdir, params, names, over = common.setup_run("1", args, fixed={"beta_cue": 0.0})  # beta_cue is unused by EXP1
    df_test = pd.read_parquet(DATA_DIR / "simu1_test.parquet")
    sem_mat = np.load(DATA_DIR / "simu1_smat.npy")
    gt = json.loads((DATA_DIR / "simu1_gt.json").read_text())

    # Run the model (or load the saved result)
    keys = ["session", "position", "study_itemno1", "study_itemno2", "test_itemno1", "test_itemno2"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_conti_recog_multi_sess(params, df_test, sem_mat, design="EXP1").merge(df_test, on=keys), args.rerun)
    err_fit = _simu1_stats(df_simu, gt, resp="p_yes")[-1]

    # HR, FAR, d' and Az for model and data
    df = prepare(df_simu)
    rates_m, rates_d = session_rates(df, "p_yes"), session_rates(df, "yes")
    az_m = session_az(df, params["c_thresh_itm"], params["thresh_sigma"])
    az_d = pd.read_csv(EXP1_AZ).rename(columns={"subject_ID": "session", "roll_cat_len_level": "sim", "log_lag_bin": "bin"})
    tabs = {s: (common.mean_sem(rates_m, ["sim", "bin"], s), common.mean_sem(rates_d, ["sim", "bin"], s)) for s in ["hr", "far", "dprime"]}
    tabs["Az"] = (common.mean_sem(az_m, ["sim", "bin"], "Az"), common.mean_sem(az_d, ["sim", "bin"], "Az"))

    # Weighted residuals against the fitting targets (gt means and SDs)
    z, zlab, stats = [], [], {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit}
    for s in ["hr", "far"]:
        for sim, tag in [("0-1", "lowsim"), (">=2", "highsim")]:
            m = curve(tabs[s][0], sim)
            z += list((m - np.array(gt[f"{s}_{tag}"])) / np.array(gt[f"{s}_{tag}_std"]))
            zlab += [f"{s} {tag} {int(l)}" for l in LAG_DISP]
            stats[f"{s}_{tag}_model"], stats[f"{s}_{tag}_gt"] = m, gt[f"{s}_{tag}"]
            stats[f"{s}_{tag}_data_check"] = curve(tabs[s][1], sim)
    for sim, tag in [("0-1", "lowsim"), (">=2", "highsim")]:
        stats[f"dprime_{tag}_model"], stats[f"Az_{tag}_model"] = curve(tabs["dprime"][0], sim), curve(tabs["Az"][0], sim)
    stats["err"] = float(np.sum(np.square(z)))
    print(f"err = {stats['err']:.4f} (fitting objective: {err_fit:.4f})")

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, s, ylab in zip(axes.flat[[0, 1, 3, 4]], ["hr", "far", "dprime", "Az"], ['P("yes" | old)', 'P("yes" | new)', "d'", "$A_z$"]):
        for sim, (lab, c) in SIMS.items():
            m, d = tabs[s]
            common.plot_model_data(ax, LAG_DISP, curve(m, sim), curve(m, sim, "sem"), curve(d, sim), curve(d, sim, "sem"), c, lab)
        ax.set(xlabel="lag", ylabel=ylab, xticks=np.arange(0, 160, 20), xlim=(0, 153))
    axes[0, 0].legend(fontsize=9)
    common.plot_residuals(axes[0, 2], zlab, z)
    common.param_text(axes[1, 2], params, names, over, f"err = {stats['err']:.4f}\nmodel: line ± SEM\ndata: squares ± SEM\n(Az data: Experiment 1 ratings)")
    fig.suptitle(f"simu1  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim and threshold diagnostics
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    for lab, q, c in [("old csim", "old", "C2"), ("new csim", "~old", "C3")]:
        ax.plot(df_simu.query(q).groupby("position").csim.mean(), color=c, label=lab)
    ax.plot(df_simu.query("position >= 20").groupby("position").crit.mean(), color="k", label="criterion (noise-free)")
    ax.set(xlabel="position", ylabel="mean over sessions", title="csim and threshold by position")
    ax.legend(fontsize=9)
    ax = axes[0, 1]
    for lab, q, c in [("HR", "old", "C2"), ("FAR", "~old", "C3")]:
        sub = df_simu.query(f"{q} and position >= 20").groupby("position")
        ax.plot(sub.p_yes.mean().rolling(20, center=True).mean(), color=c, label=f"model {lab}")
        ax.plot(sub.yes.mean().rolling(20, center=True).mean(), color=c, ls="--", label=f"data {lab}")
    ax.set(xlabel="position", ylabel='P("yes")', title="yes rate by position (20-position moving mean)")
    ax.legend(fontsize=9)
    ax = axes[1, 0]
    for lab, q, c in [("old", "old", "C2"), ("new", "~old", "C3")]:
        ax.hist(df.query(q).csim, bins=100, density=True, alpha=0.5, color=c, label=lab)
    ax.set(xlabel="csim", ylabel="density", title="csim (position >= 20)")
    ax.legend(fontsize=9)
    ax = axes[1, 1]
    for lab, q, c in [("old", "old", "C2"), ("new", "~old", "C3")]:
        ax.hist(df.query(q).eval("csim - crit"), bins=100, density=True, alpha=0.5, color=c, label=lab)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="csim - criterion", ylabel="density", title=f"margin to the noise-free criterion (thresh_sigma = {params['thresh_sigma']:.3g})")
    ax.legend(fontsize=9)
    fig.suptitle(f"simu1  {common.run_title(outdir)}  diagnostics")
    fig.tight_layout()
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, stats)
