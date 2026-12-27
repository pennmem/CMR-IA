"""Check a simuS2 (successive recognition, item and pair tests) parameter set: run CMR-IA, compare the yes rates of Test 1 and Test 2 and Yule's Q by condition with the data, and plot threshold diagnostics."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import CMR_IA as cmr
from CMR_IA.fitting import SIMUS2_FLAT_WEIGHT, _simuS2_condition, _simuS2_flat, _simuS2_stats, _simuS2_subj_stats
import common

# Inputs (read only), conditions in the order of the targets, and probe kinds
DATA_DIR = common.ANALYSIS_DIR / "simuS2_recog_recog" / "data"
CONDS = {"diff_item": "Diff Item", "item_pair": "Item/Pair", "pair_item": "Pair/Item", "same_item": "Same Item", "intact_pair": "Intact Pair", "rep_lure": "Rep Lure", "nrep_lure": "NRep Lure"}
MEASURES = ["Test 1", "Test 2", "Q"]
KINDS = {"item": (False, "C0", "c_thresh_itm"), "pair": (True, "C1", "c_thresh_assoc")}


# Run the model and add the test design
def run_model(params, df_study, df_test, sem_mat):
    df = cmr.run_success_multi_sess(params, df_study, df_test, sem_mat, mode="Recog-Recog")[0]
    df["test"] = df_test["test"]
    return df.merge(df_test, on=["session", "list", "test", "test_itemno1", "test_itemno2"])


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("S2")
    outdir, params, names, over = common.setup_run("S2", args)
    df_study = pd.read_parquet(DATA_DIR / "simuS2_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simuS2_test.parquet")
    sem_mat = np.load(common.ANALYSIS_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy")
    gt = json.loads((DATA_DIR / "simuS2_gt.json").read_text())
    data, data_se = (np.array([gt[f"{c}_{k}"] for c in CONDS]) for k in ("mean", "se"))

    # Run the model (or load the saved result) and score it as the fitting objective does
    df_simu = common.run_or_load(outdir, lambda: run_model(params, df_study, df_test, sem_mat), args.rerun)
    model, err_stats = _simuS2_stats(df_simu, gt, resp="p_yes")
    err_flat = SIMUS2_FLAT_WEIGHT * _simuS2_flat(df_simu, gt)
    err_high = 100 * np.any(model[:, :2] > 0.98)
    err_fit = err_stats + err_flat + err_high

    # Weighted residuals (no Q for the new lures of each test), and the SEM over subjects
    w = np.array([1, 1, np.sqrt(5)])
    z = w * (model - data) / data_se
    err_rate, err_q = np.sum(z[:, :2] ** 2), np.sum(z[:-1, 2] ** 2)
    df_simu["condition"] = _simuS2_condition(df_simu["type"].to_numpy(), df_simu["correct_ans"].to_numpy())
    scored = df_simu[df_simu["list"] % 3 != 0]
    model_se = pd.DataFrame([np.ravel(_simuS2_subj_stats(g, "p_yes")) for _, g in scored.groupby("subject")]).sem().to_numpy().reshape(-1, 3)
    err_text = f"err = {err_fit:.2f}\n  rates {err_rate:.2f}\n  Q {err_q:.2f}\n  flatness {err_flat:.2f}\n  rate above .98 {err_high:.0f}"
    print(err_text)
    print(pd.DataFrame(np.hstack([model, data]), index=CONDS.values(), columns=[f"{k} {m}" for k in ("model", "data") for m in MEASURES]).round(3).to_string())

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    x = np.arange(len(CONDS))
    for j, (ax, m) in enumerate(zip(axes[0], MEASURES)):
        n = len(x) if j < 2 else len(x) - 1
        ax.errorbar(x[:n] - 0.12, data[:n, j], yerr=data_se[:n, j], fmt="s", color=common.DATA_C, mfc="white", capsize=3, label="data")
        ax.errorbar(x[:n] + 0.12, model[:n, j], yerr=model_se[:n, j], fmt="o", color=common.MODEL_C, capsize=3, label="model")
        ax.set_xticks(x[:n], list(CONDS.values())[:n], rotation=30, ha="right")
        ax.set(ylim=(0, 1), ylabel='P("yes")' if j < 2 else "Yule's Q", title=m)
        ax.legend(fontsize=9)
    zlab = [f"{c} {m}" for c in CONDS.values() for m in MEASURES][:-1]
    common.plot_residuals(axes[1, 0], zlab, z.ravel()[:-1])
    ax = axes[1, 1]
    for lab, (is_pair, c, key) in KINDS.items():
        g = scored[(scored["test_itemno2"] != -1) == is_pair]
        for o, a in ((1, 0.55), (0, 0.25)):
            ax.hist(g.loc[g["correct_ans"] == o, "csim"], bins=80, density=True, color=c, alpha=a, label=f"{lab} {'old' if o else 'new'}")
        ax.axvline(params[key], color=c, ls="--", label=f"{lab} plateau criterion")
    ax.set(xlabel="csim", ylabel="density", title="csim of the scored lists")
    ax.legend(fontsize=8)
    common.param_text(axes[1, 2], params, names, over, err_text + "\n\nerror bars: ± SEM over subjects")
    fig.suptitle(f"simuS2  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, criterion and yes rate over the two tests of a list (scored lists, no data)
    n_test = int((df_test.groupby(["session", "list", "test"]).size()).iloc[0])
    scored = scored.assign(pos=scored.groupby(["session", "list"]).cumcount() + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax_col, (lab, (is_pair, _, _)) in zip(axes.T, KINDS.items()):
        g = scored[(scored["test_itemno2"] != -1) == is_pair]
        for o, c in ((1, "C2"), (0, "C3")):
            m = g[g["correct_ans"] == o].groupby("pos")[["csim", "p_yes"]].mean()
            ax_col[0].plot(m.csim, color=c, label=f"{'old' if o else 'new'} csim")
            ax_col[1].plot(m.p_yes, color=c, label=f"model {'HR' if o else 'FAR'}")
        ax_col[0].plot(g.groupby("pos").crit.mean(), color="k", label="criterion (noise-free)")
        ax_col[0].set(ylabel="mean over lists", title=f"{lab} probes")
        ax_col[1].set(xlabel="position over Test 1 and Test 2", ylabel='P("yes")', ylim=(0, 1))
        for ax in ax_col:
            ax.axvline(n_test + 0.5, color="gray", ls=":")
            ax.legend(fontsize=9)
    fig.suptitle(f"simuS2  {common.run_title(outdir)}  diagnostics")
    fig.tight_layout()
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "err_rates": err_rate, "err_q": err_q, "err_flat": err_flat,
                               "conditions": list(CONDS), "test1_model": model[:, 0], "test1_data": data[:, 0], "test2_model": model[:, 1], "test2_data": data[:, 1], "q_model": model[:-1, 2], "q_data": data[:-1, 2]})
