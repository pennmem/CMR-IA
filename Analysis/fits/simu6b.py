"""Check a simu6b (successive cued recall in the same or the reversed direction) parameter set: run CMR-IA, compare the joint results of Test 1 and Test 2 and Yule's Q with the data, and plot csim, recall-filter and response diagnostics."""

import json
import numpy as np
import pandas as pd
import CMR_IA as cmr
import matplotlib.pyplot as plt
from CMR_IA.fitting import _pair_aligned, _simu6b_stats, _simu6b_subj_stats
import common

# Inputs (read only)
DATA_DIR = common.ANALYSIS_DIR / "simu6b_cr_sym" / "data"
CONDS = {"identical": ("inde", "C0"), "reversed": ("reve", "C1")}
MEASURES = ["both correct", "only Test 1", "only Test 2", "neither", "Yule's Q"]


# Run the model and add the test design
def run_model(params, df_study, df_test, sem_mat):
    df = cmr.run_success_multi_sess(params, df_study, df_test, sem_mat, mode="CR-CR")[0]
    df["test_pos"] = df_test["test_pos"]
    return df.merge(df_test, on=["session", "list", "test_itemno1", "test_itemno2", "test_pos"])



if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("6b")
    outdir, params, names, over = common.setup_run("6b", args, fixed={"learn_while_retrieving": True, "nitems_in_accumulator": 96})
    df_study = pd.read_parquet(DATA_DIR / "simu6b_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu6b_test.parquet")
    sem_mat = np.load(common.ANALYSIS_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy")
    gt = json.loads((DATA_DIR / "simu6b_gt.json").read_text())

    # Run the model (or load the saved result) and score it as the fitting objective does
    df_simu = common.run_or_load(outdir, lambda: run_model(params, df_study, df_test, sem_mat), args.rerun, need="s_retr")
    df_simu["correct"] = df_simu["s_resp"] == df_simu["correct_ans"]
    inde, reve, err_fit = _simu6b_stats(df_simu, gt)
    model = {"inde": inde, "reve": reve}
    rej = common.cr_rejected(df_simu)

    # Test direction of each pair (the same or reversed at Test 2), and the SEM over sessions
    o1, o2 = _pair_aligned(df_simu["pair_idx"].to_numpy(), df_simu["test"].to_numpy(), df_simu["order"].to_numpy())
    same = dict(zip(np.sort(df_simu["pair_idx"].unique()), o1 == o2))
    df_simu["cond"] = np.where(df_simu["pair_idx"].map(same), "inde", "reve")
    subj = {k: np.array([_simu6b_subj_stats(g) for _, g in df_simu[df_simu["cond"] == k].groupby("session")]) for k in model}
    assert all(np.allclose(subj[k].mean(axis=0), model[k]) for k in model)

    # Residuals against the fitting targets; the objective counts Q twice
    w = np.array([1, 1, 1, 1, np.sqrt(2)])
    z = np.concatenate([w * (model[k] - np.array(gt[k])) for k in model])
    p_test = df_simu.groupby("test").correct.mean()
    err_text = f"err = {err_fit:.4f}\nfilter rejects\n  correct words {100 * rej['correct']:.1f}%\n  errors {100 * rej['errors']:.1f}%\nP(correct) Test 1 {p_test[1]:.3f}, Test 2 {p_test[2]:.3f}"
    print(err_text)

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    x = np.arange(len(MEASURES))
    for ax, (lab, (k, c)) in zip(axes[0], CONDS.items()):
        ax.plot(x - 0.12, gt[k], "s", color=common.DATA_C, mfc="white", ms=7, label="data")
        ax.errorbar(x + 0.12, model[k], yerr=subj[k].std(axis=0, ddof=1) / np.sqrt(len(subj[k])), fmt="o", color=c, capsize=3, ms=7, label="model")
        ax.axvline(3.5, color="gray", ls=":")
        ax.set_xticks(x, MEASURES, rotation=20, ha="right")
        ax.set(ylim=(-0.03, 1.03), ylabel="share of the pairs, or Q", title=f"{lab} direction at Test 2")
        ax.legend(fontsize=9)
    common.plot_residuals(axes[1, 0], [f"{lab} {m}" for lab in CONDS for m in MEASURES], z, sd=False)
    common.param_text(axes[1, 1], params, names, over, err_text + "\n\nmodel: ± SEM over sessions")
    fig.suptitle(f"simu6b  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, filter and responses
    fig = common.cr_diagnostics(df_simu, df_simu, "test_pos", "test position", params["c_thresh_rec"], f"simu6b  {common.run_title(outdir)}  diagnostics", split=df_test["test_pos"].max() / 2 + 0.5)
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "rejected_correct": rej["correct"], "rejected_errors": rej["errors"],
                               "measures": MEASURES, "inde_model": inde, "inde_data": gt["inde"], "reve_model": reve, "reve_data": gt["reve"]})
