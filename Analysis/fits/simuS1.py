"""Check a simuS1 (recognition, then cued recall of the same pairs) parameter set: run CMR-IA for the three groups, compare P(recall), HR, FAR and Yule's Q with the data, and plot the csim, criterion and yes rates of recognition and the recall-filter diagnostics."""

import json
import numpy as np
import pandas as pd
import CMR_IA as cmr
import matplotlib.pyplot as plt
from CMR_IA.fitting import FLAT_WEIGHT, _simuS1_flat, _simuS1_stats, _simuS1_subj_stats, _test_pos, simuS1_group_params
import common

# Inputs (read only), groups and measures in the order of the targets
DATA_DIR = common.ANALYSIS_DIR / "simuS1_recog_cr" / "data"
GROUPS = {1: ("item recognition", "c_thresh_itm"), 2: ("pair recognition, new pairs", "c_thresh_assoc"), 3: ("pair recognition, rearranged pairs", "c_thresh_assoc")}
MEASURES = ["P(recall)", "HR", "FAR", "Yule's Q"]


# Run the model for each group and add the test design
def run_model(params, df_study, df_test, sem_mat):
    out = []
    for g in GROUPS:
        study, test = df_study[df_study["group"] == g], df_test[df_test["group"] == g]
        df = cmr.run_success_multi_sess(simuS1_group_params(params, g), study, test, sem_mat, mode="Recog-CR", design=f"S1G{g}")[0]
        df["test"] = test["test"]
        out.append(df.merge(test, on=["session", "list", "test", "test_itemno1", "test_itemno2"]))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("S1")
    outdir, params, names, over = common.setup_run("S1", args, fixed={"nitems_in_accumulator": 192, "rec_time_limit": 10000}, optional=("c_thresh_assoc_g3",))  # older fits have one pair threshold
    df_study = pd.read_parquet(DATA_DIR / "simuS1_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simuS1_test.parquet")
    sem_mat = np.load(common.ANALYSIS_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy")
    gt = json.loads((DATA_DIR / "simuS1_gt.json").read_text())
    data, data_se = (np.array([gt[f"g{g}_{k}"] for g in GROUPS]) for k in ("mean", "se"))

    # Run the model (or load the saved result) and score it as the fitting objective does
    df_simu = common.run_or_load(outdir, lambda: run_model(params, df_study, df_test, sem_mat), args.rerun)
    dfs = [df_simu[df_simu["group"] == g] for g in GROUPS]
    model, err_stats = _simuS1_stats(dfs, gt, resp="p_yes")
    err_flat = FLAT_WEIGHT * _simuS1_flat(dfs, gt)
    err_far = 1.0 * (model[1, 2] < 0.01)
    err_fit = err_stats + err_flat + err_far

    # Weighted residuals, SEM over subjects, and the share of the recalled words that the filter rejects
    z = (model - data) / data_se
    err_parts = np.sum(z ** 2, axis=0)
    model_se = np.array([pd.DataFrame([_simuS1_subj_stats(s, "p_yes") for _, s in d.groupby("subject")]).sem() for d in dfs])
    recall = df_simu[df_simu["test"] == 2].copy()
    recall["test_pos"] = recall.groupby(["group", "session", "list"]).cumcount() + 1
    rej = common.cr_rejected(recall)
    err_text = f"err = {err_fit:.2f}\n" + "\n".join(f"  {m} {e:.2f}" for m, e in zip(MEASURES, err_parts)) + f"\n  flatness {err_flat:.2f}\n  FAR below .01 {err_far:.0f}\nfilter rejects\n  correct words {100 * rej['correct']:.1f}%\n  errors {100 * rej['errors']:.1f}%"
    print(err_text)

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    x = np.arange(len(MEASURES))
    for i, (ax, (g, (lab, _))) in enumerate(zip(axes[0], GROUPS.items())):
        ax.errorbar(x - 0.12, data[i], yerr=data_se[i], fmt="s", color=common.DATA_C, mfc="white", capsize=3, label="data")
        ax.errorbar(x + 0.12, model[i], yerr=model_se[i], fmt="o", color=common.MODEL_C, capsize=3, label="model")
        ax.set_xticks(x, MEASURES)
        ax.set(ylim=(min(0, model[i].min()) - 0.03, 1.03), ylabel="rate, or Q", title=f"group {g}: {lab}")
        ax.legend(fontsize=9)
    common.plot_residuals(axes[1, 0], [f"G{g} {m}" for g in GROUPS for m in MEASURES], z.ravel())
    common.param_text(axes[1, 1], params, names, over, err_text + "\n\nerror bars: ± SE over subjects")
    axes[1, 2].axis("off")
    fig.suptitle(f"simuS1  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, criterion and yes rates over the recognition test (no data)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax_col, d, (g, (lab, key)) in zip(axes.T, dfs, GROUPS.items()):
        d = d[d["test"] == 1]
        d = d.assign(pos=_test_pos(d))
        for o, c in ((1, "C2"), (0, "C3")):
            m = d[d["correct_ans"] == o].groupby("pos")[["csim", "p_yes"]].mean()
            ax_col[0].plot(m.csim, color=c, label="old csim" if o else "new csim")
            ax_col[1].plot(m.p_yes, color=c, label="model HR" if o else "model FAR")
        ax_col[0].axhline(simuS1_group_params(params, g)[key], color="k", label="criterion (noise-free)")
        ax_col[0].set(ylabel="mean over lists", title=f"group {g}: {lab}")
        ax_col[1].set(xlabel="test position", ylabel='P("yes")', ylim=(0, 1))
        for ax in ax_col:
            ax.legend(fontsize=9)
    fig.suptitle(f"simuS1  {common.run_title(outdir)}  recognition diagnostics")
    fig.tight_layout()
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Figure: csim, filter and responses of cued recall
    fig = common.cr_diagnostics(recall, recall, "test_pos", "test position", params["c_thresh_rec"], f"simuS1  {common.run_title(outdir)}  cued-recall diagnostics (all groups)")
    common.save_fig(fig, outdir, "diagnostics_recall", args.pdf)

    # Stats
    common.save_stats(outdir, {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, **{f"err_{k}": e for k, e in zip(("recall", "hr", "far", "q"), err_parts)}, "err_flat": err_flat,
                               "rejected_correct": rej["correct"], "rejected_errors": rej["errors"], "measures": MEASURES, **{f"g{g}_{k}": v[i] for i, g in enumerate(GROUPS) for k, v in (("model", model), ("data", data))}})
