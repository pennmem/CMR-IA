"""Check a simu5 (cued recall by study-test lag, Murdock design) parameter set: run CMR-IA, compare P(correct) by lag with the data, and plot csim, recall-filter and response diagnostics."""

import json
import numpy as np
import pandas as pd
import CMR_IA as cmr
import matplotlib.pyplot as plt
from CMR_IA.fitting import _simu5_stats
import common

# Inputs (read only)
DATA_DIR = common.ANALYSIS_DIR / "simu5_cr_rec" / "data"


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("5")
    outdir, params, names, over = common.setup_run("5", args, fixed={"nitems_in_accumulator": 48})
    df_study = pd.read_parquet(DATA_DIR / "simu5_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu5_test.parquet")
    sem_mat = np.load(common.ANALYSIS_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy")
    gt = json.loads((DATA_DIR / "simu5_gt.json").read_text())

    # Run the model (or load the saved result) and score it as the fitting objective does
    keys = ["session", "list", "test_itemno"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_norm_cr_multi_sess(params, df_study, df_test, sem_mat)[0].merge(df_test, on=keys), args.rerun, need="s_retr")
    df_simu["correct"] = df_simu["s_resp"] == df_simu["correct_ans"]
    hr, err_fit = _simu5_stats(df_simu, gt)
    rej = common.cr_rejected(df_simu)

    # Weighted residuals against the fitting targets, and the SEM over sessions
    lags = np.unique(df_simu["lag"])
    data, data_sd = np.array(gt["hr"]), np.array(gt["hr_std"])
    z = (hr - data) / data_sd
    sem = common.mean_sem(df_simu.groupby(["session", "lag"]).correct.mean().reset_index(), "lag", "correct")["sem"]
    err_text = f"err = {err_fit:.4f}\nfilter rejects\n  correct words {100 * rej['correct']:.1f}%\n  errors {100 * rej['errors']:.1f}%"
    print(err_text)

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    common.plot_model_data(axes[0], lags, hr, sem, data, data_sd)
    axes[0].set(xlabel="study-test lag (pairs)", ylabel="P(correct)", ylim=(0, 1.05), title="correct recall by lag")
    axes[0].legend(fontsize=9)
    common.plot_residuals(axes[1], [f"lag {k}" for k in lags], z)
    common.param_text(axes[2], params, names, over, err_text + "\n\nmodel: ± SEM over sessions\ndata: ± SD of the targets")
    fig.suptitle(f"simu5  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, filter and responses
    fig = common.cr_diagnostics(df_simu, df_simu, "lag", "study-test lag", params["c_thresh_rec"], f"simu5  {common.run_title(outdir)}  diagnostics")
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "rejected_correct": rej["correct"], "rejected_errors": rej["errors"],
                               "lag": lags, "p_correct_model": hr, "p_correct_data": data})
