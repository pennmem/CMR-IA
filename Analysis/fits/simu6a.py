"""Check a simu6a (forward and backward cued recall by study-test lag, Kahana design) parameter set: run CMR-IA, compare P(correct) by lag and direction with the data, and plot csim, recall-filter and response diagnostics."""

import json
import numpy as np
import pandas as pd
import CMR_IA as cmr
import matplotlib.pyplot as plt
from CMR_IA.fitting import _simu6a_stats
import common

# Inputs (read only)
DATA_DIR = common.ANALYSIS_DIR / "simu6a_cr_recsym" / "data"
ORDERS = {"forward": (1, "fw", "C0"), "backward": (2, "bw", "C1")}


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("6a")
    outdir, params, names, over = common.setup_run("6a", args, fixed={"nitems_in_accumulator": 48})
    df_study = pd.read_parquet(DATA_DIR / "simu6a_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu6a_test.parquet")
    sem_mat = np.load(common.ANALYSIS_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy")
    gt = json.loads((DATA_DIR / "simu6a_gt.json").read_text())

    # Run the model (or load the saved result) and score it as the fitting objective does
    keys = ["session", "list", "test_itemno"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_norm_cr_multi_sess(params, df_study, df_test, sem_mat)[0].merge(df_test, on=keys), args.rerun, need="s_retr")
    df_simu["correct"] = df_simu["s_resp"] == df_simu["correct_ans"]
    fw, bw, err_fit = _simu6a_stats(df_simu, gt)
    model = {"fw": fw, "bw": bw}

    # Scored lists, residuals against the fitting targets (all weights are 1), and the SEM over sessions
    scored = df_simu[df_simu["list"] > 1]
    rej = common.cr_rejected(scored)
    lags = np.unique(scored["lag"])
    z = np.concatenate([model[k] - np.array(gt[k]) for k in ("fw", "bw")])
    sem = common.mean_sem(scored.groupby(["session", "order", "lag"]).correct.mean().reset_index(), ["order", "lag"], "correct")
    err_text = f"err = {err_fit:.4f}\nfilter rejects\n  correct words {100 * rej['correct']:.1f}%\n  errors {100 * rej['errors']:.1f}%"
    print(err_text)

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (lab, (o, k, c)) in zip(axes[0], ORDERS.items()):
        common.plot_model_data(ax, lags, model[k], sem.loc[sem["order"] == o, "sem"].to_numpy(), gt[k], None, c)
        ax.set(xlabel="study-test lag (pairs)", ylabel="P(correct)", ylim=(0, 1.05), title=f"{lab} recall by lag")
        ax.legend(fontsize=9)
    common.plot_residuals(axes[1, 0], [f"{k} lag {i}" for k in ("fw", "bw") for i in lags], z, sd=False)
    common.param_text(axes[1, 1], params, names, over, err_text + "\n\nmodel: ± SEM over sessions")
    fig.suptitle(f"simu6a  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, filter and responses
    fig = common.cr_diagnostics(scored, df_simu, "lag", "study-test lag", params["c_thresh_rec"], f"simu6a  {common.run_title(outdir)}  diagnostics")
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "rejected_correct": rej["correct"], "rejected_errors": rej["errors"],
                               "lag": lags, "fw_model": fw, "fw_data": gt["fw"], "bw_model": bw, "bw_data": gt["bw"]})
