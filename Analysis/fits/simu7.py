"""Check a simu7 (cued recall with intrusions, Davis design) parameter set: run CMR-IA, compare correct responses, intrusions from earlier lists (PLI) and from the same list (ILI) with the data, overall, by lag and by quarter of the test, and plot csim, recall-filter and response diagnostics."""

import json
import numpy as np
import pandas as pd
import CMR_IA as cmr
import matplotlib.pyplot as plt
from CMR_IA.fitting import _cr_quarters, _simu7_stats, _test_pos
import common

# Inputs (read only) and the lags of the intrusions
DATA_DIR = common.ANALYSIS_DIR / "simu7_cr_pliili" / "data"
PLI_LAGS, ILI_LAGS = np.arange(1, 6), np.r_[-5:0, 1:6]
QUARTERS = np.arange(1, 5)


if __name__ == "__main__":

    # Arguments, parameters and inputs
    args = common.parse_args("7")
    outdir, params, names, over = common.setup_run("7", args, fixed={"nitems_in_accumulator": 96})
    df_study = pd.read_parquet(DATA_DIR / "simu7_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu7_test.parquet")
    sem_mat = np.load(common.ANALYSIS_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy")
    gt = json.loads((DATA_DIR / "simu7_gt.json").read_text())
    gt_q = json.loads((common.FITS_DIR / "cr_position_gt.json").read_text())["7"]

    # Run the model (or load the saved result) and score it as the fitting objective does
    keys = ["session", "list", "test_itemno"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_norm_cr_multi_sess(params, df_study, df_test, sem_mat)[0].merge(df_test, on=keys), args.rerun, need="s_retr")
    df_simu["test_pos"] = _test_pos(df_simu)
    *rates, lag_PLI, lag_ILI, err_old = _simu7_stats(df_simu, df_study, gt)
    scored = df_simu[df_simu["list"] > 0]
    correct_q, intr_q, err_q = _cr_quarters(scored, gt_q, "sd")
    err_fit = err_old + err_q
    rej = common.cr_rejected(scored)

    # Weighted residuals against the fitting targets (the "se" of simu7_gt.json are SDs over subjects)
    parts = [("rate", rates, [gt[f"p_{k}_mean"] for k in ("correct", "PLI", "ILI")], [gt[f"p_{k}_se"] for k in ("correct", "PLI", "ILI")], ["correct", "PLI", "ILI"], 1),
             ("PLI lag", lag_PLI, gt["lag_PLI_mean"], gt["lag_PLI_se"], PLI_LAGS, 5), ("ILI lag", lag_ILI, gt["lag_ILI_mean"], gt["lag_ILI_se"], ILI_LAGS, 10),
             ("correct Q", correct_q, gt_q["correct"]["mean"], gt_q["correct"]["sd"], QUARTERS, 4), ("intrusion Q", intr_q, gt_q["intrusion"]["mean"], gt_q["intrusion"]["sd"], QUARTERS, 4)]
    z = np.concatenate([(np.array(m) - np.array(d)) / np.array(s) / np.sqrt(n) for _, m, d, s, _, n in parts])
    assert np.isclose(np.sum(z ** 2), err_fit)
    err_text = f"err = {err_fit:.4f}\n  rates and lags {err_old:.4f}\n  quarters of the test {err_q:.4f}\nfilter rejects\n  correct words {100 * rej['correct']:.1f}%\n  errors {100 * rej['errors']:.1f}%"
    print(err_text)

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for ax, (name, m, d, s, x, _), xlabel, ylabel, title in zip(axes.flat, parts[:3], ("", "lists back", "position lag"), ("share of the trials", "share of the PLIs", "P(ILI), given a possible lag"), ("response types", "PLI by list lag", "ILI by position lag")):
        pos = np.arange(len(m))
        ax.errorbar(pos - 0.1, d, yerr=s, fmt="s", color=common.DATA_C, mfc="white", capsize=3, label="data")
        ax.plot(pos + 0.1, m, "o", color=common.MODEL_C, ms=7, label="model")
        ax.set_xticks(pos, x)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.legend(fontsize=9)
    ax = axes[1, 0]
    for (name, m, d, s, x, _), c, lab in zip(parts[3:], ("C2", "C3"), ("correct", "intrusion")):
        common.plot_model_data(ax, x, m, None, d, s, c, lab)
    ax.set(xlabel="quarter of the test", ylabel="share of the trials", xticks=QUARTERS, ylim=(-0.03, 1.03), title="responses by quarter of the test")
    ax.legend(fontsize=9)
    common.plot_residuals(axes[1, 1], [f"{p[0]} {x}" for p in parts for x in p[4]], z)
    common.param_text(axes[1, 2], params, names, over, err_text + "\n\ndata: ± SD over subjects")
    fig.suptitle(f"simu7  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, filter and responses
    fig = common.cr_diagnostics(scored, df_simu, "test_pos", "test position", params["c_thresh_rec"], f"simu7  {common.run_title(outdir)}  diagnostics")
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "err_rates_lags": err_old, "err_quarters": err_q, "rejected_correct": rej["correct"], "rejected_errors": rej["errors"],
                               **{f"{p[0].replace(' ', '_')}_{k}": np.array(v) for p in parts for k, v in (("model", p[1]), ("data", p[2]))}})
