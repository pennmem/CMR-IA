"""Check a simu8 (cued recall of names from similar faces, Pantelis Experiment 1) parameter set: run CMR-IA, compare P(correct) by the number of similar faces, intrusions by face distance, and responses by quarter of the test with the data, and plot csim, recall-filter and response diagnostics."""

import json
import numpy as np
import pandas as pd
import CMR_IA as cmr
import matplotlib.pyplot as plt
from CMR_IA.fitting import _cr_quarters, _simu8_g1_stats, _test_pos
import common

# Inputs (read only), distance below which two faces are neighbours, and labels
DATA_DIR = common.ANALYSIS_DIR / "simu8_cr_sim" / "data"
NEAR = 3.0
NEIGHBOURS, DISTANCES = ["1", "2", "3", "4", "5", "6-7"], ["1", "1.5", "2", "2.5", "3", "3.5", ">3.5"]
QUARTERS = np.arange(1, 5)


if __name__ == "__main__":

    # Arguments, parameters and inputs; the faces (items 1-16) cannot be recalled
    args = common.parse_args("8")
    outdir, params, names, over = common.setup_run("8", args, fixed={"nitems_in_accumulator": 16, "ban_recall": np.arange(1, 17)})
    df_study = pd.read_parquet(DATA_DIR / "simu8_study.parquet")
    df_test = pd.read_parquet(DATA_DIR / "simu8_test.parquet")
    sem_mat, distance = np.load(DATA_DIR / "simu8_smat.npy"), np.load(DATA_DIR / "simu8_distance.npy")
    gt = json.loads((DATA_DIR / "simu8_gt.json").read_text())
    gt_q = json.loads((common.FITS_DIR / "cr_position_gt.json").read_text())["8"]

    # Run the model (or load the saved result) and score it as the fitting objective does
    keys = ["session", "list", "test_itemno"]
    df_simu = common.run_or_load(outdir, lambda: cmr.run_norm_cr_multi_sess(params, df_study, df_test, sem_mat)[0].merge(df_test, on=keys), args.rerun, need="s_retr")
    df_simu["test_pos"] = _test_pos(df_simu)
    neighbour, ili, p_correct, err_neighbour, err_ili = _simu8_g1_stats(df_simu, df_study, distance, NEAR, gt)
    correct_q, intr_q, err_q = _cr_quarters(df_simu, gt_q, "se")
    err_fit = err_neighbour + err_ili + err_q
    rej = common.cr_rejected(df_simu)

    # Weighted residuals against the fitting targets
    parts = [("neighbours", neighbour, gt["exp1_neighbor_mean"], gt["exp1_neighbor_se"], NEIGHBOURS, 6), ("distance", ili, gt["exp1_ILI_mean"], gt["exp1_ILI_se"], DISTANCES, 7),
             ("correct Q", correct_q, gt_q["correct"]["mean"], gt_q["correct"]["se"], QUARTERS, 4), ("intrusion Q", intr_q, gt_q["intrusion"]["mean"], gt_q["intrusion"]["se"], QUARTERS, 4)]
    z = np.concatenate([(np.array(m) - np.array(d)) / np.array(s) / np.sqrt(n) for _, m, d, s, _, n in parts])
    assert np.isclose(np.sum(z ** 2), err_fit)
    err_text = f"err = {err_fit:.3f}\n  similar faces {err_neighbour:.3f}\n  intrusion distance {err_ili:.3f}\n  quarters of the test {err_q:.3f}\nfilter rejects\n  correct words {100 * rej['correct']:.1f}%\n  errors {100 * rej['errors']:.1f}%\nP(correct) {p_correct:.3f}"
    print(err_text)

    # Figure: model against data
    common.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for ax, (_, m, d, s, x, _), xlabel, ylabel, title in zip(axes.flat, parts[:2], ("similar faces in the list", "distance from the correct face"), ("P(correct)", "P(intrusion), given a possible face"), ("P(correct) by number of similar faces", "intrusions by face distance")):
        pos = np.arange(len(x))
        common.plot_model_data(ax, pos, m, None, d, s)
        ax.set_xticks(pos, x)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=9)
    ax = axes[0, 2]
    for (_, m, d, s, x, _), c, lab in zip(parts[2:], ("C2", "C3"), ("correct", "intrusion")):
        common.plot_model_data(ax, x, m, None, d, s, c, lab)
    ax.set(xlabel="quarter of the test", ylabel="share of the trials", xticks=QUARTERS, ylim=(-0.03, 1.03), title="responses by quarter of the test")
    ax.legend(fontsize=9)
    common.plot_residuals(axes[1, 0], [f"{p[0]} {x}" for p in parts for x in p[4]], z)
    common.param_text(axes[1, 1], params, names, over, err_text + "\n\ndata: ± SE over subjects")
    axes[1, 2].axis("off")
    fig.suptitle(f"simu8  {common.run_title(outdir)}")
    fig.tight_layout()
    common.save_fig(fig, outdir, "fit", args.pdf)

    # Figure: csim, filter and responses
    fig = common.cr_diagnostics(df_simu, df_simu, "test_pos", "test position", params["c_thresh_rec"], f"simu8  {common.run_title(outdir)}  diagnostics")
    common.save_fig(fig, outdir, "diagnostics", args.pdf)

    # Stats
    common.save_stats(outdir, {"params": {k: params[k] for k in names}, "overrides": over, "err_fit": err_fit, "err_neighbours": err_neighbour, "err_distance": err_ili, "err_quarters": err_q, "p_correct": p_correct,
                               "rejected_correct": rej["correct"], "rejected_errors": rej["errors"], **{f"{p[0].replace(' ', '_')}_{k}": np.array(v) for p in parts for k, v in (("model", p[1]), ("data", p[2]))}})
