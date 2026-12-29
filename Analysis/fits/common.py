"""Shared helpers for the fit-check scripts: arguments, parameter loading, cached model runs and plotting."""

import argparse
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import CMR_IA as cmr
from CMR_IA.fitting import fixed_params, make_boundary
from CMR_IA.utils import source_hash

# Folders
FITS_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = FITS_DIR.parent
REPO_DIR = ANALYSIS_DIR.parent
FITTING_DIR = REPO_DIR / "Modeling" / "fitting"
MODEL_C, DATA_C = "C0", "black"


# Command-line arguments shared by all simulations
def parse_args(simu):
    p = argparse.ArgumentParser(description=f"Run CMR-IA for simu{simu} at one parameter set and plot model against data.")
    p.add_argument("run", help=f"run name; parameters are read from fits/simu{simu}/<run>/params.json (written by export_params.py)")
    p.add_argument("--params", help="JSON of parameters to use instead; it is copied into the run folder")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters, e.g. thresh_rate=0; output goes to <run>/set_KEY=VALUE")
    p.add_argument("--rerun", action="store_true", help="run the model again even if result.parquet exists")
    p.add_argument("--pdf", action="store_true", help="also save each figure as PDF")
    return p.parse_args()


# Run folder, parameters and the overrides of one call. A run can fit other parameters than make_boundary does now (older
# rules with a start value or an update rate): the fitted names come from params.json, and only keys in optional may be
# missing from it. Runs without settings.json are older ones: with a start value they use the start -> plateau rule, and
# without one the settings in legacy
def setup_run(simu, args, fixed=None, optional=(), legacy=None):
    base = FITS_DIR / f"simu{simu}" / args.run
    params_path, settings = base / "params.json", base / "settings.json"  # fixed settings of the run, written by export_params.py
    if args.params:
        base.mkdir(parents=True, exist_ok=True)
        if params_path.exists() and json.loads(params_path.read_text()) != json.loads(Path(args.params).read_text()):
            sys.exit(f"{params_path} exists with other values; pick another run name.")
        if not params_path.exists() and not settings.exists():
            settings.write_text(json.dumps(fixed_params(simu), indent=2) + "\n")
        shutil.copyfile(args.params, params_path)
    if not params_path.exists():
        sys.exit(f"No {params_path}. Export a fit with Modeling/fitting/export_params.py <run>, or pass --params.")
    over = {k: float(v) for k, v in (s.split("=", 1) for s in args.set)}

    # Fitted names of this run, in the order of make_boundary
    fitted = json.loads(params_path.read_text())
    _, _, names = make_boundary(simu)
    missing, unknown = [k for k in names if k not in fitted and k not in optional], [k for k in fitted if k not in cmr.make_params()]
    if missing or unknown:
        sys.exit(f"{params_path}: missing parameters {missing}, unknown parameters {unknown}")
    names = [n for n in names if n in fitted] + [k for k in fitted if k not in names]

    # Fixed settings: those of the simulation now, then those of the run
    if settings.exists():
        run_fixed = json.loads(settings.read_text())
    else:
        run_fixed = {} if any(k.startswith("c_start") for k in fitted) else dict(legacy or {})
    now_fixed = {k: v for k, v in fixed_params(simu).items() if k not in fitted}
    params = cmr.load_params(params_path=str(params_path), fixed_params={**now_fixed, "use_flexible_thresh": True, **run_fixed, **(fixed or {}), **over})
    if source_hash() != source_hash(REPO_DIR / "Modeling" / "CMR_IA" / "CMR_IA"):
        print("WARNING: installed CMR_IA differs from the repo; reinstall it or the results come from other code.")
    outdir = base / ("set_" + "__".join(f"{k}={v:g}" for k, v in over.items())) if over else base
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    return outdir, params, names, over


# Figure title of a run: its name, and the --set subfolder if there is one
def run_title(outdir):
    return "/".join(outdir.relative_to(FITS_DIR).parts[1:])


# Load result.parquet, or run the model and save it; need is a column that older model versions did not write
def run_or_load(outdir, runner, rerun=False, need="p_yes"):
    path = outdir / "result.parquet"
    if path.exists() and not rerun:
        df = pd.read_parquet(path)
        if need in df.columns:
            print(f"Loading {path}")
            return df
        print(f"{path} has no {need} column (older model version); running again")
    df = runner()
    df.to_parquet(path)
    return df


# Figure style
def setup_style():
    cmr.analysis.setup_notebook()
    plt.rcParams.update({"font.size": 12, "axes.spines.right": False, "axes.spines.top": False,
                         "xtick.direction": "in", "ytick.direction": "in", "savefig.dpi": 150})


# Mean and SEM over sessions of a per-session table, grouped by the given columns
def mean_sem(df, by, col):
    g = df.groupby(by)[col]
    return pd.DataFrame({"mean": g.mean(), "sem": g.sem()}).reset_index()


# Model line with SEM band and data points with error bars on one axis
def plot_model_data(ax, x, model, model_sem, data, data_err, color=MODEL_C, label=""):
    ax.plot(x, model, "-o", color=color, lw=2, ms=6, label=f"model {label}".strip())
    if model_sem is not None:
        ax.fill_between(x, np.asarray(model) - model_sem, np.asarray(model) + model_sem, color=color, alpha=0.2, lw=0)
    if data is not None:
        ax.errorbar(x, data, yerr=data_err, fmt="--s", color=color, mfc="white", ms=6, lw=1.2, capsize=3, label=f"data {label}".strip())


# Signed weighted residuals sqrt(w) * (model - data) / sd; their squares sum to the fitting error. sd False: the objective has no SD
def plot_residuals(ax, labels, z, sd=True):
    z = np.asarray(z)
    ax.bar(np.arange(len(z)), z, color=np.where(z > 0, "C3", "C0"))
    ax.axhline(0, color="gray", lw=0.8)
    for v in (-1, 1) if sd else ():
        ax.axhline(v, color="gray", lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(z)), labels, rotation=90, fontsize=8)
    ax.set_ylabel("weighted residual (SD)" if sd else "weighted residual (model - data)")
    ax.set_title(f"residuals, err = sum z² = {np.sum(z ** 2):.4f}")


# Response types of cued recall as 0/1 columns: correct, intrusion, rejected by the filter and nothing retrieved
CR_TYPES = {"correct": "C2", "intrusion": "C3", "rejected by the filter": "C1", "nothing retrieved": "0.6"}


def cr_types(df):
    resp, ans = df["s_resp"], df["correct_ans"]
    return df.assign(**dict(zip(CR_TYPES, ((resp == ans) * 1.0, ((resp > 0) & (resp != ans)) * 1.0, (resp == -2) * 1.0, (resp == -1) * 1.0))))


# Share of the retrieved words that the recall filter rejects: correct words and errors
def cr_rejected(df):
    retr = df[df["s_retr"] != -1]
    ok = retr["s_retr"] == retr["correct_ans"]
    return {"correct": float((retr["s_resp"] == -2)[ok].mean()), "errors": float((retr["s_resp"] == -2)[~ok].mean())}


# Cued-recall diagnostics: csim of the retrieved words, filter and response types over x (lag or test position) and over the lists.
# df has the scored trials, df_all has every list; split draws a line between two tests
def cr_diagnostics(df, df_all, x, xlabel, thresh, title, split=None):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    cols = [(df, x, xlabel), (df_all, "list", "list in the session")]
    for col, (d, key, lab) in zip((0, 2), cols):
        d = cr_types(d)
        retr = d[d["s_retr"] != -1]
        ok = retr["s_retr"] == retr["correct_ans"]
        for name, sel, c in (("correct words", ok, "C2"), ("errors", ~ok, "C3")):
            g = retr[sel].groupby(key).csim
            m, sd = g.mean(), g.std().fillna(0)
            axes[0, col].plot(m, "-o", ms=4, color=c, label=name)
            axes[0, col].fill_between(m.index, m - sd, m + sd, color=c, alpha=0.2, lw=0)
        axes[0, col].axhline(thresh, color="k", ls="--", label="filter threshold")
        axes[0, col].set(xlabel=lab, ylabel="csim of the retrieved word", ylim=(0, 1.3), yticks=np.arange(0, 1.1, 0.2), title=f"csim by {'list' if key == 'list' else xlabel} (± SD)")
        for name, c in CR_TYPES.items():
            axes[1, col].plot(d.groupby(key)[name].mean(), "-o", ms=4, color=c, label=name)
        axes[1, col].set(xlabel=lab, ylabel="share of the trials", ylim=(-0.02, 1.02), title=f"responses by {'list' if key == 'list' else xlabel} (model)")

    # Distribution of csim, and share of the retrieved words that the filter rejects
    retr = df[df["s_retr"] != -1]
    ok = retr["s_retr"] == retr["correct_ans"]
    for name, sel, c in (("correct words", ok, "C2"), ("errors", ~ok, "C3")):
        axes[0, 1].hist(retr.loc[sel, "csim"], bins=np.linspace(0, 1, 81), color=c, alpha=0.5, label=f"{name} (n = {sel.sum()})")
        rej = (retr["s_resp"] == -2)[sel].groupby(retr.loc[sel, x]).mean()
        axes[1, 1].plot(rej, "-o", ms=4, color=c, label=name)
    axes[0, 1].axvline(thresh, color="k", ls="--", label="filter threshold")
    axes[0, 1].set(xlabel="csim of the retrieved word", ylabel="number of words", title="csim of correct words and errors")
    axes[1, 1].set(xlabel=xlabel, ylabel="share rejected", ylim=(-0.02, 1.02), title="share of the retrieved words that the filter rejects")
    for ax in axes.flat:
        ax.legend(fontsize=9)
    if split is not None:
        for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
            ax.axvline(split, color="gray", ls=":")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# Parameter text block for a figure panel
def param_text(ax, params, names, over, extra=""):
    lines = [f"{n} = {params[n]:.4g}" + ("  (set)" if n in over else "") for n in names]
    lines += [f"{k} = {v:g}  (set)" for k, v in over.items() if k not in names]
    ax.axis("off")
    ax.text(0, 1, "\n".join(lines) + ("\n\n" + extra if extra else ""), va="top", family="monospace", fontsize=10)


# Save a figure as PNG (and PDF if asked)
def save_fig(fig, outdir, name, pdf=False):
    fig.savefig(outdir / "figures" / f"{name}.png", bbox_inches="tight")
    if pdf:
        fig.savefig(outdir / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {outdir / 'figures' / name}.png")


# Write stats.json (numpy values converted to lists)
def save_stats(outdir, stats):
    conv = lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v) if isinstance(v, np.floating) else v
    (outdir / "stats.json").write_text(json.dumps({k: conv(v) for k, v in stats.items()}, indent=2) + "\n")
    print(f"Saved {outdir / 'stats.json'}")
