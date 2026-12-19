# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: cmr
#     language: python
#     name: python3
# ---

# %%
import pickle
import glob
import json
import os
import tarfile
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from CMR_IA.fitting import make_boundary

# %%
print("Live runs:", sorted(os.listdir("runs")) if os.path.isdir("runs") else [])
print("Past fits:", sorted(os.listdir("past_fits")))

# %%
# Choose which fit to inspect: a run name under runs/ (live) or past_fits/ (archived)
FIT_SOURCE = "S2_260827_200-200"  # "6a_260816_100-50"
PARAM_IDX = 7    # which fitted parameter to track

# %%
# Resolve the run folder, the simulation id and the parameter name for the chosen fit
RUN_DIR = next(f"{b}/{FIT_SOURCE}/" for b in ("runs", "past_fits") if os.path.isdir(f"{b}/{FIT_SOURCE}"))
OUTDIR = f"{RUN_DIR}outfiles/"
if os.path.exists(f"{RUN_DIR}config.json"):
    with open(f"{RUN_DIR}config.json") as f:
        SIMU_NAME = json.load(f)["simu"]
else:
    SIMU_NAME = FIT_SOURCE.split("_")[0]  # infer simu id from folder name

try:
    _, _, what_to_fit = make_boundary(SIMU_NAME)
    PARAM_NAME = what_to_fit[PARAM_IDX]
except Exception:
    PARAM_NAME = f"param[{PARAM_IDX}]"

print("Reading from:", OUTDIR)
print("Simulation:", SIMU_NAME)
print("Tracking parameter:", PARAM_NAME)

# %%
err_list = glob.glob(f"{OUTDIR}err_iter*")
all_iters = [int(os.path.basename(err).replace("err_iter", "")) for err in err_list]
max_iter = max(all_iters)
max_iter


# %%
# Yield (iter, particle, stats) from the packed data_pkl.tar.gz, or from loose pkl files of a live run
def iter_particle_stats(outdir):
    tar_path = f"{outdir}data_pkl.tar.gz"
    if os.path.exists(tar_path):
        with tarfile.open(tar_path) as tar:
            for m in tar:
                if m.isfile():
                    it, p = map(int, os.path.basename(m.name).replace(".pkl", "").split("data"))
                    yield it, p, pickle.load(tar.extractfile(m))
    else:
        for path in glob.glob(f"{outdir}*data*.pkl"):
            it, p = map(int, os.path.basename(path).replace(".pkl", "").split("data"))
            with open(path, "rb") as inp:
                yield it, p, pickle.load(inp)


# %%
rows = []
for it, p, data in iter_particle_stats(OUTDIR):
    if it > max_iter:
        continue
    try:
        err = data["err"]
        b = data["params"][PARAM_IDX]
    except Exception:
        err = np.nan
        b = np.nan
    rows.append({"iter": it, "particle": p, "err": err, "para": b})
pso_df = pd.DataFrame(rows).sort_values(["iter", "particle"], ignore_index=True)
pso_df

# %%
pso_df["iter"] = pd.to_numeric(pso_df["iter"])
pso_df.groupby("iter").err.min()

# %%
fig, ax = plt.subplots()
ax.spines[["right", "top"]].set_visible(False)
ax.tick_params(axis="y", direction="in")
ax.tick_params(axis="x", direction="in")

sns.scatterplot(data=pso_df, x="iter", y="err", hue="particle", s=5)
plt.plot(pso_df.groupby("iter").err.min(), lw=2, color="r")
plt.ylabel("err")
plt.xlabel("iteration")
plt.ylim([0, 1000])
# ax.legend().set_visible(False)
plt.title(f"PSO Fitting Outputs ({FIT_SOURCE})")
plt.show()

# %%
fig, ax = plt.subplots()
ax.spines[["right", "top"]].set_visible(False)
ax.tick_params(axis="y", direction="in")
ax.tick_params(axis="x", direction="in")

sns.scatterplot(data=pso_df, x="iter", y="para", hue="particle", s=5)
plt.ylabel(PARAM_NAME)
plt.xlabel("iteration")
# plt.ylim([400000, 600000])
ax.legend().set_visible(False)
plt.title(f"PSO Fitting Outputs ({FIT_SOURCE})")
plt.show()
