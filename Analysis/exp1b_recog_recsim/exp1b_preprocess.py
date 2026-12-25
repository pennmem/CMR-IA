"""Preprocess Experiment 1 data as in exp1_preprocess, and also discard subjects whose hit rate is not above their false alarm rate."""

# %%
import pandas as pd
import numpy as np
from scipy.stats import fisher_exact

# Significance level of the above-chance test
ALPHA = 0.05

# %% [markdown]
# ## Initial Inspection

# %%
# Load raw data
df = pd.read_csv("../exp1_recog_recsim/data/cr_preproc_data_mturk.csv")

# %%
# Drop redundant columns
df = df.drop(["time_elapsed", "correct", "correct_num", "block_type", "item_name", "prev_cat", "prev_cat_match", "prev_cat_label", "prev_cat_label_match"], axis=1)

# %% [markdown]
# ## Discard subjects with no-resp > 250

# %%
# Discard subjects with too many no-responses
subjlist = df.subject_ID.to_numpy()
subjlist = np.unique(subjlist)
discard = []
for subj in subjlist:
    df_subj = df.loc[df.subject_ID == subj]
    no_ans = np.isnan(df_subj.yes.to_numpy().astype("float"))
    num_no_ans = np.sum(no_ans)
    if num_no_ans > 250:
        discard.append(subj)

discard.append(200)  # additional, see David

# %%
# Filter discarded subjects
df_cl = df.loc[df.subject_ID.isin(discard) == False]
df_cl = df_cl.sort_values(by=["subject_ID", "position"])
df_cl = df_cl.astype({"yes": "float"})  # NaN will be kept and would not be counted in following analysis

# %% [markdown]
# ## Discard subjects not above chance (exp1b only)

# %%
# Test HR > FAR in each subject over the analyzed trials (one-sided Fisher exact test)
rows = []
for subj, df_subj in df_cl.query("position >= 20").groupby("subject_ID"):
    resp = df_subj.dropna(subset=["yes"])
    yes_old, yes_new = resp.loc[resp.old, "yes"], resp.loc[~resp.old, "yes"]
    table = [[yes_old.sum(), (1 - yes_old).sum()], [yes_new.sum(), (1 - yes_new).sum()]]
    p = fisher_exact(table, alternative="greater")[1]
    rows.append({"subject_ID": subj, "hr": yes_old.mean(), "far": yes_new.mean(), "p_above_chance": p, "median_rt": df_subj.rt.median(), "prop_rt_below_300": (df_subj.rt < 300).mean(), "keep": p < ALPHA})
df_excl = pd.DataFrame(rows)
df_excl.to_csv("data/exp1b_exclusion.csv", index=False)
print("kept / discarded:", df_excl.keep.sum(), (~df_excl.keep).sum())

# %%
# Filter subjects not above chance
df_cl = df_cl.loc[df_cl.subject_ID.isin(df_excl.loc[df_excl.keep, "subject_ID"])].copy()

# %% [markdown]
# ## Add Additional Columns

# %%
# Add item number column
items = np.unique(df_cl.item)
item2no = {}
for i in range(len(items)):
    item2no[items[i]] = i + 1
df_cl["itemno"] = df_cl.apply(lambda x: item2no[x.loc["item"]], 1)

# %%
# Count cleaned subjects
subjlist_cl = df_cl.subject_ID
subjlist_cl = np.unique(subjlist_cl)

# %%
# Assign session index and reset index
df_cl["session"] = df_cl.apply(lambda x: np.flatnonzero(np.asarray(subjlist_cl == x.loc["subject_ID"])).item(), 1)
df_cl = df_cl.reset_index(drop=True)

# %%
# Save
df_cl.to_parquet("data/exp1b_behav.parquet")
