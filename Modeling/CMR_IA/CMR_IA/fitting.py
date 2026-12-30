import os
import signal
import warnings
import numpy as np
import pandas as pd
import json
from contextlib import contextmanager
from CMR_IA.utils import make_params, param_vec_to_dict, wmse, Yule_Q
from CMR_IA.analysis import compute_roc_core
from CMR_IA import _core as cmr


# --- Helpers for parameters --- #


def fixed_params(simu_name):
    """
    Settings that are not fitted but differ from make_params() for a simulation. Used by the objective and by load_params.
    """
    constant = dict(use_flexible_thresh=False, thresh_ref=2, thresh_noise=2)  # one threshold in csim units for all sessions, noise relative to the csim
    fixed = {
        "1": constant,
        "2": constant,
        "2b": constant,
        "3": constant,
        "4": dict(thresh_ref=2, thresh_noise=2),  # the criteria shift c_s needs the flexible form; without c_start_itm its base threshold is constant. The controls 4base, 4shift and 4attn still use the running mean
        "4lsa": dict(constant, gamma_fc=0.5, psi_c=2),  # only gamma_fc / (1 - gamma_fc) * attention matters, so gamma_fc is a free scale; psi_c = 1 / gamma_fc: full attention at sem_mean 0
        "S1": dict(constant, learn_while_retrieving=True),  # noise only in recognition; the recall filter has none
        "S2": dict(constant, learn_while_retrieving=True),
    }
    return dict(fixed.get(simu_name, {}))


def make_boundary(simu_name):
    """
    Make two vectors of boundary for parameters you want to fit.
    Also returns what parameters to fit in each simulation.
    """

    # Generate a base paramater dictionary
    lb_dict = make_params()
    lb_dict.update(
        beta_enc=0,
        beta_rec=0,
        beta_cue=0,
        beta_distract=0,
        beta_rec_post=0,
        phi_s=0,
        phi_d=0,
        s_cf=0,
        s_fc=0,
        kappa=0,
        eta=0,
        omega=1,
        alpha=0.5,
        c_thresh_itm=0,
        c_thresh_assoc=0,
        c_start_itm=0,
        c_start_assoc=0,
        lamb=0,
        gamma_fc=0,
        gamma_cf=0,
        thresh_sigma=0,
        thresh_rate=0,
    )

    ub_dict = make_params()
    ub_dict.update(
        beta_enc=1,
        beta_rec=1,
        beta_cue=1,
        beta_distract=1,
        beta_rec_post=1,
        phi_s=8,
        phi_d=5,
        s_cf=1,
        s_fc=1,
        kappa=0.5,
        eta=0.25,
        omega=10,
        alpha=1,
        c_thresh_itm=2,
        c_thresh_assoc=2,
        c_start_itm=2,
        c_start_assoc=2,
        lamb=0.25,
        gamma_fc=1,
        gamma_cf=1,
        thresh_sigma=0.5,
        thresh_rate=0.2,
    )

    # Determine which parameters to fit and their boundary for different simulations
    if simu_name == "1":

        what_to_fit = [
            "beta_enc",
            "beta_rec_post",
            "s_fc",
            "gamma_fc",
            "c_thresh_itm",
            "thresh_sigma",
        ]
        ub_dict.update(
            beta_enc=0.5,  # csim and the criteria scale with beta_enc; with wide bounds the PSO misses the best region
            beta_rec_post=0.1,
            s_fc=0.05,
            gamma_fc=0.5,
            c_thresh_itm=0.2,  # csim units
            thresh_sigma=2,  # relative to the csim; the best value is above 1
        )

    elif simu_name == "2":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_distract",
            "beta_rec_post",
            "s_fc",
            "gamma_fc",
            "c_thresh_itm",
            "thresh_sigma",
        ]
        ub_dict.update(
            c_thresh_itm=1,  # csim units
            thresh_sigma=1,  # relative to the csim
        )

    elif simu_name == "2b":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_distract",
            "beta_rec_post",
            "s_fc",
            "gamma_fc",
            "c_thresh_assoc",
            "thresh_sigma",
        ]
        ub_dict.update(
            c_thresh_assoc=1,  # csim units
            thresh_sigma=0.2,  # relative to the csim
        )

    elif simu_name == "3":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_rec_post",
            "s_fc",
            "gamma_fc",
            "c_thresh_itm",
            "c_thresh_assoc",
            "thresh_sigma",
        ]
        ub_dict.update(
            c_thresh_itm=1,  # csim units
            c_thresh_assoc=1,
            thresh_sigma=1,  # relative to the csim
        )

    elif simu_name == "4":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_distract",
            "s_fc",
            "gamma_fc",
            "c_thresh_itm",
            "thresh_sigma",
            "c_s",
            "psi_s",
            "psi_c",
        ]
        lb_dict.update(
            c_s=0,
            psi_s=0,
            psi_c=-6,
        )
        ub_dict.update(
            s_fc=0.1,
            c_thresh_itm=0.2,  # csim units
            thresh_sigma=1,  # relative to the csim
            c_s=20,  # the factor 1 + c_s * (sem_mean - mean) reaches 0 for the least connected word at about 13
            psi_s=60,  # attention psi_s * sem_mean + psi_c, with sem_mean 0.03 to 0.18
            psi_c=1,
        )

    elif simu_name == "4lsa":  # simu4 with the LSA matrix: elevated attention, no criteria shift

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_distract",
            "s_fc",
            "c_thresh_itm",
            "thresh_sigma",
            "psi_s",
        ]
        lb_dict.update(
            psi_s=-20,  # negative: with LSA the rare words have the lower sem_mean
        )
        ub_dict.update(
            s_fc=0.003,  # good solutions have a small s_fc and criteria; the PSO misses them under the bounds of simu4
            c_thresh_itm=0.005,  # csim units
            thresh_sigma=1,  # relative to the csim
            psi_s=0,  # attention psi_s * sem_mean + psi_c, with sem_mean 0.01 to 0.24 and psi_c fixed
        )

    elif simu_name == "4base":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_distract",
            "s_fc",
            "gamma_fc",
            "c_thresh_itm",
            "thresh_rate",
        ]
        ub_dict.update(
            c_thresh_itm=10,
        )

    elif simu_name == "4shift":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_distract",
            "s_fc",
            "gamma_fc",
            "c_thresh_itm",
            "c_s",
            "thresh_rate",
        ]
        lb_dict.update(
            c_thresh_itm=-10,
            c_s=0,
        )
        ub_dict.update(
            c_thresh_itm=10,
            c_s=100,
        )

    elif simu_name == "4attn":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_distract",
            "s_fc",
            "gamma_fc",
            "c_thresh_itm",
            "psi_s",
            "psi_c",
            "thresh_rate",
        ]
        lb_dict.update(
            c_thresh_itm=-10,
            psi_s=0,
            psi_c=-10,
        )
        ub_dict.update(
            c_thresh_itm=10,
            psi_s=100,
            psi_c=10,
        )

    elif simu_name == "5":

        what_to_fit = [
            "beta_enc",
            "beta_rec",
            "beta_cue",
            "beta_rec_post",
            "beta_distract",
            "gamma_fc",
            "gamma_cf",
            "s_fc",
            "s_cf",
            "phi_s",
            "phi_d",
            "kappa",
            "lamb",
            "eta",
            "omega",
            "alpha",
        ]

    elif simu_name == "6a":

        what_to_fit = [
            "beta_enc",
            "beta_rec",
            "beta_cue",
            "beta_rec_post",
            "beta_distract",
            "gamma_fc",
            "gamma_cf",
            "s_fc",
            "s_cf",
            "phi_s",
            "phi_d",
            "kappa",
            "lamb",
            "eta",
            "omega",
            "alpha",
        ]

    elif simu_name == "6b":

        what_to_fit = [
            "beta_enc",
            "beta_rec",
            "beta_cue",
            "beta_rec_post",
            "beta_distract",
            "gamma_fc",
            "gamma_cf",
            "s_fc",
            "s_cf",
            "phi_s",
            "phi_d",
            "kappa",
            "lamb",
            "eta",
            "omega",
            "alpha",
        ]

    elif simu_name == "7":

        what_to_fit = [
            "beta_enc",
            "beta_rec",
            "beta_cue",
            "beta_rec_post",
            "beta_distract",
            "gamma_fc",
            "gamma_cf",
            "s_fc",
            "s_cf",
            "phi_s",
            "phi_d",
            "kappa",
            "lamb",
            "eta",
            "omega",
            "alpha",
        ]

    elif simu_name == "8":

        what_to_fit = [
            "beta_enc",
            "beta_rec",
            "beta_cue",
            "beta_distract",
            "gamma_fc",
            "gamma_cf",
            "s_fc",
            "phi_s",
            "phi_d",
            "kappa",
            "lamb",
            "eta",
            "omega",
            "alpha",
        ]
        ub_dict.update(
            s_fc=3.0,
        )

    elif simu_name == "S1":

        what_to_fit = [
            "beta_enc",
            "beta_rec",
            "beta_cue",
            "beta_rec_post",
            "beta_distract",
            "gamma_fc",
            "gamma_cf",
            "s_fc",
            "s_cf",
            "phi_s",
            "phi_d",
            "kappa",
            "lamb",
            "eta",
            "omega",
            "alpha",
            "c_thresh_itm",
            "c_thresh_assoc",
            "c_thresh_assoc_g3",
            "thresh_sigma",
        ]
        lb_dict.update(
            beta_enc=0.4,
            beta_rec=0,
            beta_cue=0.4,
            beta_distract=0,
            beta_rec_post=0.2,
            gamma_fc=0,
            gamma_cf=0,
            s_cf=0,
            s_fc=0,
            phi_s=1,
            phi_d=2,
            kappa=0,
            lamb=0,
            eta=0,
            omega=2,
            alpha=0.5,
            c_thresh_assoc_g3=0,
        )
        ub_dict.update(
            beta_enc=1,
            beta_rec=0.8,
            beta_cue=1,
            beta_distract=1,
            beta_rec_post=1,
            gamma_fc=1,
            gamma_cf=1,
            s_cf=0.6,
            s_fc=0.4,
            phi_s=5,
            phi_d=5,
            kappa=0.5,
            lamb=0.2,
            eta=0.2,
            omega=10,
            alpha=1,
            c_thresh_itm=1,  # csim units
            c_thresh_assoc=1,  # group 2, new pairs as lures
            c_thresh_assoc_g3=1,  # group 3, rearranged pairs as lures
            thresh_sigma=1,  # relative to the csim; one value for the three groups, whose old/new csim ratios differ much
        )

    elif simu_name == "S2":

        what_to_fit = [
            "beta_enc",
            "beta_cue",
            "beta_rec_post",
            "beta_distract",
            "gamma_fc",
            "s_fc",
            "c_thresh_itm",
            "c_thresh_assoc",
            "thresh_sigma",
        ]
        lb_dict.update(
            beta_cue=0.01,
        )
        ub_dict.update(
            s_fc=0.3,
            c_thresh_itm=0.5,  # csim units
            c_thresh_assoc=0.5,
            thresh_sigma=0.2,  # relative to the csim
        )

    # Create lb and ub as list
    lb = [lb_dict[key] for key in what_to_fit]
    ub = [ub_dict[key] for key in what_to_fit]

    return lb, ub, what_to_fit


# --- Helpers for objective function --- #


_EVAL_TIMEOUT = float(os.environ.get("CMR_EVAL_TIMEOUT", 360))
_TIMEOUT_PENALTY = 1e6  # also the error of a parameter set whose error is not finite


class _EvalTimeout(Exception):
    """Raised when a single model evaluation exceeds _EVAL_TIMEOUT seconds."""


@contextmanager
def _time_limit(seconds):
    """Abort the wrapped block with _EvalTimeout after `seconds` wall-clock seconds.

    Relies on SIGALRM, which is delivered between Python bytecodes. This is safe
    here because the multi-session model runners loop over sessions in Python, so
    the alarm fires promptly between Cython per-session calls.
    """
    if not seconds or seconds <= 0:
        yield
        return

    def _handler(signum, frame):
        raise _EvalTimeout()

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


# --- Recall filter --- #


def apply_recall_filter(df, c_thresh_rec):
    """Responses of cued recall under another recall filter: a retrieved item (s_retr) with csim below c_thresh_rec is
    rejected (-2). Exact, because the filter only labels the response; it changes neither context nor learning.
    Trials without a retrieved item, which include all recognition trials, stay the same."""
    retr = df["s_retr"].to_numpy()
    s_resp = np.where(df["csim"].to_numpy() >= c_thresh_rec, retr, -2)
    return df.assign(s_resp=np.where(retr == -1, df["s_resp"], s_resp), thresh=np.where(retr == -1, df["thresh"], c_thresh_rec))


def fit_recall_filter(score, c_thresh_rec=None):
    """
    Find the c_thresh_rec (0 to 1, in steps of .01) with the lowest error, without another run of the model. If errors are
    equal, the lowest threshold wins, so the filter rejects nothing that the data do not ask for.

    :param score: Function of c_thresh_rec that returns a tuple with the error first.
    :param c_thresh_rec: If given, only this value is scored.
    :returns: The best c_thresh_rec and its score tuple.
    """
    if c_thresh_rec is not None:
        return c_thresh_rec, score(c_thresh_rec)
    done = {}

    def best(grid):
        with warnings.catch_warnings():  # a filter that rejects almost everything leaves empty cells
            warnings.simplefilter("ignore", RuntimeWarning)
            for c in grid:
                if c not in done:
                    done[c] = score(c / 100)
        return min(done, key=lambda c: (done[c][0] if np.isfinite(done[c][0]) else np.inf, c))

    mid = best(range(0, 101, 5))
    c = best(range(max(mid - 4, 0), min(mid + 4, 100) + 1))
    return c / 100, done[c]


# --- Numpy helpers  --- #

def _codes(arr):
    """Integer codes for ``arr`` ordered by sorted unique values (pandas groupby order)."""
    uniq, inv = np.unique(arr, return_inverse=True)
    return uniq, inv


def _sess_collapse_mean(values, session, cats):
    """Two-level grouped mean: per (session, *cats), then averaged across sessions.

    ``cats`` is an (N, k) integer-code array. Reproduces
    ``df.groupby([session]+cats).mean().groupby(cats).mean()``: the returned
    ``ucats`` rows are the unique category combinations in lexicographic order
    with their session-collapsed means.
    """
    values = np.asarray(values, dtype=float)
    cats = np.asarray(cats, dtype=np.int64)
    if cats.ndim == 1:
        cats = cats[:, None]
    full = np.column_stack([np.asarray(session, dtype=np.int64), cats])
    uf, inv = np.unique(full, axis=0, return_inverse=True)
    cell = np.bincount(inv, weights=values) / np.bincount(inv)
    ucats, inv2 = np.unique(uf[:, 1:], axis=0, return_inverse=True)
    collapsed = np.bincount(inv2, weights=cell) / np.bincount(inv2)
    return ucats, collapsed


def _Yule_Q_smoothed(n11, n10, n01, n00):
    """Yule's Q with 0.5 continuity correction, matching the original crosstab order."""
    return Yule_Q(n11 + 0.5, n01 + 0.5, n10 + 0.5, n00 + 0.5)



def _pair_aligned(pair, test, value, t1=1, t2=2):
    """Per-pair mean of ``value`` at ``test==t1`` and ``test==t2``, aligned over common pairs.

    Reproduces a ``pivot_table(index=pair, columns=test, values=value)`` of the two
    test columns (default ``aggfunc='mean'``), keeping only pairs present at both tests.
    """
    value = np.asarray(value, dtype=float)
    m1, m2 = test == t1, test == t2
    up1, inv1 = np.unique(pair[m1], return_inverse=True)
    c1 = np.bincount(inv1, weights=value[m1]) / np.bincount(inv1)
    up2, inv2 = np.unique(pair[m2], return_inverse=True)
    c2 = np.bincount(inv2, weights=value[m2]) / np.bincount(inv2)
    common = np.intersect1d(up1, up2)
    return c1[np.searchsorted(up1, common)], c2[np.searchsorted(up2, common)]


def _contingency(a, b, categorical=True):
    """2x2 counts (n11, n10, n01, n00) of paired binary outcomes ``a`` (test1), ``b`` (test2).

    ``categorical=True`` mimics ``pd.Categorical(.., categories=[0/1])`` by dropping pairs
    whose mean is not exactly 0 or 1; ``False`` truncates to int (``to_numpy(dtype=int)``).
    """
    if categorical:
        keep = np.isin(a, (0.0, 1.0)) & np.isin(b, (0.0, 1.0))
        a, b = a[keep], b[keep]
    a, b = a.astype(int), b.astype(int)
    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n00 = int(np.sum((a == 0) & (b == 0)))
    return n11, n10, n01, n00


def _roc_interp(far, hr, xs):
    """Piecewise-linear interpolation of ``hr`` onto ``far`` at points ``xs`` (sorted far). Where far does not change
    (e.g. a ROC of one point, when the criterion is far below every csim), the hr of that point is returned, not NaN."""
    out = []
    for x in xs:
        idx = np.searchsorted(far, x)
        if idx < len(far) and far[idx] == far[idx - 1]:
            v = hr[idx]
        elif idx < len(far):
            v = hr[idx - 1] + (x - far[idx - 1]) * (hr[idx] - hr[idx - 1]) / (far[idx] - far[idx - 1])
        else:
            v = hr[idx - 1]
        out.append(v)
    return np.array(out)


# --- Per-simulation stats helpers --- #

SIMU1_LAG_BINS = [0, 2, 3, 4, 5]  # log-lag bins (bin 1 is collapsed into 0, and 5 is open)
SIMU1_POS_EDGES = [20, 40, 80, 160, 320]  # first position of each FAR bin, after the 20 dropped trials
SIMU1_SIM_WEIGHT = 30.0  # weight of the similarity guard: strong enough that the best solutions keep the margins
SIMU1_SIM_MARGIN = [0, 0.01, 0.01, 0.01, 0.005]  # smallest HR gap (high - low similarity) per lag bin; a gap at the shortest lag costs the flat HR


def _simu1_run(param_dict, df, sem_mat):
    """
    Run simu1 once per item sequence (548 sessions share 100 sequences) and give the results to all sessions with that
    sequence. csim, crit and p_yes are exact, because they do not depend on the sampled threshold noise. The
    sampled columns (thresh, s_resp) are left out, because the loss does not use them.
    """
    df = df.sort_values(["session", "position"], kind="stable").reset_index(drop=True)
    sess = np.unique(df["session"].to_numpy())
    items = df["test_itemno1"].to_numpy().reshape(len(sess), -1)  # all sessions have the same number of trials
    _, rep, seq = np.unique(items, axis=0, return_index=True, return_inverse=True)

    # One session per sequence
    keys = ["session", "position", "study_itemno1", "study_itemno2", "test_itemno1", "test_itemno2"]
    df_rep = df[df["session"].isin(sess[rep])].reset_index(drop=True)
    res = cmr.run_conti_recog_multi_sess(param_dict, df_rep, sem_mat, design="EXP1", disable_tqdm=True)
    res = df_rep[keys].merge(res, on=keys, how="left", validate="one_to_one")

    # Spread the results over all sessions
    row = np.searchsorted(np.sort(sess[rep]), sess[rep][seq.ravel()])
    for col in ("csim", "crit", "p_yes"):
        df[col] = res[col].to_numpy().reshape(len(rep), -1)[row].ravel()
    return df


def _simu1_prepare(df_simu):
    """simu1 trial labels: rolling category similarity level, log-lag bin (lag_bin, old items) and membership of each
    log-lag bin with the local new items. Drops the first 20 trials."""
    df_simu = df_simu.copy()
    n = len(df_simu)

    # Rolling count of same-category items in the trailing window of 9 trials
    rolling_window = 9
    cat_dummies = df_simu["category_label"].str.get_dummies()
    cat_dummies.columns = ["cl_" + col for col in cat_dummies.columns]
    events = pd.concat([df_simu, cat_dummies], axis=1)
    cl_rolling_sum = events.groupby("session").rolling(rolling_window, min_periods=1, on="position")[cat_dummies.columns].sum().reset_index()
    df_rollcat = df_simu.merge(cl_rolling_sum, on=["session", "position"])
    clcols = list(cat_dummies.columns)
    col_index = {c: i for i, c in enumerate(clcols)}
    code = np.array([col_index["cl_" + c] for c in df_simu["category_label"].to_numpy()])
    df_simu["roll_cat_label_length"] = df_rollcat[clcols].to_numpy()[np.arange(n), code] - 1
    df_simu["roll_cat_len_level"] = pd.cut(x=df_simu.roll_cat_label_length, bins=[0, 2, np.inf], right=False, include_lowest=True, labels=["0-1", ">=2"]).astype("str")

    # Log-lag bin (collapse bin 1 into 0, cap at 5)
    log_lag = np.log(df_simu["lag"].to_numpy())
    bins = pd.cut(log_lag, np.arange(np.max(log_lag) + 1), labels=False, right=False).astype(float)
    bins = np.where(bins == 1, 0, bins)
    bins = np.where(bins > 5, 5, bins)

    # Local FAR: carry a neighbouring old item's lag bin onto a new item (vectorised)
    old_vec = df_simu["old"].to_numpy().astype(bool)
    position_vec = df_simu["position"].to_numpy()
    max_position = np.max(position_vec)
    prev_old = np.concatenate([[False], old_vec[:-1]])
    next_old = np.concatenate([old_vec[1:], [False]])
    prev_bin = np.concatenate([[None], bins[:-1].astype(object)])
    next_bin = np.concatenate([bins[1:].astype(object), [None]])
    newpre = np.where((position_vec > 0) & (~old_vec) & prev_old, prev_bin, "N")
    newpost = np.where((position_vec < max_position) & (~old_vec) & next_old, next_bin, "N")

    # Membership of each log-lag bin (own bin or a carried neighbour bin)
    df_simu["lag_bin"] = bins
    for b in SIMU1_LAG_BINS:
        df_simu["log_lag_bin_" + str(b)] = (bins == b) | (newpre == b) | (newpost == b)

    # Clean the first 20 trials
    return df_simu.query("position >= 20").copy()


def _simu1_pos(df, resp="p_yes"):
    """simu1 error of the FAR by session position and similarity level, over all new items of a _simu1_prepare table, in
    SDs over sessions like the other simu1 targets. The position bins double in width (SIMU1_POS_EDGES). Also returns
    the model and data rates (level "0-1" first, then ">=2")."""
    df = df[~df["old"].to_numpy().astype(bool)]
    pos_bin = np.digitize(df["position"].to_numpy(), SIMU1_POS_EDGES) - 1
    keys = [df["session"].to_numpy(), (df["roll_cat_len_level"] == ">=2").to_numpy().astype(int), pos_bin]
    sess = df[[resp, "yes"]].astype(float).groupby(keys).mean()
    g = sess.groupby(level=[1, 2])
    model, data = g[resp].mean().to_numpy(), g["yes"].mean().to_numpy()
    return wmse(data, model, g["yes"].std().to_numpy()), model, data


def _simu1_guard(hr_low, hr_high):
    """simu1 similarity guard: HR of high similarity should be above HR of low similarity by SIMU1_SIM_MARGIN in every
    lag bin. Linear in the size of each violation, and 0 without one."""
    return SIMU1_SIM_WEIGHT * np.sum(np.maximum(hr_low - hr_high + np.array(SIMU1_SIM_MARGIN), 0))


def _simu1_flat(df, gt, resp="p_yes"):
    """simu1 flatness penalty: HR by session position, per lag bin and similarity level, from a _simu1_prepare table.
    Old items only, because the human FAR rises over the session (_simu1_pos). Scaled by the mean 1 / SD^2 of the HR
    targets, so it has the same units as the other terms."""
    df = df[df["old"].to_numpy().astype(bool)]
    cell = (df["lag_bin"].to_numpy() * 2 + (df["roll_cat_len_level"] == ">=2").to_numpy()).astype(np.int64)
    scale = np.mean(1 / np.array(gt["hr_lowsim_std"] + gt["hr_highsim_std"]) ** 2)
    return scale * _flat_penalty(df[resp].to_numpy(), df["position"].to_numpy() - 19, np.zeros(len(df), dtype=np.int64), cell)


def _simu1_stats(df_simu, gt, resp="s_resp", far_lag=True, prepared=False):
    """simu1 continuous recognition: HR / FAR by log-lag and rolling category similarity, from response column resp.
    far_lag False leaves the FAR by lag out of the error; prepared True means df_simu comes from _simu1_prepare."""
    df_simu = df_simu if prepared else _simu1_prepare(df_simu)

    # Yes rate per (session, old, similarity level) for each log-lag bin
    df_lst = []
    for b in SIMU1_LAG_BINS:
        col_name = "log_lag_bin_" + str(b)
        df_tmp = df_simu.query(col_name + " == True").groupby(["session", "old", "roll_cat_len_level"])[resp].agg(["mean", "sum", "count"]).reset_index()
        df_tmp["log_lag_bin"] = b
        df_lst.append(df_tmp)
    df_laggp = pd.concat(df_lst)
    df_laggp.rename(columns={"mean": "yes_rate"}, inplace=True)

    # Pivot to HR / FAR and collapse across sessions
    df_laggp["log_lag_disp"] = np.ceil(np.e ** df_laggp.log_lag_bin)
    df_laggp["old"] = df_laggp["old"].astype("str")
    df_dprime = pd.pivot_table(df_laggp, values=["yes_rate"], index=["session", "roll_cat_len_level", "log_lag_disp"], columns="old").reset_index()
    df_dprime.columns = [" ".join(col).strip() for col in df_dprime.columns.values]
    df_dprime = df_dprime.rename(columns={"yes_rate False": "far", "yes_rate True": "hr"})
    df_hrfar = df_dprime.groupby(["roll_cat_len_level", "log_lag_disp"])[["hr", "far"]].mean().reset_index()
    hr_lowsim = df_hrfar.query('roll_cat_len_level == "0-1"')["hr"].to_numpy()
    hr_highsim = df_hrfar.query('roll_cat_len_level == ">=2"')["hr"].to_numpy()
    far_lowsim = df_hrfar.query('roll_cat_len_level == "0-1"')["far"].to_numpy()
    far_highsim = df_hrfar.query('roll_cat_len_level == ">=2"')["far"].to_numpy()

    err = wmse(np.array(gt["hr_lowsim"]), hr_lowsim, np.array(gt["hr_lowsim_std"])) \
        + wmse(np.array(gt["hr_highsim"]), hr_highsim, np.array(gt["hr_highsim_std"]))
    if far_lag:
        err += wmse(np.array(gt["far_lowsim"]), far_lowsim, np.array(gt["far_lowsim_std"])) \
            + wmse(np.array(gt["far_highsim"]), far_highsim, np.array(gt["far_highsim_std"]))
    return hr_lowsim, hr_highsim, far_lowsim, far_highsim, err


# ROC sweep of simu2 in units of the reference csim: fine where the csims are, coarse outside. It starts below 0 because
# with threshold noise a sweep from 0 can stop before the most liberal data point (FAR 0.66)
FLAT_WEIGHT = 1.0  # weight of the flatness penalty in the loss
SIMUS2_FLAT_WEIGHT = 3.0  # simuS2 needs more: its loss is large, and with 1 the PSO accepts a trend within the tests
SIMU2_RATE_WEIGHT = 4.0  # weight of the overall HR and FAR in the simu2 loss (the weight the four quarters had together)
SIMU2_PREV_WEIGHT = 1.0  # weight of the previous-probe effect in the simu2 loss
SIMU2_SWEEP = np.concatenate([np.arange(-4, 0, 0.01), np.arange(0, 2, 0.001), np.arange(2, 4, 0.01)])


def _flat_penalty(p, pos, group, cell):
    """Flatness of the yes rate over the test: the rate in each
    position bin should equal the rate over the whole test. The bins double in width (positions 1, 2-3, 4-7, 8-15, ...),
    so the start of the test, where csim is not at its plateau yet, has the most weight. Each trial is compared with
    the overall rate of its cell (e.g. type x lag), so a bin with another mix of cells is not penalised. Returns the
    mean over the bins (those with trials) of the squared mean difference, summed over the groups (e.g. old, new).
    pos counts from 1."""
    p, pos, group, cell = np.asarray(p, dtype=float), np.asarray(pos), np.asarray(group), np.asarray(cell)
    b = np.floor(np.log2(pos)).astype(np.int64)
    n_bin, n_group = b.max() + 1, group.max() + 1

    # Difference of each trial from the overall rate of its cell, averaged per group and bin
    overall = np.bincount(cell, weights=p) / np.maximum(np.bincount(cell), 1)
    code = group * n_bin + b
    cnt = np.bincount(code, minlength=n_group * n_bin).reshape(n_group, n_bin)
    dev = np.bincount(code, weights=p - overall[cell], minlength=n_group * n_bin).reshape(n_group, n_bin) / np.maximum(cnt, 1)
    return np.sum(np.sum(dev ** 2, axis=1) / np.maximum(np.sum(cnt > 0, axis=1), 1))


def _simu2_flat(df_simu, resp="p_yes"):
    """simu2 flatness penalty: HR and FAR by test position."""
    old = df_simu["old"].to_numpy().astype(np.int64)
    return _flat_penalty(df_simu[resp].to_numpy(), df_simu["recog_pos"].to_numpy(), old, old)


def _simu2b_flat(df_simu, gt, resp="p_yes"):
    """simu2b flatness penalty: HR and FAR by test position, FAR per lag. Scaled by the mean 1 / SD^2 of the targets, so
    it has the same units as the other terms."""
    old = (df_simu["type"] == "intact").to_numpy().astype(np.int64)
    cell = np.where(old == 1, 0, df_simu["lag"].to_numpy()).astype(np.int64)  # rearranged pairs have lag 1-5
    scale = np.mean(1 / np.array([gt["hr_std"]] + gt["far_std"]) ** 2)
    return scale * _flat_penalty(df_simu[resp].to_numpy(), df_simu["trial"].to_numpy() + 2, old, cell)  # trial starts at -1


SIMU3_FIRST_POS = 16  # first scored session position: before it only short lags are possible and csim still builds up


def _simu3_cut(df_simu):
    """Drop the first SIMU3_FIRST_POS session positions, and count the position from the first scored one."""
    df = df_simu[df_simu["position"] >= SIMU3_FIRST_POS].copy()
    df["position"] -= SIMU3_FIRST_POS
    return df


def _simu3_flat(df_simu, resp="p_yes"):
    """simu3 flatness penalty: yes rate of each probe type by session position, per lag."""
    df = df_simu[df_simu["type"] != "study"]
    _, tcode = _codes(df["type"].to_numpy())
    _, cell = np.unique(np.column_stack([tcode, df["lag"].to_numpy()]), axis=0, return_inverse=True)
    return _flat_penalty(df[resp].to_numpy(), df["position"].to_numpy() + 1, tcode, cell.ravel())


def _simu2_quarters(df, resp):
    """simu2 HR and FAR in each quarter of the test (recog_pos 1-128), from response column resp (missing ones dropped)."""
    df = df[df[resp].notna()]
    quarter = (df["recog_pos"].to_numpy() - 1) // 32
    ucats, rate = _sess_collapse_mean(df[resp].to_numpy(dtype=float), df["session"].to_numpy(), np.column_stack([df["old"].to_numpy().astype(int), quarter]))
    return rate[ucats[:, 0] == 1], rate[ucats[:, 0] == 0]


def _simu2_overall(df_simu, resp="p_yes"):
    """simu2 error of the overall HR and FAR, weighted by SIMU2_RATE_WEIGHT; also returns model and data (FAR, HR)."""
    rates = []
    for col in (resp, "yes"):
        df = df_simu[df_simu[col].notna()]
        rates.append(_sess_collapse_mean(df[col].to_numpy(dtype=float), df["session"].to_numpy(), df[["old"]].to_numpy().astype(int))[1])
    return SIMU2_RATE_WEIGHT * np.sum((rates[0] - rates[1]) ** 2), rates[0], rates[1]


def _simu2_prev(df_simu, resp="p_yes"):
    """simu2 error of the previous-probe effect: FAR after an old probe minus FAR after a new probe, weighted by
    SIMU2_PREV_WEIGHT; also returns the model and data effects. The target is 0, not the data effect (+.055), which is
    response repetition: it is about 0 when the previous response is controlled. The rows must be in test order."""
    old, pos = df_simu["old"].to_numpy().astype(bool), df_simu["recog_pos"].to_numpy()
    prev_old = np.concatenate([[False], old[:-1]])
    new = ~old & (pos > 1)
    effect = []
    for col in (resp, "yes"):
        p = df_simu[col].to_numpy(dtype=float)
        m = new & ~np.isnan(p)  # some human responses are missing
        effect.append(p[m & prev_old].mean() - p[m & ~prev_old].mean())
    return SIMU2_PREV_WEIGHT * effect[0] ** 2, effect[0], effect[1]


def _simu2_stats(df_simu, gt, thresh_sigma=None, c_thresh=1.0, thresh_noise=0):
    """simu2 continuous recognition ROC: interpolated HR for adjacent / remote lags. With thresh_sigma, the sweep scales
    the reference csim (crit / c_thresh) and counts each trial with its probability over threshold noise of that SD;
    without it, the sweep scales the noisy "thresh" (old behavior). thresh_noise 1 or 2: that SD is relative to the
    fitted criterion or to the csim of the trial, so it does not change along the sweep. Use c_thresh 1 for thresh_ref 2,
    where the sweep scales the criterion curve itself."""
    old_lag = df_simu["old_lag"].to_numpy()
    abslag = np.abs(old_lag)
    code = np.zeros(len(old_lag), dtype=np.int64)  # 0 = nan, 1 = 'a', 2 = 'r'
    code[(old_lag != -999) & (abslag == 1)] = 1
    code[(old_lag != -999) & (abslag > 10)] = 2

    # Carry the previous trial's lag category onto a new item following an old item
    old = df_simu["old"].to_numpy()
    recog_pos = df_simu["recog_pos"].to_numpy()
    prev_code = np.empty_like(code)
    prev_code[1:] = code[:-1]
    prev_code[0] = 0
    prev_old = np.empty_like(old)
    prev_old[1:] = old[:-1]
    prev_old[0] = 0
    carry = (recog_pos > 1) & (old == 0) & (prev_old == 1)
    new_code = np.where(carry, prev_code, code)

    # Keep classified trials; level = old*2 + (lag == 'a'): 0 new_r, 1 new_a, 2 old_r, 3 old_a
    keep = new_code != 0
    level = (old[keep] * 2 + (new_code[keep] == 1)).astype(np.int64)
    csim = df_simu["csim"].to_numpy()[keep]
    base_thresh = (df_simu["thresh"] if thresh_sigma is None else df_simu["crit"] / c_thresh).to_numpy()[keep]
    session = df_simu["session"].to_numpy()[keep]

    # Threshold sweep -> per-level ROC (cols 0 new_r, 1 new_a, 2 old_r, 3 old_a)
    thresh_arr = np.arange(0, 2, 0.001) if thresh_sigma is None else SIMU2_SWEEP
    if thresh_noise == 0 or thresh_sigma is None:
        sd = thresh_sigma
    else:
        sd = thresh_sigma * np.abs(df_simu["crit"].to_numpy()[keep] if thresh_noise == 1 else csim)
    roc = compute_roc_core(csim, base_thresh, session, level, thresh_arr, 4, sd=sd)

    far_a, hr_a = np.sort(roc[:, 1]), np.sort(roc[:, 3])
    far_r, hr_r = np.sort(roc[:, 0]), np.sort(roc[:, 2])

    far_a_gt, hr_a_gt = np.array(gt["far_a"]), np.array(gt["hr_a"])
    far_r_gt, hr_r_gt = np.array(gt["far_r"]), np.array(gt["hr_r"])
    hr_a_interp = _roc_interp(far_a, hr_a, far_a_gt)
    hr_r_interp = _roc_interp(far_r, hr_r, far_r_gt)
    err = np.power(hr_a_interp - hr_a_gt, 2).sum() + np.power(hr_r_interp - hr_r_gt, 2).sum()

    # Penalise ROCs where adjacent does not dominate remote
    above_range = np.arange(0.08, 0.61, 0.01)
    if not np.all(_roc_interp(far_a, hr_a, above_range) > _roc_interp(far_r, hr_r, above_range)):
        err += 0.5
    if not np.all((hr_a_interp > hr_r_interp)[1:]):
        err += 0.5
    return hr_a_interp, hr_r_interp, err


def _simu2b_stats(df_simu, gt, resp="s_resp"):
    """simu2b associative continuous recognition: overall HR + FAR by lag, from response column resp (P(yes) or 0/1)."""
    session = df_simu["session"].to_numpy()
    typ = df_simu["type"].to_numpy()
    yes = df_simu[resp].to_numpy(dtype=float)
    lag = df_simu["lag"].to_numpy()
    old = (typ == "intact").astype(int)
    correct = np.where(old == 1, yes, 1 - yes)

    # HR: session-collapsed correct rate for intact pairs
    utype, tcode = _codes(typ)
    ucats, type_mean = _sess_collapse_mean(correct, session, tcode)
    hr = type_mean[np.where(utype == "intact")[0][0]]

    # FAR by lag among rearranged pairs
    rmask = typ == "rearranged"
    _, lag_mean = _sess_collapse_mean(correct[rmask], session[rmask], lag[rmask])
    far = 1 - lag_mean

    err = 5 * wmse(np.array(gt["hr"]), hr, np.array(gt["hr_std"])) + wmse(np.array(gt["far"]), far, np.array(gt["far_std"]))
    return hr, far, err


def _simu3_stats(df_simu, gt, resp="s_resp"):
    """simu3 recognition & forgetting: item / associative HR & FAR by lag, from response column resp."""
    session = df_simu["session"].to_numpy()
    lag = df_simu["lag"].to_numpy()
    s_resp = df_simu[resp].to_numpy(dtype=float)
    utype, tcode = _codes(df_simu["type"].to_numpy())
    cats = np.column_stack([tcode, lag])
    ucats, collapsed = _sess_collapse_mean(s_resp, session, cats)

    def sel(name):
        return collapsed[ucats[:, 0] == np.where(utype == name)[0][0]]

    I_hr = sel("single_old")
    I_far = np.mean(sel("single_new"))
    A_hr = sel("pair_old")
    A_far = sel("pair_new")

    I_hr_gt = np.array(gt["I_hr"])
    I_far_gt = np.array(gt["I_far"])
    A_hr_gt = np.array(gt["A_hr"])
    A_far_gt = 1 - np.array(gt["A_cr"])
    err = np.sum((I_hr - I_hr_gt) ** 2) + np.sum((A_hr - A_hr_gt) ** 2) + (I_far - I_far_gt) ** 2 * 5 + np.sum((A_far - A_far_gt) ** 2)
    return I_hr, I_far, A_hr, A_far, err


def _simu4_stats(df_simu, gt, resp="s_resp"):
    """simu4 word-frequency effect: HR / FAR by quantile, from response column resp."""
    session = df_simu["session"].to_numpy()
    quantile = df_simu["quantile"].to_numpy()
    old = df_simu["old"].to_numpy().astype(int)
    s_resp = df_simu[resp].to_numpy(dtype=float)
    cats = np.column_stack([quantile, old])
    ucats, collapsed = _sess_collapse_mean(s_resp, session, cats)
    hr = collapsed[ucats[:, 1] == 1]
    far = collapsed[ucats[:, 1] == 0]
    err = wmse(np.array(gt["hr"]), hr, np.array(gt["hr_std"])) + wmse(np.array(gt["far"]), far, np.array(gt["far_std"]))
    return hr, far, err


def _simu4_flat(df_simu, gt, resp="p_yes"):
    """simu4 flatness penalty: HR and FAR by test position, per frequency quantile. Scaled by the mean 1 / SD^2 of the
    targets, so it has the same units as the other terms."""
    old = df_simu["old"].to_numpy().astype(np.int64)
    cell = old * 10 + df_simu["quantile"].to_numpy().astype(np.int64)
    scale = np.mean(1 / np.array(gt["hr_std"] + gt["far_std"]) ** 2)
    return scale * _flat_penalty(df_simu[resp].to_numpy(), df_simu["position"].to_numpy() + 1, old, cell)


def _test_pos(df):
    """Position of each trial in its test list (from 1); the rows must be in test order. Groups share session numbers."""
    return df.groupby([k for k in ("group", "session", "list") if k in df]).cumcount().to_numpy() + 1


def _cr_quarters(df, gt, scale):
    """P(correct) and P(intrusion) by quarter of an 8-trial cued-recall test, against the human data (SD or SE given by scale)."""
    session, quarter = df["session"].to_numpy(), (_test_pos(df) - 1) // 2
    resp, ans = df["s_resp"].to_numpy(), df["correct_ans"].to_numpy()
    rates, err = [], 0.0
    for key, x in (("correct", resp == ans), ("intrusion", (resp > 0) & (resp != ans))):
        _, rate = _sess_collapse_mean(x.astype(float), session, quarter)
        err += wmse(np.array(gt[key]["mean"]), rate, np.array(gt[key][scale])) / len(rate)
        rates.append(rate)
    return rates[0], rates[1], err


def _cr_position_gt(simu_name):
    with open("../../Analysis/fits/cr_position_gt.json") as f:
        return json.load(f)[simu_name]


def _simu5_stats(df_simu, gt):
    """simu5 cued recall: correct rate by study-test lag."""
    session = df_simu["session"].to_numpy()
    lag = df_simu["lag"].to_numpy()
    correct = df_simu["correct"].to_numpy(dtype=float)
    _, hr = _sess_collapse_mean(correct, session, lag)
    err = wmse(np.array(gt["hr"]), hr, np.array(gt["hr_std"]))
    return hr, err


def _simu6a_stats(df_simu, gt):
    """simu6a symmetric cued recall: forward / backward correct rate by lag."""
    mask = df_simu["list"].to_numpy() > 1
    session = df_simu["session"].to_numpy()[mask]
    lag = df_simu["lag"].to_numpy()[mask]
    order = df_simu["order"].to_numpy()[mask]
    correct = df_simu["correct"].to_numpy(dtype=float)[mask]
    cats = np.column_stack([lag, order])
    ucats, collapsed = _sess_collapse_mean(correct, session, cats)
    fw = collapsed[ucats[:, 1] == 1]
    bw = collapsed[ucats[:, 1] == 2]
    err = np.power(fw - np.array(gt["fw"]), 2).sum() + np.power(bw - np.array(gt["bw"]), 2).sum()
    return fw, bw, err


def _simu6b_subj_stats(df_simu):
    """simu6b per-subject joint test1/test2 proportions and Yule's Q. Requires a 'correct' column."""
    pair = df_simu["pair_idx"].to_numpy()
    test = df_simu["test"].to_numpy()
    correct = df_simu["correct"].to_numpy().astype(int)
    a, b = _pair_aligned(pair, test, correct)
    n11, n10, n01, n00 = _contingency(a, b, categorical=True)
    N = n11 + n10 + n01 + n00
    q = _Yule_Q_smoothed(n11, n10, n01, n00)
    return n11 / N, n10 / N, n01 / N, n00 / N, q


def _simu6b_stats(df_simu, gt):
    """simu6b symmetric cued recall: identical vs reversed test-order pair statistics."""
    df_simu = df_simu.copy()
    df_simu["correct"] = df_simu["s_resp"] == df_simu["correct_ans"]
    pair = df_simu["pair_idx"].to_numpy()
    test = df_simu["test"].to_numpy()
    order = df_simu["order"].to_numpy(dtype=float)

    # Congruence per pair from the test-direction at test1 vs test2
    o1, o2 = _pair_aligned(pair, test, order)
    common = np.intersect1d(pair[test == 1], pair[test == 2])
    identical = ((o1 == 1) & (o2 == 1)) | ((o1 == 2) & (o2 == 2))
    df_simu["cong"] = identical[np.searchsorted(common, pair)]  # every pair is tested twice

    inde_stats, reve_stats = [], []
    for (_, cong), df_subj in df_simu[["session", "cong", "pair_idx", "test", "correct"]].groupby(["session", "cong"]):
        (inde_stats if cong else reve_stats).append(list(_simu6b_subj_stats(df_subj)))
    inde_mean = np.mean(inde_stats, axis=0)
    reve_mean = np.mean(reve_stats, axis=0)
    inde_gt = np.array(gt["inde"])
    reve_gt = np.array(gt["reve"])
    err = np.sum(np.power(inde_mean - inde_gt, 2)) + np.sum(np.power(reve_mean - reve_gt, 2)) \
        + np.power(inde_mean[-1] - inde_gt[-1], 2) + np.power(reve_mean[-1] - reve_gt[-1], 2)
    return inde_mean, reve_mean, err


def _simu7_resp_origin(df_simu, df_study):
    """For each response, find its study (list, pair-position); NaN for non-responses (-1/-2)."""
    nlist = df_simu["list"].nunique()
    npair = len(df_study) // (nlist * df_study["session"].nunique())
    s_resp = df_simu["s_resp"].to_numpy()
    base = int(df_study[["study_itemno1", "study_itemno2"]].to_numpy().max()) + 1

    # One key per session and studied item; no item is studied twice in a session
    items = df_study[["study_itemno1", "study_itemno2"]].to_numpy()
    keys = (df_study["session"].to_numpy()[:, None] * base + items).ravel()
    order = np.argsort(keys)

    # Row of the studied pair of each response (the study rows are in session, list and position order)
    resp_list = np.full(len(df_simu), np.nan)
    resp_pos = np.full(len(df_simu), np.nan)
    valid = s_resp > 0
    query = df_simu["session"].to_numpy()[valid] * base + s_resp[valid]
    row = order[np.searchsorted(keys, query, sorter=order)] // 2
    resp_list[valid] = row // npair % nlist
    resp_pos[valid] = row % npair
    return resp_list, resp_pos


def _simu7_stats(df_simu, df_study, gt):
    """simu7 cued recall: correct / PLI / ILI probabilities and their lag distributions."""
    resp_list, resp_pos = _simu7_resp_origin(df_simu, df_study)
    list_no = df_simu["list"].to_numpy()
    study_pos = df_simu["study_pos"].to_numpy()
    session = df_simu["session"].to_numpy()
    list_lag = resp_list - list_no
    pos_lag = resp_pos - study_pos

    # Intrusion code: 0 NoResp, 1 Correct, 2 PLI, 3 ILI, -1 other (forward intrusion)
    intr = np.full(len(df_simu), -1, dtype=int)
    noresp = np.isnan(resp_list)
    intr[noresp] = 0
    valid = ~noresp
    intr[valid & (list_lag == 0) & (pos_lag == 0)] = 1
    intr[valid & (list_lag < 0)] = 2
    intr[valid & (list_lag == 0) & (pos_lag != 0)] = 3

    # Keep list > 0
    keep = list_no > 0
    session, intr, list_no = session[keep], intr[keep], list_no[keep]
    list_lag, pos_lag, study_pos = list_lag[keep], pos_lag[keep], study_pos[keep]

    # Overall correct / PLI / ILI probability (per-session rate, averaged over sessions)
    usess, sidx = np.unique(session, return_inverse=True)
    total = np.bincount(sidx, minlength=len(usess))
    p_correct_mean = np.mean(np.bincount(sidx[intr == 1], minlength=len(usess)) / total)
    p_ILI_mean = np.mean(np.bincount(sidx[intr == 3], minlength=len(usess)) / total)
    p_PLI_mean = np.mean(np.bincount(sidx[intr == 2], minlength=len(usess)) / total)

    try:
        # PLI list-lag distribution (lists > 5, lag in -5..-1)
        fm = (intr == 2) & (list_no > 5) & (list_lag > -6)
        ps, pinv = np.unique(session[fm], return_inverse=True)
        cnt_sess = np.bincount(pinv, minlength=len(ps))
        al = np.abs(list_lag[fm]).astype(int)
        lag_PLI_mean = np.array([np.mean(np.bincount(pinv[al == lag], minlength=len(ps)) / cnt_sess) for lag in [1, 2, 3, 4, 5]])

        # ILI position-lag distribution (lag in -5..-1, 1..5), normalised by reachable positions
        im = intr == 3
        lag_vals = list(range(-5, 0)) + list(range(1, 6))
        rows = {lag: [] for lag in lag_vals}
        for sess in np.unique(session[im]):
            sm = (session == sess) & im
            sp_sess = study_pos[sm]
            pl_sess = pos_lag[sm].astype(int)
            possible = {}
            for pair_pos in sp_sess:
                for i in range(-int(pair_pos), 11 - int(pair_pos) + 1):
                    possible[i] = possible.get(i, 0) + 1
            for lag in lag_vals:
                cnt = np.sum(pl_sess == lag)
                rows[lag].append(cnt / possible[lag] if lag in possible else np.nan)
        lag_ILI_mean = np.array([np.nanmean(rows[lag]) for lag in lag_vals])
    except Exception:
        lag_PLI_mean = np.full(5, 0)
        lag_ILI_mean = np.full(10, 0)

    # Without any PLI (or ILI) its lag distribution is empty: count it as 0, because NaN would stop the PSO particle
    lag_PLI_mean, lag_ILI_mean = np.nan_to_num(lag_PLI_mean), np.nan_to_num(lag_ILI_mean)

    p_correct_err = wmse(np.array(gt["p_correct_mean"]), p_correct_mean, np.array(gt["p_correct_se"]))
    p_PLI_err = wmse(np.array(gt["p_PLI_mean"]), p_PLI_mean, np.array(gt["p_PLI_se"]))
    p_ILI_err = wmse(np.array(gt["p_ILI_mean"]), p_ILI_mean, np.array(gt["p_ILI_se"]))
    lag_PLI_err = wmse(np.array(gt["lag_PLI_mean"]), lag_PLI_mean, np.array(gt["lag_PLI_se"])) / len(gt["lag_PLI_mean"])
    lag_ILI_err = wmse(np.array(gt["lag_ILI_mean"]), lag_ILI_mean, np.array(gt["lag_ILI_se"])) / len(gt["lag_ILI_mean"])
    err = p_correct_err + p_PLI_err + p_ILI_err + lag_PLI_err + lag_ILI_err
    return p_correct_mean, p_PLI_mean, p_ILI_mean, lag_PLI_mean, lag_ILI_mean, err


def _simu8_name_face_lookup(df_study):
    """Build a vectorized per-session (study name -> studied face) lookup."""
    sess = df_study["session"].to_numpy(dtype=np.int64)
    name = df_study["study_itemno2"].to_numpy(dtype=np.int64)
    face = df_study["study_itemno1"].to_numpy(dtype=np.int64)
    base = int(name.max()) + 1
    keys = sess * base + name
    order = np.argsort(keys, kind="stable")
    keys_sorted, face_sorted = keys[order], face[order]

    def lookup(sess_q, name_q):
        q = sess_q.astype(np.int64) * base + name_q.astype(np.int64)
        return face_sorted[np.searchsorted(keys_sorted, q)]

    return lookup


def _simu8_ili_bin(d):
    """ILI distance -> bin index 0..6 (cats 1.0,1.5,2.0,2.5,3.0,3.5,>3.5); -1 excluded."""
    d = np.asarray(d, dtype=float)
    idx = np.floor(2.0 * d).astype(int) - 1  # d in [0.5,1.0) -> 0 ("1.0")
    idx = np.where(d >= 3.5, 6, idx)  # ">3.5"
    idx = np.where(idx < 0, -1, idx)  # d < 0.5 excluded
    return idx


def _simu8_cut_bin(x, edges):
    """pd.cut-equivalent (right-closed): 0-based label index, -1 if outside range."""
    x = np.asarray(x, dtype=float)
    d = np.digitize(x, edges, right=True)  # 0..len(edges)
    return np.where((d < 1) | (d >= len(edges)), -1, d - 1)


def _simu8_grouped_mean(values, group_idx, n_bins):
    """Mean of ``values`` per bin index in [0, n_bins); NaN where empty. Returns (mean, count)."""
    valid = group_idx >= 0
    cnt = np.bincount(group_idx[valid], minlength=n_bins)[:n_bins]
    summ = np.bincount(group_idx[valid], weights=values[valid], minlength=n_bins)[:n_bins]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = summ / cnt
    out[cnt == 0] = np.nan
    return out, cnt


def _simu8_g1_stats(df_simu, df_study_g1, face_distance, thresh, gt):
    """g1 cued recall: neighbourhood effect on correct rate + ILI by distance bin."""
    sess = df_simu["session"].to_numpy(dtype=np.int64)
    test_itemno = df_simu["test_itemno"].to_numpy(dtype=np.int64)
    s_resp = df_simu["s_resp"].to_numpy(dtype=np.int64)
    correct_ans = df_simu["correct_ans"].to_numpy(dtype=np.int64)
    correct = s_resp == correct_ans
    p_correct = correct.mean()

    # Group rows by session (each session has exactly 8 unique test faces)
    order = np.argsort(sess, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    S = len(sess) // 8
    F = test_itemno[order].reshape(S, 8) - 1  # face indices, (S, 8)

    # Neighbour count: other session faces within thresh (exclude self)
    A = face_distance < thresh  # includes diagonal (dist 0)
    neighbour = (A[F[:, :, None], F[:, None, :]].sum(axis=2) - 1).ravel()[inv]
    ng = np.where(neighbour == 7, 6, neighbour)
    mask = ng > 0
    cnt = np.bincount(ng[mask])
    summ = np.bincount(ng[mask], weights=correct[mask].astype(float))
    present = np.where(cnt > 0)[0]
    present = present[present > 0]
    neighbor_mean = summ[present] / cnt[present]

    # ILI possible counts: off-diagonal session distances, binned
    Dsub = face_distance[F[:, :, None], F[:, None, :]]
    off = ~np.eye(8, dtype=bool)
    poss_idx = _simu8_ili_bin(Dsub[:, off].ravel())
    ILI_poss = np.bincount(poss_idx[poss_idx >= 0], minlength=7)[:7]

    try:
        # is_studied: s_resp among the session's correct answers
        CA = correct_ans[order].reshape(S, 8)
        SR = s_resp[order].reshape(S, 8)
        is_studied = (SR[:, :, None] == CA[:, None, :]).any(axis=2).ravel()[inv]
        is_ILI = is_studied & (~correct)

        lookup = _simu8_name_face_lookup(df_study_g1)
        resp_face = lookup(sess[is_ILI], s_resp[is_ILI])
        resp_corr_d = face_distance[test_itemno[is_ILI] - 1, resp_face - 1]
        ili_idx = _simu8_ili_bin(resp_corr_d)
        ILI_cnt = np.bincount(ili_idx[ili_idx >= 0], minlength=7)[:7]
        with np.errstate(invalid="ignore", divide="ignore"):
            ILI_mean = ILI_cnt / ILI_poss
    except Exception:
        ILI_mean = np.full(7, 0)

    neighbor_mean_gt = np.array(gt["exp1_neighbor_mean"])
    neighbor_se_gt = np.array(gt["exp1_neighbor_se"])
    ILI_mean_gt = np.array(gt["exp1_ILI_mean"])
    ILI_se_gt = np.array(gt["exp1_ILI_se"])
    neighbor_err = wmse(neighbor_mean_gt, neighbor_mean, neighbor_se_gt) / len(neighbor_mean_gt)
    ILI_err = wmse(ILI_mean_gt, ILI_mean, ILI_se_gt) / len(ILI_mean_gt)
    return neighbor_mean, ILI_mean, p_correct, neighbor_err, ILI_err


def _simu8_g2_stats(df_recog, df_cr, df_study_g2, face_distance, thresh, gt):
    """g2: recognition density (HR/FAR) + probe-distance yes rate + final cued recall. Deprecated."""
    lookup = _simu8_name_face_lookup(df_study_g2)

    # Recognition: density effect on HR / FAR
    r_sess = df_recog["session"].to_numpy(dtype=np.int64)
    r_f1 = df_recog["test_itemno1"].to_numpy(dtype=np.int64)
    r_f2 = df_recog["test_itemno2"].to_numpy(dtype=np.int64)
    r_corr = df_recog["correct_ans"].to_numpy(dtype=np.int64)
    r_yes = (df_recog["s_resp"].to_numpy(dtype=np.int64) == 1).astype(float)

    neighbour_count = ((face_distance < thresh) & (face_distance > 0)).sum(axis=1)
    dens = _simu8_cut_bin(neighbour_count[r_f1 - 1], [4, 6, 8, 10])  # 0 low,1 med,2 high
    hr_all, hr_cnt = _simu8_grouped_mean(r_yes[r_corr == 1], dens[r_corr == 1], 3)
    far_all, far_cnt = _simu8_grouped_mean(r_yes[r_corr == 0], dens[r_corr == 0], 3)
    hr_mean = hr_all[hr_cnt > 0]  # observed=True drops empty densities
    far_mean = far_all[far_cnt > 0]

    # Recognition: probe distance effect on yes rate (Targets + 4 lure bins)
    lure = r_corr != 1
    probe_d = face_distance[r_f1[lure] - 1, lookup(r_sess[lure], r_f2[lure]) - 1]
    yesdist_mean = np.full(5, np.nan)
    yesdist_mean[0] = r_yes[r_corr == 1].mean() if (r_corr == 1).any() else np.nan
    lure_mean, _ = _simu8_grouped_mean(r_yes[lure], _simu8_cut_bin(probe_d, [0.5, 1.5, 2.5, 3.5, 4.5]), 4)
    yesdist_mean[1:] = lure_mean

    # Final cued recall by recalled-name distance
    c_sess = df_cr["session"].to_numpy(dtype=np.int64)
    c_f1 = df_cr["test_itemno1"].to_numpy(dtype=np.int64)
    c_resp = df_cr["s_resp"].to_numpy(dtype=np.int64)
    correct = c_resp == df_cr["correct_ans"].to_numpy(dtype=np.int64)
    recalled = c_resp > 0
    rec_f1 = c_f1[recalled]
    resp_face = rec_f1.copy()  # correct -> own face
    inc = ~correct[recalled]
    resp_face[inc] = lookup(c_sess[recalled][inc], c_resp[recalled][inc])
    fin_edges = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]  # labels 0, 1.5, 2.5, 3.5, 4.5
    cr_idx = _simu8_cut_bin(face_distance[rec_f1 - 1, resp_face - 1], fin_edges)
    recall_cnt = np.bincount(cr_idx[cr_idx >= 0], minlength=5)[:5]
    poss_idx = _simu8_cut_bin(face_distance[c_f1 - 1, :].ravel(), fin_edges)
    recall_poss = np.bincount(poss_idx[poss_idx >= 0], minlength=5)[:5]
    with np.errstate(invalid="ignore", divide="ignore"):
        crdist_mean = recall_cnt / recall_poss

    hr_mean_gt = np.array(gt["exp3_neighbor_hr_mean"])
    hr_se_gt = np.array(gt["exp3_neighbor_hr_se"])
    far_mean_gt = np.array(gt["exp3_neighbor_far_mean"])
    far_se_gt = np.array(gt["exp3_neighbor_far_se"])
    yesdist_mean_gt = np.array(gt["exp3_yesdist_mean"])
    yesdist_se_gt = np.array(gt["exp3_yesdist_se"])
    crdist_mean_gt = np.array(gt["exp3_crdist_mean"])
    crdist_se_gt = np.array(gt["exp3_crdist_se"])
    hr_err = wmse(hr_mean_gt, hr_mean, hr_se_gt) / len(hr_mean_gt)
    far_err = wmse(far_mean_gt, far_mean, far_se_gt) / len(far_mean_gt)
    yesdist_err = wmse(yesdist_mean_gt, yesdist_mean, yesdist_se_gt) / len(yesdist_mean_gt)
    crdist_err = wmse(crdist_mean_gt, crdist_mean, crdist_se_gt) / len(crdist_mean_gt)
    return (hr_mean, far_mean, yesdist_mean, crdist_mean, hr_err, far_err, yesdist_err, crdist_err)


def simuS1_group_params(params, group):
    """simuS1: parameters of one group. Group 3 has its own pair threshold, because its lures are rearranged pairs."""
    params = dict(params)
    if group == 3 and params.get("c_thresh_assoc_g3") is not None:
        params["c_thresh_assoc"] = params["c_thresh_assoc_g3"]
    return params


def _simuS1_subj_stats(df_simu, resp="s_resp"):
    """simuS1 per-subject cued-recall rate, recognition HR/FAR, and successive-test Q. HR and FAR come from column resp,
    and Q always from the sampled responses, because it needs the two responses to the same pair."""
    test = df_simu["test"].to_numpy()
    s_resp = df_simu["s_resp"].to_numpy()
    correct_ans = df_simu["correct_ans"].to_numpy()
    pair_idx = df_simu["pair_idx"].to_numpy()
    correct = (s_resp == correct_ans).astype(int)

    rmask = test == 1
    is_old = correct_ans[rmask]
    yes = df_simu[resp].to_numpy()[rmask]
    hr = np.sum(yes * is_old) / np.sum(is_old)
    far = np.sum(yes * (1 - is_old)) / np.sum(1 - is_old)

    cmask = test == 2
    p_rc = np.mean(s_resp[cmask] == correct_ans[cmask])

    smask = pair_idx >= 0
    a, b = _pair_aligned(pair_idx[smask], test[smask], correct[smask])
    n11, n10, n01, n00 = _contingency(a, b, categorical=False)
    q = _Yule_Q_smoothed(n11, n10, n01, n00)
    return p_rc, hr, far, q


def _simuS1_stats(dfs, gt, resp="s_resp"):
    """simuS1: stack per-group means and score against ground truth (base err, no constraint). resp: column of HR and FAR."""
    stats_mean = []
    for df_gp in dfs:
        subjects = np.unique(df_gp["subject"].to_numpy())
        stats_gp = [list(_simuS1_subj_stats(df_gp[df_gp["subject"] == subj], resp)) for subj in subjects]
        stats_mean.append(list(np.mean(stats_gp, axis=0)))
    stats_mean = np.array(stats_mean)
    stats_mean_gt = np.array([gt["g1_mean"], gt["g2_mean"], gt["g3_mean"]])
    stats_se_gt = np.array([gt["g1_se"], gt["g2_se"], gt["g3_se"]])
    # err = np.sum(np.power(stats_mean - stats_mean_gt, 2))
    err = wmse(stats_mean_gt, stats_mean, stats_se_gt)
    return stats_mean, err


def _simuS1_flat(dfs, gt, resp="p_yes"):
    """simuS1 flatness penalty: HR and FAR by position within the recognition test, averaged over the groups and scaled by
    the mean 1 / SE^2 of the HR and FAR targets, so it has the same units as the other terms. Recognition only: the
    human P(correct) of cued recall falls over a test."""
    pen = []
    for df in dfs:
        df = df[df["test"] == 1]
        old = df["correct_ans"].to_numpy().astype(np.int64)
        pos = df.groupby(["session", "list"]).cumcount().to_numpy() + 1
        pen.append(_flat_penalty(df[resp].to_numpy(), pos, old, old))
    scale = np.mean(1 / np.array([gt[f"g{i}_se"][1:3] for i in (1, 2, 3)]) ** 2)
    return scale * np.mean(pen)


def _simuS2_condition(typ, correct_ans):
    """Map (type, correct_ans) to the seven simuS2 conditions (matching get_cond)."""
    cond = np.full(len(typ), None, dtype=object)
    for name in ["Different_Item", "Item_Pair", "Pair_Item", "Same_Item", "Intact_Pair"]:
        cond[(correct_ans == 1) & (typ == name)] = name
    cond[(correct_ans == 0) & (typ == "extra")] = "NR_Lure"
    cond[(correct_ans == 0) & ((typ == "Same_Item") | (typ == "Intact_Pair"))] = "Repeated_Lure"
    cond[(correct_ans == 0) & ~((typ == "extra") | (typ == "Same_Item") | (typ == "Intact_Pair"))] = "Discard"
    return cond


def _simuS2_subj_stats(df_simu, resp="s_resp"):
    """simuS2 per-subject [Test1_p, Test2_p, Q] for each condition. Requires a 'condition' column. The yes rates come
    from column resp, and Q always from the sampled responses, because it needs the two responses to the same pair."""
    _SIMUS2_CONDS = ["Different_Item", "Item_Pair", "Pair_Item", "Same_Item", "Intact_Pair", "Repeated_Lure", "NR_Lure"]
    condition = df_simu["condition"].to_numpy()
    test = df_simu["test"].to_numpy()
    s_resp = df_simu["s_resp"].to_numpy()
    yes = df_simu[resp].to_numpy()
    pair_idx = df_simu["pair_idx"].to_numpy()
    correct = (s_resp == df_simu["correct_ans"].to_numpy()).astype(int)
    stats = []
    for cond in _SIMUS2_CONDS:
        cm = condition == cond
        m1, m2 = cm & (test == 1), cm & (test == 2)
        t1p = yes[m1].mean() if m1.any() else 0.0  # a subject with no trials in a condition scores 0
        t2p = yes[m2].mean() if m2.any() else 0.0
        if cond == "NR_Lure" or not cm.any():  # NR_Lure has no pair table; no pairs -> smoothed Q of an all-zero table
            q = 0.0
        else:
            a, b = _pair_aligned(pair_idx[cm], test[cm], correct[cm])
            q = _Yule_Q_smoothed(*_contingency(a, b, categorical=True))
        stats.append([t1p, t2p, q])
    return stats


def _simuS2_stats(df_simu, gt, resp="s_resp"):
    """simuS2 successive recognition: per-condition Test1_p, Test2_p (from column resp), and Q vs ground truth."""
    df_simu = df_simu.copy()
    df_simu["condition"] = _simuS2_condition(df_simu["type"].to_numpy(), df_simu["correct_ans"].to_numpy())
    subject = df_simu["subject"].to_numpy()
    list_no = df_simu["list"].to_numpy()

    stats = []
    for subj in np.unique(subject):
        m = (subject == subj) & (list_no % 3 != 0)
        stats.append(_simuS2_subj_stats(df_simu[m], resp))
    stats_mean = np.mean(stats, axis=0)  # no NaN by construction; every subject contributes
    _conds = ["diff_item", "item_pair", "pair_item", "same_item", "intact_pair", "rep_lure", "nrep_lure"]
    stats_mean_gt = np.array([gt[f"{c}_mean"] for c in _conds])
    stats_se_gt = np.array([gt[f"{c}_se"] for c in _conds])
    err = wmse(stats_mean_gt[:, :2], stats_mean[:, :2], stats_se_gt[:, :2]) + 5 * wmse(stats_mean_gt[:, 2], stats_mean[:, 2], stats_se_gt[:, 2])
    return stats_mean, err


def _simuS2_flat(df_simu, gt, resp="p_yes"):
    """simuS2 flatness penalty: HR and FAR by position within each test, for item and pair probes, per condition. Only
    the scored lists. Averaged over the 4 blocks (test x item or pair) and scaled by the mean 1 / SE^2 of the yes-rate
    targets, so it has the same units as the other terms."""
    pos = df_simu.groupby(["session", "list", "test"]).cumcount().to_numpy() + 1
    m = (df_simu["list"] % 3 != 0).to_numpy()
    df, pos = df_simu[m], pos[m]
    old, pair = df["correct_ans"].to_numpy().astype(np.int64), (df["test_itemno2"] != -1).to_numpy().astype(np.int64)
    group = (df["test"].to_numpy() - 1) * 4 + pair * 2 + old
    _, tcode = _codes(df["type"].to_numpy())
    _, cell = np.unique(group * (tcode.max() + 1) + tcode, return_inverse=True)
    scale = np.mean(1 / np.array([v[:2] for k, v in gt.items() if k.endswith("_se")]) ** 2)
    return scale * _flat_penalty(df[resp].to_numpy(), pos, group, cell) / 4


# --- Objective function --- #

def obj_func(param_vec, df_study, df_test, sem_mat, sources, simu_name, return_df=False, fixed=None):
    """
    Combined objective function for all simulations. Dispatches on simu_name.
    return_df is only used by simu_name == "S1". fixed is an optional dict of settings of this fit, over fixed_params().
    In the simulations with recall, cmr_stats also has the best c_thresh_rec (or the one given in fixed).
    """

    # Reformat parameter vector to the dictionary format expected by CMR
    param_dict = param_vec_to_dict(param_vec, simu_name=simu_name)
    param_dict.update(fixed or {})

    # The recall filter is not a PSO parameter: the model runs once, and the best c_thresh_rec is found from the saved csims
    c_rec = param_dict["c_thresh_rec"]
    if c_rec is None:
        param_dict["c_thresh_rec"] = 0

    # Recognition simus score P(yes) instead of sampled responses, valid only if responses do not change later memory
    if simu_name in ("1", "2", "2b", "3", "4", "4lsa", "4base", "4shift", "4attn"):
        assert not param_dict.get("learn_while_retrieving", False), "P(yes) scoring needs learn_while_retrieving=False."


    ## SIMU1 ##
    if simu_name == "1":

        assert df_study is None
        df = df_test
        param_dict["beta_cue"] = 0.0  # unused by EXP1 (probes do not update context), but required by recognition

        # Run model
        df_simu = _simu1_run(param_dict, df, sem_mat)

        # Calculate error
        with open("../../Analysis/simu1_recog_recsim/data/simu1_gt.json") as f:
            _gt = json.load(f)
        df_prep = _simu1_prepare(df_simu)
        hr_low, hr_high, far_low, far_high, err = _simu1_stats(df_prep, _gt, resp="p_yes", far_lag=False, prepared=True)

        # HR by lag of high similarity above low similarity
        err += _simu1_guard(hr_low, hr_high)

        # FAR by session position, which drives the FAR by lag (that one is saved only)
        err_pos, far_pos, _ = _simu1_pos(df_prep)
        err += err_pos

        # Flat HR over the session positions at a given lag
        err += FLAT_WEIGHT * _simu1_flat(df_prep, _gt)
        cmr_stats = {"err": err, "params": param_vec, "stats": [hr_low, hr_high, far_low, far_high, far_pos]}


    ## SIMU2 ##
    elif simu_name == "2":

        # Run model
        df_simu = cmr.run_norm_recog_multi_sess(param_dict, df_study, df_test, sem_mat, disable_tqdm=True)
        df_simu = df_simu.merge(df_test, on=["session", "list", "itemno1", "itemno2"])

        # Calculate err
        with open("../../Analysis/simu2_recog_conti/data/simu2_gt.json") as f:
            _gt = json.load(f)
        c_ref = 1.0 if param_dict["thresh_ref"] == 2 else param_dict["c_thresh_itm"]  # thresh_ref 2 sweeps the criterion itself
        hr_a_interp, hr_r_interp, err = _simu2_stats(df_simu, _gt, param_dict["thresh_sigma"], c_ref, param_dict["thresh_noise"])

        # Overall HR and FAR, which set the level of the criterion (the ROC does not depend on it)
        err += _simu2_overall(df_simu)[0]

        # Flat HR and FAR over the test positions, which also keeps the ROC from coming from a drift over the test
        err += FLAT_WEIGHT * _simu2_flat(df_simu)

        # FAR after an old against a new probe (target 0); the other terms do not constrain how much a probe raises the next csim
        err_prev, prev_effect, _ = _simu2_prev(df_simu)
        err += err_prev
        hr_q, far_q = _simu2_quarters(df_simu, "p_yes")  # saved only
        cmr_stats = {"err": err, "params": param_vec, "stats": [hr_a_interp, hr_r_interp, hr_q, far_q, prev_effect]}


    ## SIMU2b ##
    elif simu_name == "2b":

        # Run model
        df_simu = cmr.run_norm_recog_multi_sess(param_dict, df_study, df_test, sem_mat, design="Osth", disable_tqdm=True)
        df_simu = df_simu.merge(df_test, on=["session", "list", "itemno1", "itemno2"])

        # Calculate err
        with open("../../Analysis/simu2b_recog_assoc_conti/data/simu2b_gt.json") as f:
            _gt = json.load(f)
        hr, far, err = _simu2b_stats(df_simu, _gt, resp="p_yes")

        # Flat HR and FAR over the test positions
        err += FLAT_WEIGHT * _simu2b_flat(df_simu, _gt)
        cmr_stats = {"err": err, "params": param_vec, "stats": [hr, far]}


    ## SIMU3 ##
    elif simu_name == "3":

        assert df_study is None
        df = df_test

        # Run model
        df_simu = cmr.run_conti_recog_multi_sess(param_dict, df, sem_mat, design="Hockley", disable_tqdm=True)
        df_simu = df_simu.merge(df, on=["session", "position", "study_itemno1", "study_itemno2", "test_itemno1", "test_itemno2"])
        df_simu = _simu3_cut(df_simu)  # the human data have all positions

        # Calculate err
        with open("../../Analysis/simu3_recog_forget/data/simu3_gt.json") as f:
            _gt = json.load(f)
        I_hr, I_far, A_hr, A_far, err = _simu3_stats(df_simu, _gt, resp="p_yes")

        # Apply some constraints
        if np.any(np.diff(I_hr) > 0):
            err += 1
        if np.any(np.diff(A_hr) > 0):
            err += 1
        if np.any(np.diff(A_far) > 0):
            err += 1
        if np.any(I_hr < A_hr):
            err += 1

        # Flat yes rates over the session positions
        err += FLAT_WEIGHT * _simu3_flat(df_simu)
        cmr_stats = {"err": err, "params": param_vec, "stats": [I_hr, I_far, A_hr, A_far]}


    ## SIMU4 ##
    elif simu_name in ("4", "4lsa", "4base", "4shift", "4attn"):

        # Run model
        df_simu = cmr.run_norm_recog_multi_sess(param_dict, df_study, df_test, sem_mat, disable_tqdm=True)
        df_simu = df_simu.merge(df_test, on=["session", "list", "itemno1", "itemno2"])

        # Get behavioral stats and compare with ground truth
        with open("../../Analysis/simu4_recog_wfe/data/simu4_gt.json") as f:
            _gt = json.load(f)
        hr, far, err = _simu4_stats(df_simu, _gt, resp="p_yes")

        # Flat HR and FAR over the test positions (not for the controls)
        if simu_name in ("4", "4lsa"):
            err += FLAT_WEIGHT * _simu4_flat(df_simu, _gt)
        cmr_stats = {"err": err, "params": param_vec, "stats": [hr, far]}


    ## SIMU5 ##
    elif simu_name == "5":

        # Run model
        param_dict.update(nitems_in_accumulator=48)
        df_simu, _, _ = cmr.run_norm_cr_multi_sess(param_dict, df_study, df_test, sem_mat, disable_tqdm=True)
        df_simu = df_simu.merge(df_test, on=["session", "test_itemno"])

        # Get error
        with open("../../Analysis/simu5_cr_rec/data/simu5_gt.json") as f:
            _gt = json.load(f)

        def score(c):
            df = apply_recall_filter(df_simu, c)
            hr, err = _simu5_stats(df.assign(correct=df.s_resp == df.correct_ans), _gt)
            return err, hr

        c_rec, (err, stats) = fit_recall_filter(score, c_rec)
        cmr_stats = {"err": err, "params": param_vec, "c_thresh_rec": c_rec, "stats": stats}


    ## SIMU6a ##
    elif simu_name == "6a":

        # Run model
        param_dict.update(nitems_in_accumulator=48)
        df_simu, _, _ = cmr.run_norm_cr_multi_sess(param_dict, df_study, df_test, sem_mat, disable_tqdm=True)
        df_simu = df_simu.merge(df_test, on=["session", "list", "test_itemno"])

        # Get error (helper drops the first list internally)
        with open("../../Analysis/simu6a_cr_recsym/data/simu6a_gt.json") as f:
            _gt = json.load(f)

        def score(c):
            df = apply_recall_filter(df_simu, c)
            fw, bw, err = _simu6a_stats(df.assign(correct=df.s_resp == df.correct_ans), _gt)
            return err, [fw, bw]

        c_rec, (err, stats) = fit_recall_filter(score, c_rec)
        cmr_stats = {"err": err, "params": param_vec, "c_thresh_rec": c_rec, "stats": stats}


    ## SIMU6b ##
    elif simu_name == "6b":

        # Run model
        param_dict.update(learn_while_retrieving=True, nitems_in_accumulator=96)
        df_simu, _, _ = cmr.run_success_multi_sess(param_dict, df_study, df_test, sem_mat, mode="CR-CR", disable_tqdm=True)
        df_simu["test_pos"] = df_test["test_pos"]
        df_simu = df_simu.merge(df_test, on=["session", "list", "test_itemno1", "test_itemno2", "test_pos"])

        # Score the model's behavioral stats as compared with the true data
        with open("../../Analysis/simu6b_cr_sym/data/simu6b_gt.json") as f:
            _gt = json.load(f)

        def score(c):
            inde_stats_mean, reve_stats_mean, err = _simu6b_stats(apply_recall_filter(df_simu, c), _gt)
            return err, [inde_stats_mean, reve_stats_mean]

        c_rec, (err, stats) = fit_recall_filter(score, c_rec)
        cmr_stats = {"err": err, "params": param_vec, "c_thresh_rec": c_rec, "stats": stats}


    ## SIMU7 ##
    elif simu_name == "7":

        # Run model
        param_dict.update(nitems_in_accumulator=96)
        df_simu, _, _ = cmr.run_norm_cr_multi_sess(param_dict, df_study, df_test, sem_mat, disable_tqdm=True)
        df_simu = df_simu.merge(df_test, on=["session", "list", "test_itemno"])

        # Get error
        with open("../../Analysis/simu7_cr_pliili/data/simu7_gt.json") as f:
            _gt = json.load(f)
        _gt_q = _cr_position_gt("7")

        def score(c):
            df = apply_recall_filter(df_simu, c)
            *stats, err = _simu7_stats(df, df_study, _gt)

            # Correct responses and intrusions by quarter of the test
            correct_q, intr_q, err_q = _cr_quarters(df[df["list"] > 0], _gt_q, "sd")
            return err + err_q, [*stats, correct_q, intr_q]

        c_rec, (err, stats) = fit_recall_filter(score, c_rec)
        cmr_stats = {"err": err, "params": param_vec, "c_thresh_rec": c_rec, "stats": stats}


    ## SIMU8 ##
    elif simu_name == "8":

        # Shared face distance matrix and ground truth
        face_distance = np.load("../../Analysis/simu8_cr_sim/data/simu8_distance.npy")
        thresh = 3.0
        with open("../../Analysis/simu8_cr_sim/data/simu8_gt.json") as f:
            _gt = json.load(f)

        # Run model
        param_dict.update(nitems_in_accumulator=16, ban_recall=np.arange(1, 17))
        try:
            with _time_limit(_EVAL_TIMEOUT):
                df_simu, _, _ = cmr.run_norm_cr_multi_sess(param_dict, df_study, df_test, sem_mat, disable_tqdm=True)
        except _EvalTimeout:
            return _TIMEOUT_PENALTY, {"err": _TIMEOUT_PENALTY, "params": param_vec}
        df_simu = df_simu.merge(df_test, on=["session", "list", "test_itemno"])

        # Get error
        _gt_q = _cr_position_gt("8")

        def score(c):
            df = apply_recall_filter(df_simu, c)
            neighbor_mean, ILI_mean, _, neighbor_err, ILI_err = _simu8_g1_stats(df, df_study, face_distance, thresh, _gt)

            # Correct responses and intrusions by quarter of the test
            correct_q, intr_q, err_q = _cr_quarters(df, _gt_q, "se")
            return neighbor_err + ILI_err + err_q, [neighbor_mean, ILI_mean, correct_q, intr_q]

        c_rec, (err, stats) = fit_recall_filter(score, c_rec)
        cmr_stats = {"err": err, "params": param_vec, "c_thresh_rec": c_rec, "stats": stats}


    ## SIMUS1 ##
    elif simu_name == "S1":

        # Separate 3 groups of simulation
        dfs = []
        for i in [1, 2, 3]:

            df_study_gp = df_study.query(f"group == {i}").copy()
            df_test_gp = df_test.query(f"group == {i}").copy()
            mode = "Recog-CR"
            design = f"S1G{i}"
            nitems = 4 * 48

            # Run model
            param_dict.update(nitems_in_accumulator=nitems, rec_time_limit=10000)
            df_simu, _, _ = cmr.run_success_multi_sess(simuS1_group_params(param_dict, i), df_study_gp, df_test_gp, sem_mat, mode=mode, design=design, disable_tqdm=True)
            df_simu["test"] = df_test_gp["test"]
            df_simu = df_simu.merge(df_test_gp, on=["session", "list", "test", "test_itemno1", "test_itemno2"])
            dfs.append(df_simu)

        # Score the model's behavioral stats as compared with the true data
        with open("../../Analysis/simuS1_recog_cr/data/simuS1_gt.json") as f:
            _gt = json.load(f)

        # HR and FAR from p_yes, as in simuS2: exact given the earlier responses. Recall and Q from the sampled responses
        def score(c):
            stats_mean, err = _simuS1_stats([apply_recall_filter(df, c) for df in dfs], _gt, resp="p_yes")
            return err, stats_mean

        c_rec, (err, stats_mean) = fit_recall_filter(score, c_rec)

        # Flat HR and FAR over the recognition test
        err += FLAT_WEIGHT * _simuS1_flat(dfs, _gt)

        # Apply some constraints that pair FAR should not be 0
        if stats_mean[1, 2] < 0.01:
            err += 1
        cmr_stats = {"err": err, "params": param_vec, "c_thresh_rec": c_rec, "stats": stats_mean}

        if return_df:
            return err, cmr_stats, df_simu


    ## SIMUS2 ##
    elif simu_name == "S2":

        # Run model
        df_simu, _, _ = cmr.run_success_multi_sess(param_dict, df_study, df_test, sem_mat, mode="Recog-Recog", disable_tqdm=True)
        df_simu["test"] = df_test["test"]
        df_simu = df_simu.merge(df_test, on=["session", "list", "test", "test_itemno1", "test_itemno2"])

        # Score the model's behavioral stats as compared with the true data
        with open("../../Analysis/simuS2_recog_recog/data/simuS2_gt.json") as f:
            _gt = json.load(f)

        # Yes rates from p_yes. The sampled responses do change later memory here (learn_while_retrieving), but p_yes is
        # exact given the earlier responses, so its mean has the same expected value as the sampled rate, with less noise
        stats_mean, err = _simuS2_stats(df_simu, _gt, resp="p_yes")

        # Flat HR and FAR over each test
        err += SIMUS2_FLAT_WEIGHT * _simuS2_flat(df_simu, _gt)

        # Apply some constraints that HR should not be too high
        if np.any(stats_mean[:, :2] > 0.98):
            err += 100

        cmr_stats = {"err": err, "params": param_vec, "stats": stats_mean}

    else:
        raise ValueError(f"Unknown simu_name: {simu_name!r}")

    # The PSO would never move a particle again whose first error is NaN or inf
    if not np.isfinite(err):
        err = cmr_stats["err"] = _TIMEOUT_PENALTY
    return err, cmr_stats
