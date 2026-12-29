"""Human P(correct) and P(intrusion) by quarter of the cued-recall test, for simu7 (Davis) and simu8 (Pantelis, Experiment 1). Writes cr_position_gt.json."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio

FITS_DIR = Path(__file__).resolve().parent
ANAL_DIR = FITS_DIR.parent


# Mean over subjects, with SD and SE, of a rate in each quarter of the 8 test positions
def quarters(df, col):
    rate = df.assign(q=(df["pos"] - 1) // 2).groupby(["subject", "q"])[col].mean().unstack()
    return {"mean": rate.mean().tolist(), "sd": rate.std(ddof=0).tolist(), "se": rate.sem().tolist()}


# Davis: positions 9-12 test four of the pairs again, so only positions 1-8 count; list 1 is dropped as in simu7_Davis.py
def davis():
    rows, d = [], ANAL_DIR / "simu7_cr_pliili" / "data"
    for f in sorted((d / "original_test").glob("*.mat")):
        test, study = sio.loadmat(f)["theinfomatrix"], sio.loadmat(d / "original_study" / f.name)["studymatrix"]
        for l in range(1, test.shape[2]):
            studied = set(study[:, :, : l + 1].ravel())
            assert len(set(test[:8, 2, l])) == 8, "the first 8 tests must be 8 different pairs"
            for k, (cue, resp, correct) in enumerate(test[:8, [0, 1, 5], l]):
                rows.append((f.stem, k + 1, correct == 1, correct != 1 and resp in studied and resp != cue))
    return pd.DataFrame(rows, columns=["subject", "pos", "correct", "intrusion"])


# Pantelis: every block tests the 8 pairs once; an intrusion is a name of another studied face, as in simu8_Pantelis.py
def pantelis():
    ev = sio.loadmat(ANAL_DIR / "simu8_cr_sim" / "data" / "original_experiments" / "Experiment1" / "Experiment1.mat")["events"][:, 0]
    num = lambda r, k: float(np.array(r[k]).squeeze()) if np.array(r[k]).size == 1 else np.nan
    df = pd.DataFrame([[str(np.array(r["subject"]).squeeze())] + [num(r, k) for k in ("typeevent", "halfnum", "blocknum", "trialnum", "face", "iscorrect", "intrusion", "distance")] for r in ev],
                      columns=["subject", "type", "half", "block", "trial", "face", "correct", "intr", "distance"])
    test, rec = df[df["type"] == 2].copy(), df[df["type"] == 3]
    key = ["subject", "half", "block", "face"]
    test["pos"] = test.groupby(key[:3]).cumcount() + 1
    ili = rec[(rec["intr"] == 0) & (rec["correct"] == 0) & (rec["distance"] > 0)][key].drop_duplicates().assign(intrusion=1.0)
    test = test.merge(ili, on=key, how="left").fillna({"intrusion": 0.0})
    assert test["pos"].max() == 8 and not test.duplicated(key).any()
    return test


if __name__ == "__main__":
    out = {}
    for simu, df in (("7", davis()), ("8", pantelis())):
        out[simu] = {"n_subject": int(df["subject"].nunique()), "correct": quarters(df, "correct"), "intrusion": quarters(df, "intrusion")}
        print(simu, df.groupby("pos")[["correct", "intrusion"]].mean().round(3).T.to_string())
        print({k: np.round(v["mean"], 3).tolist() if isinstance(v, dict) else v for k, v in out[simu].items()})
    (FITS_DIR / "cr_position_gt.json").write_text(json.dumps(out, indent=1))
