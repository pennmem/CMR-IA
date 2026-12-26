"""Registry of the Analysis data files that each simulation is fitted to."""

from pathlib import Path
import numpy as np
import pandas as pd

# Analysis folder, resolved from this file so the working directory does not matter
ANAL_DIR = Path(__file__).resolve().parents[2] / "Analysis"
WORDPOOL_SMAT = ANAL_DIR / "wordpools" / "ltp_FR_similarity_matrix.npy"

# simu name -> (Analysis folder, file prefix, has study file, has own smat: True for <prefix>_smat.npy, or another file name)
SIMU_DATA = {
    "1": ("simu1_recog_recsim", "simu1", False, True),
    "2": ("simu2_recog_conti", "simu2", True, True),
    "2b": ("simu2b_recog_assoc_conti", "simu2b", True, True),
    "3": ("simu3_recog_forget", "simu3", False, False),
    "4": ("simu4_recog_wfe", "simu4", True, True),
    "4lsa": ("simu4_recog_wfe", "simu4", True, "simu4_smat_lsa.npy"),
    "4base": ("simu4_recog_wfe", "simu4", True, True),
    "4shift": ("simu4_recog_wfe", "simu4", True, True),
    "4attn": ("simu4_recog_wfe", "simu4", True, True),
    "5": ("simu5_cr_rec", "simu5", True, False),
    "6a": ("simu6a_cr_recsym", "simu6a", True, False),
    "6b": ("simu6b_cr_sym", "simu6b", True, False),
    "7": ("simu7_cr_pliili", "simu7", True, False),
    "8": ("simu8_cr_sim", "simu8", True, True),
    "S1": ("simuS1_recog_cr", "simuS1", True, False),
    "S2": ("simuS2_recog_recog", "simuS2", True, False),
}


# Paths of the data folder and the study, test and smat files of one simulation
def data_dir(simu):
    return ANAL_DIR / SIMU_DATA[simu][0] / "data"


def data_files(simu):
    _, prefix, has_study, own_smat = SIMU_DATA[simu]
    d = data_dir(simu)
    study = d / f"{prefix}_study.parquet" if has_study else None
    test = d / f"{prefix}_test.parquet"
    smat = d / (f"{prefix}_smat.npy" if own_smat is True else own_smat) if own_smat else WORDPOOL_SMAT
    return study, test, smat


# Load the study and test DataFrames and the semantic matrix of one simulation
def load_simu_data(simu):
    study, test, smat = data_files(simu)
    df_study = pd.read_parquet(study) if study is not None else None
    return df_study, pd.read_parquet(test), np.load(smat)
