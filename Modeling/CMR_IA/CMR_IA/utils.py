import os
import json
import hashlib
from pathlib import Path
import numpy as np
import scipy.io


def source_files(folder=None):
    """
    The CMR_IA source files (.py and .pyx) in folder, by name. Default folder: the imported (installed) package.
    """
    folder = Path(folder) if folder is not None else Path(__file__).resolve().parent
    return {f.name: f for f in sorted([*folder.glob("*.py"), *folder.glob("*.pyx")])}


def source_hash(folder=None):
    """
    SHA-256 over the names and contents of the CMR_IA source files in folder (default: the installed package).
    Compare the installed package with the repo copy to catch a forgotten reinstall.
    """
    h = hashlib.sha256()
    for name, f in source_files(folder).items():
        h.update(name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def make_params(source_coding=False):
    """
    Returns a dictionary containing all parameters that need to be defined in order for CMR to run. Can be used as a template for the "params" input. [Modified]

    :param source_coding: If True, parameter dictionary will contain the parameters required for the source coding version of the model. If False, the dictionary will only condain parameters required for the base version of the model.
    """
    param_dict = {
        # Beta parameters
        "beta_enc": None,  # Beta for encoding (Must set explicitly)
        "beta_rec": None,  # Beta for recall
        "beta_cue": None,  # Beta for cue [CMR-IA]
        "beta_rec_post": 0.,  # Beta for post-recall (Defaults to 0)
        "beta_distract": 0.,  # Beta for distractor task (Defaults to 0)
        "beta_enc_inpair": None,  # Beta for drift within pairs, not used [CMR-IA]

        # Semantic parameters
        "s_fc": 0.,  # Semantic scaling in feature-to-context associations (Defaults to 0)
        "s_cf": 0.,  # Semantic scaling in context-to-feature associations (Defaults to 0)
    
        # Primacy parameters
        "phi_s": 0.,  # Scaling (Defaults to 0)
        "phi_d": 0.,  # Exponential decay rate (Defaults to 0)
        
        # Elevated-attention parameters [CMR-IA]
        "psi_s": 0.,  # Slope with sem_mean (Defaults to 0)
        "psi_c": 1.,  # Intercept (Defaults to 1)
        
        # Other encoding parameters [CMR-IA]
        "d_assoc": None,  # Direct association, not used
        "use_new_context": True,  # Whether to use updated context for learning (Defaults to True, False to be consistent with CMR2)

        # Recognition parameters [CMR-IA]
        "use_flexible_thresh": True,  # Whether to use flexible recognition threshold (Defaults to True)
        "thresh_rate": 0.1,  # thresh_ref 0: update rate of the running csim mean that sets the flexible threshold, m <- m + thresh_rate * (csim - m); thresh_ref 2: part of the start-plateau difference that is left after each test position (Defaults to 0.1)
        "thresh_ref": 0,  # Reference for the flexible threshold: 0 running csim mean (thresh_rate), 1 list context (mean match of the studied items with the current context), 2 none, the criterion goes from a start value to a plateau, crit(t) = c_thresh + (c_start - c_thresh) * thresh_rate^(t - 1) (Defaults to 0)
        "thresh_window": None,  # thresh_ref 1 in continuous recognition: only items studied within this many lags count (None: whole list)
        "c_thresh_itm": 1.,  # Threshold constant for item recognition: a multiple of the reference csim, or under thresh_ref 2 the plateau criterion in csim units (Defaults to 1)
        "c_thresh_assoc": 1.,  # Threshold constant for associative recognition (Defaults to 1)
        "c_thresh_assoc_g3": None,  # simuS1 only: c_thresh_assoc of group 3 (rearranged lures), set by simuS1_group_params (None: the same as group 2)
        "c_start_itm": None,  # thresh_ref 2: item criterion at the first test position, in csim units like the plateau c_thresh_itm (None: no start phase)
        "c_start_assoc": None,  # thresh_ref 2: the same for associative recognition, with the plateau c_thresh_assoc
        "c_s": 0.,  # Criteria-shift slope with sem_mean (Defaults to 0): the item criterion is (c_s * sem_mean + c_thresh_itm) times the reference csim, or under thresh_ref 2 the start -> plateau curve times 1 + c_s * (sem_mean - its mean over the pool)
        "thresh_sigma": 0.,  # SD of the Gaussian threshold noise, drawn on every recognition decision; its unit is set by thresh_noise (Defaults to 0)
        "thresh_noise": 0,  # SD of the threshold noise: 0 fixed, thresh_sigma; 1 relative to the criterion, thresh_sigma * |crit|; 2 relative to the csim of the probe, thresh_sigma * |csim| (Defaults to 0)
        "seed_offset": 0,  # Added to every session's random seed; change it to evaluate on other noise draws (Defaults to 0)
        
        # Recall parameters
        "kappa": None,
        "eta": None,
        "omega": None,
        "alpha": None,
        "lamb": None,
        "c_thresh_rec": None,  # Constant threshold of the recall filter, in csim units
        "ban_recall": None,  # List of item ID numbers (as in pres_mat) that should not be recalled [CMR-IA]
        
        # Timing & recall settings
        "rec_time_limit": 60000.,  # Duration of recall period (in ms) (Defaults to 60000)
        "dt": 10,  # Number of milliseconds to simulate in each loop of the accumulator (Defaults to 10)
        "nitems_in_accumulator": 50,  # Number of items in accumulator (Defaults to 50)
        "max_recalls": 50,  # Maximum recalls allowed per trial (Defaults to 50)
        "learn_while_retrieving": False,  # Whether associations should be learned during recall (Defaults to False)
    }

    # If not using source coding, set up 2 associative scaling parameters (gamma)
    if not source_coding:
        param_dict["gamma_fc"] = 0.  # Gamma FC (Defaults to 0)
        param_dict["gamma_cf"] = 0.  # Gamma CF (Defaults to 0)

    # If using source coding, add an extra beta parameter and set up 8 associative scaling parameters
    else:
        param_dict["beta_source"] = None  # Beta source

        param_dict["L_FC_tftc"] = None  # Scale of items reinstating past temporal contexts (Recommend setting to gamma FC)
        param_dict["L_FC_sftc"] = 0  # Scale of sources reinstating past temporal contexts (Defaults to 0)
        param_dict["L_FC_tfsc"] = None  # Scale of items reinstating past source contexts (Recommend setting to gamma FC)
        param_dict["L_FC_sfsc"] = 0  # Scale of sources reinstating past source contexts (Defaults to 0)

        param_dict["L_CF_tctf"] = None  # Scale of temporal context cueing past items (Recommend setting to gamma CF)
        param_dict["L_CF_sctf"] = None  # Scale of source context cueing past items (Recommend setting to gamma CF or fitting as gamma source)
        param_dict["L_CF_tcsf"] = 0  # Scale of temporal context cueing past sources (Defaults to 0, since model does not recall sources)
        param_dict["L_CF_scsf"] = 0  # Scale of source context cueing past sources (Defaults to 0, since model does not recall sources)

    return param_dict


def load_params(simu_name=None, params_path=None, fixed_params=None):
    """Load fitted parameters for a simulation. fixed_params is an optional dict of overrides applied after loading.

    At least one of simu_name or params_path must be provided.
    If simu_name is given, the JSON keys are validated against what_to_fit for that simulation.
    If params_path is None, defaults to data/simu{simu_name}_params.json relative to the caller's cwd.
    """
    if simu_name is None and params_path is None:
        raise ValueError("At least one of simu_name or params_path must be provided.")

    # Read fitted params
    if params_path is None:
        params_path = f"data/simu{simu_name}_params.json"
    with open(params_path, "r") as f:
        fitted_params = json.load(f)

    # Check what to fit
    if simu_name is not None:
        from CMR_IA.fitting import make_boundary
        _, _, what_to_fit = make_boundary(simu_name)
        json_keys = set(fitted_params.keys())
        expected_keys = set(what_to_fit)
        if json_keys != expected_keys:
            extra = json_keys - expected_keys
            missing = expected_keys - json_keys
            msg = f"JSON keys do not match what_to_fit for simu '{simu_name}'."
            if extra:
                msg += f" Extra keys: {extra}."
            if missing:
                msg += f" Missing keys: {missing}."
            raise ValueError(msg)

    # Load into full params, with the fixed settings of the simulation under the fitted values
    params = make_params()
    if simu_name is not None:
        from CMR_IA.fitting import fixed_params as simu_fixed_params
        params.update(simu_fixed_params(simu_name))
    params.update(fitted_params)

    # Apply fixed params
    if fixed_params is not None:
        params.update(fixed_params)

    return params


def load_pres(path):
    """
    Loads matrix of presented items from a .txt file, a .json behavioral data, file, or a .mat behavioral data file. Uses numpy's loadtxt function, json's load function, or scipy's loadmat function, respectively. [Unchanged from CMR2]

    :param path: The path to a .txt, .json, or .mat file containing a matrix where item (i, j) is the jth word presented on trial i.

    :returns: A 2D array of presented items.
    """
    if os.path.splitext(path) == ".txt":
        data = np.loadtxt(path)
    elif os.path.splitext(path) == ".json":
        with open(path, "r") as f:
            data = json.load(f)
            data = data["pres_nos"] if "pres_nos" in data else data["pres_itemnos"]
    elif os.path.splitext(path) == ".mat":
        data = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)["data"].pres_itemnos
    else:
        raise ValueError("Can only load presented items from .txt, .json, and .mat formats.")
    return np.atleast_2d(data)


def split_data(pres_mat, identifiers, source_mat=None):
    """
    If data from multiple subjects or sessions are in one matrix, separate out the data into separate presentation and source matrices for each unique identifier. [Unchanged from CMR2]

    :param pres_mat: A 2D array of presented items from multiple consolidated subjects or sessions.
    :param identifiers: A 1D array with length equal to the number of rows in pres_mat, where entry i identifies the subject/session/etc. to which row i of the presentation matrix belongs.
    :param source_mat: (Optional) A trials x serial positions x nsources array of source information for each presented item in pres_mat.

    :returns: A list of presented item matrices (one matrix per unique identifier), an array of the unique identifiers, and a list of source information matrices (one matrix per subject, None if no source_mat provided).
    """
    pres_mat = np.array(pres_mat)
    if source_mat is not None:
        source_mat = np.atleast_3d(source_mat)

    unique_ids = np.unique(identifiers)

    data = []
    sources = None if source_mat is None else []
    for i in unique_ids:
        mask = identifiers == i
        data.append(pres_mat[mask, :])
        if source_mat is not None:
            sources.append(source_mat[mask, :, :])

    return data, unique_ids, sources


def param_vec_to_dict(param_vec, simu_name):
    from CMR_IA.fitting import make_boundary, fixed_params
    param_dict = make_params()
    param_dict.update(fixed_params(simu_name))
    _, _, what_to_fit = make_boundary(simu_name)
    for name, value in zip(what_to_fit, param_vec):
        param_dict[name] = value
    return param_dict


def wmse(y_true, y_pred, y_std):
    return np.sum((y_true - y_pred) ** 2 / y_std**2)


def Yule_Q(A, B, C, D):
    return (A * D - B * C) / (A * D + B * C)