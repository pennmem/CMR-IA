from __future__ import print_function
import math
import time
import numpy as np
from tqdm import tqdm
from libc.math cimport log, sqrt
cimport numpy as np
cimport cython
from CMR_IA.utils import split_data


# ---------- Cython Functions ---------- #

# Portable xorshift64 RNG — fixed algorithm, identical output on every platform/OS [CMR-IA]
cdef unsigned long long _xorshift_state = 1

cdef inline unsigned long long splitmix64(unsigned long long x):
    # Scramble a seed into a well-mixed 64-bit value (SplitMix64), so nearby seeds give unrelated streams [CMR-IA]
    cdef unsigned long long z = x + 0x9E3779B97F4A7C15ULL
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL
    return z ^ (z >> 31)

cdef inline void seed_xorshift(unsigned long long s):
    global _xorshift_state
    s = splitmix64(s)
    _xorshift_state = s if s != 0 else 1  # state must never be 0

cdef inline unsigned long long xorshift64():
    global _xorshift_state
    _xorshift_state ^= _xorshift_state << 13
    _xorshift_state ^= _xorshift_state >> 7
    _xorshift_state ^= _xorshift_state << 17
    return _xorshift_state

cdef double random_uniform():
    return (xorshift64() >> 11) * (1.0 / 9007199254740992.0)


# Credit to "senderle" for the cython random number generation functions used below. Original code can be found at:
# https://stackoverflow.com/questions/42767816/what-is-the-most-efficient-and-portable-way-to-generate-gaussian-random-numbers
@cython.cdivision(True)
cdef double random_gaussian():
    cdef double x1, x2, w
    w = 2.0
    while (w >= 1.0):
        x1 = 2.0 * random_uniform() - 1.0
        x2 = 2.0 * random_uniform() - 1.0
        w = x1 * x1 + x2 * x2

    w = ((-2.0 * log(w)) / w) ** 0.5
    return x1 * w


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void assign_random_gaussian_pair(double[:] out, int assign_ix):
    cdef double x1, x2, w
    w = 2.0
    while (w >= 1.0):
        x1 = 2.0 * random_uniform() - 1.0
        x2 = 2.0 * random_uniform() - 1.0
        w = x1 * x1 + x2 * x2

    w = sqrt((-2.0 * log(w)) / w)
    out[assign_ix] = x1 * w
    out[assign_ix + 1] = x2 * w  # fixed! [CMR-IA]


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void fill_randn(double[:] out, Py_ssize_t n):
    # Fill out[:n] with standard normal draws in place (no allocation, for use inside loops) [CMR-IA]
    cdef Py_ssize_t i
    for i in range(n // 2):  # Int division ensures trailing index if n is odd.
        assign_random_gaussian_pair(out, i * 2)
    if n % 2 == 1:
        out[n - 1] = random_gaussian()


cdef cython_randn(int n):
    np_result = np.zeros(n, dtype="f8", order="C")
    cdef double[:] result = np_result
    fill_randn(result, n)

    return result


# ---------- Data Preparation ---------- #

def prep_sem_mat(sem_mat):
    """
    Prepares a semantic similarity matrix for CMR. It does not depend on the session, so prepare it once and pass both outputs to every CMR object.

    :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool.

    :returns: A float32 copy of sem_mat with a zero diagonal, and a 1D array of each word's average similarity with all other words.
    [CMR-IA]
    """
    sem_mat = np.array(sem_mat, dtype=np.float32)
    np.fill_diagonal(sem_mat, 0)
    sem_mean = np.sum(sem_mat, axis=1) / (np.shape(sem_mat)[1] - 1)
    return sem_mat, sem_mean


def split_sessions(df, cols, sessions):
    """
    Splits columns of a DataFrame by its "session" column in one pass.

    :param df: DataFrame with a "session" column.
    :param cols: Column name (gives 1D arrays) or list of column names (gives 2D arrays).
    :param sessions: Sorted 1D array of the session numbers to extract.

    :returns: A list with one array per session, holding the rows of that session in their order in df.
    [CMR-IA]
    """
    values = df[cols].to_numpy()
    sess = df["session"].to_numpy()
    order = np.argsort(sess, kind="stable")
    sess_sorted = sess[order]
    starts = np.searchsorted(sess_sorted, sessions, side="left")
    ends = np.searchsorted(sess_sorted, sessions, side="right")
    return [values[order[lo:hi]] for lo, hi in zip(starts, ends)]


# ---------- Main Model ---------- #

class CMR(object):

    def __init__(self, params, pres_mat, sem_mat,
                 source_mat=None, rec_mat=None, ffr_mat=None, cue_mat=None,
                 mode="IFR", design=None, seed=12345, sem_mean=None):
        """
        Initializes a CMR object and prepares it to simulate the session defined by pres_mat.

        :param params: Dictionary of model parameters and settings for the simulation. Use CMR_IA.make_params() to get a template dictionary.
        :param pres_mat: 2D array specifying the ID numbers of words presented to the model on each trial. Row i, column j holds the ID number of the jth word on the ith trial. ID numbers range from 1 to N (number of words in sem_mat). 0s are treated as padding and ignored. If presenting word pairs, use a 3D array with the length of the third dimension equals to 2.
        :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool. The order of words must match the word ID numbers, with scores for word k located along row k-1 and column k-1.
        :param source_mat: 3D array of source features for each presented word. One row per trial, one column per serial position, and the third dimension for the number of source features. Cell (i, j, k) contains the kth source feature of the jth item on list i. If None, no source features are used.
        :param rec_mat: 2D array of ID numbers of words recalled by real subjects in a free recall phase on each trial. Rows correspond to pres_mat.
        :param ffr_mat: 1D array of ID numbers of words recalled by real subjects in a final free recall phase.
        :param cue_mat: 1D array of ID numbers of words presented to the model in recognition and cued recall. If presenting word pairs, use a 2D array with the length of the second dimension equals to 2.
        :param mode: String indicating the task and mode to simulate.
            - Free recall: "IFR" (immediate), "DFR" (delayed).
            - Cued recall: "CRNormal" (cued recall in final stage).
            - Recognition: "RecogNormal" (recognition in final stage), "RecogContinuous" (continuous recognition).
            - Successive tests: "Recog-Recog", "Recog-CR", "CR-Recog", "CR-CR".
        :param design: String indicating the experimental design variant. "Hockley" for Hockley's variation of continuous recognition (mode="RecogContinuous"), "Osth" for Osth's associative recognition paradigm (mode="RecogNormal"). None uses the standard paradigm.
        :param sem_mean: If given, sem_mat and sem_mean are taken as the two outputs of prep_sem_mat(), which saves preparing the full matrix again for every session. If None, sem_mat is prepared here.
        [CMR2->CMR-IA]
        """
        ##########
        #
        # Set up model parameters and presentation data
        #
        ##########

        # Dictionary of model parameters
        self.params = params

        # Presented item ID numbers (trial x serial position)
        self.pres_nos = np.array(pres_mat, dtype=np.int16)

        # Semantic similarity matrix (e.g. Word2vec, LSA, WAS) with a zero diagonal, and each item's
        # average semantic association with other items (for attention and criteria shift) [CMR-IA]
        if sem_mean is None:
            sem_mat, sem_mean = prep_sem_mat(sem_mat)
        self.sem_mean = sem_mean

        # Input cue mat [CMR-IA]
        if cue_mat is None:
            self.have_cue = False
        else:
            self.have_cue = True
            self.cues_nos = np.array(cue_mat, dtype=np.int16)
        
        # Input recall mat [CMR-IA]
        if rec_mat is None:
            self.have_rec = False
        else:
            self.have_rec = True
            self.rec_nos = np.array(rec_mat, dtype=np.int16)
        
        # Input final free recall mat [CMR-IA]
        if ffr_mat is None:
            self.have_ffr = False
        else:
            self.have_ffr = True
            self.ffr_nos = np.array(ffr_mat, dtype=np.int16)
        
        # Input source
        if source_mat is None:
            self.nsources = 0
        else:
            self.sources = np.atleast_3d(source_mat).astype(np.float32)
            self.nsources = self.sources.shape[2]
            if self.sources.shape[0:2] != self.pres_nos.shape[0:2]:
                raise ValueError("Source matrix must have the same number of rows and columns as the presented item matrix.")
        
        # Input mode [CMR-IA]
        if mode not in ("IFR", "DFR", "CRNormal", "RecogNormal", "RecogContinuous", "Recog-Recog", "Recog-CR", "CR-Recog", "CR-CR"):
            raise ValueError("Mode %s is invalid." % mode)
        if mode not in ("IFR", "DFR") and cue_mat is None:
            raise ValueError("Mode %s requires a cue matrix." % mode)
        self.mode = mode

        # Input design [CMR-IA]
        if design is not None and design not in ("Osth", "EXP1", "Hockley", "S1G1", "S1G2", "S1G3"):
            raise ValueError("Design %s is invalid." % design)
        _design_mode_map = {"Osth": "RecogNormal", "EXP1": "RecogContinuous", "Hockley": "RecogContinuous", "S1G1": "Recog-CR", "S1G2": "Recog-CR", "S1G3": "Recog-CR"}
        if design is not None and mode != _design_mode_map[design]:
            raise ValueError("Design %s requires mode='%s', got '%s'." % (design, _design_mode_map[design], mode))
        self.design = design

        # Validate parameters
        self._validate_parameters()

        # Determine the number of lists and the maximum list length (how many words or word-pairs)
        self.nlists = self.pres_nos.shape[0]
        self.max_list_length = self.pres_nos.shape[1]

        # Initialize the number of extra distractor [CMR-IA]
        self.extra_distract = 0

        # Create arrays of sorted and unique (nonzero) items [CMR-IA]
        self.pres_nonzero_mask = self.pres_nos > 0
        self.pres_nos_nonzero = self.pres_nos[self.pres_nonzero_mask]
        self.all_nos = self.pres_nos_nonzero
        if self.have_rec:
            self.rec_nonzero_mask = self.rec_nos > 0
            self.rec_nos_nonzero = self.rec_nos[self.rec_nonzero_mask]
            self.all_nos = np.concatenate((self.all_nos, self.rec_nos_nonzero), axis=None)
        if self.have_ffr:
            self.ffr_nonzero_mask = self.ffr_nos > 0
            self.ffr_nos_nonzero = self.ffr_nos[self.ffr_nonzero_mask]
            self.all_nos = np.concatenate((self.all_nos, self.ffr_nos_nonzero), axis=None)
            self.extra_distract += 1
        if self.have_cue:
            self.cues_nonzero_mask = self.cues_nos > 0
            self.cues_nos_nonzero = self.cues_nos[self.cues_nonzero_mask]
            self.all_nos = np.concatenate((self.all_nos,self.cues_nos_nonzero), axis=None)
        self.all_nos_sorted = np.sort(self.all_nos)
        self.all_nos_unique = np.unique(self.all_nos_sorted)  # 1D, order in feature vector

        # Convert presented item and cue item ID numbers to indexes within the feature vector [CMR-IA]
        indexer_func = lambda x: np.where(x > 0, np.searchsorted(self.all_nos_unique, x), x)
        self.pres_indexes = indexer_func(self.pres_nos)
        if self.have_rec:
            self.rec_indexes = indexer_func(self.rec_nos)
        if self.have_ffr:
            self.ffr_indexes = indexer_func(self.ffr_nos)
        if self.have_cue:
            self.cues_indexes = indexer_func(self.cues_nos)
        
        # Cut down semantic matrix to contain only the items in the session
        self.sem_mat = sem_mat[np.ix_(self.all_nos_unique - 1, self.all_nos_unique - 1)]

        # Initialize phase
        self.phase = None

        # Learn while retrieving
        self.learn_while_retrieving = self.params["learn_while_retrieving"] if "learn_while_retrieving" in self.params else False

        ##########
        #
        # Set up context and feature vectors
        #
        ##########

        # Determine number of cells in each region of the feature/context vectors [CMR-IA]
        self.nitems_unique = len(self.all_nos_unique) 
        if self.mode in ("RecogNormal", "CRNormal"):  # for norm recog and norm cr
            self.extra_distract += self.nlists
        if self.mode in ("Recog-Recog", "Recog-CR", "CR-Recog", "CR-CR"):  # for successive tests
            self.extra_distract += 2*self.nlists
        if self.mode == "DFR":  # one extra distractor before each recall period if running DFR
            self.extra_distract += self.nlists
        self.ndistractors = self.nlists + self.extra_distract
        self.ntemporal = self.nitems_unique + self.ndistractors
        self.nelements = self.ntemporal + self.nsources

        # Create context and feature vectors
        self.f = np.zeros((self.nelements, 1), dtype=np.float32)
        self.c = np.zeros_like(self.f)
        self.c_old = np.zeros_like(self.f)
        self.c_in = np.zeros_like(self.f)

        ##########
        #
        # Set up weight matrices
        #
        ##########

        # Set up primacy scaling vector
        self.prim_vec = self.params["phi_s"] * np.exp(-1 * self.params["phi_d"] * np.arange(self.max_list_length)) + 1

        # Set up learning rate matrix for M_FC (dimensions are context x features)
        self.L_FC = np.empty((self.nelements, self.nelements), dtype=np.float32)
        if self.nsources == 0:
            # If no source, uniformly gamma_fc
            self.L_FC.fill(self.params["gamma_fc"])
        else:
            # Temporal Context x Item Features (items reinstating their previous temporal contexts)
            self.L_FC[:self.ntemporal, :self.ntemporal] = self.params["L_FC_tftc"]
            # Temporal Context x Source Features (sources reinstating previous temporal contexts)
            self.L_FC[:self.ntemporal, self.ntemporal:] = self.params["L_FC_sftc"]
            # Source Context x Item Features (items reinstating previous source contexts)
            self.L_FC[self.ntemporal:, :self.ntemporal] = self.params["L_FC_tfsc"]
            # Source Context x Source Features (sources reinstating previous source contexts)
            self.L_FC[self.ntemporal:, self.ntemporal:] = self.params["L_FC_sfsc"]

        # Set up learning rate matrix for M_CF (dimensions are features x context)
        self.L_CF = np.empty((self.nelements, self.nelements), dtype=np.float32)
        if self.nsources == 0:
            # If no source, uniformly gamma_cf
            self.L_CF.fill(self.params["gamma_cf"])
        else:
            # Item Features x Temporal Context (temporal context cueing retrieval of items)
            self.L_CF[:self.ntemporal, :self.ntemporal] = self.params["L_CF_tctf"]
            # Item Features x Source Context (source context cueing retrieval of items)
            self.L_CF[:self.ntemporal, self.ntemporal:] = self.params["L_CF_sctf"]
            # Source Features x Temporal Context (temporal context cueing retrieval of sources)
            self.L_CF[self.ntemporal:, :self.ntemporal] = self.params["L_CF_tcsf"]
            # Source Features x Source Context (source context cueing retrieval of sources)
            self.L_CF[self.ntemporal:, self.ntemporal:] = self.params["L_CF_scsf"]

        # Initialize weight matrices as identity matrices
        self.M_FC = np.identity(self.nelements, dtype=np.float32)
        self.M_CF = np.identity(self.nelements, dtype=np.float32)

        # Scale the semantic similarity matrix by s_fc (Healey et al., 2016) and s_cf (Lohnas et al., 2015)
        fc_sem_mat = self.params["s_fc"] * self.sem_mat
        cf_sem_mat = self.params["s_cf"] * self.sem_mat

        # Complete the pre-experimental associative matrices by layering on the scaled semantic matrices
        self.M_FC[:self.nitems_unique, :self.nitems_unique] += fc_sem_mat
        self.M_CF[:self.nitems_unique, :self.nitems_unique] += cf_sem_mat

        # Scale pre-experimental associative matrices by 1 - gamma
        self.M_FC *= 1 - self.L_FC
        self.M_CF *= 1 - self.L_CF

        #####
        #
        # Initialize leaky accumulator and recall variables
        #
        #####

        # Retrieval thresholds
        self.ret_thresh = np.ones(self.nitems_unique, dtype=np.float32)

        # Items that should not be recalled (necessary for simu8) [CMR-IA]
        if self.params["ban_recall"] is not None:
            ban_itemnos = np.atleast_1d(self.params["ban_recall"])
            self.ban_recall_idx = np.nonzero(np.isin(self.all_nos_unique, ban_itemnos))[0]
            self.ret_thresh[self.ban_recall_idx] = np.inf
        else:
            self.ban_recall_idx = None

        # Number of items in accumulator
        self.nitems_in_race = self.params["nitems_in_accumulator"]

        # Recalled items from each trial
        self.rec_items = []

        # Rectimes of recalled items from each trial
        self.rec_times = []

        # Calculate dt_tau and its square root based on dt
        self.params["dt_tau"] = self.params["dt"] / 1000.
        self.params["sq_dt_tau"] = np.sqrt(self.params["dt_tau"])

        ##########
        #
        # Initialize variables for tracking simulation progress
        #
        ##########

        # Current trial number (0-indexed)
        self.trial_idx = 0

        # Current serial position (0-indexed)
        self.serial_position = 0

        # Current distractor index
        self.distractor_idx = self.nitems_unique

        # Index of the first source feature
        self.first_source_idx = self.ntemporal

        # Set up random seed for reproducibility, shifted by seed_offset to draw other noise [CMR-IA]
        self.seed = int(seed) + int(self.params.get("seed_offset", 0))
        seed_xorshift(self.seed)

        # Intermediate measures for debugging [CMR-IA]
        self.recog_csims = []
        self.recog_threshs = []
        self.recog_crits = []
        self.recog_p_yes = []
        self.f_in_acc = []
        self.f_in_dif = []

        ##########
        #
        # Set up elevated-attention, criteria-shift, retrieval variability [CMR-IA]
        #
        ##########
        
        # Set up elevated-attention scaling vector for all itemno
        self.att_vec = self.params["psi_s"] * self.sem_mean + self.params["psi_c"]
        if self.nsources == 0:
            att_ceil = 1 / self.params["gamma_fc"]
        else:
            att_ceil = 1 / self.params["L_FC_tftc"]
        self.att_vec[self.att_vec > att_ceil] = att_ceil
        self.att_vec[self.att_vec < 0] = 0

        # Set up recognition threshold vector for all itemno, allowing criterion shifting for different items
        self.c_vec = self.params["c_s"] * self.sem_mean + self.params["c_thresh_itm"]

        # The same shift for thresh_ref 2: a factor on the whole start -> plateau curve, 1 for an item of average sem_mean.
        # crit = curve(t) * (1 + c_s * (sem_mean - mean)) has the form of the shift above, m * (c_s * sem_mean + c_thresh)
        self.c_gain = np.maximum(1 + self.params["c_s"] * (self.sem_mean - np.mean(self.sem_mean)), 0)

        # Set up random mechanism for threshold, seeded per session (a numpy stream, independent of the xorshift one)
        self.thresh_rng = np.random.default_rng(self.seed)
        self.thresh_sigma = self.params["thresh_sigma"]

        # Flexible threshold: one reference csim per threshold kind ("item", "assoc", "recall"), set when the test of
        # that kind starts. thresh_ref 1 recomputes it before every probe from the list context; thresh_ref 0, and the
        # recall kind under any setting, keep a running mean of past csims updated at rate thresh_rate. thresh_ref 2
        # has no reference: the criterion goes from a start value to a plateau over the test positions
        self.thresh_ref = int(self.params.get("thresh_ref", 0))
        assert self.thresh_ref in (0, 1, 2), "thresh_ref must be 0, 1 or 2."
        self.thresh_rate = self.params["thresh_rate"]
        self.thresh_noise = int(self.params.get("thresh_noise", 0))
        assert self.thresh_noise in (0, 1, 2), "thresh_noise must be 0, 1 or 2."
        self.ref_csims = {}
        self.thresh_steps = {}  # thresh_ref 2: test positions passed per kind (or the position the count starts at)
        self.c_shifts = {}  # thresh_ref 2: start minus plateau criterion per kind (0 without a start value)
        for kind, key in (("item", "itm"), ("assoc", "assoc")):
            c_start = self.params.get("c_start_" + key, None)
            self.c_shifts[kind] = 0. if c_start is None else c_start - self.params["c_thresh_" + key]
        self.seen_items = []  # only for thresh_ref 0 seeding
        self.seen_pairs = []  # only for thresh_ref 0 seeding
        self.studied_items = []
        self.studied_pairs = []
        self.thresh_window = self.params.get("thresh_window", None)  # lags covered by the list context, None = whole list
        if self.thresh_window is not None:
            self.thresh_window = int(self.thresh_window)
        assert self.thresh_window is None or (self.thresh_ref == 1 and self.mode == "RecogContinuous"), "thresh_window needs thresh_ref 1 and continuous recognition."
        if self.thresh_ref == 1:
            self._init_list_context()


    def _validate_parameters(self):
        """
        Validate required parameters.
        [CMR-IA]
        """
        # Always required
        for key in ["beta_enc", "beta_rec_post", "beta_distract", "s_fc", "s_cf", "phi_s", "phi_d", "psi_s", "psi_c", "c_s", "thresh_sigma", "thresh_rate"]:
            assert self.params[key] is not None, "params['%s'] must be set." % key

        # Source specific / gamma
        if self.nsources == 0:
            for key in ["gamma_fc", "gamma_cf"]:
                assert self.params[key] is not None, "params['%s'] must be set when not using source coding." % key
        else:
            for key in ["beta_source", "L_FC_tftc", "L_FC_tfsc", "L_CF_tctf", "L_CF_sctf"]:
                assert self.params[key] is not None, "params['%s'] must be set when using source coding." % key
        
        # Recall specific
        if self.mode in ("IFR", "DFR") or "CR" in self.mode:
            for key in ["beta_rec", "kappa", "eta", "omega", "alpha", "lamb", "c_thresh_rec"]:
                assert self.params[key] is not None, "params['%s'] must be set for recall tasks." % key
            if "CR" in self.mode:
                for key in ["beta_cue"]:
                    assert self.params[key] is not None, "params['%s'] must be set for cued recall." % key

        # Recognition specific
        if "Recog" in self.mode:
            for key in ["beta_cue", "c_thresh_itm", "c_thresh_assoc"]:
                assert self.params[key] is not None, "params['%s'] must be set for recognition tasks." % key


    def _track_presentation(self, item_idx, studied):
        """
        Record a presented item or pair for the flexible threshold.
        seen_* track every probe; studied_* track only studied items/pairs (and feed the list context of thresh_ref 1).
        [CMR-IA]
        """
        is_pair = np.logical_not(np.isscalar(item_idx))
        items = tuple(item_idx) if is_pair else (item_idx,)

        # Everything ever shown (studied or cued), for thresh_ref 0 seeding
        for i in items:
            if i not in self.seen_items:
                self.seen_items.append(i)
        if is_pair and items not in self.seen_pairs:
            self.seen_pairs.append(items)

        # Studied items/pairs
        if studied:
            for i in items:
                if i not in self.studied_items:
                    self.studied_items.append(i)
                    if self.thresh_ref == 1:
                        self._add_list_item(i)
            if is_pair and items not in self.studied_pairs:
                self.studied_pairs.append(items)
                if self.thresh_ref == 1:
                    self._add_list_pair(*items)


    def _reset_studied_tracking(self):
        """
        Reset studied tracking at the start of a new list.
        [CMR-IA]
        """
        self.ref_csims = {}
        self.studied_items = []
        self.studied_pairs = []
        if self.thresh_ref == 1:
            self._reset_list_context()


    def _uses_running_mean(self, kind):
        """
        Whether a threshold kind uses the running-mean reference: always under thresh_ref 0, and for the recall kind,
        which has no list-context form yet.
        [CMR-IA]
        """
        return self.thresh_ref == 0 or kind == "recall"


    def _start_thresholds(self):
        """
        Start the flexible thresholds of every kind the current test uses.
        [CMR-IA]
        """
        assert not self.ref_csims, "thresholds already started."

        # Kinds by task and design
        if self.mode == "RecogNormal":
            kinds = ["assoc"] if self.design == "Osth" else ["item"]  # Osth only has rearranged probes
        elif self.mode == "RecogContinuous":
            if self.design == "EXP1":  # EXP1 has only item recognition
                kinds = ["item"]
            else:  # Hockley implemented through _maybe_start_conti_thresholds
                raise NotImplementedError
        elif self.mode in ["CRNormal", "CR-CR"]:  # cued recall tasks
            kinds = ["recall"]
        elif self.mode == "Recog-CR":
            if self.design == "S1G1":  # S1G1 is item + cued recall
                kinds = ["item", "recall"]
            elif self.design in ["S1G2", "S1G3"]:  # S1G2 and S1G3 are pair + cued recall
                kinds = ["assoc", "recall"]
            else:
                raise NotImplementedError
        elif self.mode == "Recog-Recog":  # S2
            kinds = ["item", "assoc"]
        else:
            raise NotImplementedError

        for kind in kinds:
            self._start_kind(kind)


    def _start_kind(self, kind, cur_pos=None):
        """
        Start the flexible threshold of one kind: seed its running mean, or mark it as started for the list-context
        reference (set before each probe) and for the start -> plateau criterion (whose test positions count from here).
        cur_pos is the presentation the start happens at (for Hockley seeding).
        [CMR-IA]
        """
        self.ref_csims[kind] = self._seed_running_mean(kind, cur_pos) if self._uses_running_mean(kind) else None

        # thresh_ref 2: test positions are probes of the kind in a study-test list, and trials in a continuous session
        # (from the test start in EXP1; from the session start in Hockley, where the tests of a kind start anywhere)
        if self.mode == "RecogContinuous":
            self.thresh_steps[kind] = 0 if self.design == "Hockley" else self.cur_pos
        else:
            self.thresh_steps[kind] = 0


    def _maybe_start_conti_thresholds(self, trial_idx):
        """
        Start the flexible thresholds partway through a continuous-recognition session.
        [CMR-IA]
        """
        if not self.params["use_flexible_thresh"]:
            return
        if self.design == "EXP1":  # for our Exp1, start at trial 21
            if trial_idx == 20:
                self._start_thresholds()
        elif self.design == "Hockley":  # for Hockley's experiment, start each kind at its own first valid test probe
            cue_idx = self.cues_indexes[trial_idx]
            if np.logical_not(np.isscalar(cue_idx)) and cue_idx[1] == -1:
                cue_idx = cue_idx[0].astype(int)
            if np.all(cue_idx >= 0):
                kind = "assoc" if np.logical_not(np.isscalar(cue_idx)) else "item"
                if kind not in self.ref_csims:
                    self._start_kind(kind, cur_pos=trial_idx)  # each position is one presentation
        else:
            raise NotImplementedError


    def _cue_rho(self, u):
        """
        Rho of a context update at rate beta_cue for an item whose c_in matches the current context by u.
        [CMR-IA]
        """
        b = self.params["beta_cue"]
        return np.sqrt(1 + b ** 2 * (u ** 2 - 1)) - b * u


    def _set_list_reference(self, kind):
        """
        Before a probe changes context, set the reference csim of a list-context kind (thresh_ref 1) from the current
        context. Other kinds, and kinds whose test has not started, are left unchanged.
        [CMR-IA]
        """
        if self.params["use_flexible_thresh"] and self.thresh_ref == 1 and kind in self.ref_csims and not self._uses_running_mean(kind):
            self.ref_csims[kind] = self._list_context_csim(kind)


    def _compute_threshold(self, kind, c_thresh, csim, gain=1.):
        """
        Return a recognition/recall threshold, its noise-free criterion and the SD of its noise:
        thresh = crit + noise, crit = c_thresh * m, noise ~ N(0, sd^2), with m the reference csim of the kind. sd is
        thresh_sigma (thresh_noise 0), thresh_sigma * |crit| (1) or thresh_sigma * |csim| (2).
        For a running-mean kind, then advance m <- m + thresh_rate * (csim - m).
        thresh_ref 2 (recognition kinds): crit = c_thresh + (c_start - c_plateau) * thresh_rate^(t - 1) at test position
        t, so c_thresh is the plateau criterion in csim units. gain is the criteria shift of the probed item, which
        multiplies this curve.
        [CMR-IA]
        """
        thresh_epsilon = self.thresh_rng.normal(0, self.thresh_sigma)
        if self.params["use_flexible_thresh"] and self.thresh_ref == 2 and kind in self.ref_csims and not self._uses_running_mean(kind):
            if self.mode == "RecogContinuous":
                step = self.cur_pos - self.thresh_steps[kind]
            else:
                step = self.thresh_steps[kind]
                self.thresh_steps[kind] += 1
            crit, sd = (c_thresh + self.c_shifts[kind] * self.thresh_rate ** step) * gain, self.thresh_sigma
        elif self.params["use_flexible_thresh"] and kind in self.ref_csims:
            crit, sd = self.ref_csims[kind] * c_thresh, self.thresh_sigma
        elif self.params["use_flexible_thresh"]:  # before the test starts (for EXP1), without noise
            crit, sd = 1, 0
        else:
            crit, sd = c_thresh, self.thresh_sigma
        if self.thresh_noise > 0:  # relative noise
            scale = abs(crit) if self.thresh_noise == 1 else abs(csim)
            sd *= scale
            thresh_epsilon *= scale
        thresh = crit + thresh_epsilon if sd > 0 else crit
        if kind in self.ref_csims and self._uses_running_mean(kind):
            self.ref_csims[kind] += self.thresh_rate * (csim - self.ref_csims[kind])
        return thresh, crit, sd


    # List-context reference (thresh_ref 1): kept up to date incrementally, so a probe costs one dot product

    def _init_list_context(self):
        """
        Set up the list context of thresh_ref 1: the normalized temporal c_in of every item (one column per item, as
        present_item computes it), kept in sync with M_FC by _sync_list_context, and empty list sums.
        [CMR-IA, thresh_ref 1]
        """
        x = self.M_FC[:self.ntemporal, :self.nitems_unique].astype(np.float64)
        norm = np.sqrt(np.sum(x ** 2, axis=0))
        self.lc_x = x / np.where(norm != 0, norm, 1)
        self._reset_list_context()


    def _reset_list_context(self):
        """
        Empty the list sums: v_item (sum of x over studied items), v_pair (sum of x over the words of studied pairs),
        and g (sum of x_a . x_b over studied pairs), with their counts and each word's pair partners.
        [CMR-IA, thresh_ref 1]
        """
        n = self.nitems_unique
        self.lc_in_item, self.lc_in_pair = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        self.lc_v_item, self.lc_v_pair = np.zeros(self.ntemporal), np.zeros(self.ntemporal)
        self.lc_n_item = self.lc_n_pair_words = self.lc_n_pairs = 0
        self.lc_g = 0.0
        self.lc_partners = {}


    def _add_list_item(self, i):
        """
        Add a newly studied item to the item sum.
        [CMR-IA, thresh_ref 1]
        """
        self.lc_in_item[i] = True
        self.lc_v_item += self.lc_x[:, i]
        self.lc_n_item += 1


    def _add_list_pair(self, a, b):
        """
        Add a newly studied pair: its new words to the pair-word sum, and x_a . x_b to g.
        [CMR-IA, thresh_ref 1]
        """
        for i in (a, b):
            if not self.lc_in_pair[i]:
                self.lc_in_pair[i] = True
                self.lc_v_pair += self.lc_x[:, i]
                self.lc_n_pair_words += 1
        self.lc_partners.setdefault(a, []).append(b)
        self.lc_partners.setdefault(b, []).append(a)
        self.lc_g += np.dot(self.lc_x[:, a], self.lc_x[:, b])
        self.lc_n_pairs += 1


    def _sync_list_context(self, cols):
        """
        After M_FC changed on the given item columns, update their normalized c_in and every list sum that holds them.
        Columns are updated one at a time, so a pair whose two words both changed gets the exact new x_a . x_b.
        [CMR-IA, thresh_ref 1]
        """
        for j in cols:
            new = self.M_FC[:self.ntemporal, j].astype(np.float64)
            norm = np.sqrt(np.dot(new, new))
            if norm != 0:
                new /= norm
            delta = new - self.lc_x[:, j]
            if self.lc_in_item[j]:
                self.lc_v_item += delta
            if self.lc_in_pair[j]:
                self.lc_v_pair += delta
            for p in self.lc_partners.get(j, ()):
                self.lc_g += np.dot(delta, self.lc_x[:, p])
            self.lc_x[:, j] = new


    def _list_context_csim(self, kind):
        """
        Reference csim from the list context: for items, the mean match u = c . v_list of the studied items; for pairs,
        the pair-probe formula rho(u) * u + beta_cue * g on the words of the studied pairs, with g the mean x_a . x_b.
        [CMR-IA, thresh_ref 1]
        """
        c = self.c[:self.ntemporal, 0]
        if self.thresh_window is not None:
            return self._window_context_csim(kind, c)
        if kind == "item":
            return float(np.dot(c, self.lc_v_item) / self.lc_n_item)
        u = np.dot(c, self.lc_v_pair) / self.lc_n_pair_words
        return float(self._cue_rho(u) * u + self.params["beta_cue"] * self.lc_g / self.lc_n_pairs)


    def _window_context_csim(self, kind, c):
        """
        Same reference as _list_context_csim, but only over the items/pairs studied within thresh_window lags of the
        current probe (a lag of L means L presentations between study and test), for designs that only test recent items.
        [CMR-IA, thresh_ref 1]
        """
        recent = self.pres_indexes[max(self.cur_pos - self.thresh_window - 1, 0):self.cur_pos, 0]
        recent = recent.reshape(len(recent), -1).astype(int)
        if kind == "assoc":
            recent = recent[np.all(recent >= 0, axis=1)]
        words = recent[recent >= 0]
        assert len(words) > 0, "Nothing studied within thresh_window, cannot set the reference csim."
        u = np.mean(np.dot(c, self.lc_x[:, words]))
        if kind == "item":
            return float(u)
        g = np.mean(np.sum(self.lc_x[:, recent[:, 0]] * self.lc_x[:, recent[:, 1]], axis=0))
        return float(self._cue_rho(u) * u + self.params["beta_cue"] * g)


    # Running-mean reference (thresh_ref 0, and the recall kind): only used to seed the running mean

    def _seed_running_mean(self, kind, cur_pos=None):
        """
        Starting value of the running csim mean for a given threshold kind: the average match of the old
        probes and of the lures a test of this kind can present, the two sets weighted equally, from the current context.
        cur_pos is the presentation the seeding happens at, needed by designs that match lags.
        [CMR-IA, thresh_ref 0]
        """
        old, lures = self._seed_probes(kind, cur_pos)
        assert len(old) > 0 and len(lures) > 0, "No old probes or lures, cannot seed csim mean."
        if kind == "item":
            csim_old, csim_lure = self._item_csims(old).mean(), self._item_csims(lures).mean()
        else:
            csim_old = self._pair_csims(old).mean()
            csim_lure = self._unseen_pair_csim_mean(lures) if lures.ndim == 1 else self._pair_csims(lures).mean()
        return float(0.5 * (csim_old + csim_lure))


    def _seed_probes(self, kind, cur_pos=None):
        """
        All old probes and lures a test of this kind can present, for seeding its threshold.
        Items are 1-D arrays of feature indices and pairs are (n, 2) arrays. Unseen-pair lures are returned as a
        1-D array of unseen items, standing for every ordered pair of two distinct ones.
        [CMR-IA, thresh_ref 0]
        """
        unseen = np.setdiff1d(np.arange(self.nitems_unique), np.array(self.seen_items, dtype=int))
        studied_pairs = np.array(self.studied_pairs, dtype=int).reshape(-1, 2)

        # Item probes: studied items against unseen items
        if kind == "item":
            if self.design == "Hockley":  # Hockley's item probes come from pairs studied at certain lags
                return self._get_Hockley_lag_pairs(cur_pos).ravel(), unseen
            return np.array(self.studied_items, dtype=int), unseen

        # Pair probes: studied pairs against the lures of each design
        old = self._get_Hockley_lag_pairs(cur_pos) if self.design == "Hockley" else studied_pairs
        if self.design == "Osth":  # rearranged pairs from pairs studied at lags 1-5, first word from the earlier pair
            lures = [[studied_pairs[i, fw], studied_pairs[i + lag, 1 - fw]] for lag in range(1, 6) for i in range(len(studied_pairs) - lag) for fw in (0, 1)]
        elif self.design == "Hockley":  # rearranged pairs from two consecutively studied pairs at the tested lags
            lures = []
            for pos in self._get_Hockley_lag_pos(cur_pos):
                prev_pos = np.flatnonzero(self.pres_indexes[:pos, 0, 0] >= 0)
                if len(prev_pos) == 0:
                    continue
                recent, prev = self.pres_indexes[pos, 0], self.pres_indexes[prev_pos[-1], 0]
                lures += [[recent[0], prev[1]], [prev[0], recent[1]]]
            if not lures:  # only at the earliest probes, where the smallest lag reaches back to position 0
                lures = [[studied_pairs[0, 0], studied_pairs[1, 1]], [studied_pairs[0, 1], studied_pairs[1, 0]]]
        elif self.design == "S1G3" or self.mode in ["CRNormal", "CR-CR"]:  # rearranged pairs from any two studied pairs
            n = len(studied_pairs)
            lures = [[studied_pairs[i, fw], studied_pairs[j, 1 - fw]] for i in range(n) for j in range(n) if i != j for fw in (0, 1)]
        else:  # unseen pairs
            return old, unseen
        return old, np.array(lures, dtype=int).reshape(-1, 2)


    def _probe_vectors(self, items):
        """
        Normalized temporal c_in of each item (one column per item), as present_item computes it, and its match u
        with the current context.
        [CMR-IA, thresh_ref 0]
        """
        x = self.M_FC[:self.ntemporal, items]
        norm = np.sqrt(np.sum(x ** 2, axis=0))
        x = x / np.where(norm != 0, norm, 1)
        u = np.dot(self.c[:self.ntemporal, 0], x)
        return x, u


    def _item_csims(self, items):
        """
        Match of each item probe with the current context, as in simulate_recog (no context update).
        [CMR-IA, thresh_ref 0]
        """
        return self._probe_vectors(items)[1]


    def _pair_csims(self, pairs):
        """
        Match of each pair probe, as in simulate_recog: the first word updates context at rate beta_cue and the
        second word's c_in is matched with the result, so csim = rho(u_first) * u_second + beta_cue * x_first . x_second.
        [CMR-IA, thresh_ref 0]
        """
        items, idx = np.unique(pairs, return_inverse=True)  # each word once, then index into its match and Gram matrix
        idx = idx.reshape(pairs.shape)
        x, u = self._probe_vectors(items)
        gram = np.dot(x.T, x)
        return self._cue_rho(u[idx[:, 0]]) * u[idx[:, 1]] + self.params["beta_cue"] * gram[idx[:, 0], idx[:, 1]]


    def _unseen_pair_csim_mean(self, items):
        """
        Mean pair-probe match over every ordered pair of two distinct items, in closed form (linear in the number of items).
        [CMR-IA, thresh_ref 0]
        """
        n = len(items)
        assert n > 1, "Not enough unseen items, cannot seed csim mean."
        x, u = self._probe_vectors(items)
        rho = self._cue_rho(u)
        total = rho.sum() * u.sum() - np.dot(rho, u) + self.params["beta_cue"] * (np.sum(x.sum(axis=1) ** 2) - np.sum(x ** 2))
        return total / (n * (n - 1))


    def _get_Hockley_lag_pos(self, cur_pos):
        """
        Find the positions studied at exactly the lags a probe at cur_pos could be tested at.
        A lag pins down one position, so lags are read off the design rather than being recorded.
        [CMR-IA, thresh_ref 0]
        """
        assert cur_pos is not None, "cur_pos is needed to derive the lag of a studied pair."
        lags = np.array([2, 4, 6, 8, 16])
        pos = cur_pos - lags[lags < cur_pos] - 1
        return pos[self.pres_indexes[pos, 0, 0] >= 0]


    def _get_Hockley_lag_pairs(self, cur_pos):
        """
        Get the pairs studied at exactly the lags a probe at cur_pos could be tested at.
        [CMR-IA, thresh_ref 0]
        """
        return self.pres_indexes[self._get_Hockley_lag_pos(cur_pos), 0]


    def present_item(self, item_idx, source=None, update_context=True, update_weights=True, use_new_context=False):
        """
        Presents a single item (or distractor) to the model by updating the feature vector. Options are provided to update context and the model's associative matrices after presentation.

        :param item_idx: Index of the cell within the feature vector to be activated by the presented item.
        :param source: If None, no source features are activated. If a 1D array, the source features in the feature vector are set to match the numbers in the source array.
        :param update_context: If True, the context vector updates after the feature vector is updated.
        :param update_weights: If True, the model's weight matrices update to strengthen the association between the presented item and the context state.
        :param use_new_context: If True, use the updated context vector to update the weight matrices (used in the paper). If False, use the old context vector (used in CMR2).
        [CMR2->CMR-IA]
        """
        ##########
        #
        # Activate item's features
        #
        ##########

        assert np.all(item_idx >= 0), "Item index must be greater than or equal to 0."
        paired_pres = np.logical_not(np.isscalar(item_idx))

        # Activate the presented item itself
        self.f.fill(0)
        self.f[item_idx] = 1

        # Activate the source feature(s) of the presented item
        if self.nsources > 0 and source is not None:
            self.f[self.first_source_idx:, 0] = np.atleast_1d(source)

        # Indexes of the active (nonzero) features. Every product with f below uses only these entries, which
        # gives the same result as the full product for any f and is much cheaper when f is sparse [CMR-IA]
        act = np.flatnonzero(self.f[:, 0])

        # Copy c_old [CMR-IA]
        self.c_old = self.c.copy()

        # Compute c_in = M_FC f
        self.c_in = np.dot(self.M_FC[:, act], self.f[act])

        # Normalize the temporal and source subregions of c_in separately
        norm_t = np.sqrt(np.sum(self.c_in[:self.ntemporal] ** 2))
        if norm_t != 0:
            self.c_in[:self.ntemporal] /= norm_t
        if self.nsources > 0:
            norm_s = np.sqrt(np.sum(self.c_in[self.ntemporal:] ** 2))
            if norm_s != 0:
                self.c_in[self.ntemporal:] /= norm_s

        ##########
        #
        # Update context
        #
        ##########

        if update_context:

            # Calculate rho for the temporal subregion
            c_dot_t = np.dot(self.c[:self.ntemporal].T, self.c_in[:self.ntemporal]).item()
            rho_t = math.sqrt(1 + self.beta ** 2 * (c_dot_t ** 2 - 1)) - self.beta * c_dot_t

            # Without sources, the whole vector is temporal: update context with one rho and one beta
            if self.nsources == 0:
                self.c = (np.float32(rho_t) * self.c_old) + (np.float32(self.beta) * self.c_in)

            # With sources, set beta and rho separately for the temporal and source subregions
            else:
                beta_vec = np.empty_like(self.c)
                beta_vec[:self.ntemporal] = self.beta
                beta_vec[self.ntemporal:] = self.beta_source
                rho_vec = np.empty_like(self.c)
                rho_vec[:self.ntemporal] = rho_t
                c_dot_s = np.dot(self.c[self.ntemporal:].T, self.c_in[self.ntemporal:]).item()
                rho_vec[self.ntemporal:] = math.sqrt(1 + self.beta_source ** 2 * (c_dot_s ** 2 - 1)) - self.beta_source * c_dot_s
                self.c = (rho_vec * self.c_old) + (beta_vec * self.c_in)

        ##########
        #
        # Update weight matrices [CMR-IA]
        #
        ##########

        if update_weights:

            # Context to associate with the features: updated c as in CMR-IA, or c_old as in CMR2
            n = self.nitems_unique
            c_learn = self.c[:n] if use_new_context else self.c_old[:n]

            # Active item features (the outer products of c and f are zero everywhere else)
            act_itm = act[act < n]
            f_itm = self.f[act_itm]

            # Only apply elevated-attention and primacy during encoding
            if self.phase == "encoding":
                fc_scale = np.mean(self.att_vec[self.all_nos_unique[item_idx] - 1])  # mean for pair presentation (not used)
                cf_scale = self.prim_vec[self.serial_position]
            else:
                fc_scale = cf_scale = 1

            # M_FC += L_FC * (c f^T) on the columns of the active features, M_CF += L_CF * (f c^T) on their rows
            self.M_FC[:n, act_itm] += self.L_FC[:n, act_itm] * np.dot(c_learn, f_itm.T) * fc_scale
            self.M_CF[act_itm, :n] += self.L_CF[act_itm, :n] * np.dot(f_itm, c_learn.T) * cf_scale

            # Direct association between pairs (not used)
            if paired_pres and self.params["d_assoc"] is not None:
                pair_assoc = self.params["d_assoc"] * np.dot(self.f, self.f.T)
                np.fill_diagonal(pair_assoc, 0)
                self.M_FC += self.L_FC * pair_assoc
                self.M_CF += self.L_CF * self.prim_vec[self.serial_position] * pair_assoc

            # Keep the list context of thresh_ref 1 in sync with the changed M_FC columns
            if self.thresh_ref == 1:
                self._sync_list_context(act_itm)


    def simulate_recall(self, time_limit=60000, max_recalls=np.inf):
        """
        Simulates a recall period starting from the current state of context.

        :param time_limit: Simulated duration of the recall period in milliseconds. Determines the number of cycles of the leaky accumulator before the recall period ends.
        :param max_recalls: Maximum number of retrievals (not overt recalls) the model is allowed to make. If this limit is reached, the recall period ends early. This setting prevents the model from consuming excessive runtime if its parameters cause it to make numerous recalls per trial.
        [CMR2]
        """
        cycles_elapsed = 0
        nrecalls = 0
        max_cycles = time_limit // self.params["dt"]

        while cycles_elapsed < max_cycles and nrecalls < max_recalls:
            # Use context to cue items
            f_in = np.dot(self.M_CF, self.c)[:self.nitems_unique].flatten()

            # Identify set of items with the highest activation
            top_items = np.argsort(f_in)[self.nitems_unique-self.nitems_in_race:]
            top_activation = f_in[top_items]
            top_activation[top_activation < 0] = 0

            # Run accumulator until an item is retrieved
            winner_idx, ncycles = self.leaky_accumulator(top_activation, self.ret_thresh[top_items], int(max_cycles - cycles_elapsed))
            # Update elapsed time
            cycles_elapsed += ncycles
            nrecalls += 1

            # Perform the following steps only if an item was retrieved
            if winner_idx != -1:

                # Identify the feature index of the retrieved item
                item = top_items[winner_idx]

                # Decay retrieval thresholds, then set the retrieved item's threshold to maximum
                self.ret_thresh = 1 + self.params["alpha"] * (self.ret_thresh - 1)
                self.ret_thresh[item] = 1 + self.params["omega"]

                # Present retrieved item to the model, with no source information
                if self.learn_while_retrieving:
                    self.present_item(item, source=None, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])  # [CMR-IA]
                else:
                    self.present_item(item, source=None, update_context=True, update_weights=False)

                # Filter intrusions using temporal context comparison, and log item if overtly recalled
                csim = np.dot(self.c_old[:self.ntemporal].T, self.c_in[:self.ntemporal])
                if csim >= self.params["c_thresh_rec"]:
                    rec_itemno = self.all_nos_unique[item] # [CMR-IA]
                    self.rec_items[-1].append(rec_itemno)
                    self.rec_times[-1].append(cycles_elapsed * self.params["dt"])


    def simulate_recog(self, cue_idx):
        """
        Simulate a recognition period.

        :param cue_idx: The index of the provided cue in the feature vector.
        [CMR-IA]
        """
        # Check if the cue is negative, if so, just skip and return
        if np.any(cue_idx < 0):
            self.rec_items.append(-1)
            self.rec_times.append(-1)
            self.recog_csims.append(-1)
            self.recog_threshs.append(-1)
            self.recog_crits.append(-1)
            self.recog_p_yes.append(-1)
            return

        # Present cue and update the context
        is_paired_cue = np.logical_not(np.isscalar(cue_idx))
        self._set_list_reference("assoc" if is_paired_cue else "item")  # before the probe changes context
        if self.mode == "RecogContinuous" and self.design == "EXP1":  # special for EXP1, as we just encode the same item
            if is_paired_cue:
                raise NotImplementedError
            else:
                self.present_item(cue_idx, source=None, update_context=False, update_weights=False)
        else:
            if is_paired_cue:
                self.present_item(cue_idx[0], source=None, update_context=True, update_weights=False)
                self.present_item(cue_idx[1], source=None, update_context=True, update_weights=False)
            else:
                self.present_item(cue_idx, source=None, update_context=True, update_weights=False)

        # Calculate context similarity
        csim = np.dot(self.c_old[:self.ntemporal].T, self.c_in[:self.ntemporal]).item()
        self.recog_csims.append(csim)

        # Get recognition threshold (advances the matching running csim mean)
        gain = 1.
        if is_paired_cue:
            kind, c_thresh = "assoc", self.params["c_thresh_assoc"]
        elif self.thresh_ref == 2 and self.params["use_flexible_thresh"]:  # criteria shift on the whole curve
            kind, c_thresh, gain = "item", self.params["c_thresh_itm"], self.c_gain[self.all_nos_unique[cue_idx] - 1]
        else:
            kind, c_thresh = "item", self.c_vec[self.all_nos_unique[cue_idx] - 1]
        thresh, crit, sd = self._compute_threshold(kind, c_thresh, csim, gain)
        self.recog_threshs.append(thresh)
        self.recog_crits.append(crit)

        # Probability of an OLD response over the threshold noise, P(csim > crit + noise)
        self.recog_p_yes.append(0.5 * math.erfc(-(csim - crit) / (sd * math.sqrt(2))) if sd > 0 else float(csim > crit))

        # Get response
        if csim > thresh:  # OLD response
            self.rec_items.append(1)
            # Output encoding for judged-as-old items or pairs
            if self.learn_while_retrieving:
                self.present_item(cue_idx, source=None, update_context=False, update_weights=True, use_new_context=self.params["use_new_context"])
        else:  # NEW response
            self.rec_items.append(0)  
        self.rec_times.append(0)  # RT not developed yet

        # Track presentation for the cue item/pair
        self._track_presentation(cue_idx, studied=False)


    def simulate_cr(self, cue_idx, time_limit=5000):
        """
        Simulate a cued recall period.

        :param cue_idx: The index of the provided cue in the feature vector.
        :param time_limit: The simulated duration of the recall period (in ms). Determines how many cycles of the leaky accumulator will run before the recall period ends.
        [CMR-IA]
        """
        cycles_elapsed = 0
        max_cycles = time_limit // self.params["dt"]

        # Present cue and update the context
        self.present_item(cue_idx, source=None, update_context=True, update_weights=False)
        if not np.isinf(self.ret_thresh[cue_idx]):
            self.ret_thresh[cue_idx] = 1 + self.params["omega"]  # can't recall the cue!

        # Use context to cue items
        f_in = np.dot(self.M_CF, self.c)[:self.nitems_unique].flatten()
        self.f_in_acc.append(f_in)  # for testing
        self.f_in_dif.append(f_in - self.ret_thresh)  # for testing, distance to threshold

        # Identify set of items with the highest activation
        top_items = np.argsort(f_in)[self.nitems_unique - self.nitems_in_race:]  # returns the original index of the sorted order
        if self.ban_recall_idx is not None:
            top_items = top_items[~np.isin(top_items, self.ban_recall_idx)]
        top_activation = f_in[top_items]
        top_activation[top_activation < 0] = 0

        # Run accumulator until an item is retrieved, winnder_idx is the index with in top_activation
        winner_idx, ncycles = self.leaky_accumulator(top_activation, self.ret_thresh[top_items], int(max_cycles))
        cycles_elapsed += ncycles

        # Perform the following steps only if an item was retrieved
        if winner_idx != -1:

            # Identify the feature index of the retrieved item
            item = top_items[winner_idx]

            # Decay retrieval thresholds, then set the retrieved item's threshold to maximum.
            self.ret_thresh = 1 + self.params["alpha"] * (self.ret_thresh - 1)
            if not np.isinf(self.ret_thresh[item]):
                self.ret_thresh[item] = 1 + self.params["omega"]

            # Present retrieved item to the model, with no source information
            self.beta = self.params["beta_rec"]
            self.present_item(item, source=None, update_context=True, update_weights=False)

            # Compute context similarity for filtering
            csim = np.dot(self.c_old[:self.ntemporal].T, self.c_in[:self.ntemporal])

            # Output encoding for the pair of cue and recalled item
            if self.learn_while_retrieving:
                self.present_item(np.array([item, cue_idx]), source=None, update_context=False, update_weights=True, use_new_context=self.params["use_new_context"])

            # Get recall threshold (advances the recall running csim mean)
            thresh = self._compute_threshold("recall", self.params["c_thresh_rec"], csim.item())[0]
            self.recog_csims.append(csim.item())
            self.recog_threshs.append(thresh)

            # Filter intrusions using temporal context comparison, log item only if overtly recalled
            if csim >= thresh:
                rec_itemno = self.all_nos_unique[item]
                self.rec_items.append(rec_itemno)
                self.rec_times.append(cycles_elapsed * self.params["dt"])
            else:
                self.rec_items.append(-2) # reject
                self.rec_times.append(-2)
            
            # Track presentation for the retrieved pair
            self._track_presentation([item, cue_idx], studied=False)

        else:
            self.rec_items.append(-1) # fail
            self.rec_times.append(-1)
            self.recog_csims.append(-1)
            self.recog_threshs.append(-1)

            # Track presentation only for the cue item
            self._track_presentation(cue_idx, studied=False)


    @cython.boundscheck(False)  # Deactivate bounds checking
    @cython.wraparound(False)   # Deactivate negative indexing
    @cython.cdivision(True)  # Skip checks for division by zero
    def leaky_accumulator(self, float [:] in_act, float [:] x_thresholds, Py_ssize_t max_cycles):
        """
        Simulates the item retrieval process using a leaky accumulator. The process loops until an item is retrieved or the recall period ends.

        :param in_act: 1D array of incoming activation values for all items in the competition.
        :param x_thresholds: 1D array of activation thresholds required to retrieve each item in the competition.
        :param max_cycles: Maximum number of cycles the accumulator can run before the recall period ends.

        :returns: Tuple containing the index of the retrieved item (or -1 if no item was retrieved) and the number of cycles that elapsed before retrieval.
        [CMR2]
        """
        # Set up indexes
        cdef Py_ssize_t i, j, cycle = 0
        cdef Py_ssize_t nitems_in_race = in_act.shape[0]

        # Set up time constants
        cdef float dt_tau = self.params["dt_tau"]
        cdef float sq_dt_tau = self.params["sq_dt_tau"]

        # Pre-scale decay rate (kappa) based on dt
        cdef float kappa = self.params["kappa"]
        kappa *= dt_tau
        # Pre-scale inhibition (lambda) based on dt
        cdef float lamb = self.params["lamb"]
        lamb *= dt_tau
        # Take sqrt(eta) and pre-scale it based on sqrt(dt_tau)
        # Note that we do this because (for cythonization purposes) we multiply the noise
        # vector by sqrt(eta), rather than directly setting the SD to eta
        cdef float eta = self.params["eta"] ** .5
        eta *= sq_dt_tau
        # Pre-scale incoming activation based on dt
        np_in_act_scaled = np.empty(nitems_in_race, dtype=np.float32)
        cdef float [:] in_act_scaled = np_in_act_scaled
        for i in range(nitems_in_race):
            in_act_scaled[i] = in_act[i] * dt_tau

        # Set up activation variables
        np_x = np.zeros(nitems_in_race, dtype=np.float32)
        cdef float [:] x = np_x
        cdef float act
        cdef float sum_x
        cdef float delta_x
        np_noise = np.empty(nitems_in_race, dtype=np.float64)
        cdef double [:] noise_vec = np_noise

        # Set up winner variables
        cdef int has_retrieved_item = 0
        cdef int nwinners = 0
        np_retrieved = np.zeros(nitems_in_race, dtype=np.int32)
        cdef int [:] retrieved = np_retrieved
        cdef int [:] winner_vec
        cdef int winner
        cdef (int, int) winner_and_cycle

        # Loop accumulator until retrieving an item or running out of time
        while cycle < max_cycles and not has_retrieved_item:

            # Compute sum of activations for lateral inhibition
            sum_x = 0
            i = 0
            while i < nitems_in_race:
                sum_x += x[i]
                i += 1

            # Update activation and check whether any items were retrieved
            fill_randn(noise_vec, nitems_in_race)
            i = 0
            while i < nitems_in_race:
                # Note that kappa, lambda, eta, and in_act have all been pre-scaled above based on dt
                x[i] += in_act_scaled[i] + (eta * noise_vec[i]) - (kappa * x[i]) - (lamb * (sum_x - x[i]))
                x[i] = max(x[i], 0)
                if x[i] >= x_thresholds[i]:
                    has_retrieved_item = 1
                    nwinners += 1
                    retrieved[i] = 1
                    winner = i
                i += 1

            cycle += 1

        # If no items were retrieved, set winner to -1
        if nwinners == 0:
            winner = -1
        # If multiple items crossed the retrieval threshold on the same cycle, choose one randomly
        elif nwinners > 1:
            winner_vec = np.zeros(nwinners, dtype=np.int32)
            i = 0
            j = 0
            while i < nitems_in_race:
                if retrieved[i] == 1:
                    winner_vec[j] = i
                    j += 1
                i += 1
            rand_idx = xorshift64() % nwinners
            winner = winner_vec[rand_idx]
        # If only one item crossed the retrieval threshold, we already set it as the winner above

        # Return winning item's index within in_act, as well as the number of cycles elapsed
        winner_and_cycle = (winner, cycle)
        return winner_and_cycle


    def run_fr_trial(self):
        """
        Simulates an entire standard trial, consisting of the following steps:
        1) A pre-trial context shift.
        2) A sequence of item presentations.
        3) A pre-recall distractor (only if the mode was set to "DFR").
        4) A recall period.
        [CMR2]
        """
        ##########
        #
        # Shift context before start of new list
        #
        ##########

        # On first trial, present orthogonal item that starts the system;
        # On subsequent trials, present an interlist distractor item
        # Assume source context changes at same rate as temporal between trials
        self.phase = "pretrial"
        self.serial_position = 0
        self.beta = 1 if self.trial_idx == 0 else self.params["beta_rec_post"]
        self.beta_source = 1 if self.trial_idx == 0 else self.params["beta_rec_post"]
        # Treat initial source and intertrial source as an even mixture of all sources
        source = self.sources[self.trial_idx, self.serial_position] if self.nsources > 0 else None
        self.present_item(self.distractor_idx, source, update_context=True, update_weights=False)
        self.distractor_idx += 1

        ##########
        #
        # Present items
        #
        ##########

        self.phase = "encoding"
        for self.serial_position in range(self.pres_indexes.shape[1]):
            # Skip over any zero-padding in the presentation matrix in order to allow variable list length
            if not self.pres_nonzero_mask[self.trial_idx, self.serial_position].all():
                continue
            pres_idx = self.pres_indexes[self.trial_idx, self.serial_position]
            source = self.sources[self.trial_idx, self.serial_position] if self.nsources > 0 else None
            self.beta = self.params["beta_enc"]
            self.beta_source = self.params["beta_source"] if self.nsources > 0 else 0
            self.present_item(pres_idx, source, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])

        ##########
        #
        # Pre-recall distractor (if delayed free recall)
        #
        ##########

        if self.mode == "DFR":
            self.phase = "distractor"
            self.beta = self.params["beta_distract"]
            # Assume source context changes at the same rate as temporal during distractors
            self.beta_source = self.params["beta_distract"]
            # By default, treat distractor source as an even mixture of all sources
            # [If your distractors and sources are related, you should modify this so that you can specify distractor source.]
            source = self.sources[self.trial_idx, self.serial_position] if self.nsources > 0 else None
            self.present_item(self.distractor_idx, source, update_context=True, update_weights=False)
            self.distractor_idx += 1

        ##########
        #
        # Recall period
        #
        ##########

        self.phase = "recall"
        self.beta = self.params["beta_rec"]
        # Follow Polyn et al. (2009) assumption that beta_source is the same at encoding and retrieval
        self.beta_source = self.params["beta_source"] if self.nsources > 0 else 0
        self.rec_items.append([])
        self.rec_times.append([])
        if "max_recalls" in self.params:  # Limit number of recalls per trial if user has specified a maximum
            self.simulate_recall(time_limit=self.params["rec_time_limit"], max_recalls=self.params["max_recalls"])
        else:
            self.simulate_recall(time_limit=self.params["rec_time_limit"])

        self.trial_idx += 1


    def run_norm_recog_single_sess(self):
        """
        Simulates a session of normal recognition, consisting of the following steps:
        1) Pre-trial context initialization / between-trial distractor.
        2) Item presentation as encoding.
        3) Pre-recog distractor.
        4) Recognition simulation.
        [CMR-IA]
        """
        phases = ["pretrial", "encoding", "prerecall", "recognition"]
        for trial_idx in range(self.nlists):
            for self.phase in phases:

                #####
                # Shift context before start of new list
                #####
                if self.phase == "pretrial":
                    self.beta = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.beta_source = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.present_item(self.distractor_idx, source=None, update_context=True, update_weights=False)
                    self.distractor_idx += 1
                    self._reset_studied_tracking()

                #####
                # Present items
                #####
                if self.phase == "encoding":
                    self.beta = self.params["beta_enc"]
                    self.beta_source = 0
                    for self.serial_position in range(self.pres_indexes.shape[1]):
                        pres_idx = self.pres_indexes[trial_idx, self.serial_position]  # if word-pair, give a pair
                        if np.logical_not(np.isscalar(pres_idx)) and pres_idx[1] == -1:
                            pres_idx = pres_idx[0].astype(int)
                        self.present_item(pres_idx, source=None, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])
                        self._track_presentation(pres_idx, studied=True)

                #####
                # Shift context before recall phase (e.g., distractor)
                #####
                if self.phase == "prerecall":
                    self.beta = self.params["beta_distract"]
                    self.beta_source = self.params["beta_distract"]
                    self.present_item(self.distractor_idx, source=None, update_context=True, update_weights=False)
                    self.distractor_idx += 1
                    self._start_thresholds()

                #####
                # Simulate recognition
                #####
                if self.phase == "recognition":
                    self.beta = self.params["beta_cue"]
                    self.beta_source = 0
                    for test_position in range(self.cues_indexes.shape[1]):
                        cue_idx = self.cues_indexes[trial_idx, test_position]
                        if np.logical_not(np.isscalar(cue_idx)) and cue_idx[1] == -1:
                            cue_idx = cue_idx[0].astype(int)
                        self.simulate_recog(cue_idx)


    def run_conti_recog_single_sess(self):
        """
        Simulates a session of continuous recognition, consisting of the following steps:
        1) Pre-session context initialization / between-trial distractor.
        2) Recognition.
        3) Item presentation as encoding.
        4) Loop step 1-3.
        For Hockley's variant, we changes the order of encoding and recognition.
        [CMR-IA]
        """
        if self.design == "Hockley":
            phases = ["pretrial", "encoding", "recognition"]
        else:
            phases = ["pretrial", "recognition", "encoding"]
        for trial_idx in range(self.nlists):
            self.cur_pos = trial_idx
            for self.phase in phases:

                #####
                # Shift context before each trial
                #####
                if self.phase == "pretrial":
                    self.beta = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.beta_source = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.present_item(self.distractor_idx, source=None, update_context=True, update_weights=False)
                    self.distractor_idx += 1
                    self._maybe_start_conti_thresholds(trial_idx)

                #####
                # Present items
                #####
                if self.phase == "encoding":
                    self.beta = self.params["beta_enc"]
                    self.beta_source = 0
                    self.serial_position = 0
                    pres_idx = self.pres_indexes[trial_idx, self.serial_position]
                    if np.logical_not(np.isscalar(pres_idx)) and pres_idx[1] == -1:
                        pres_idx = pres_idx[0].astype(int)
                    if np.all(pres_idx >= 0):  # skip encoding on test-only presentations (for Hockley)
                        self.present_item(pres_idx, source=None, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])
                        self._track_presentation(pres_idx, studied=True)

                #####
                # Simulate recognition
                #####
                if self.phase == "recognition":
                    self.beta = self.params["beta_cue"]
                    self.beta_source = 0
                    cue_idx = self.cues_indexes[trial_idx]
                    if np.logical_not(np.isscalar(cue_idx)) and cue_idx[1] == -1:
                        cue_idx = cue_idx[0].astype(int)
                    self.simulate_recog(cue_idx)


    def run_norm_cr_single_sess(self):
        """
        Simulates a standard session of cued recall, for each list (trial), consisting of the following steps:
        1) A pre-trial context shift
        2) A sequence of item (word pair) presentations
        3) A pre-recall context shift (distractor, beta_distractor = 0 to cancel)
        4) A cued recall period
        [CMR-IA]
        """
        phases = ["pretrial", "encoding", "prerecall", "recall"]
        for trial_idx in range(self.nlists):
            for self.phase in phases:

                #####
                # Shift context before each trial
                #####
                if self.phase == "pretrial":
                    source = None
                    self.beta = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.beta_source = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.present_item(self.distractor_idx, source, update_context=True, update_weights=False)
                    self.distractor_idx += 1
                    self._reset_studied_tracking()

                #####
                # Present items (pairs)
                #####
                if self.phase == "encoding":
                    for self.serial_position in range(self.pres_indexes.shape[1]):
                        pres_idx = self.pres_indexes[trial_idx, self.serial_position]
                        self.beta = self.params["beta_enc"]
                        self.beta_source = 0
                        if self.params["beta_enc_inpair"] is None:  # default is Gestalt
                            self.present_item(pres_idx, source, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])
                        else:  # alternatively, we can let the context drift within a pair
                            self.present_item(pres_idx[0], source, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])
                            self.beta = self.params["beta_enc_inpair"]
                            self.present_item(pres_idx[1], source, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])
                        self._track_presentation(pres_idx, studied=True)

                #####
                # Shift context before recall phase (e.g., distractor)
                #####
                if self.phase == "prerecall":
                    self.beta = self.params["beta_distract"]
                    self.beta_source = self.params["beta_distract"]
                    self.present_item(self.distractor_idx, source, update_context=True, update_weights=False)
                    self.distractor_idx += 1
                    self._start_thresholds()

                #####
                # Simulate cued recall
                #####
                if self.phase == "recall":
                    for test_position in range(self.cues_indexes.shape[1]):
                        cue_idx = self.cues_indexes[trial_idx,test_position]
                        self.beta = self.params["beta_cue"]
                        self.beta_source = 0
                        self.simulate_cr(cue_idx)


    def run_success_single_sess(self, test1_num):
        """
        Simulates a session of successive test, consisting of the following steps:
        1) A pre-trial context shift
        2) A sequence of item (word pair) presentations
        3) A pre-recall context shift [potentially distraction]
        4) Test 1
        5) A pre-recall context shift [potentially distraction]
        6) Test 2

        :param test1_num: Integer indicating the number of items tested in test1 during successive tests.
        [CMR-IA]
        """
        if "Recog-Recog" in self.mode:
            test1 = "recognition"
            test2 = "recognition"
        elif "Recog-CR" in self.mode:
            test1 = "recognition"
            test2 = "cued recall"
        elif "CR-Recog" in self.mode:
            test1 = "cued recall"
            test2 = "recognition"
        elif "CR-CR" in self.mode:
            test1 = "cued recall"
            test2 = "cued recall"
        phases = ["pretrial", "encoding", "prerecall", test1, "prerecall", test2]
        for trial_idx in range(self.nlists):
            is_test1 = True
            for self.phase in phases:

                #####
                # Shift context before each trial
                #####
                if self.phase == "pretrial":
                    source = None
                    self.beta = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.beta_source = 1 if trial_idx == 0 else self.params["beta_rec_post"]
                    self.present_item(self.distractor_idx, source, update_context=True, update_weights=False)
                    self.distractor_idx += 1
                    self._reset_studied_tracking()

                #####
                # Shift context before recall phase (e.g., distractor)
                #####
                if self.phase == "prerecall":
                    self.beta = self.params["beta_distract"]
                    self.beta_source = self.params["beta_distract"]
                    self.present_item(self.distractor_idx, source, update_context=True, update_weights=False)
                    self.distractor_idx += 1
                    self.ret_thresh = np.ones(self.nitems_unique, dtype=np.float32)  # reset threshold
                    if not self.ref_csims:  # skip for the second prerecall
                        self._start_thresholds()

                #####
                # Present items
                #####
                if self.phase == "encoding":
                    for self.serial_position in range(self.pres_indexes.shape[1]):
                        pres_idx = self.pres_indexes[trial_idx, self.serial_position]
                        self.beta = self.params["beta_enc"]
                        self.beta_source = 0
                        self.present_item(pres_idx, source, update_context=True, update_weights=True, use_new_context=self.params["use_new_context"])
                        self._track_presentation(pres_idx, studied=True)

                #####
                # Simulate recognition
                #####            
                if self.phase == "recognition":
                    if is_test1:
                        cue_indexes = self.cues_indexes[trial_idx, :test1_num]
                        is_test1 = False
                    else:
                        cue_indexes = self.cues_indexes[trial_idx, test1_num:]
                    for cue_idx in cue_indexes:
                        if np.logical_not(np.isscalar(cue_idx)) and cue_idx[1] == -1:
                            cue_idx = cue_idx[0].astype(int)
                        self.beta = self.params["beta_cue"]
                        self.beta_source = 0
                        self.simulate_recog(cue_idx)  # can be pair, can be scalar

                #####
                # Simulate cued recall
                #####                 
                if self.phase == "cued recall":
                    if is_test1:
                        cue_indexes = self.cues_indexes[trial_idx, :test1_num]
                        is_test1 = False
                    else:
                        cue_indexes = self.cues_indexes[trial_idx, test1_num:]
                    for cue_idx in cue_indexes:
                        if np.logical_not(np.isscalar(cue_idx)) and cue_idx[1] == -1:
                            cue_idx = cue_idx[0].astype(int)
                        self.beta = self.params["beta_cue"]
                        self.beta_source = 0
                        self.simulate_cr(cue_idx)


# ---------- Wrapper functions ---------- #

def run_cmr2_single_sess(params, pres_mat, sem_mat, source_mat=None, mode="IFR"):
    """
    Simulates a single session of free recall using the specified parameter set.

    :param params: Dictionary of model parameters and settings for the simulation. Use CMR_IA.make_params() to get a template dictionary.
    :param pres_mat: 2D array specifying the ID numbers of words presented to the model on each trial. Row i, column j holds the ID number of the jth word on the ith trial. ID numbers range from 1 to N (number of words in sem_mat). 0s are treated as padding and ignored, allowing zero-padding for varying list lengths.
    :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool. The order of words must match the word ID numbers, with scores for word k located along row k-1 and column k-1.
    :param source_mat: 3D array of source features for each presented word if not None. One row per trial, one column per serial position, and the third dimension for the number of source features. Cell (i, j, k) contains the kth source feature of the jth item on list i.
    :param mode: String indicating the type of free recall to simulate. "IFR" for immediate free recall or "DFR" for delayed recall.

    :returns: Two 2D arrays. The first contains the ID numbers of items the model recalled on each trial. The second contains the response times of each item relative to the start of the recall period.
    [CMR2]
    """
    ntrials = pres_mat.shape[0]

    # Simulate all trials of the session using CMR2
    cmr = CMR(params, pres_mat, sem_mat, source_mat=source_mat, mode=mode)
    for i in range(ntrials):
        cmr.run_fr_trial()

    # Get the model's simulated recall data
    rec_items = cmr.rec_items
    rec_times = cmr.rec_times

    # Identify the max number of recalls made on any trial
    max_recalls = max([len(trial_data) for trial_data in rec_times])

    # Zero-pad response data into an ntrials x max_recalls matrix
    rec_mat = np.zeros((ntrials, max_recalls), dtype=int)
    time_mat = np.zeros((ntrials, max_recalls))
    for i, trial_data in enumerate(rec_items):
        trial_nrec = len(trial_data)
        if trial_nrec > 0:
            rec_mat[i, :trial_nrec] = rec_items[i]
            time_mat[i, :trial_nrec] = rec_times[i]

    return rec_mat, time_mat


def run_cmr2_multi_sess(params, pres_mat, identifiers, sem_mat, source_mat=None, mode="IFR"):
    """
    Simulates multiple sessions of free recall using a single set of parameters.

    :param params: Dictionary of model parameters and settings for the simulation. Use CMR_IA.make_params() to get a template dictionary.
    :param pres_mat: 2D array specifying the ID numbers of words presented to the model on each trial. Row i, column j holds the ID number of the jth word on the ith trial. ID numbers range from 1 to N (number of words in sem_mat). 0s are treated as padding and ignored, allowing zero-padding for varying list lengths.
    :param identifiers: 1D array of session numbers, subject IDs, or other values indicating how the rows/trials in pres_mat and source_mat should be divided into sessions. For example, to simulate two four-trial sessions, set identifiers to np.array([0, 0, 0, 0, 1, 1, 1, 1]), indicating the latter four trials are from a different session than the first four.
    :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool. The order of words must match the word ID numbers, with scores for word k located along row k-1 and column k-1.
    :param source_mat: 3D array of source features for each presented word if not None. One row per trial, one column per serial position, and the third dimension for the number of source features. Cell (i, j, k) contains the kth source feature of the jth item on list i.
    :param mode: String indicating the type of free recall to simulate. "IFR" for immediate free recall or "DFR" for delayed recall.

    :returns: Two 2D arrays. The first contains the ID numbers of items the model recalled on each trial. The second contains the response times of each item relative to the start of the recall period.
    [CMR2]
    """
    now_test = time.time()

    # Split data based on identifiers provided
    pres, unique_ids, sources = split_data(pres_mat, identifiers, source_mat=source_mat)

    # Run CMR2 for each subject/session
    rec_items = []
    rec_times = []
    for i, sess_pres in enumerate(pres):
        sess_sources = None if sources is None else sources[i]
        out_tuple = run_cmr2_single_sess(params, sess_pres, sem_mat, source_mat=sess_sources, mode=mode)
        rec_items.append(out_tuple[0])
        rec_times.append(out_tuple[1])
    
    # Identify the maximum number of recalls made in any session
    max_recalls = max([sess_data.shape[1] for sess_data in rec_items])

    # Zero-pad response data into an total_trials x max_recalls matrix where rows align with those in the original data_mat
    total_trials = len(identifiers)
    rec_mat = np.zeros((total_trials, max_recalls), dtype=int)
    time_mat = np.zeros((total_trials, max_recalls))
    for i, uid in enumerate(unique_ids):
        sess_max_recalls = rec_items[i].shape[1]
        if sess_max_recalls > 0:
            rec_mat[identifiers == uid, :sess_max_recalls] = rec_items[i]
            time_mat[identifiers == uid, :sess_max_recalls] = rec_times[i]

    print("CMR Time: " + str(time.time() - now_test))

    return rec_mat, time_mat


def run_norm_recog_multi_sess(params, df_study, df_test, sem_mat, design=None, disable_tqdm=False):
    """
    Simulates multiple sessions of normal recognition (recognition after studying a list of items) using a single set of parameters. Only item recognition for now.

    :param params: Dictionary of model parameters and settings for the simulation. Use CMR_IA.make_params() to get a template dictionary.
    :param df_study: DataFrame containing the study list with columns "session" and "itemno".
    :param df_test: DataFrame containing the test list with columns "session" and "itemno".
    :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool. The order of words must match the word ID numbers, with scores for word k located along row k-1 and column k-1.

    :returns: DataFrame with columns "session", "list", and "test_itemno" in df_test plus the columns "s_resp" (simulated response), "s_rt" (simulated reaction time, not used in the paper), "csim" (context similarity for the test probe), "thresh" (threshold with noise), "crit" (noise-free criterion), and "p_yes" (probability of an old response over the threshold noise).
    [CMR-IA]
    """
    now_test = time.time()
    
    sessions = np.unique(df_study.session)
    list_num = len(np.unique(df_study.list))
    df_thin = df_test[["session", "list", "itemno1", "itemno2"]]

    # Prepare the data shared by all sessions
    sem_mat, sem_mean = prep_sem_mat(sem_mat)
    pres_mats = split_sessions(df_study, ["itemno1", "itemno2"], sessions)
    cue_mats = split_sessions(df_thin, ["itemno1", "itemno2"], sessions)

    resps, rts, csims, threshs, crits, p_yes = [], [], [], [], [], []
    for i, sess in enumerate(tqdm(sessions, disable=disable_tqdm)):

        # Extarct the session data
        pres_mat = np.reshape(pres_mats[i], (list_num, -1, 2))
        cue_mat = np.reshape(cue_mats[i], (list_num, -1, 2))

        # Run CMR for each session
        cmr_model = CMR(params, pres_mat, sem_mat, cue_mat=cue_mat, mode="RecogNormal", design=design, seed=sess, sem_mean=sem_mean)
        cmr_model.run_norm_recog_single_sess()

        # Save results
        resps += cmr_model.rec_items
        rts += cmr_model.rec_times
        csims += cmr_model.recog_csims
        threshs += cmr_model.recog_threshs
        crits += cmr_model.recog_crits
        p_yes += cmr_model.recog_p_yes

    df_thin = df_thin.assign(s_resp=resps, s_rt=rts, csim=csims, thresh=threshs, crit=crits, p_yes=p_yes)
    print("CMR Time: " + str(time.time() - now_test))

    return df_thin


def run_conti_recog_multi_sess(params, df, sem_mat, design=None, disable_tqdm=False):
    """
    Simulates multiple sessions of continuous recognition using a single set of parameters.

    :param params: Dictionary of model parameters and settings for the simulation. Use CMR_IA.make_params() to get a template dictionary.
    :param df: DataFrame containing the study list with columns "session", "position", "study_itemno1", "study_itemno2", "test_itemno1", and "test_itemno2". For item recognition, "study_itemno2" and "test_itemno2" should be -1.
    :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool. The order of words must match the word ID numbers, with scores for word k located along row k-1 and column k-1.
    :param source_mat: If None, source coding will not be used (as in the paper).
    :param design: String indicating the experimental design variant. Set "Hockley" for Hockley's variant of continuous recognition. None uses the standard paradigm.

    :returns: Dataframe with columns "session", "position", "study_itemno1", "study_itemno2", "test_itemno1", and "test_itemno2" in df plus the columns "s_resp" (simulated response), "s_rt" (simulated reaction time, not used in the paper), "csim" (context similarity for the test probe), "thresh" (threshold with noise), "crit" (noise-free criterion), and "p_yes" (probability of an old response over the threshold noise).
    [CMR-IA]
    """
    now_test = time.time()

    sessions = np.unique(df.session)
    df_thin = df[["session", "position", "study_itemno1", "study_itemno2", "test_itemno1", "test_itemno2"]]

    # Prepare the data shared by all sessions
    sem_mat, sem_mean = prep_sem_mat(sem_mat)
    pres_mats = split_sessions(df_thin, ["study_itemno1", "study_itemno2"], sessions)
    cue_mats = split_sessions(df_thin, ["test_itemno1", "test_itemno2"], sessions)

    resps, rts, csims, threshs, crits, p_yes = [], [], [], [], [], []
    for i, sess in enumerate(tqdm(sessions, disable=disable_tqdm)):

        # Extarct the session data
        pres_mat = np.reshape(pres_mats[i], (len(pres_mats[i]), 1, 2))  # each presentation here is treated as a length-1 list
        cue_mat = cue_mats[i]

        # Run CMR for each session
        cmr_model = CMR(params, pres_mat, sem_mat, cue_mat=cue_mat, mode="RecogContinuous", design=design, seed=sess, sem_mean=sem_mean)
        cmr_model.run_conti_recog_single_sess()

        # Save results
        resps += cmr_model.rec_items
        rts += cmr_model.rec_times
        csims += cmr_model.recog_csims
        threshs += cmr_model.recog_threshs
        crits += cmr_model.recog_crits
        p_yes += cmr_model.recog_p_yes

    df_thin = df_thin.assign(s_resp=resps, s_rt=rts, csim=csims, thresh=threshs, crit=crits, p_yes=p_yes)
    print("CMR Time: " + str(time.time() - now_test))

    return df_thin


def run_norm_cr_multi_sess(params, df_study, df_test, sem_mat, disable_tqdm=False):
    """
    Simulates multiple sessions of cued recall using a single set of parameters.

    :param params: Dictionary of model parameters and settings for the simulation. Use CMR_IA.make_params() to get a template dictionary.
    :param df_study: DataFrame containing the study list with columns "session", "list", "study_itemno1", and "study_itemno2".
    :param df_test: DataFrame containing the test list with columns "session", "list", and "test_itemno".    
    :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool. The order of words must match the word ID numbers, with scores for word k located along row k-1 and column k-1.
    :param source_mat: If None, source coding will not be used (as in the paper).
    
    :returns: 
    - df_thin: Dataframe with columns "session", "list", and "test_itemno" in df_test plus three additional columns: "s_resp" (simulated response), "s_rt" (simulated reaction time, not used in the paper), and "c_sim" (context similarity for intrusion filtering).
    - f_in_acc: List of Arrays of f_in for cued recalls (for developers).
    - f_in_dif: List of Arrays of f_in minus retrieval threshold for cued recalls (for developers).
    [CMR-IA]
    """
    now_test = time.time()

    sessions = np.unique(df_study.session)
    list_num = len(np.unique(df_study.list))
    df_thin = df_test[["session", "list", "test_itemno"]]

    resps, rts, csims, threshs = [], [], [], []
    f_in, f_dif = [], []

    # Prepare the data shared by all sessions
    sem_mat, sem_mean = prep_sem_mat(sem_mat)
    pres_mats = split_sessions(df_study, ["study_itemno1", "study_itemno2"], sessions)
    cue_mats = split_sessions(df_thin, "test_itemno", sessions)

    for i, sess in enumerate(tqdm(sessions, disable=disable_tqdm)):

        # Extarct the session data
        pres_mat = np.reshape(pres_mats[i], (list_num, -1, 2))
        cue_mat = np.reshape(cue_mats[i], (list_num, -1))

        # Run CMR for each session
        cmr_model = CMR(params, pres_mat, sem_mat, cue_mat=cue_mat, mode="CRNormal", seed=sess, sem_mean=sem_mean)
        cmr_model.run_norm_cr_single_sess()

        # Save results
        resps += cmr_model.rec_items
        rts += cmr_model.rec_times
        csims += cmr_model.recog_csims
        threshs += cmr_model.recog_threshs
        f_in.append(cmr_model.f_in_acc)
        f_dif.append(cmr_model.f_in_dif)

    df_thin = df_thin.assign(s_resp=resps, s_rt=rts, csim=csims, thresh=threshs)
    print("CMR Time: " + str(time.time() - now_test))

    return df_thin, f_in, f_dif


def run_success_multi_sess(params, df_study, df_test, sem_mat, mode="Recog-CR", design=None, disable_tqdm=False):
    """
    Simulates multiple sessions of sucessitve tests using a single set of parameters.

    :param params: Dictionary of model parameters and settings for the simulation. Use CMR_IA.make_params() to get a template dictionary.
    :param df_study: DataFrame containing the study list with columns "session", "list", "study_itemno1", and "study_itemno2".
    :param df_test: DataFrame containing the test list with columns "session", "list", "test_itemno1", and "test_itemno2".
    :param sem_mat: 2D array of pairwise semantic similarities between all words in the word pool. The order of words must match the word ID numbers, with scores for word k located along row k-1 and column k-1.
    :param source_mat: If None, source coding will not be used (as in the paper).
    :param mode: String indicating the type of successive tests to simulate. Set "Recog-Recog" for recognition-recognition, "Recog-CR" for recognition-cued recall, "CR-Recog" for cued recall-recognition, or "CR-CR" for cued recall-cued recall.

    :returns: 
    - df_thin: Dataframe with columns "session", "list", "test_itemno1", and "test_itemno2" in df_test plus three additional columns: "s_resp" (simulated response), "s_rt" (simulated reaction time, not used in the paper), and "c_sim" (context similarity for the test probe in recognition or intrusion filtering in cued recall). "Recog-Recog" also gives "crit" (noise-free criterion) and "p_yes" (probability of an old response over the threshold noise, given the earlier responses).
    - f_in_acc: List of Arrays of f_in for cued recalls (for developers).
    - f_in_dif: List of Arrays of f_in minus retrieval threshold for cued recalls (for developers).
    [CMR-IA]
    """
    now_test = time.time()

    sessions = np.unique(df_study.session)
    list_num = len(np.unique(df_study.list))
    df_thin = df_test[["session", "list", "test_itemno1", "test_itemno2"]]
    test1_num = sum(df_test.query("session == 0 and list == 0").test == 1)

    resps, rts, csims, threshs, crits, p_yes = [], [], [], [], [], []
    f_in, f_dif = [], []

    # Prepare the data shared by all sessions
    sem_mat, sem_mean = prep_sem_mat(sem_mat)
    pres_mats = split_sessions(df_study, ["study_itemno1", "study_itemno2"], sessions)
    cue_mats = split_sessions(df_thin, ["test_itemno1", "test_itemno2"], sessions)

    for i, sess in enumerate(tqdm(sessions, disable=disable_tqdm)):

        # Extarct the session data
        pres_mat = np.reshape(pres_mats[i], (list_num, -1, 2))
        cue_mat = np.reshape(cue_mats[i], (list_num, -1, 2))

        # Run CMR for each session
        cmr_model = CMR(params, pres_mat, sem_mat, cue_mat=cue_mat, mode=mode, design=design, seed=sess, sem_mean=sem_mean)
        cmr_model.run_success_single_sess(test1_num=test1_num)

        # Save results
        resps += cmr_model.rec_items
        rts += cmr_model.rec_times
        csims += cmr_model.recog_csims
        threshs += cmr_model.recog_threshs
        crits += cmr_model.recog_crits
        p_yes += cmr_model.recog_p_yes
        f_in.append(cmr_model.f_in_acc)
        f_dif.append(cmr_model.f_in_dif)

    df_thin = df_thin.assign(s_resp=resps, s_rt=rts, csim=csims, thresh=threshs)
    if mode == "Recog-Recog":  # cued recall has no crit and p_yes
        df_thin = df_thin.assign(crit=crits, p_yes=p_yes)
    print("CMR Time: " + str(time.time() - now_test))

    return df_thin, f_in, f_dif