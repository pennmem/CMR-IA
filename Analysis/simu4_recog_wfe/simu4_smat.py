"""
Extract the semantic similarity matrices of the 984 simu4 words from the PEERS/LTP word pool: word2vec (simu4_smat.npy, the default) and LSA (simu4_smat_lsa.npy).
"""

import numpy as np
import pandas as pd
import scipy.io

# Load the PEERS/LTP word list (the order of both similarity matrices)
with open("../wordpools/PEERS_wordpool.txt") as f:
    words = [line.strip() for line in f]

# Load the similarity matrices of the whole pool
w2v = np.load("../wordpools/ltp_FR_similarity_matrix.npy")
lsa = scipy.io.loadmat("../wordpools/PEERS_LSA.mat")["LSA"]

# Load simu4 word frequency data (contains itemno_old mapping into LTP)
df = pd.read_parquet("data/simu4_word_freq.parquet")
select_idx = df.itemno_old.to_numpy() - 1
assert [words[i] for i in select_idx] == df.item.tolist()

# Extract the submatrices for the 984 simu4 words (two pool words have no LSA vector; neither is a simu4 word)
for name, mat in [("simu4_smat.npy", w2v), ("simu4_smat_lsa.npy", lsa)]:
    mat_new = mat[np.ix_(select_idx, select_idx)]
    assert not np.isnan(mat_new).any()
    np.save(f"data/{name}", mat_new)
    print(f"Saved: {name}  shape={mat_new.shape}")
