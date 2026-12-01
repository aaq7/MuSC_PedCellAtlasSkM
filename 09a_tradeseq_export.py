"""
Exports the CellBender MuSC object for tradeSeq (09b_tradeseq_fit.R).
"""

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io

from utils import AGE_GROUP_KEY, BATCH_KEY, OUT_DIR, compute_dpt, read_musc

TS_DIR = OUT_DIR / "tradeseq"
N_HVG = 2000
MIN_NUCLEI = 50
MARKERS = ["PAX7", "MYF5", "MYOD1", "MYOG", "MYMK", "MKI67", "CALCR", "SPRY1", "H19", "MYH3", "TMEM52"]


def main():
    TS_DIR.mkdir(parents=True, exist_ok=True)
    adata = compute_dpt(read_musc())
    counts = adata.layers["counts"].tocsr()
    assert np.all(counts.data == np.round(counts.data)), "tradeSeq needs integer counts"

    hvg = sc.pp.highly_variable_genes(adata, layer="counts", flavor="seurat_v3", n_top_genes=N_HVG,
                                      batch_key=BATCH_KEY, inplace=False)["highly_variable"].to_numpy()
    detected = np.asarray((counts > 0).sum(axis=0)).ravel() >= MIN_NUCLEI
    genes = list(adata.var_names[hvg & detected]) + [g for g in MARKERS if g in adata.var_names]
    genes = [g for g in dict.fromkeys(genes) if not g.startswith("MT-")]

    scipy.io.mmwrite(TS_DIR / "counts.mtx", counts.T.tocsc().astype("int32"))  # genes x nuclei
    pd.Series(adata.var_names).to_csv(TS_DIR / "genes.txt", index=False, header=False)
    pd.Series(adata.obs_names).to_csv(TS_DIR / "cells.txt", index=False, header=False)
    pd.Series(genes).to_csv(TS_DIR / "genes_to_fit.txt", index=False, header=False)
    pd.DataFrame({"cell": adata.obs_names, "batch": adata.obs[BATCH_KEY].astype(str).to_numpy(),
                  "age_group": adata.obs[AGE_GROUP_KEY].astype(str).to_numpy(),
                  "pseudotime": adata.obs["dpt_pseudotime"].to_numpy()}).to_csv(TS_DIR / "cell_metadata.csv",
                                                                                index=False)
    print(f"{adata.n_obs} nuclei, {adata.n_vars} genes exported; {len(genes)} genes to fit")


if __name__ == "__main__":
    main()
