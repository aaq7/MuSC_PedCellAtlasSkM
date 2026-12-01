"""
Differential gene expression for each MuSC cluster against all other MuSCs

Output table (output/dge_go/)
    musc_cluster_dge.csv
"""

import numpy as np
import scanpy as sc

from utils import LEIDEN_KEY, OUT_DIR, read_musc

DGE_GO_DIR = OUT_DIR / "dge_go"

# parameters based on Seurat findAllMarkers defaults, can adjust as needed
MIN_PCT = 0.10
MIN_LOG2FC = 0.5 # higher selectivity than default (0.25)
MAX_PADJ = 0.05


def cluster_dge(adata):
    """Wilcoxon DE genes for every cluster, filtered by detection, fold change, and adjusted p."""

    adata.X = adata.layers["lognorm"]
    sc.tl.rank_genes_groups(adata, groupby=LEIDEN_KEY, method="wilcoxon", pts=True, tie_correct=True,
                            n_genes=adata.n_vars)
    dge = sc.get.rank_genes_groups_df(adata, group=None).rename(columns={
        "group": "cluster", "names": "gene", "logfoldchanges": "log2FC", "scores": "wilcoxon_score",
        "pct_nz_group": "pct_in_cluster", "pct_nz_reference": "pct_in_other_muscs",
    })
    dge["p_val_adj"] = np.minimum(dge["pvals"] * adata.n_vars, 1.0)  # Bonferroni over all genes tested

    dge = dge[
        ((dge["pct_in_cluster"] > MIN_PCT) | (dge["pct_in_other_muscs"] > MIN_PCT))
        & (dge["log2FC"].abs() > MIN_LOG2FC)
        & (dge["p_val_adj"] < MAX_PADJ)
    ]
    dge = dge[["cluster", "gene", "log2FC", "p_val_adj", "wilcoxon_score"]]
    dge["cluster"] = dge["cluster"].astype(int)
    return dge.sort_values(["cluster", "log2FC"], ascending=[True, False])


def main():
    DGE_GO_DIR.mkdir(parents=True, exist_ok=True)
    cluster_dge(read_musc()).to_csv(DGE_GO_DIR / "musc_cluster_dge.csv", index=False)


if __name__ == "__main__":
    main()
