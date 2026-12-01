"""
Shared settings and helpers for the MuSC (satellite cell) pipeline.

Run 01_subcluster.py first; it writes the clustered MuSC object that the other scripts read.

Sources
    configure_plotting, savefig, present_genes: adapted from the upstream FAP analysis
    repository (https://github.com/sorrymaker03/Pediatric_FAPs).
    Age groups: pediatric age brackets from the GTEx Portal (https://gtexportal.org).
"""

from pathlib import Path

import anndata
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

anndata.settings.allow_write_nullable_strings = True

DATA_DIR = Path(__file__).resolve().parents[1] / "MrVI"
FULL_ATLAS_H5AD = DATA_DIR / "full_atlas_SoupX_MRVI_final.h5ad"
MRVI_MODEL_DIR = DATA_DIR / "mrvi_model"
AGE_MODEL_DIR = DATA_DIR / "mrvi_model_age"

OUT_DIR = Path(__file__).resolve().parent / "output"
FIG_DIR = OUT_DIR / "figures"
AGE_DIR = OUT_DIR / "results_age"
MUSC_H5AD = OUT_DIR / "musc_mrvi.h5ad"

SAMPLE_KEY = "orig.ident"
BATCH_KEY = "batch"  # B = BCH, C = Cornell
AGE_KEY = "age"
AGE_GROUP_KEY = "age_group"
LEIDEN_KEY = "leiden_musc"
LATENT_KEY = "X_mrvi_u"

SEED = 4269
MRVI_N_LATENT = 20
MRVI_MAX_EPOCHS = 100
MRVI_BATCH_SIZE = 256

AGE_GROUP_BINS = [0, 2, 8, 12.5, np.inf]  # [0,2), [2,8), [8,12.5), [12.5, oldest donor]
AGE_GROUP_LABELS = ["Infant", "Early Childhood", "Pre-pubertal", "Post-pubertal"]


def configure_plotting():
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["font.family"] = "Arial"
    sc.settings.set_figure_params(dpi=120, dpi_save=300, frameon=False, fontsize=9)


def savefig(names, fig=None, folder=FIG_DIR):
    """Saves a figure (the current one by default) under one or more file names, then closes it."""

    folder.mkdir(parents=True, exist_ok=True)
    fig = fig or plt.gcf()
    for name in [names] if isinstance(names, str) else names:
        fig.savefig(folder / name, bbox_inches="tight")
    plt.close(fig)


def present_genes(adata, genes):
    return [g for g in genes if g in adata.var_names]


def read_musc():
    """Loads the clustered MuSC object and bins donor age into age groups."""

    adata = sc.read_h5ad(MUSC_H5AD)
    adata.obs[AGE_GROUP_KEY] = pd.Categorical(
        pd.cut(adata.obs[AGE_KEY], bins=AGE_GROUP_BINS, labels=AGE_GROUP_LABELS, right=False),
        categories=AGE_GROUP_LABELS,
    )
    clusters = sorted(adata.obs[LEIDEN_KEY].astype(str).unique(), key=int)
    adata.obs[LEIDEN_KEY] = pd.Categorical(adata.obs[LEIDEN_KEY].astype(str), categories=clusters)
    return adata
