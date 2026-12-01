"""
PHATE embedding of the MuSCs. This file is used to show the subcluster representation is actually connected.
The main takeaway from this plot is that cluster 4 remains connected to the quiescent embedding, while cluster 3
seems to diverge, hinting that it might not just be a simple progenitor subcluster.

Figures: 11_phate_clusters.png, 12_phate_pseudotime.png, 13_phate_feature_markers.png, 14_phate_feature_h19_igf2.png
"""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import phate
import scanpy as sc

from utils import LATENT_KEY, LEIDEN_KEY, SEED, configure_plotting, read_musc, savefig

PHATE_KNN = 15
PHATE_DECAY = 40
# Including fusogens per Casey & Doug interest
MARKERS = ["PAX7", "MYF5", "MYOD1", "MKI67", "MYOG", "MYMK", "MYMX", "MYH3"]
# Per Pam's request
MARKERS2 = ["H19", "IGF2"]
POINT_SIZE = 2
ZERO_COLOR = "#E0E0E0"
SINGLE_PANEL_SIZE = (4, 3.8)


def plot_clusters(coords, clusters):
    """Clusters colored in with same colors as found in the UMAP figures"""

    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    colors = {c: sc.pl.palettes.default_20[int(c)] for c in sorted(set(clusters), key=int)}
    order = np.random.default_rng(SEED).permutation(len(clusters))  # random draw order so no cluster hides another
    ax.scatter(coords[order, 0], coords[order, 1], c=[colors[c] for c in clusters[order]], s=POINT_SIZE,
               linewidths=0, rasterized=True)
    for cluster in colors:
        x, y = np.median(coords[clusters == cluster], axis=0)
        ax.text(x, y, cluster, fontsize=9, fontweight="bold", ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.set_title("MrVI Leiden clusters", fontsize=9)
    ax.set_axis_off()
    savefig("11_phate_clusters.png", fig)


def plot_pseudotime(adata, coords):
    """Diffusion pseudotime rooted at the highest-PAX7 cell."""

    pax7 = np.asarray(adata[:, "PAX7"].layers["lognorm"].todense()).ravel()
    total_counts = np.asarray(adata.layers["counts"].sum(axis=1)).ravel()
    well_captured = np.flatnonzero(total_counts >= np.median(total_counts))
    adata.uns["iroot"] = int(well_captured[np.argmax(pax7[well_captured])])
    sc.tl.diffmap(adata)
    sc.tl.dpt(adata)
    pt = adata.obs["dpt_pseudotime"]
    pt = pt.replace(np.inf, pt[np.isfinite(pt)].max()).to_numpy()

    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    order = np.argsort(pt)  # latest pseudotime drawn last so it is not buried
    pts = ax.scatter(coords[order, 0], coords[order, 1], c=pt[order], cmap="plasma", vmin=0,
                     vmax=np.percentile(pt, 99), s=POINT_SIZE, linewidths=0, rasterized=True)
    cbar = plt.colorbar(pts, cax=ax.inset_axes([1.0, 0.6, 0.03, 0.35]))
    cbar.outline.set_linewidth(0.4)
    cbar.ax.tick_params(labelsize=6, width=0.4, length=2)
    ax.set_title("Diffusion pseudotime", fontsize=9)
    ax.set_axis_off()
    savefig("12_phate_pseudotime.png", fig)


def plot_genes(adata, coords, genes, nrows, ncols, figsize, name):
    """Feature plots of lognorm expression. Cells with no expression are grey."""

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    for ax, gene in zip(np.ravel(axes), genes):
        expr = adata[:, gene].layers["lognorm"].toarray().ravel()
        zero = expr == 0
        ax.scatter(coords[zero, 0], coords[zero, 1], c=ZERO_COLOR, s=POINT_SIZE, linewidths=0, rasterized=True)
        shown = np.flatnonzero(~zero)
        shown = shown[np.argsort(expr[shown])]  # highest expression drawn last so it is not buried
        pts = ax.scatter(coords[shown, 0], coords[shown, 1], c=expr[shown], cmap="viridis", vmin=0,
                         vmax=np.percentile(expr[shown], 99), s=POINT_SIZE, linewidths=0, rasterized=True)
        cbar = plt.colorbar(pts, cax=ax.inset_axes([1.0, 0.6, 0.03, 0.35]))
        cbar.outline.set_linewidth(0.4)
        cbar.ax.tick_params(labelsize=6, width=0.4, length=2)
        ax.set_title(gene, fontsize=9, style="italic")
        ax.set_axis_off()
    fig.tight_layout(w_pad=3.5, h_pad=2)
    savefig(name, fig)


def main():
    configure_plotting()
    adata = read_musc()
    coords = phate.PHATE(n_components=2, knn=PHATE_KNN, decay=PHATE_DECAY, random_state=SEED, n_jobs=4,
                         verbose=0).fit_transform(adata.obsm[LATENT_KEY])

    # Plot the PHATE clusters
    plot_clusters(coords, adata.obs[LEIDEN_KEY].astype(str).to_numpy())

    # Plot the pseudotime over PHATE embedding
    plot_pseudotime(adata, coords)

    # Plot feature map of marker genes
    plot_genes(adata, coords, MARKERS, 2, 4, (13.2, 6.6), "13_phate_feature_markers.png")

    # Plot feature map of H19 and IGF2
    plot_genes(adata, coords, MARKERS2, 1, 2, (6.6, 3.2), "14_phate_feature_h19_igf2.png")


if __name__ == "__main__":
    main()
