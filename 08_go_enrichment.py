"""
GO Biological Process enrichment of each cluster's DE genes from 07_dge.py (run that first).

Up and down genes are tested separately with PANTHER against a background of every gene that could have been called DE. 
Correlated genes come from the GO human annotation file.

Output tables (output/dge_go/)
    go_all_de_genes.csv
    go_upregulated.csv
    go_downregulated.csv

Figures (output/go_dotplots/): go_dotplot_cluster<N>.png
"""

import gzip
import json
import textwrap
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator

from utils import DATA_DIR, LEIDEN_KEY, OUT_DIR, configure_plotting, read_musc, savefig

GO_DIR = DATA_DIR / "tables" / "go_resources"  # go-basic.obo and goa_human.gaf.gz
DGE_GO_DIR = OUT_DIR / "dge_go"
DOTPLOT_DIR = OUT_DIR / "go_dotplots"
PANTHER_URL = "https://pantherdb.org/services/oai/pantherdb/enrich/overrep"
GO_BP = "GO:0008150"

MIN_PCT = 0.10  # same cutoff as used for DGE script
MAX_FDR = 0.05
TERM_SIZE = (15, 500)  # drops very small and very broad terms
RIBOSOMAL_GENES = r"^(?:RPL\d|RPS\d|RPLP|RPSA$)"  
MITO_GENES = "MT-"  

N_TERMS_SHOWN = 10
MAX_TERM_OVERLAP = 0.7  # skip a term if it shares this many genes with one already shown
SIGNIFICANCE_CMAP = LinearSegmentedColormap.from_list("significance", ["blue", "#C00080", "red"])
DIRECTION_TITLES = {"up": "Upregulated", "down": "Downregulated"}


def background_genes(adata):
    """Genes detected in >= MIN_PCT of nuclei in at least one cluster, minus mito and ribosomal genes."""

    detected = adata.layers["counts"].tocsr() > 0
    clusters = adata.obs[LEIDEN_KEY].astype(str).to_numpy()
    pct = np.vstack([np.asarray(detected[clusters == c].mean(axis=0)).ravel() for c in np.unique(clusters)])
    genes = adata.var_names[(pct >= MIN_PCT).any(axis=0)]
    return sorted(genes[~genes.str.startswith(MITO_GENES) & ~genes.str.match(RIBOSOMAL_GENES)])


def panther(genes, background):
    data = urllib.parse.urlencode({
        "geneInputList": ",".join(genes), "organism": "9606", "refInputList": ",".join(background),
        "refOrganism": "9606", "annotDataSet": GO_BP, "enrichmentTestType": "FISHER", "correction": "FDR",
    }).encode()
    # PANTHER blocks python's default user agent
    request = urllib.request.Request(PANTHER_URL, data=data, headers={"User-Agent": "Mozilla/5.0"})
    # server sometimes times out for a few minutes, so retry with longer waits
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=300) as resp:
                return json.load(resp)["results"]
        except Exception:
            if attempt == 5:
                raise
            time.sleep(30 * 2 ** attempt)


def enriched_terms(de, background):
    """Significant GO terms for each cluster's up and down genes."""

    rows = []
    for (cluster, direction), d in de.groupby(["cluster", "direction"]):
        res = panther(d["gene"].tolist(), background)
        for r in res["result"]:
            rows.append({
                "cluster": cluster, "direction": direction, "go_id": r["term"].get("id", ""),
                "go_term": r["term"]["label"], "over_or_under": r["plus_minus"],
                "genes_in_list": r["number_in_list"], "n_list": res["input_list"]["mapped_count"],
                "genes_in_background": r["number_in_reference"], "fold_enrichment": r["fold_enrichment"],
                "fdr": r["fdr"],
            })
    terms = pd.DataFrame(rows)
    terms = terms[(terms["over_or_under"] == "+") & (terms["fdr"] < MAX_FDR) & (terms["go_id"] != "")
                  & terms["genes_in_background"].between(*TERM_SIZE)]
    return terms.sort_values("fdr")


def gene_to_go_bp(genes):
    """Each gene's GO BP terms, including all parent terms."""

    parents, term = defaultdict(set), None
    for line in open(GO_DIR / "go-basic.obo"):
        line = line.strip()
        if line == "[Term]":
            term = None
        elif line.startswith("id: GO:"):
            term = line[4:]
        elif term and line.startswith("is_a: "):
            parents[term].add(line.split()[1])
        elif term and line.startswith("relationship: part_of "):
            parents[term].add(line.split()[2])

    @cache
    def ancestors(term):
        return frozenset({term}.union(*(ancestors(p) for p in parents.get(term, ()))))

    wanted, direct = set(genes), defaultdict(set)
    with gzip.open(GO_DIR / "goa_human.gaf.gz", "rt") as gaf:
        for line in gaf:
            if line.startswith("!"):
                continue
            f = line.split("\t")
            # f[2] = gene, f[3] = qualifier, f[4] = GO id, f[8] = aspect (P = biological process)
            if f[8] == "P" and f[2] in wanted and "NOT" not in f[3]:
                direct[f[2]].add(f[4])
    return {g: set().union(*(ancestors(t) for t in terms)) for g, terms in direct.items()}


def annotate_de(de, terms, gene_terms):
    """Adds each DE gene's enriched GO terms to the DE table."""

    enriched = dict(list(terms.groupby(["cluster", "direction"])))

    def gene_functions(row):
        d = enriched.get((row["cluster"], row["direction"]), terms.iloc[:0])
        hits = d[d["go_id"].isin(gene_terms.get(row["gene"], ()))]
        top = hits.iloc[0] if len(hits) else None
        return pd.Series({
            "n_enriched_go_terms": len(hits),
            "top_go_term": "" if top is None else top["go_term"],
            "top_go_term_fold_enrichment": np.nan if top is None else top["fold_enrichment"],
            "top_go_term_fdr": np.nan if top is None else top["fdr"],
            "enriched_go_terms": "; ".join(hits["go_term"]),
        })

    annotated = pd.concat([de, de.apply(gene_functions, axis=1)], axis=1)
    annotated["ribosomal_gene"] = annotated["gene"].str.match(RIBOSOMAL_GENES)
    return annotated


def shown_terms(d, members):
    """Top terms by FDR, skipping near-duplicates (GO often returns a parent and child with the same genes)."""

    kept, kept_genes = [], []
    for i, term in d.sort_values("fdr").iterrows():
        genes = members(term["go_id"])
        if all(len(genes & g) / len(genes | g) < MAX_TERM_OVERLAP for g in kept_genes):
            kept.append(i)
            kept_genes.append(genes)
        if len(kept) == N_TERMS_SHOWN:
            break
    return d.loc[kept]


def go_dotplot(cluster, shown):
    """clusterProfiler-style dot plot, up and down terms side by side."""

    all_terms = pd.concat(shown.values())
    labels = [textwrap.fill(t, 45) for t in all_terms["go_term"]]
    y = np.arange(len(labels))[::-1]
    significance = -np.log10(all_terms["fdr"])
    norm = Normalize(vmin=significance.min(), vmax=max(significance.max(), significance.min() + 1))
    max_count = all_terms["genes_in_list"].max()

    fig = plt.figure(figsize=(9, max(5.2, 0.3 * len(labels) + 1.3)), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.25])
    axes = [fig.add_subplot(grid[0])]
    axes.append(fig.add_subplot(grid[1], sharex=axes[0], sharey=axes[0]))
    axes[1].tick_params(labelleft=False)
    key = fig.add_subplot(grid[2])  # holds the legends
    key.axis("off")
    start = 0
    for ax, (direction, d) in zip(axes, shown.items()):
        pos = y[start:start + len(d)]
        start += len(d)
        pts = ax.scatter(d["genes_in_list"] / d["n_list"], pos, s=250 * d["genes_in_list"] / max_count,
                         c=-np.log10(d["fdr"]), cmap=SIGNIFICANCE_CMAP, norm=norm, edgecolors="none", zorder=3)
        if d.empty:
            ax.text(0.5, 0.5, "No enriched terms", transform=ax.transAxes, ha="center", va="center", fontsize=8,
                    color="grey")
        ax.grid(color="#EBEBEB", linewidth=0.6)
        ax.set_axisbelow(True)
        # grey title bar above each panel
        header = ax.inset_axes([0, 1.0, 1, 0.3 / fig.get_figheight()])
        header.set_facecolor("#D9D9D9")
        header.set_xticks([])
        header.set_yticks([])
        header.text(0.5, 0.5, DIRECTION_TITLES[direction], ha="center", va="center", fontsize=9)
    axes[0].set_yticks(y, labels, fontsize=8)
    axes[0].set_ylim(-0.7, len(labels) - 0.3)
    axes[0].set_xlim(0, (all_terms["genes_in_list"] / all_terms["n_list"]).max() * 1.15)
    xlabel = fig.supxlabel("GeneRatio", fontsize=9)
    title = fig.suptitle(f"Cluster {cluster}", fontsize=10)

    # count legend with the color bar underneath
    lo = all_terms["genes_in_list"].min()
    counts = [int(c) for c in MaxNLocator(nbins=4, integer=True).tick_values(lo, max_count) if lo <= c <= max_count]
    counts = counts or [int(lo)]
    handles = [plt.scatter([], [], s=250 * c / max_count, c="black", edgecolors="none") for c in counts]
    key.legend(handles, counts, title="Count", loc="upper left", alignment="left", frameon=False, fontsize=8,
               title_fontsize=9, labelspacing=1.3, handletextpad=1.2, borderaxespad=0)
    bar_height = 2.0 / fig.get_figheight()
    bar_top = 1 - 2.5 / fig.get_figheight()
    cax = key.inset_axes([0, bar_top - bar_height, 0.28, bar_height])
    cbar = fig.colorbar(pts, cax=cax)
    cax.set_title("-log$_{10}$(p.adjust)", fontsize=9, loc="left", pad=8)
    cbar.ax.tick_params(which="both", labelsize=8, length=0)
    cax.grid(False)

    # center the x label and title on the two panels, not the whole figure
    fig.canvas.draw()
    fig.set_layout_engine("none")
    middle = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
    xlabel.set_x(middle)
    title.set_x(middle)
    savefig(f"go_dotplot_cluster{cluster}.png", fig, folder=DOTPLOT_DIR)


def plot_go_dotplots(terms, de, gene_terms):
    for cluster in sorted(de["cluster"].unique()):
        shown = {}
        for direction in DIRECTION_TITLES:
            in_list = de.loc[(de["cluster"] == cluster) & (de["direction"] == direction), "gene"]

            def members(go_id):
                return {g for g in in_list if go_id in gene_terms.get(g, ())}

            d = terms[(terms["cluster"] == cluster) & (terms["direction"] == direction)]
            shown[direction] = shown_terms(d, members)
        go_dotplot(cluster, shown)


def main():
    configure_plotting()
    de = pd.read_csv(DGE_GO_DIR / "musc_cluster_dge.csv")
    de["direction"] = np.where(de["log2FC"] > 0, "up", "down")

    terms = enriched_terms(de[~de["gene"].str.match(RIBOSOMAL_GENES)], background_genes(read_musc()))
    gene_terms = gene_to_go_bp(de["gene"].unique())

    annotated = annotate_de(de, terms, gene_terms)
    annotated.to_csv(DGE_GO_DIR / "go_all_de_genes.csv", index=False)
    kept = annotated[~annotated["ribosomal_gene"]].drop(columns="ribosomal_gene")
    kept[kept["direction"] == "up"].to_csv(DGE_GO_DIR / "go_upregulated.csv", index=False)
    kept[kept["direction"] == "down"].sort_values(["cluster", "log2FC"]).to_csv(
        DGE_GO_DIR / "go_downregulated.csv", index=False)

    plot_go_dotplots(terms, de, gene_terms)


if __name__ == "__main__":
    main()
