# adapted from SELENON pipeline for tradeseq heatmap plotting

suppressPackageStartupMessages({
  library(pheatmap)
  library(RColorBrewer)
  library(viridisLite)
})

ts_dir <- "output/tradeseq"
FDR <- 0.05
GRID <- seq(0, 0.9, length.out = 100)  # few nuclei past 0.9
Z_LIMIT <- 2.5
AGE_GROUPS <- c("Infant", "Early Childhood", "Pre-pubertal", "Post-pubertal")
MARKERS <- c("PAX7", "MYF5", "MYOD1", "MYOG")

heatmap_matrix <- function() {
  smooth <- read.csv(file.path(ts_dir, "smooth.csv"))
  assoc <- read.csv(file.path(ts_dir, "association.csv"), row.names = 1)
  genes <- sort(rownames(assoc)[!is.na(assoc$fdr) & assoc$fdr < FDR], method = "radix")

  # genes x (4 x 100): the four age groups' curves side by side
  curve <- function(gene, group) {
    d <- smooth[smooth$gene == gene & smooth$condition == group, ]
    approx(d$time, log1p(d$yhat), xout = GRID, rule = 2)$y
  }
  smooth <- smooth[smooth$gene %in% genes, ]
  mat <- t(sapply(genes, function(g) unlist(lapply(AGE_GROUPS, function(a) curve(g, a)))))

  # z-score per gene across all four age groups (population SD), capped
  sd_pop <- sqrt(rowMeans((mat - rowMeans(mat))^2))
  sd_pop[sd_pop == 0] <- 1
  z <- pmin(pmax((mat - rowMeans(mat)) / sd_pop, -Z_LIMIT), Z_LIMIT)

  # order by the peak of the age-group-averaged z curve
  mean_curve <- Reduce(`+`, lapply(0:3, function(i) z[, i * 100 + 1:100])) / 4
  peak <- GRID[apply(mean_curve, 1, which.max)]
  order_ <- order(peak, -apply(mean_curve, 1, max))
  list(z = z[order_, ], peak = peak[order_])
}

plot_heatmap <- function(h, file) {
  # panels left to right: Infant, Early Childhood, Pre-pubertal, Post-pubertal
  annotation <- data.frame(Pseudotime = rep(GRID, 4))
  rownames(annotation) <- colnames(h$z) <- paste0("c", seq_len(ncol(h$z)))
  pheatmap(h$z, cluster_rows = FALSE, cluster_cols = FALSE, gaps_col = c(100, 200, 300),
           color = colorRampPalette(rev(brewer.pal(11, "RdYlBu")))(100),
           breaks = seq(-Z_LIMIT, Z_LIMIT, length.out = 101),
           annotation_col = annotation, annotation_colors = list(Pseudotime = plasma(100)), show_colnames = FALSE,
           labels_row = ifelse(rownames(h$z) %in% MARKERS, rownames(h$z), ""), fontsize_row = 9,
           border_color = NA, filename = file, width = 16, height = 6)
}

if (sys.nframe() == 0) {
  h <- heatmap_matrix()
  write.csv(data.frame(gene = rownames(h$z), peak_pseudotime = h$peak),
            file.path(ts_dir, "heatmap_gene_order_R.csv"), row.names = FALSE)
  plot_heatmap(h, "output/figures/18_tradeseq_heatmaps_all_age_groups_R.png")
  cat(nrow(h$z), "genes\n")
}
