# adapted from SELENON pipeline for tradeseq fitting / pre-process

suppressPackageStartupMessages({
  library(tradeSeq)
  library(Matrix)
  library(SummarizedExperiment)
})

out_root <- if (Sys.getenv("CB_VARIANT") == "noMT") "output_noMT" else "output"
ts_dir <- file.path(out_root, "tradeseq")
args <- commandArgs(trailingOnly = TRUE)
genes_file <- if (length(args) >= 1) args[1] else file.path(ts_dir, "genes_to_fit.txt")
out_dir <- if (length(args) >= 2) file.path(ts_dir, args[2]) else ts_dir
batch_dir <- file.path(out_dir, "batches")
dir.create(batch_dir, recursive = TRUE, showWarnings = FALSE)

BATCH_SIZE <- 25
NKNOTS <- as.integer(Sys.getenv("TRADESEQ_NKNOTS", "6"))  # override only for the knot sensitivity check
age_levels <- c("Infant", "Early Childhood", "Pre-pubertal", "Post-pubertal")

counts <- as(readMM(file.path(ts_dir, "counts.mtx")), "CsparseMatrix")
rownames(counts) <- readLines(file.path(ts_dir, "genes.txt"))
colnames(counts) <- readLines(file.path(ts_dir, "cells.txt"))
meta <- read.csv(file.path(ts_dir, "cell_metadata.csv"))
stopifnot(identical(meta$cell, colnames(counts)))
if (length(args) >= 3) {  # one cohort only
  keep <- meta$batch == args[3]
  counts <- counts[, keep]
  meta <- meta[keep, ]
}

genes <- readLines(genes_file)
conditions <- factor(meta$age_group, levels = age_levels)
pseudotime <- matrix(meta$pseudotime, ncol = 1)
cell_weights <- matrix(1, nrow = ncol(counts), ncol = 1)  # one lineage, every nucleus on it
offset <- log(Matrix::colSums(counts))

for (i in seq_along(batches <- split(genes, ceiling(seq_along(genes) / BATCH_SIZE)))) {
  path <- file.path(batch_dir, sprintf("batch_%03d.rds", i))
  if (file.exists(path)) next
  set.seed(4269)
  fit <- tryCatch(
    fitGAM(counts = as.matrix(counts[batches[[i]], , drop = FALSE]), pseudotime = pseudotime,
           cellWeights = cell_weights, conditions = conditions, offset = offset, nknots = NKNOTS,
           parallel = FALSE, verbose = FALSE),
    error = function(e) { message(sprintf("batch %d failed: %s", i, conditionMessage(e))); NULL })
  if (is.null(fit)) next
  fit <- fit[which(rowData(fit)$tradeSeq$converged), ]  # genes whose GAM did not converge are dropped
  saveRDS(list(assoc = associationTest(fit, lineages = TRUE), cond = conditionTest(fit),
               smooth = predictSmooth(fit, gene = rownames(fit), nPoints = 100, tidy = TRUE)), path)
  message(sprintf("batch %d / %d done (%d genes)", i, length(batches), nrow(fit)))
}

res <- lapply(list.files(batch_dir, full.names = TRUE), readRDS)
assoc <- do.call(rbind, lapply(res, `[[`, "assoc"))
cond <- do.call(rbind, lapply(res, `[[`, "cond"))
assoc$fdr <- p.adjust(assoc$pvalue, method = "BH")
cond$fdr <- p.adjust(cond$pvalue, method = "BH")
write.csv(assoc, file.path(out_dir, "association.csv"))
write.csv(cond, file.path(out_dir, "condition.csv"))
write.csv(do.call(rbind, lapply(res, `[[`, "smooth")), file.path(out_dir, "smooth.csv"), row.names = FALSE)
message(sprintf("%d genes fit; %d with association FDR < 0.05; %d with condition (age) FDR < 0.05",
                nrow(assoc), sum(assoc$fdr < 0.05, na.rm = TRUE), sum(cond$fdr < 0.05, na.rm = TRUE)))
