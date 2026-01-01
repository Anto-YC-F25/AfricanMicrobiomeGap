#!/usr/bin/env Rscript
# Per-sample DADA2 → Greengenes 13.8 genus relative abundance (Armstrong-parity).
suppressPackageStartupMessages({
  library(dada2)
  library(ShortRead)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
`%||%` <- function(a, b) if (!is.null(a) && !is.na(a) && a != "") a else b

get_opt <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) return(default)
  args[[i + 1]]
}

sample_id <- get_opt("--sample-id")
r1 <- get_opt("--r1")
r2 <- get_opt("--r2")
outdir <- get_opt("--outdir", ".")
threads <- as.integer(get_opt("--threads", "4"))
trim_left <- as.integer(get_opt("--trim-left", "0"))
trim_left_r2 <- as.integer(get_opt("--trim-left-r2", "0"))
trunc_len <- as.integer(get_opt("--trunc-len", "0"))
trunc_len_r2 <- as.integer(get_opt("--trunc-len-r2", "0"))
max_ee <- as.numeric(get_opt("--max-ee", "2"))
max_ee_r2 <- as.numeric(get_opt("--max-ee-r2", "2"))
# Armstrong: Greengenes 13.8 via assignTaxonomy. Accept legacy --silva-train alias.
tax_train <- get_opt("--tax-train", "")
if (!nzchar(tax_train %||% "")) tax_train <- get_opt("--silva-train", "")
tax_species <- get_opt("--tax-species", "")
if (!nzchar(tax_species %||% "")) tax_species <- get_opt("--silva-species", "")
tax_db_name <- get_opt("--tax-db", "greengenes_13_8")

stopifnot(!is.null(sample_id), !is.null(r1), file.exists(r1))

paired <- !is.null(r2) && file.exists(r2) && file.info(r2)$size > 100

filt_dir <- file.path(outdir, "filtered")
dir.create(filt_dir, showWarnings = FALSE, recursive = TRUE)
filt1 <- file.path(filt_dir, paste0(sample_id, "_F_filt.fastq.gz"))
filt2 <- file.path(filt_dir, paste0(sample_id, "_R_filt.fastq.gz"))

# Auto truncLen from empirical read widths (avoid ShortRead::qa column drift)
auto_trunc <- function(fq, fallback = 200L) {
  sr <- tryCatch(readFastq(fq, n = 5000L), error = function(e) NULL)
  if (is.null(sr) || length(sr) == 0) return(fallback)
  lens <- width(sread(sr))
  as.integer(max(50L, floor(as.numeric(quantile(lens, probs = 0.1, na.rm = TRUE)))))
}

if (trunc_len <= 0) trunc_len <- auto_trunc(r1, 220L)
if (paired && trunc_len_r2 <= 0) trunc_len_r2 <- auto_trunc(r2, 200L)

message(sprintf("[dada2] sample=%s paired=%s trunc=%s/%s", sample_id, paired, trunc_len, if (paired) trunc_len_r2 else NA))

if (paired) {
  out_ft <- filterAndTrim(
    r1, filt1, r2, filt2,
    trimLeft = c(trim_left, trim_left_r2),
    truncLen = c(trunc_len, trunc_len_r2),
    maxN = 0, maxEE = c(max_ee, max_ee_r2),
    truncQ = 2, rm.phix = TRUE, compress = TRUE,
    multithread = threads
  )
} else {
  out_ft <- filterAndTrim(
    r1, filt1,
    trimLeft = trim_left,
    truncLen = trunc_len,
    maxN = 0, maxEE = max_ee,
    truncQ = 2, rm.phix = TRUE, compress = TRUE,
    multithread = threads
  )
}

reads_in <- as.integer(out_ft[1, "reads.in"])
reads_out <- as.integer(out_ft[1, "reads.out"])
if (is.na(reads_out) || reads_out < 10) {
  stop(sprintf("Too few reads after filterAndTrim: in=%s out=%s", reads_in, reads_out))
}

if (paired) {
  err_f <- learnErrors(filt1, multithread = threads, nbases = 1e8, verbose = TRUE)
  err_r <- learnErrors(filt2, multithread = threads, nbases = 1e8, verbose = TRUE)
  derep_f <- derepFastq(filt1)
  derep_r <- derepFastq(filt2)
  dd_f <- dada(derep_f, err = err_f, multithread = threads)
  dd_r <- dada(derep_r, err = err_r, multithread = threads)
  merged <- mergePairs(dd_f, derep_f, dd_r, derep_r, verbose = TRUE)
  seqtab <- makeSequenceTable(merged)
} else {
  err_f <- learnErrors(filt1, multithread = threads, nbases = 1e8, verbose = TRUE)
  derep_f <- derepFastq(filt1)
  dd_f <- dada(derep_f, err = err_f, multithread = threads)
  seqtab <- makeSequenceTable(dd_f)
}

seqtab_nochim <- removeBimeraDenovo(seqtab, method = "consensus", multithread = threads)
asv_pre <- sum(seqtab)
asv_post <- sum(seqtab_nochim)
n_asv <- ncol(seqtab_nochim)

# Persist ASV table so taxonomy DB swaps do not require a FASTQ re-run
saveRDS(seqtab_nochim, file.path(outdir, "seqtab_nochim.rds"))
asv_seqs <- colnames(seqtab_nochim)
writeLines(asv_seqs, file.path(outdir, "asv_seqs.fasta.tmp"))
# Write proper FASTA
fa <- file.path(outdir, "asv_seqs.fasta")
con <- file(fa, "w")
for (i in seq_along(asv_seqs)) {
  writeLines(sprintf(">ASV_%d", i), con)
  writeLines(asv_seqs[[i]], con)
}
close(con)
unlink(file.path(outdir, "asv_seqs.fasta.tmp"))

tax <- NULL
tax_method <- "none"
if (!is.null(tax_train) && nzchar(tax_train) && file.exists(tax_train)) {
  message(sprintf("[dada2] assignTaxonomy db=%s file=%s", tax_db_name, tax_train))
  tax <- assignTaxonomy(seqtab_nochim, tax_train, multithread = threads)
  tax_method <- paste0("assignTaxonomy:", tax_db_name)
  if (!is.null(tax_species) && nzchar(tax_species) && file.exists(tax_species)) {
    tax <- addSpecies(tax, tax_species)
    tax_method <- paste0(tax_method, "+addSpecies")
  }
} else {
  # Placeholder taxonomy: ASV id as genus — smoke contract only, not ML-ready.
  message("[dada2] WARNING: no tax train set — writing ASV pseudo-genera (NOT ML-ready)")
  tax <- matrix(NA_character_, nrow = n_asv, ncol = 6,
                dimnames = list(colnames(seqtab_nochim),
                                c("Kingdom", "Phylum", "Class", "Order", "Family", "Genus")))
  tax[, "Genus"] <- paste0("ASV_", seq_len(n_asv))
  tax_method <- "placeholder_asv"
}

# Armstrong-style filters (kingdom Bacteria; drop mito/chloro/cyano)
keep <- rep(TRUE, n_asv)
if ("Kingdom" %in% colnames(tax)) {
  k <- as.character(tax[, "Kingdom"])
  keep <- keep & (is.na(k) | grepl("Bacteria", k, ignore.case = TRUE))
}
if ("Family" %in% colnames(tax)) {
  fam <- as.character(tax[, "Family"])
  keep <- keep & !(tolower(fam) %in% c("mitochondria"))
}
if ("Class" %in% colnames(tax)) {
  cls <- as.character(tax[, "Class"])
  keep <- keep & !(tolower(cls) %in% c("chloroplast"))
}
if ("Phylum" %in% colnames(tax)) {
  phy <- as.character(tax[, "Phylum"])
  keep <- keep & !(grepl("Cyanobacteria|Chloroplast", phy, ignore.case = TRUE))
}
n_filtered <- sum(!keep)
if (n_filtered > 0 && n_filtered < n_asv) {
  seqtab_nochim <- seqtab_nochim[, keep, drop = FALSE]
  tax <- tax[keep, , drop = FALSE]
  n_asv <- ncol(seqtab_nochim)
  message(sprintf("[dada2] filtered %d non-bacterial/mito/chloro ASVs; n_asv=%d", n_filtered, n_asv))
}

# Write ASV×taxonomy for audit
tax_df <- data.frame(
  asv_id = paste0("ASV_", seq_len(nrow(tax))),
  sequence = rownames(tax),
  tax,
  count = as.numeric(seqtab_nochim[1, ]),
  stringsAsFactors = FALSE
)
write.table(tax_df, file.path(outdir, "asv_taxonomy.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

counts <- as.numeric(seqtab_nochim[1, ])
genera <- as.character(tax[, "Genus"])
genera[is.na(genera) | genera == ""] <- "Unassigned"
# Strip Greengenes trailing clutter (rare)
genera <- gsub("\\[|\\]", "", genera)
agg <- tapply(counts, genera, sum)
agg <- sort(agg, decreasing = TRUE)
rel <- agg / sum(agg)

out_tsv <- file.path(outdir, "genus_relab.tsv")
write.table(
  data.frame(genus = names(rel), count = as.numeric(agg), rel_abundance = as.numeric(rel),
             stringsAsFactors = FALSE),
  file = out_tsv, sep = "\t", quote = FALSE, row.names = FALSE
)

stats <- list(
  sample_id = sample_id,
  paired = paired,
  reads_in = reads_in,
  reads_out = reads_out,
  asv_reads_pre_chimera = as.numeric(asv_pre),
  asv_reads_post_chimera = as.numeric(asv_post),
  n_asv = as.integer(n_asv),
  n_asv_filtered_out = as.integer(n_filtered),
  n_genera = length(rel),
  trunc_len = trunc_len,
  trunc_len_r2 = if (paired) trunc_len_r2 else NA,
  tax_method = tax_method,
  tax_db = tax_db_name,
  top_genus = names(rel)[1],
  top_genus_rel = unname(rel[1]),
  seqtab_rds = "seqtab_nochim.rds",
  asv_taxonomy_tsv = "asv_taxonomy.tsv"
)
write_json(stats, file.path(outdir, "dada2_stats.json"), auto_unbox = TRUE, pretty = TRUE)
message(sprintf("[dada2] wrote %s genera=%d tax=%s", out_tsv, length(rel), tax_method))
