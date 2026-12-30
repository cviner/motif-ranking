source("helper.R")

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 2) {
  stop("Usage: Rscript calculate_ranking.R <meta.txt> <sites.txt> [output, default=ranking.txt] [m, default=number of motifs in meta.txt]")
}

meta <- read.delim(args[1], quote="", comment.char="", na.strings=character(0),
                   colClasses=c(id="character", alt="character"))
sites <- read.delim(args[2])

outfile <- if (length(args) > 2) args[3] else "ranking.txt"
m <- if (length(args) > 3) as.numeric(args[4]) else nrow(meta)

x <- meta$sites_in_bin
n <- meta$total_sites
w <- meta$bin_width
s <- meta$total_width

result <- data.frame(
  id = meta$id,
  alt = meta$alt,
  N = meta$n_sequences,
  n = n,
  prevalence = n/meta$n_sequences,
  bin_width = w,
  log_adj_pvalue = meta$log_adj_pvalue,
  raw = raw.excess(x, n, w, s),
  L = lower.normal.score(x, n, w, s, m),
  zeta = lower.zeta.score(x, n, w, s, m),
  credible = lower.credible.region(x, n, w, s, m),
  cliffs.delta = sapply(meta$uid, function(uid) cliffs.delta(na.omit(sites[[uid]])))
)

result$centrimo.rank <- score.rank(-result$log_adj_pvalue)
for (score in c("raw", "L", "zeta", "credible", "cliffs.delta")) {
  result[[paste0(score, ".rank")]] <- score.rank(result[[score]])
}

result <- result[order(result$L.rank), ]

write.table(result, outfile, sep="\t", row.names=FALSE, quote=FALSE)
