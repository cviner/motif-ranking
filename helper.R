# x: sites_in_bin, n: total_sites, w: bin_width, s: total_width, m: motifs

raw.excess <- function(x, n, w, s) {
  x/n - w/s
}

lower.normal.score <- function(x, n, w, s, m, alpha=0.05) {
  theta <- x/n
  z <- qnorm(alpha/(2*m), lower.tail=FALSE)
  theta - w/s - z*sqrt(theta*(1 - theta)/n)
}

lower.zeta.score <- function(x, n, w, s, m, alpha=0.05) {
  x/n - w/s - sqrt(log(2*m/alpha)/(2*n))
}

lower.credible.region <- function(x, n, w, s, m, alpha=0.05) {
  qbeta(alpha/(2*m), x + 0.5, n - x + 0.5) - w/s
}

cliffs.delta <- function(counts) {
  s <- length(counts)
  j <- seq_len(s) - (s + 1)/2
  sum(counts*(s - 4*abs(j)))/(s*sum(counts))
}

score.rank <- function(score) {
  rank(-score, ties.method="min")
}
