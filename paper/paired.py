"""Paired 100-motif simulations across odd window widths (Tables S5-S8)."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import betainc, gammaln, ndtr, ndtri
from scipy.stats import kendalltau, rankdata

from scores import (credible_score, mc_error, normal_score, raw_excess,
                    write_table, zeta_score)

MOTIFS, REPLICATES, MAX_MATCHES, POSITIONS = 100, 500, 1500, 501
WIDTHS = np.arange(1, 500, 2)
SEEDS = {'I': 23651701, 'II': 23651702}
METHODS = ['significance', 'raw', 'L', 'zeta', 'credible', 'cliff']
LOG_FACTORIAL = gammaln(np.arange(MAX_MATCHES + 1) + 1.)


def draw(setting, rng):
    if setting == 'I':
        mu = np.zeros(MOTIFS)
        sd = np.sort(rng.uniform(10, 120, MOTIFS))
    else:
        mu = np.sort(rng.uniform(0, 150, MOTIFS))
        sd = np.full(MOTIFS, 30.)

    low, high = ndtr((-250 - mu)/sd), ndtr((250 - mu)/sd)
    u = rng.random((MAX_MATCHES, MOTIFS))
    distance = np.abs(np.rint(mu + sd*ndtri(low + u*(high - low))))

    increasing = np.rint(np.linspace(100, MAX_MATCHES, MOTIFS)).astype(int)
    n = np.stack([np.full(MOTIFS, 800),                        # A: fixed
                  rng.integers(100, MAX_MATCHES + 1, MOTIFS),  # B: random
                  increasing[::-1],                            # C: aligned
                  increasing])                                 # D: inverted
    return n, distance.astype(int)


def window_counts(n, distance):
    counts = np.empty((len(n), MOTIFS, len(WIDTHS)), dtype=int)
    bins = distance + 251*np.arange(MOTIFS)
    for design, sizes in enumerate(n):
        used = np.arange(MAX_MATCHES)[:, None] < sizes
        histogram = np.bincount(bins[used], minlength=251*MOTIFS)
        counts[design] = histogram.reshape(MOTIFS, 251)[:, :250].cumsum(axis=1)
    return counts


def log_tail(x, n, p, log_mass):
    tail = np.ones(x.shape)
    some = x > 0
    tail[some] = betainc(x[some], n[some] - x[some] + 1, p[some])
    small = tail < 1e-200
    tail[small] = 1
    tail = np.log(tail)

    if small.any():
        k, size, odds = x[small], n[small], p[small]/(1 - p[small])
        term = np.ones(k.shape)
        total = term.copy()
        while np.any(term > 1e-17):
            term *= np.maximum(size - k, 0)/(k + 1)*odds
            total += term
            k = k + 1
        tail[small] = log_mass[small] + np.log(total)
    return tail


def best_window(n, counts):
    shape = n.shape
    n, x = n.reshape(-1, 1), counts.reshape(-1, len(WIDTHS))
    p = WIDTHS/POSITIONS
    log_mass = (LOG_FACTORIAL[n] - LOG_FACTORIAL[x] - LOG_FACTORIAL[n - x]
                + x*np.log(p) + (n - x)*np.log1p(-p))

    # prune windows ruled out by tail bounds
    bound = np.where(x >= n*p, log_mass + np.log(n - x + 1), 0.)
    bound = bound.min(axis=1, keepdims=True)
    i, j = np.where(log_mass <= np.minimum(0, bound) + 1e-8)
    tail = np.full(x.shape, np.inf)
    tail[i, j] = log_tail(x[i, j], n[i, 0], p[j], log_mass[i, j])

    best = tail.argmin(axis=1)
    row = np.arange(len(n))
    return (WIDTHS[best].reshape(shape), x[row, best].reshape(shape),
            tail[row, best].reshape(shape))


def simulate(setting):
    rng = np.random.Generator(np.random.PCG64(SEEDS[setting]))
    truth = np.arange(MOTIFS)
    ranks = np.empty((REPLICATES, 4, MOTIFS, len(METHODS)))
    tau = np.empty((REPLICATES, 4, len(METHODS)))

    for r in range(REPLICATES):
        n, distance = draw(setting, rng)
        w, x, tail = best_window(n, window_counts(n, distance))
        total_distance = distance.cumsum(axis=0)[n - 1, truth]
        scores = np.stack([-tail,
                           raw_excess(x, n, w, POSITIONS),
                           normal_score(x, n, w, POSITIONS, MOTIFS),
                           zeta_score(x, n, w, POSITIONS, MOTIFS),
                           credible_score(x, n, w, POSITIONS, MOTIFS),
                           1 - 4*(total_distance/n)/POSITIONS], axis=-1)
        ranks[r] = rankdata(-scores, axis=1)
        for design in range(4):
            for k in range(len(METHODS)):
                r_k = ranks[r, design, :, k]
                tau[r, design, k] = kendalltau(truth, r_k)[0]
    return ranks, tau


def main(out):
    summary, top_ten, paired = [], [], []
    for setting in SEEDS:
        ranks, tau = simulate(setting)
        for d, design in enumerate('ABCD'):
            key = dict(set=setting, design=design)
            for k, method in enumerate(METHODS):
                t = tau[:, d, k]
                summary.append(dict(key, method=method, mean_tau=t.mean(),
                                    sd=t.std(ddof=1), mcse=mc_error(t)))
                for i in range(10):
                    rank = ranks[:, d, i, k]
                    top_ten.append(dict(key, method=method, true_rank=i + 1,
                                        mean_rank=rank.mean(),
                                        sd=rank.std(ddof=1)))
                if method != 'L':
                    difference = tau[:, d, METHODS.index('L')] - t
                    paired.append(dict(key, comparator=method,
                                       L_minus_comparator=difference.mean(),
                                       mcse=mc_error(difference)))

    write_table(out/'paired_tau.tsv', summary)
    write_table(out/'paired_top_ten.tsv', top_ten)
    write_table(out/'paired_differences.tsv', paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='Directory for output')
    main(parser.parse_args().out)
