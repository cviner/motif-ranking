"""Shared-peak dependence and null window-selection simulations."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import binom, kendalltau, norm, rankdata

from scores import (credible_score, mc_error, normal_score, raw_excess,
                    write_table, zeta_score)

MOTIFS, PEAKS, POSITIONS, CENTRE = 48, 800, 491, 51
WIDTHS = np.array([11, 25, 51, 75, 101, 151, 201, 301, 401])
ENRICHMENT = np.linspace(0.03, 0.35, MOTIFS)
SHARING = [0., 0.5, 0.9]
METHODS = ['significance', 'raw', 'L', 'zeta', 'credible', 'cliff']


def log_tails(max_n):
    n = np.arange(max_n + 1)[:, None]
    x = np.arange(max_n + 1)
    return np.array([binom.logsf(x - 1, n, p) for p in WIDTHS/POSITIONS])


def positions(u):
    return np.where(u[:, :, 1] < ENRICHMENT[:, None],
                    (POSITIONS - CENTRE)//2 + (u[:, :, 2]*CENTRE).astype(int),
                    (u[:, :, 2]*POSITIONS).astype(int))


def all_scores(hit, position, tails):
    n = hit.sum(axis=1)
    distance = np.abs(position - POSITIONS//2)
    counts = np.array([(hit & (distance <= w//2)).sum(axis=1) for w in WIDTHS])
    tail = tails[np.arange(len(WIDTHS))[:, None], n, counts]
    best = tail.argmin(axis=0)
    motif = np.arange(MOTIFS)
    x, w = counts[best, motif], WIDTHS[best]
    cliff = ((1 - 4*distance/POSITIONS)*hit).sum(axis=1)/n
    return [-tail[best, motif],
            raw_excess(x, n, w, POSITIONS),
            normal_score(x, n, w, POSITIONS, MOTIFS),
            zeta_score(x, n, w, POSITIONS, MOTIFS),
            credible_score(x, n, w, POSITIONS, MOTIFS),
            cliff]


def shared_peaks(replicates=500):
    rng = np.random.Generator(np.random.PCG64(23652026))
    increasing = np.linspace(0.10, 0.90, MOTIFS)
    frequencies = dict(constant=np.full(MOTIFS, 0.5), increasing=increasing,
                       decreasing=increasing[::-1])
    tails = log_tails(PEAKS)
    family = np.arange(MOTIFS)//6
    tau = {(d, f): np.empty((replicates, len(METHODS)))
           for d in SHARING for f in frequencies}
    first = {key: np.zeros((replicates, len(METHODS))) for key in tau}

    for r in range(replicates):
        common = rng.random((8, PEAKS, 3))[family]
        own = rng.random((MOTIFS, PEAKS, 3))
        copied = rng.random((MOTIFS, PEAKS, 1))
        for d in SHARING:
            u = np.where(copied < d, common, own)
            position = positions(u)
            for name, frequency in frequencies.items():
                hit = u[:, :, 0] < frequency[:, None]
                for k, score in enumerate(all_scores(hit, position, tails)):
                    rank = rankdata(-score, method='min')
                    tau[d, name][r, k] = kendalltau(-ENRICHMENT, rank)[0]
                    if rank[-1] == 1:
                        first[d, name][r, k] = 1/(rank == 1).sum()

    rows = []
    for (d, name), t in tau.items():
        difference = t[:, [METHODS.index('L')]] - t
        for k, method in enumerate(METHODS):
            rows.append(dict(sharing=d, hit_frequency=name, method=method,
                             mean_tau=t[:, k].mean(),
                             first_place=first[d, name][:, k].mean(),
                             L_minus_method=difference[:, k].mean(),
                             mcse=mc_error(difference[:, k])))
    return rows


def null_windows(replicates=100000):
    rng = np.random.Generator(np.random.PCG64(23651703))
    p = WIDTHS/POSITIONS
    rings = np.diff(np.r_[0, WIDTHS, POSITIONS]/POSITIONS)
    rows = []
    for n in (100, 800):
        x = rng.multinomial(n, rings, size=replicates)[:, :-1].cumsum(axis=1)
        tail = binom.logsf(np.arange(n + 1)[:, None] - 1, n, p)
        best = tail[x, np.arange(len(p))].argmin(axis=1)
        row = np.arange(replicates)
        theta = x/n
        excess = theta - p
        lower = excess - norm.isf(0.025)*np.sqrt(theta*(1 - theta)/n)
        selected = excess[row, best]
        for limit, positive in [
                ('normal, fixed window', lower[:, 2] > 0),
                ('normal, selected window', lower[row, best] > 0),
                ('Hoeffding, selected window',
                 selected > np.sqrt(np.log(2/0.05)/(2*n))),
                ('Hoeffding, selected from nine windows',
                 selected > np.sqrt(np.log(2*9/0.05)/(2*n)))]:
            rows.append(dict(n=n, limit=limit, positive_rate=positive.mean()))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='Directory for output')
    out = parser.parse_args().out
    write_table(out/'dependence.tsv', shared_peaks())
    write_table(out/'null_windows.tsv', null_windows())
