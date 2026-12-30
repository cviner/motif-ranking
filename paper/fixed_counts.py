"""Fixed match-count simulations and exact sums (Tables S13-S14)."""
import argparse
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binom

from dependence import (CENTRE, ENRICHMENT, MOTIFS, PEAKS, POSITIONS, SHARING,
                        WIDTHS, log_tails, positions)
from scores import mc_error, normal_score, raw_excess, write_table

SCORES = {'raw': lambda x, n, w, s, m: raw_excess(x, n, w, s),
          'L': normal_score}
EXCESS = ENRICHMENT*(1 - CENTRE/POSITIONS)
CENTRAL = CENTRE/POSITIONS + EXCESS


def evaluate(truth, score):
    i, j = np.triu_indices(len(truth), 1)
    expected = np.sign(truth[i] - truth[j])
    observed = np.sign(score[:, i] - score[:, j])
    tau = observed @ expected/np.sqrt((expected @ expected)
                                      * (observed**2).sum(axis=1))
    best = truth == truth.max()
    first = score == score.max(axis=1, keepdims=True)
    credit = first[:, best].sum(axis=1)/first.sum(axis=1)
    top = score[:, best].max(axis=1, keepdims=True)
    rank = (score > top).sum(axis=1) + ((score == top).sum(axis=1) + 1)/2
    return np.array([tau, credit, rank])


def compare(key, metric, raw, lower):
    return dict(key, metric=metric, raw=raw.mean(), L=lower.mean(),
                L_minus_raw=(lower - raw).mean(), mcse=mc_error(lower - raw))


def assignments(rng, replicates=500):
    ramp = np.rint(np.linspace(100, 720, MOTIFS)).astype(int)
    half = np.repeat([100, 400], MOTIFS//2)
    tails = log_tails(PEAKS)
    window = np.arange(len(WIDTHS))[:, None]
    family = np.arange(MOTIFS)//6
    motif = np.arange(MOTIFS)
    scores = defaultdict(list)

    for _ in range(replicates):
        common = rng.random((8, PEAKS, 3))[family]
        own = rng.random((MOTIFS, PEAKS, 3))
        copied = rng.random((MOTIFS, PEAKS, 1))
        order = rng.permutation(MOTIFS)
        counts = {'100 for all': np.full(MOTIFS, 100),
                  '400 for all': np.full(MOTIFS, 400),
                  '400 for stronger half': half,
                  '400 for random half': half[order],
                  '400 for weaker half': half[::-1],
                  '100 to 720, increasing': ramp,
                  '100 to 720, random': ramp[order],
                  '100 to 720, decreasing': ramp[::-1]}
        for d in SHARING:
            u = np.where(copied < d, common, own)
            distance = np.abs(positions(u) - POSITIONS//2)
            peak = np.argsort(u[:, :, 0], axis=1)
            distance = np.take_along_axis(distance, peak, axis=1)
            inside = (distance <= WIDTHS[:, None, None]//2).cumsum(axis=2)
            for name, n in counts.items():
                x = inside[:, motif, n - 1]
                best = tails[window, n, x].argmin(axis=0)
                scores[d, name].append(
                    [score(x[best, motif], n, WIDTHS[best], POSITIONS, MOTIFS)
                     for score in SCORES.values()])

    rows = []
    for (d, name), values in scores.items():
        raw, lower = (evaluate(ENRICHMENT, v)
                      for v in np.array(values).transpose(1, 0, 2))
        key = dict(sharing=d, matches=name)
        rows.append(compare(key, 'tau', raw[0], lower[0]))
        rows.append(compare(key, 'first place', raw[1], lower[1]))
    return rows


def strongest_motif(replicates=20000, batch=250):
    # Table S14 ran on x86-64; NumPy multinomial draws differ slightly on arm64
    rng = np.random.default_rng(23651218)
    a = ENRICHMENT[:, None]
    inside = (1 - a)*WIDTHS/POSITIONS + a*np.minimum(WIDTHS/CENTRE, 1)
    rings = np.diff(inside, axis=1, prepend=0, append=1)
    tails = log_tails(400)
    window = np.arange(len(WIDTHS))
    results, many = [], []

    for _ in range(replicates//batch):
        few, more = (rng.multinomial(n, rings, size=(batch, MOTIFS))
                     .cumsum(axis=2)[:, :, :-1] for n in (100, 400))
        large = np.argsort(rng.random((batch, MOTIFS)), axis=1) >= MOTIFS//2
        n = np.where(large, 400, 100)
        x = np.where(large[:, :, None], more, few)
        best = tails[window, n[:, :, None], x].argmin(axis=2)
        x = np.take_along_axis(x, best[:, :, None], axis=2)[:, :, 0]
        many.append(large[:, -1])
        both = []
        for score in SCORES.values():
            value = score(x, n, WIDTHS[best], POSITIONS, MOTIFS)
            first = value == value.max(axis=1, keepdims=True)
            first = first/first.sum(axis=1, keepdims=True)
            both.append([*evaluate(ENRICHMENT, value),
                         (first*large).sum(axis=1),
                         first @ (EXCESS[-1] - EXCESS)])
        results.append(both)

    raw, lower = np.concatenate(results, axis=2)
    many = np.concatenate(many)
    rows = []
    for matches, use in [('both', many | True), ('100', ~many), ('400', many)]:
        key = dict(strongest_motif_matches=matches, replicates=use.sum())
        for k, metric in enumerate(['tau', 'first place', 'mean rank',
                                    'winner has 400 matches',
                                    'excess lost by the winner']):
            rows.append(compare(key, metric, raw[k, use], lower[k, use]))
    return rows


def exact_fixed_window():
    pmf = {n: binom.pmf(np.arange(n + 1), n, CENTRAL[:, None])
           for n in (100, 400)}
    weaker, stronger = np.triu_indices(MOTIFS, 1)
    # Gauss-Legendre quadrature for tied-rank credit
    node, weight = np.polynomial.legendre.leggauss(24)
    node, weight = (node + 1)/2, weight/2
    rows = []

    for method, score in SCORES.items():
        value = {n: score(np.arange(n + 1), n, CENTRE, POSITIONS, MOTIFS)
                 for n in (100, 400)}

        mean = 0
        for a in (100, 400):
            for b in (100, 400):
                wins = ((value[a][:, None] < value[b])
                        + (value[a][:, None] == value[b])/2)
                correct = (pmf[a] @ wins @ pmf[b].T)[weaker, stronger].mean()
                rows.append(dict(method=method, quantity='pair accuracy',
                                 matches=f'{b} stronger, {a} weaker',
                                 percent=100*correct))
                chance = (MOTIFS/2 - (a == b))/(2*(MOTIFS - 1))
                mean += chance*correct
        rows.append(dict(method=method, quantity='pair accuracy',
                         matches='random', percent=100*mean))

        credit = []
        for n in (100, 400):
            # DP over subsets of j motifs with 400 matches
            needed = MOTIFS//2 - (n == 400)
            ways = np.zeros((needed + 1, n + 1, len(node)))
            ways[0] = 1
            for i in range(MOTIFS - 1):
                few, more = (
                    (pmf[c][i] @ (value[c][:, None] < value[n]))[:, None]
                    + ((pmf[c][i] @ (value[c][:, None] == value[n]))[:, None]
                       * node)
                    for c in (100, 400))
                added = ways[:-1]*more
                ways *= few
                ways[1:] += added
            first = ways[needed] @ weight/comb(MOTIFS - 1, needed)
            credit.append(100*pmf[n][-1] @ first)
            rows.append(dict(method=method, quantity='first place',
                             matches=f'{n} strongest', percent=credit[-1]))
        rows.append(dict(method=method, quantity='first place',
                         matches='random', percent=np.mean(credit)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='Directory for output')
    out = parser.parse_args().out
    seed = np.random.SeedSequence(23651217).spawn(2)[0]
    rng = np.random.Generator(np.random.PCG64(seed))
    write_table(out/'fixed_counts.tsv', assignments(rng))
    write_table(out/'strongest_motif.tsv', strongest_motif())
    write_table(out/'exact_fixed_window.tsv', exact_fixed_window())
