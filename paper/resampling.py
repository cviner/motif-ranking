"""Peak resampling across 18 Codebook control libraries (Table S15)."""
import argparse
import gzip
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binom

from fixed_counts import compare, evaluate
from scores import mc_error, normal_penalty, write_table

DATA = Path(__file__).resolve().parent/'data'
FAMILIES = {'ETS': ['ELF3', 'FLI1', 'GABPA'],
            'AP1': ['FOSL2', 'JUN', 'JUNB'],
            'SOX': ['SOX2', 'SOX15', 'SRY']}
LENGTH = 500
REPLICATES = 500


def read_motifs(path):
    motifs = {}
    for block in path.read_text().split('\nMOTIF ')[1:]:
        m = re.search(r'w= *(\d+) nsites= *([\d.]+)', block)
        width, sites = m.groups()
        lines = block.split('letter-probability')[1].splitlines()
        p = np.array([line.split() for line in lines[1:int(width) + 1]], float)
        p = (float(sites)*p/p.sum(axis=1, keepdims=True) + 0.025
             )/(float(sites) + 0.1)
        motifs[block.split()[0]] = np.log2(4*p)
    return motifs


def read_windows():
    libraries = defaultdict(list)
    with gzip.open(DATA/'control_windows.fa.gz', 'rt') as f:
        for header in f:
            experiment, target, _ = header[1:].split('|')
            libraries[experiment, target].append(next(f).strip())
    return {k: np.searchsorted(list(b'ACGT'), np.array(
                [list(dna.encode()) for dna in v])).astype(np.uint8)
            for k, v in libraries.items()}


def classify(dna, odds, rng):
    """0: none, 1: peripheral, 2: central."""
    width = len(odds)
    starts = LENGTH - width + 1
    forward, reverse = np.zeros((2, len(dna), starts))
    for i in range(width):
        base = dna[:, i:i + starts]
        forward += odds[i, base]
        reverse += odds[width - 1 - i, 3 - base]
    score = np.maximum(forward, reverse)
    high = score.max(axis=1)
    tied = high[:, None] - score <= 1e-10
    position = score.argmax(axis=1)
    for i in np.flatnonzero((tied.sum(axis=1) > 1) & (high >= 5)):
        position[i] = rng.choice(np.flatnonzero(tied[i]))
    central = np.abs(2*np.arange(starts) - (starts - 1)) <= 50
    return np.where(high < 5, 0, 1 + central[position]), central.mean()


def resample(outcome, null, truth, rng, whole):
    peaks, m = outcome.shape
    if whole:
        weight = rng.multinomial(LENGTH, np.full(peaks, 1/peaks),
                                 size=REPLICATES)
        hits = weight @ (outcome > 0).astype(float)
        central = weight @ (outcome == 2).astype(float)
    else:
        draws = np.stack(
            [rng.multinomial(LENGTH, np.bincount(column, minlength=3)/peaks,
                             size=REPLICATES) for column in outcome.T], axis=1)
        hits, central = LENGTH - draws[:, :, 0], draws[:, :, 2]
    n = np.maximum(1, hits)
    raw = central/n - null
    scores = [-binom.logsf(central - 1, hits, null), raw,
              raw - normal_penalty(central, n, m)]
    return np.array([evaluate(truth, np.where(hits > 0, s, -1e9))[0]
                     for s in scores])


def by_factor(libraries):
    factors = {t: np.mean(v, axis=0) for t, v in libraries.items()}
    return {'mean': np.mean(list(factors.values()), axis=0), **factors}


def observed_proportions(libraries, rng):
    results = defaultdict(lambda: defaultdict(list))
    for (target, _), (hits, central, null, truth) in sorted(libraries.items()):
        proportional = -(-100*hits//hits.min())
        for name, n in [('100 for all', np.full(len(hits), 100)),
                        ('proportional to observed', proportional)]:
            x = rng.binomial(n, central/hits, size=(REPLICATES, len(n)))
            raw = x/n - null
            lower = raw - normal_penalty(x, n, len(n))
            results[name][target].append(
                [evaluate(truth, raw), evaluate(truth, lower)])
    return [compare(dict(matches=name, target=target),
                    metric, raw[k], lower[k])
            for name, targets in results.items()
            for target, (raw, lower) in by_factor(targets).items()
            for k, metric in enumerate(['tau', 'first place'])]


def main(out):
    rng = np.random.default_rng(23651216)
    family = {t: read_motifs(DATA/f'{name}.meme')
              for name, targets in FAMILIES.items() for t in targets}
    tau = {True: defaultdict(list), False: defaultdict(list)}
    observed = {}
    for (experiment, target), dna in read_windows().items():
        outcomes, null = zip(*[classify(dna, odds, rng)
                               for odds in family[target].values()])
        outcome, null = np.transpose(outcomes), np.array(null)
        hits, central = (outcome > 0).sum(axis=0), (outcome == 2).sum(axis=0)
        keep = hits >= 50
        outcome, null, hits, central = (outcome[:, keep], null[keep],
                                        hits[keep], central[keep])
        truth = central/hits - null
        observed[target, experiment] = hits, central, null, truth
        for whole in (True, False):
            tau[whole][target].append(
                resample(outcome, null, truth, rng, whole))

    rows = []
    whole, separate = by_factor(tau[True]), by_factor(tau[False])
    for target in whole:
        a, b = (np.vstack([v, v[2] - v[1]])
                for v in (whole[target], separate[target]))
        for k, score in enumerate(['significance', 'raw', 'L', 'L minus raw']):
            errors = mc_error(a[k]), mc_error(b[k])
            rows.append(dict(target=target, score=score,
                             whole=a[k].mean(), whole_mcse=errors[0],
                             independent=b[k].mean(),
                             independent_mcse=errors[1],
                             difference=a[k].mean() - b[k].mean(),
                             difference_mcse=np.hypot(*errors)))
    write_table(out/'resampling.tsv', rows)

    # second stream of fixed_counts.py seed
    seed = np.random.SeedSequence(23651217).spawn(2)[1]
    write_table(out/'observed_proportions.tsv', observed_proportions(
        observed, np.random.Generator(np.random.PCG64(seed))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='Directory for output')
    main(parser.parse_args().out)
