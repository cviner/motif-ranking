"""Codebook target retrieval (Tables S9-S12)."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from scores import credible_score, normal_score, raw_excess, zeta_score

DATA = Path(__file__).resolve().parent/'data'
METHODS = ['significance', 'raw', 'L', 'zeta', 'credible', 'cliff',
           'concentration']


def read(name):
    return pd.read_csv(DATA/name, sep='\t', dtype={'batch': str},
                       keep_default_na=False, float_precision='round_trip')


def rank_first(library, candidates, profiles):
    data = candidates.merge(profiles, on='accession', validate='1:1')
    documented = profiles.independent_subset == 1
    log_e = data.log_adj_p + np.log(len(profiles))
    restrictions = {
        'none': (data, profiles),
        'n >= 100': (data[data.n >= 100], profiles),
        'E <= 10': (data[log_e <= np.log(10)], profiles),
        'documented sources': (data[data.independent_subset == 1],
                               profiles[documented])}
    rows = []
    for restriction, (d, universe) in restrictions.items():
        if not (universe.codebook_ensg == library.ensg).any() or d.empty:
            continue
        d = d.sort_values('tie_key')
        counts = d.weight, d.n, d.width, d.support
        scores = {'significance': -d.log_adj_p, 'raw': raw_excess(*counts),
                  'L': normal_score(*counts, len(universe)),
                  'zeta': zeta_score(*counts, len(universe)),
                  'credible': credible_score(*counts, len(universe)),
                  'cliff': d.cliff, 'concentration': d.concentration}
        target = (d.codebook_ensg == library.ensg).to_numpy()
        for method in METHODS:
            score = np.asarray(scores[method])
            order = np.argsort(-score, kind='stable')
            first = d.iloc[order[0]]
            rows.append(dict(
                series=library.group, database=library.release,
                experiment=library.experiment, batch=library.batch,
                target=library.target, ensg=library.ensg,
                restriction=restriction, method=method,
                first=first.accession, symbol=first.symbol, n=first.n,
                prevalence=first.n/library.scanned,
                theta=first.weight/first.n, score=score[order[0]],
                tied=(score == score[order[0]]).sum(),
                hit=int(target[order[0]]),
                target_rank=(target[order].argmax() + 1 if target.any()
                             else '')))
    return rows


def interval(percent):
    n = len(percent)
    if n < 2:
        return dict(low='', high='')
    draws = np.random.default_rng(23651215).integers(n, size=(10000, n))
    low, high = np.quantile(percent[draws].mean(axis=1), [0.025, 0.975])
    return dict(low=low, high=high)


def summarize(first):
    retrieval, paired = [], []
    names = ['restriction', 'series', 'database']
    for key, group in first.groupby(names, sort=False):
        key = dict(zip(names, key))
        hit = group.pivot(index=['ensg', 'experiment'], columns='method',
                          values='hit')
        percent = 100*hit.groupby('ensg').mean()
        for method in METHODS:
            retrieval.append(dict(
                key, method=method, factors=len(percent), libraries=len(hit),
                hits=hit[method].sum(), percent=percent[method].mean(),
                **interval(percent[method].to_numpy())))
            if method == 'L':
                continue
            difference = (percent['L'] - percent[method]).to_numpy()
            paired.append(dict(
                key, comparator=method,
                both=(hit['L'] & hit[method]).sum(),
                only_L=(hit['L'] > hit[method]).sum(),
                only_comparator=(hit['L'] < hit[method]).sum(),
                neither=((hit['L'] | hit[method]) == 0).sum(),
                difference=difference.mean(), **interval(difference)))
    return pd.DataFrame(retrieval), pd.DataFrame(paired)


def coverage(libraries):
    rows = []
    known = libraries[libraries.represented == 1]
    for (series, database), d in known.groupby(['group', 'release']):
        selected = d[d.sample_status == 'available']
        row = dict(series=series, database=database)
        for name, use in [('attempts', d), ('selected', selected),
                          ('usable', selected[selected.scanned > 0])]:
            row[name], row[name + '_factors'] = len(use), use.ensg.nunique()
        rows.append(row)
    return pd.DataFrame(rows)


def main(out):
    libraries, profiles = read('libraries.tsv'), read('profiles.tsv')
    profiles['tie_key'] = [
        sha256(f'{p.release}\t{p.accession}'.encode()).hexdigest()
        for p in profiles.itertuples()]
    profiles = dict(list(profiles.groupby('release')))
    candidates = dict(list(read('candidates.tsv.gz').groupby(
        ['experiment', 'release'])))

    rows = []
    for library in libraries[libraries.scanned > 0].itertuples():
        rows += rank_first(
            library,
            candidates[library.experiment, library.release].drop(
                columns=['experiment', 'release']),
            profiles[library.release])
    first = pd.DataFrame(rows)
    subset = first[(first.restriction == 'none') & (first.batch != '3')]
    retrieval, paired = summarize(
        pd.concat([first, subset.assign(restriction='omit batch 3')]))

    out.mkdir(parents=True, exist_ok=True)
    for name, table in [('coverage', coverage(libraries)),
                        ('first_ranked', first), ('retrieval', retrieval),
                        ('retrieval_paired', paired)]:
        table.to_csv(out/f'{name}.tsv', sep='\t', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='Directory for output')
    main(parser.parse_args().out)
