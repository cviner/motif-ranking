"""Central enrichment scores matching helper.R."""
import csv

import numpy as np
from scipy.special import betaincinv
from scipy.stats import norm

ALPHA = 0.05


def raw_excess(x, n, w, s):
    # single division preserves exact ties
    x, n = np.asarray(x, dtype=float), np.asarray(n, dtype=float)
    return (s*x - n*w)/(s*n)


def normal_penalty(x, n, m):
    theta = x/n
    return norm.isf(ALPHA/(2*m))*np.sqrt(theta*(1 - theta)/n)


def normal_score(x, n, w, s, m):
    return raw_excess(x, n, w, s) - normal_penalty(x, n, m)


def zeta_score(x, n, w, s, m):
    return raw_excess(x, n, w, s) - np.sqrt(np.log(2*m/ALPHA)/(2*n))


def credible_score(x, n, w, s, m):
    return betaincinv(x + 0.5, n - x + 0.5, ALPHA/(2*m)) - w/s


def mc_error(values):
    return np.std(values, axis=0, ddof=1)/np.sqrt(len(values))


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        table = csv.DictWriter(f, rows[0].keys(), delimiter='\t',
                               lineterminator='\n')
        table.writeheader()
        table.writerows(rows)
