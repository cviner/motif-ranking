#!/usr/bin/env python

import argparse
import json
import re
import os


def read_data(html):
    match = re.search(r'\bdata\s*=\s*(?={)', html)
    if match is None:
        raise ValueError('Could not find "data" variable in centrimo.html.')

    return json.JSONDecoder().raw_decode(html, match.end())[0]


def parse(file_name, outdir):
    with open(file_name, 'r') as file:
        data = read_data(file.read())

    # ---------------------- meta.txt ----------------------

    keys = ['uid', 'id', 'alt', 'len', 'motif_evalue', 'n_tested',
            'n_sequences', 'total_sites', 'sites_in_bin', 'bin_width',
            'total_width', 'log_adj_pvalue']

    with open(outdir + '/meta.txt', 'w') as f:
        f.write('\t'.join(keys) + '\n')

        for i, motif in enumerate(data['motifs']):
            if len(motif['peaks']) != 1 or motif['peaks'][0]['center'] != 0:
                raise ValueError('Expected one central window per motif: '
                                 'run CentriMo without --local.')

            peak = motif['peaks'][0]
            motif.update(uid='motif_' + str(i).zfill(5),
                         n_sequences=data['sequence_db']['count'],
                         sites_in_bin=peak['sites'],
                         bin_width=peak['spread'],
                         total_width=data['seqlen'] - motif['len'] + 1,
                         log_adj_pvalue=peak['log_adj_pvalue'])
            line = [str(motif.get(key, '')) for key in keys]

            f.write('\t'.join(line) + '\n')

    # ---------------------- sites.txt ----------------------

    max_sites = max([len(motif['sites']) for motif in data['motifs']])

    with open(outdir + '/sites.txt', 'w') as f:
        uids = [motif['uid'] for motif in data['motifs']]
        f.write('\t'.join(uids) + '\n')

        for i in range(max_sites):
            line = []

            for motif in data['motifs']:
                if i >= len(motif['sites']):
                    line.append('NA')
                else:
                    line.append(str(motif['sites'][i]))
            f.write('\t'.join(line) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parses CentriMo HTML files')

    parser.add_argument('html_file', help='Centrimo HTML file')
    parser.add_argument('output', help='Directory for output',
                        default="./out", nargs='?')

    args = parser.parse_args()

    file_name = args.html_file

    directory = args.output
    if not os.path.exists(directory):
        os.makedirs(directory)

    parse(file_name, directory)
