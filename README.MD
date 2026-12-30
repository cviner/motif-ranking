How to use:

1. Parse CentriMo HTML

`python centrimo_parser.py example/gata3.html example/out`

2. Calculate rankings

`Rscript calculate_ranking.R example/out/meta.txt example/out/sites.txt example/out/ranking.txt`

Analyses in the paper (`pip install numpy==2.2.6 scipy==1.15.3 pandas==2.2.3`):

- `python paper/paired.py results`: Tables S5-S8
- `python paper/codebook.py results`: Tables S9-S12
- `python paper/fixed_counts.py results`: Tables S13 and S14
- `python paper/resampling.py results`: Table S15
- `python paper/dependence.py results`: simulations with shared peaks or no enrichment

`paper/data` has our CentriMo results for [Codebook](https://codebook.ccbr.utoronto.ca) ChIP-seq, and the control sequences and motifs for Table S15. Motifs are from [JASPAR 2024](https://jaspar2024.elixir.no) and [HOCOMOCO v12](https://zenodo.org/records/10012938).
