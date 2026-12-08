# ProtNegDB benchmark reproduction

Recompute benchmark metrics from fixed evaluation cohorts, labels, model scores and splits. Python 3.8–3.11 and a CPU are sufficient.

```bash
python -m pip install -r reproduction/requirements.txt
python reproduction/benchmark.py --output /tmp/protnegdb-benchmark-results
```

| Output | Evaluation |
|---|---|
| `structural.tsv` | Anchor-weighted D-over-C ranking and held-out contact AUROC and average precision |
| `matched_reference.tsv` | D-over-C, D-over-R and C-over-R win rates |
| `assay_discrimination.tsv` | 14 assay categories, three coverage scopes and same-assay conflict sensitivity |
| `assay_ranking.tsv` | Same-anchor win rates for comparisons whose two scores share an inference protocol or archive source |
| `assay_operating_points.tsv` | Assay-specific five-fold FPR-cap and maximum-F1 rules, evaluated within protocol |
| `dip_dpr.tsv` | Top-two nomination yields, average precision and expected random yield for three predictors |

`common11` requires a score from every predictor except PPLM-Contact. `common12` requires all 12. `available` uses each predictor's available scores. Ranking ties count as half a win, with equal weight per anchor. The random reference R has no structural contact label. The literature folds keep observations linked by protein pair or publication together.

The `data/` directory includes specifications for the 12 predictors and resource and assay counts. Local integer IDs preserve the repeated pairs, anchors, components and protocol strata required for the analysis. Structural evidence comes from PDB. Experimental outcomes come from ProtNegDB and Negatome 2.0 Manual, with assay-matched IntAct positives. The DIP–Dpr labels and flagged measurements come from [Cosmanescu et al. (2018)](https://pubmed.ncbi.nlm.nih.gov/30467080/). The complete negative-interaction resource is available from [ProtNegDB](http://protnegdb.bjmu.edu.cn/).

The script calculates point estimates from the saved scores. Model checkpoints and raw input sequences are distributed by their original providers under their respective terms.
