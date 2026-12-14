# Reproduce the ProtNegDB benchmark

From the repository root, in a Python 3.8–3.11 environment:

```sh
python -m pip install -r reproduction/requirements.txt
python reproduction/benchmark.py --output benchmark-results
```

The analysis reads local TSV files and writes 13 tables. No network, GPU or predictor weights are needed after installation. The pinned dependencies were tested with Python 3.8. To verify the checkout on Linux, run `sha256sum --check --quiet SHA256SUMS` at the repository root.

## Where to find each result

| Manuscript | Outputs in benchmark-results/ |
|---|---|
| Figures 1, 2 and S1–S2 | `structural.tsv` by coverage and release period, `matched_reference.tsv` before and after the copy audit |
| Figures 3 and S4 | `assay_counts.tsv` by negative source, `assay_discrimination.tsv` including conflict sensitivity, `assay_ranking.tsv` by predictor |
| Figures 4 and S5 | `assay_operating_points.tsv` (132 rows), `cap_sweep.tsv` (24 rows), `transfer.tsv` for structural and DIP–Dpr decisions |
| Figures 5 and S6 | `resources.tsv`, `runtime_bins.tsv`, `msa_seconds.tsv` |
| Figures 6 and S7 | `dip_dpr.tsv` for five budgets and `dip_hits.tsv` for per-DIP hits at two nominations per DIP |

[Resource counts](data/resource_counts.tsv), [initial assay counts](data/assay_counts.tsv), [predictor definitions](data/model_specifications.tsv) and [model checksums](data/model_manifest.tsv) accompany these outputs. Table S2 counts precede score coverage filtering. For Supporting Data 1, use the operating points, the ten additional assays in the discrimination and ranking tables, the conflict contrast below, and the 237-anchor reference set.

## Interpretation and checks

**Coverage.** `common11` requires all predictors except PPLM-Contact, `common12` requires all twelve, and `available` uses each predictor's own scores. Structural common11 ranking covers 1,237 comparisons and 600 anchors. Each anchor has equal weight and exact ties earn half credit. Structural binary discrimination uses 604 contacts and 464 noncontacts. Release periods split at September 30, 2021 (earlier includes the cutoff). The 237 length-matched anchors in `strict237` become 226 after the copy audit.

**Exact-pair audit.** IDs are local to this package. The three columns after `pair` in `exact_matches.tsv.gz` indicate unordered matches of both full input sequences to SPRINT training positives or humanV12 positives or negatives. A hit in any column excludes the individual binary observation and any comparison involving that pair. Missing flags identify unscored pairs without sufficient sequence information. The flags are supplied inputs. This replay does not independently audit the training files or remove homologs. A reference match indicates potential exposure.

**Assays.** Binary panels include unmatched negatives. The primary Co-IP, pull-down and two-hybrid panels contain 922, 524 and 395 observations. For Figure S4C, use `delta_AUROC` on the `without_context_conflicts`, `common11` rows for these three assays. It subtracts the primary AUROC before rounding. `Human480` denotes manually reviewed ProtNegDB records. Only categories with initial matched positives enter the 14-assay summary. For ranking, `rank_protocol` also distinguishes source archives when inference details are absent. Single-class AUROC is undefined.

**Calibration.** A valid out-of-fold rule for each predictor reduces these panels to 920, 514 and 379. Within a score protocol, local calibration uses four other folds. Pooled rules remove the held-out components across assays. Equal-assay weighting gives each assay equal weight within each class. The three capped rules maximize recall under a 10% development FPR cap. Max F1 is fitted independently. The PLM-Interact sweep uses one archive (grid flag). Structural transfer uses 610 development observations. The separate ipTM/cLIS comparison uses 623 development and 1,094 test observations. Calls include scores equal to the cutoff.

**Screening.** [Cosmanescu et al.](https://doi.org/10.1016/j.neuron.2018.10.046) supplied the experimental DIP–Dpr measurements. The resolved set contains 39 binders (dissociation constant below 200 µM). At k = 2, RF2-PPI recovers 12 binders, AF3 nine and PLM-Interact one, with 4.11 expected at random. Pooled metrics are recorded on k = 2 rows only. AF3_repeat is a repeat of AF3. Equal scores are ordered by ascending Dpr number. The tie bounds reflect alternative orderings. Fixed cutoffs are evaluated separately in `transfer.tsv`.

**Resource measurements.** Worker time sums concurrent job durations. Peaks are per worker. The 190-pair profile includes each required search once per workflow. Timing bins use successful Interactome3D runs (GPU only for MINT) and a separate PPLM-Contact cohort. AF3 uses inference logs, RF2-PPI includes alignment loading and output, RAPPPID reuses monomer embeddings, and D-SCRIPT and Topsy-Turvy share a timer. Bin edges are 0, 500, 1,024, 1,500, 2,000 and 3,000 residues, inclusive on the right. Monomer search bins start at the reported lower bound and the last includes lengths ≥2,400.

**Scope.** This script recomputes point estimates. For Figure 2C and Figure S3, [layer summaries](data/layers.tsv.gz), [final-layer subspaces](data/subspaces.tsv) and [strict test results](data/strict_probes.tsv) are supplied directly. The MLP used 1,580 fitting and 272 validation triplets. Ridge used 1,852. Both used 510 held-out triplets, of which 247 passed the primary structural audit. These summaries do not support probe retraining. Raw embeddings, upstream database construction, model inference, hardware profiling and full bootstrap reruns are outside this replay.
