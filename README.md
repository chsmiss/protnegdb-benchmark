# ProtNegDB Benchmark

Evaluation cohorts, model scores, figure source data and analysis code for ProtNegDB.

Run the [benchmark reproduction](reproduction/) to recompute metrics from saved scores and evaluation splits.

The complete negative-interaction resource is available at [http://protnegdb.bjmu.edu.cn/](http://protnegdb.bjmu.edu.cn/). Model checkpoints, source databases and GPU runtimes are not included.

## Benchmark archive

```text
code/scripts/     analysis and rendering programs
data/cohorts/     locked evaluation subsets
data/interim/     scores, splits and intermediate tables
data/source_data/ figure source tables
```

Scripts treat the repository root as two directories above `code/scripts/`.

The two 300-triplet files (`multimodel_300_256anchors.tsv` and `same_anchor_300_266anchors.tsv`) are independent cohorts and must not be merged.

Triplet notation: **A** is the shared anchor, **D** is a direct assembly contact of A, and **C** is a coordinate-QC noncontact in the same biological assembly.

## Evaluation cohorts

Row counts exclude the header.

| File | Rows |
|---|---:|
| `structural_core_3365_triplets.tsv` | 3,365 |
| `structural_core_3051_noncontacts.tsv` | 3,051 |
| `structural_repeated_ranking.tsv` | 2,329 |
| `structural_repeated_1894_noncontacts.tsv` | 1,894 |
| `clean_structural_2480.tsv` | 2,480 |
| `multimodel_300_256anchors.tsv` | 300 |
| `same_anchor_300_266anchors.tsv` | 300 |
| `split50_train_eligible.tsv` | 1,865 |
| `split50_family_unseen.tsv` | 540 |
| `split50_protein_unseen_family_seen.tsv` | 101 |
| `split50_train_ineligible_unpermuted.tsv` | 259 |
| `split50_dropped_mixed_family.tsv` | 277 |
| `split50_dropped_mixed_protein.tsv` | 273 |
| `split50_dropped_pdb_overlap.tsv` | 50 |
| `negatome_reconstituted_direct.tsv` | 298 |
| `negatome_cell_binary_proximity.tsv` | 145 |
| `negatome_co_complex_association.tsv` | 119 |
| `negatome_other_or_unresolved.tsv` | 22 |
| `protnegdb_direct_104.tsv` | 104 |
| `supportive_ranking_192.tsv` | 192 |
| `verified_same_assembly_555.tsv` | 555 |

Negative labels are not interchangeable: experimental non-binding, cellular/proximity evidence, co-complex evidence, assembly noncontact and random pairing are distinct claims.

See the [archived analysis scripts](code/README.md), [analysis dependencies](requirements.txt) and [file checksums](SHA256SUMS).

## Citation

Cheng, H., Sun, C., Ye, C. & Zhao, D. ProtNegDB Benchmark. https://github.com/chsmiss/protnegdb-benchmark

See [`CITATION.cff`](CITATION.cff). Correspondence: Dongyu Zhao, Peking University.

## License

Code is released under the MIT License. Redistributed fields may inherit upstream terms from PDB, UniProt, Negatome, IntAct, STRING and the original model publications.
