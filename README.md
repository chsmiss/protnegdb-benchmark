# ProtNegDB Benchmark

Evaluation data and code for *Benchmarking protein–protein interaction predictors for direct physical contacts and assay-specific associations using ProtNegDB*.

Start with [reproduction/](reproduction/) for the current analysis. It runs on CPU from saved scores, labels, reference-match flags and grouped splits. The [ProtNegDB database](http://protnegdb.bjmu.edu.cn/) hosts the full evidence catalogs.

```sh
python -m pip install -r reproduction/requirements.txt
python reproduction/benchmark.py --output benchmark-results
```

## What the benchmark measures

- **Structural contact.** For the same anchor A, does the predictor rank contacting partner D above noncontacting partner C in the same assembly? The structural analysis uses 1,348 eligible comparisons. Binary discrimination uses a separate pair–assembly test set.
- **Assay-specific association.** Of 1,118 initial same-anchor comparisons, 762 remain after excluding exact matches to two training references. An experimental negative means non-detection under the reported conditions.
- **Candidate selection.** Compare fixed decision thresholds with a budget of one to five Dprs per DIP on 190 published SPR measurements. The comparison is retrospective.

See the [analysis guide](reproduction/README.md) for figure and table mappings, the [model manifest](reproduction/data/model_manifest.tsv) for file checksums, and [SHA256SUMS](SHA256SUMS) for repository integrity.

## Earlier analyses

[code/](code/README.md), [data/](data/) and the root requirements file preserve earlier experiments. Their cohort sizes, figure numbers and random references can differ from the current analysis. Use the inputs in `reproduction/data/` together.

## Citation and terms

See [CITATION.cff](CITATION.cff). Contact Dongyu Zhao, Peking University. Code is released under the [MIT License](LICENSE). Source-derived data remain subject to the terms of their respective providers, including PDB, UniProt, Negatome, IntAct, STRING and the model authors.
