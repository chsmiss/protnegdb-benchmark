# Analysis code

The repository root contains both `code/` and `data/`. Scripts resolve that
root as two directories above `code/scripts/`.

`data/cohorts` holds the locked evaluation subsets. Keep the two 300-triplet
cohorts separate. To run the [archived figure renderer](scripts/render_benchmark_figures.py),
supply the additional input `data/reported_stats/figure34_render_stats_v1.json`.
