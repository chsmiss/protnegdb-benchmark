"""Recompute the ProtNegDB benchmark from saved scores and evaluation splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


MODELS = (
    "PLM-Interact", "MINT", "D-SCRIPT", "Topsy-Turvy", "SPRINT", "PPLM-PPI",
    "RAPPPID", "TUnA", "AF3", "RoseTTAFold2-PPI", "ESMFold", "PPLM-Contact",
)
SHARED = {"common11": MODELS[:-1], "common12": MODELS}


def read(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def discrimination(labels, scores):
    positive = int(labels.sum())
    negative = len(labels) - positive
    return {
        "n": len(labels), "positive": positive, "negative": negative,
        "prevalence": labels.mean(),
        "AUROC": roc_auc_score(labels, scores) if positive and negative else np.nan,
        "AP": average_precision_score(labels, scores) if positive else np.nan,
    }


def anchor_wins(anchor, first, second):
    scores = (first > second).astype(float) + 0.5 * (first == second)
    means = scores.groupby(anchor).mean()
    return len(scores), len(means), means.mean()


def structural(data):
    comparisons = read(data / "structural_ranking.tsv.gz")
    observations = read(data / "structural_binary.tsv.gz").query("split == 'test'")
    rows = []
    for scope, models in [*(("available", (m,)) for m in MODELS), *SHARED.items()]:
        rank_columns = [f"{model}_{role}" for model in models for role in ("D", "C")]
        ranked = comparisons.dropna(subset=rank_columns)
        binary = observations.dropna(subset=list(models))
        for model in models:
            periods = ["all", "pre_or_on_cutoff", "post_cutoff"] if scope == "common11" else ["all"]
            for period in periods:
                r = ranked if period == "all" else ranked[ranked.period == period]
                b = binary if period == "all" else binary[binary.period == period]
                n, anchors, win = anchor_wins(r.anchor, r[f"{model}_D"], r[f"{model}_C"])
                rows.append(dict(scope=scope, period=period, model=model, ranking_comparisons=n,
                                 ranking_anchors=anchors, win_rate=win, **discrimination(b.label, b[model])))
    return rows


def matched_reference(data):
    comparisons = read(data / "matched_reference.tsv.gz")
    rows = []
    for scope, cohort in [("strict237", comparisons),
                          ("primary_all_copy", comparisons[comparisons.primary_admitted.astype(bool)])]:
        for model, panel in cohort.groupby("model"):
            for first, second in [("D", "C"), ("D", "R"), ("C", "R")]:
                n, anchors, win = anchor_wins(panel.anchor, panel[f"score_{first}"], panel[f"score_{second}"])
                rows.append({"scope": scope, "model": model, "metric": f"{first}_gt_{second}",
                             "comparisons": n, "anchors": anchors, "win_rate": win})
    return rows


def assay_discrimination(observations, scores):
    wide = scores.pivot(index="pair", columns="model", values="score")
    eligible = observations.join(wide, on="pair")
    rows = []
    for method, panel in eligible.groupby("method"):
        reviews = {"all_sources": panel,
                   "without_context_conflicts": panel[~panel.same_method_positive_conflict.astype(bool)]}
        primary = {}
        for review, cohort in reviews.items():
            for scope, models in {"available": MODELS, **SHARED}.items():
                shared = cohort if scope == "available" else cohort.dropna(subset=list(models))
                for model in models:
                    tested = shared.dropna(subset=[model])
                    metrics = discrimination(tested.label, tested[model])
                    if review == "all_sources":
                        primary[scope, model] = metrics["AUROC"]
                    else:
                        metrics["delta_AUROC"] = metrics["AUROC"] - primary[scope, model]
                    rows.append({"method": method, "review_scope": review, "score_scope": scope,
                                 "model": model, **metrics})
    return rows


def assay_ranking(matches, scores):
    rows = []
    for model, bank in scores.groupby("model"):
        bank = bank.set_index("pair")
        paired = matches.join(bank, on="positive_pair").join(bank, on="negative_pair", rsuffix="_negative")
        paired = paired[paired.rank_protocol.eq(paired.rank_protocol_negative)]
        for method in matches.method.unique():
            panel = paired[paired.method.eq(method)]
            n, anchors, win = anchor_wins(panel.anchor, panel.score, panel.score_negative)
            rows.append({"method": method, "model": model, "comparisons": n, "anchors": anchors,
                         "anchor_macro_win": win})
    return rows


def fit_cutoff(frame, cap=0.10, rule="assay_local"):
    """Maximize recall subject to the cap, or maximize F1. Never split ties."""
    weights = np.ones(len(frame))
    if rule == "assay_equal":
        weights /= frame.groupby(["method", "label"]).label.transform("size").to_numpy()
    order = np.argsort(-frame.score.to_numpy(), kind="stable")
    y, scores = frame.label.to_numpy()[order], frame.score.to_numpy()[order]
    w = weights[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    tp = np.r_[0, np.cumsum(w * y)[ends]]
    fp = np.r_[0, np.cumsum(w * (1 - y))[ends]]
    cutoffs = np.r_[np.inf, scores[ends]]
    if rule == "maxF1":
        f1 = 2 * tp / (tp[-1] + tp + fp)
        index = min(range(len(tp)), key=lambda i: (-f1[i], fp[i], i))
    else:
        valid = np.flatnonzero(fp / fp[-1] <= cap + 1e-12)
        index = min(valid, key=lambda i: (-tp[i], fp[i], i))
    return cutoffs[index]


def counts(y, called):
    hits = int(y[called].sum())
    fp = int(called.sum()) - hits
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    return dict(n=len(y), positive=pos, negative=neg, TP=hits, FP=fp, FN=pos-hits, TN=neg-fp,
                precision=hits/(hits+fp) if hits+fp else np.nan,
                recall=hits/pos, FPR=fp/neg, F1=2*hits/(pos+hits+fp))


def calibration(obs, scores):
    """Grouped out-of-fold predictions on the same evaluable observations."""
    bank = scores[scores.model.isin(SHARED["common11"])]
    panel = obs[obs.method.isin(["Co-IP", "pull_down", "two_hybrid"])].merge(bank, on="pair")
    shared = panel.groupby("sample").model.transform("size").eq(11)
    calls = []
    for (model, protocol), frame in panel.groupby(["model", "protocol"]):
        for (method, fold), test in frame[shared.loc[frame.index]].groupby(["method", "fold"]):
            local = frame[(frame.method == method) & (frame.fold != fold)]
            if local.label.nunique() < 2:
                continue
            if set(test.component) & set(local.component):
                raise ValueError("Dependency group crosses folds within assay")
            pooled = frame[~frame.component.isin(test.component)]
            rules = [("assay_local", local, .1), ("maxF1", local, .1),
                     ("pooled", pooled, .1), ("assay_equal", pooled, .1)]
            if test.grid.iloc[0]:
                rules += [("sweep", local, a) for a in (.01, .02, .05, .1, .15, .2, .3, .5)]
            for policy, training, cap in rules:
                cut = fit_cutoff(training, cap, policy)
                calls.append(test[["sample", "method", "model", "label"]].assign(
                    policy=policy, alpha=cap, called=test.score.ge(cut)))
    calls = pd.concat(calls)
    kept = calls.groupby("sample").model.transform("nunique").eq(11)
    results, sweep = [], []
    for (method, model, policy, alpha), group in calls[kept].groupby(
            ["method", "model", "policy", "alpha"]):
        metrics = counts(group.label, group.called)
        if policy == "sweep":
            sweep.append(dict(method=method, alpha=alpha, **metrics))
        else:
            results.append(dict(method=method, model=model, policy=policy, **metrics))
    return results, sweep


def transfer(data):
    pdb = read(data / "structural_binary.tsv.gz").dropna(subset=list(SHARED["common11"]))
    if pdb.groupby("component").split.nunique().max() != 1:
        raise ValueError("Development/test overlap")
    external = read(data / "i3d.tsv.gz")
    fly = read(data / "dip_dpr.tsv.gz").rename(columns={"spr_under_200": "label"})
    interface = read(data / "interface.tsv.gz")
    rows = []
    for frame, models in [(pdb, [m for m in MODELS if m in external]),
                          (interface, [m for m in interface if m not in ("split", "label")])]:
        for m in models:
            train = frame[frame.split == "validation"]
            threshold = fit_cutoff(train.assign(score=train[m]))
            panels = {"PDB interface" if frame is interface else "PDB": frame[frame.split == "test"]}
            if frame is pdb:
                panels["I3D"] = external
                if m in ("PLM-Interact", "RoseTTAFold2-PPI", "AF3"):
                    panels["DIP-Dpr"] = fly
            for dataset, x in panels.items():
                rows.append(dict(dataset=dataset, model=m, threshold=threshold, development_n=len(train),
                                 AUROC=roc_auc_score(x.label, x[m]),
                                 **counts(x.label, x[m] >= threshold)))
    return rows


def nominations(data):
    x = read(data / "dip_dpr.tsv.gz")
    outputs, per_dip = [], []
    for model in [*MODELS[:-1], "AF3_repeat"]:
        scored = x.sort_values(["dip", model, "dpr_number"], ascending=[True, False, True])
        metrics = discrimination(scored.spr_under_200, scored[model])
        for k in range(1, 6):
            shortlist = scored.groupby("dip").head(k)
            dip_hits = shortlist.groupby("dip").spr_under_200.sum()
            if k == 2:
                per_dip.append({"model": model, **dip_hits.to_dict()})
            # Tie bounds put binders last or first among equal scores within each DIP.
            limits = [scored.sort_values(["dip", model, "spr_under_200"], ascending=[True, False, asc])
                      .groupby("dip").head(k).spr_under_200.sum() for asc in (True, False)]
            outputs.append(dict(model=model, k=k, nominated=len(shortlist), hits=dip_hits.sum(),
                                anchors_with_hit=(dip_hits > 0).sum(), tie_min=limits[0], tie_max=limits[1],
                                hits_excluding_flagged=shortlist[shortlist.apparent_nonspecific == 0].spr_under_200.sum(),
                                random_expected_hits=k*x.groupby("dip").spr_under_200.mean().sum(),
                                **(metrics if k == 2 else {})))
    return outputs, per_dip


def resources(data):
    jobs = read(data / "workers.tsv.gz")
    stages = dict(AF3="querydb uniprot uniref90 small_bfd mgnify templates pack af3",
                  **{"RoseTTAFold2-PPI": "querydb uniprot pairing rf2", "PLM-Interact": "plm",
                     "D-SCRIPT": "dscript", "Topsy-Turvy": "topsy", "PPLM-PPI": "pplm"})
    rows = []
    for model in MODELS[:-1]:
        workflow = stages.get(model, model.lower()).split()
        for prepared in ([False, True] if len(workflow) > 1 else [False]):
            batch = jobs[jobs.stage.isin(workflow[-1:] if prepared else workflow)]
            if batch.empty:
                raise ValueError(model)
            rows.append(dict(model=model, prepared=prepared, worker_min=batch.worker_seconds.sum()/60,
                             cpu_core_h=batch.cpu_seconds.sum()/3600, gpu_card_h=batch.gpu_card_seconds.sum()/3600,
                             host_GiB=batch[["rss_tree_bytes", "max_single_process_rss_bytes"]].max().max()/2**30,
                             gpu_GiB=batch.gpu_process_bytes.max()/2**30))
    times = read(data / "timings.tsv.gz")
    times = times[~((times.model == "MINT") & (times.device == "CPU"))].copy()
    times["bin"] = pd.cut(times.length_aa, [0, 500, 1024, 1500, 2000, 3000], labels=False)
    bins = times.groupby(["model", "cohort", "bin"]).agg(
        n=("seconds", "size"), median_s=("seconds", "median"), median_aa=("length_aa", "median"))
    msa = read(data / "alignments.tsv.gz")
    msa["lower_aa"] = (msa.length_aa // 200 * 200).clip(upper=2400)
    workload = msa.groupby("lower_aa").seconds.agg(["size", "sum", "median"])
    return rows, bins.reset_index(), workload.reset_index()


def validate(results):
    """Catch mixed input versions before writing any tables."""
    structural = pd.DataFrame(results["structural"]).query("scope == 'common11' and period == 'all'")
    assay = pd.DataFrame(results["assay_operating_points"])
    sizes = {"Co-IP": 920, "pull_down": 514, "two_hybrid": 379}
    dip = pd.DataFrame(results["dip_dpr"]).query("k == 2").set_index("model")
    checks = {
        "structural coverage": len(structural) == 11 and structural.ranking_comparisons.eq(1237).all()
                               and structural.n.eq(1068).all(),
        "grouped calibration": len(assay) == 132 and assay.n.eq(assay.method.map(sizes)).all()
                               and not assay.duplicated(["method", "model", "policy"]).any(),
        "fixed-budget recovery": len(dip) == 12 and dip.n.eq(190).all() and dip.positive.eq(39).all()
                                 and dip.loc[["RoseTTAFold2-PPI", "AF3", "PLM-Interact"], "hits"].tolist() == [12, 9, 1],
        "resource coverage": len(results["resources"]) == 13 and results["msa_seconds"]["size"].sum() == 2312,
    }
    for label, passed in checks.items():
        if not passed:
            raise ValueError(f"Unexpected {label}. Check that all files come from the same revision.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results"))
    args = parser.parse_args()
    data = args.data
    obs = read(data / "assay_observations.tsv.gz")
    matches = read(data / "assay_matches.tsv.gz")
    scores = read(data / "assay_scores.tsv.gz")
    flags = read(data / "exact_matches.tsv.gz").set_index("pair")
    excluded = flags.index[flags.eq(1).any(axis=1)]
    obs = obs[~obs.pair.isin(excluded)]
    matches = matches[~matches.positive_pair.isin(excluded) & ~matches.negative_pair.isin(excluded)]
    if len(matches) != 762 or scores.pair.isin(flags.index[flags.isna().any(axis=1)]).any():
        raise ValueError("Unexpected match count or missing audit flag for a scored pair")
    operating, sweep = calibration(obs, scores)
    budgets, anchors = nominations(data)
    cost, bins, workload = resources(data)
    results = {
        "structural": structural(data),
        "matched_reference": matched_reference(data),
        "assay_counts": matches.groupby(["method", "source"]).agg(
            n=("anchor", "size"), shared_pmid=("shared_pmid", "sum")).reset_index(),
        "assay_discrimination": assay_discrimination(obs, scores),
        "assay_ranking": assay_ranking(matches, scores),
        "assay_operating_points": operating,
        "cap_sweep": sweep,
        "transfer": transfer(data),
        "dip_dpr": budgets,
        "dip_hits": anchors,
        "resources": cost,
        "runtime_bins": bins,
        "msa_seconds": workload,
    }
    validate(results)
    args.output.mkdir(parents=True, exist_ok=True)
    for key, rows in results.items():
        pd.DataFrame(rows).to_csv(args.output / f"{key}.tsv", sep="\t", index=False, float_format="%.17g")
    print(f"Reproduced {len(matches)} matched comparisons and {len(operating)} operating points in {args.output}")


if __name__ == "__main__":
    main()
