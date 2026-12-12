"""E11 (docs/11): the four reference analysts of the defence plan, measured on the current protection.

The defender-oriented design (docs/11) fixes four analysts from the attacker hierarchy against which
every future defence is measured. E8 weakened one capability at a time; here each analyst is one
fixed combination, on the anchor configurations of ``dataset_ladder`` (T2: ``permute``, ``full``,
``full_extended``; T3: ``junk``, ``full``, ``full_extended``), random forest of the main study:

* **R1 strongest** -- L3, labelled training builds of the target configuration (16 training
  programs), complete traces of the target (12 inputs), seeds 1-3.
* **R2 no labels** -- L3, no labelled builds. T2: k-means over the per-byte behaviour of the test
  builds of the configuration (the protected builds at hand), k chosen by silhouette (label-free);
  AMI against the true operation, and macro-F1 after a one-to-one (Hungarian) naming, which uses the
  labels and is therefore an upper bound for naming by inspection; the same for a single build
  (mean over builds). T3: the label-free dataflow rule (F1), and an Isolation Forest fitted on the
  target's own sites (ROC-AUC; F1 at its default decision).
* **R3 scarce data** -- L3, labelled builds of only four training programs (ten nested draws as in
  E8, training seed = draw), and one target build observed on its first three inputs with every run
  cut to its first 30 % of steps (recomputed from the truncated events). Score on the rows seen,
  coverage of the complete-trace rows, and the coverage-adjusted score (unseen bytes wrong, unseen
  sites not flagged). The analyst's own training and validation builds are complete.
* **R4 no memory tracing** -- L0 (opcode bytes and addresses), otherwise as R1.

    PYTHONPATH=. python -m ml.analysis.reference_analysts

Writes ``<results-dir>/analysis/reference_analysts.json`` (``--out`` for another name; ``--t2-configs`` /
``--t3-configs`` select the configurations, default the E11 anchors).
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_mutual_info_score, roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from ml.analysis.weak_attacker import (LABS, evaluate, fit_predict, name_hungarian, summarise, table,
                                       truncated_events)
from ml.data import visibility
from ml.data.behavior import BuildBehavior, compute_behavior
from ml.data.features import extract
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from ml.eval.metrics import classification_metrics, mean_std
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json

SEEDS = (1, 2, 3)
DRAWS = tuple(range(1, 11))
TASKS = {"t2": ("semantic_op", ("permute", "full", "full_extended")),
         "t3": ("is_dummy", ("junk", "full", "full_extended"))}
SCARCE = {"programs": 4, "inputs": 3, "trace_fraction": 0.3}
K_GRID = (4, 6, 8, 12, 16, 20, 24, 32, 48)
ANALYSTS = ("R1", "R2", "R3", "R4")


# ------------------------------------------------------------------------------- R2 (no labels)

def _kmeans(X: np.ndarray, k: int, s: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X)


def _sil_k(X: np.ndarray, grid) -> int:
    best, best_k = -2.0, grid[0]
    for k in grid:
        c = _kmeans(X, k, SEEDS[0])
        if len(np.unique(c)) < 2:
            continue
        s = silhouette_score(X, c)
        if s > best:
            best, best_k = s, k
    return best_k


def _cluster(X: np.ndarray, y: np.ndarray) -> dict:
    X = StandardScaler().fit_transform(np.nan_to_num(X))
    k = _sil_k(X, [g for g in K_GRID if g < len(y)])
    rows = []
    for s in SEEDS:
        c = _kmeans(X, k, s)
        rows.append({"ami": adjusted_mutual_info_score(y, c),
                     "hungarian_macro_f1": classification_metrics(y, name_hungarian(y, c), labels=LABS)["macro_f1"]})
    return {**summarise(rows), "k": k}


def no_labels_t2(te) -> dict:
    y = te.y["semantic_op"]
    pooled = _cluster(te.X, y)
    per = [_cluster(te.X[m], y[m]) for m in (te.meta["build"] == b for b in np.unique(te.meta["build"]))]
    return {"pooled": pooled, "single_build": {k: mean_std([p[k][0] for p in per]) for k in ("ami", "hungarian_macro_f1")},
            "n_bytes": int(len(y)), "k_true": int(len(np.unique(y)))}


def no_labels_t3(te, n_estimators: int) -> dict:
    y = te.y["is_dummy"]
    rule = te.meta["rule"].astype(int)
    out = {"dataflow_rule_f1": classification_metrics(y, rule, labels=[0, 1])["f1"]}
    rows = []
    for s in SEEDS:
        iso = IsolationForest(n_estimators=n_estimators, random_state=s, n_jobs=-1).fit(te.X)
        sc = -iso.score_samples(te.X)
        rows.append({"roc_auc": float(roc_auc_score(y, sc)),
                     "f1": classification_metrics(y, (iso.predict(te.X) == -1).astype(int), labels=[0, 1])["f1"]})
    out["isolation_forest"] = summarise(rows)
    return out


# ------------------------------------------------------------------------------- R3 (scarce data)

def _init(level: str) -> None:
    visibility.set_level(level)


def _scarce_target(build) -> BuildBehavior:
    traces = build.traces()[:SCARCE["inputs"]]
    return BuildBehavior([compute_behavior(truncated_events(ev, SCARCE["trace_fraction"])) for ev in traces])


def scarce(task: str, label: str, t: dict, b: dict, hp: dict, workers: int) -> dict:
    with Pool(workers, initializer=_init, initargs=("L3",)) as pool:
        bbs = pool.map(_scarce_target, b["test"], chunksize=1)
    te = table(b["test"], task, bbs)
    progs = sorted({x.program for x in b["train"]})
    rows, picks = [], []
    for d in DRAWS:
        pick = [str(p) for p in np.random.default_rng(d).permutation(progs)[:SCARCE["programs"]]]
        tr = t["train"].select(np.isin(t["train"].meta["program"], pick))
        rows.append(evaluate(task, label, fit_predict(task, label, tr, t["val"], hp, d), te, t["test"]))
        picks.append(pick)
    return {**summarise(rows), "programs_per_draw": picks, "rows_seen": int(len(te))}


# ------------------------------------------------------------------------------- main

def supervised(task: str, label: str, t: dict, hp: dict) -> dict:
    return summarise([evaluate(task, label, fit_predict(task, label, t["train"], t["val"], hp, s), t["test"])
                      for s in SEEDS])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=3, help="random-forest threads (results do not depend on it)")
    ap.add_argument("--t2-configs", default=",".join(TASKS["t2"][1]),
                    help="comma-separated configs for T2 (default: the E11 anchors)")
    ap.add_argument("--t3-configs", default=",".join(TASKS["t3"][1]),
                    help="comma-separated configs for T3 (default: the E11 anchors)")
    ap.add_argument("--out", default="reference_analysts.json",
                    help="file name under <results-dir>/analysis (use another name for a new defence)")
    args = ap.parse_args()
    tasks = {"t2": (TASKS["t2"][0], tuple(args.t2_configs.split(","))),
             "t3": (TASKS["t3"][0], tuple(args.t3_configs.split(",")))}
    ds = Dataset(args.dataset)
    hps = load_hparams(None)["classical"]
    hp = dict(hps["random_forest"], n_jobs=args.n_jobs)
    iso_n = int(hps["isolation_forest"]["n_estimators"])
    res: dict = {"dataset_hash": ds.content_hash, "seeds": list(SEEDS), "draws": list(DRAWS),
                 "scarce": SCARCE, "analysts": {a: {} for a in ANALYSTS}}
    for task, (label, configs) in tasks.items():
        for c in (c for c in configs if c):
            key = f"{task}/{c}"
            b = {s: ds.builds(s, [c]) for s in SPLITS}
            assert_disjoint_programs(b["train"], b["val"], b["test"])
            visibility.set_level("L3")
            t = {s: extract(bs, task, CACHE_DIR, ds.content_hash) for s, bs in b.items()}
            r1 = supervised(task, label, t, hp)
            r2 = no_labels_t2(t["test"]) if task == "t2" else no_labels_t3(t["test"], iso_n)
            r3 = scarce(task, label, t, b, hp, args.workers)
            visibility.set_level("L0")
            t0 = {s: extract(bs, task, CACHE_DIR, ds.content_hash) for s, bs in b.items()}
            r4 = supervised(task, label, t0, hp)
            for a, r in zip(ANALYSTS, (r1, r2, r3, r4)):
                res["analysts"][a][key] = r
            r2s = (f"AMI {r2['pooled']['ami'][0]:.3f} hung {r2['pooled']['hungarian_macro_f1'][0]:.3f} (k {r2['pooled']['k']})"
                   if task == "t2" else f"rule {r2['dataflow_rule_f1']:.3f} iso AUC {r2['isolation_forest']['roc_auc'][0]:.3f}")
            print(f"[e11] {key}: R1 {r1['score'][0]:.3f} | R2 {r2s} | R3 {r3['score'][0]:.3f} "
                  f"(cov {r3['coverage'][0]:.2f}, adj {r3['score_full_coverage'][0]:.3f}) | R4 {r4['score'][0]:.3f}",
                  flush=True)
    write_json(Path(args.results_dir) / "analysis" / args.out, res)


if __name__ == "__main__":
    main()
