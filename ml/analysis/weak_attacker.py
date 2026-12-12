"""E8 (ADR-035): how much of the attack rests on what the attacker is given?

(a) **No labels** (T2). The attacker cannot build labelled training builds (closed obfuscator) and
    clusters the per-byte behaviour of the target builds instead (k-means, Ward). The T2 features
    are behaviour summaries, never byte values, so bytes of different builds can share a cluster.
    Two settings: *pooled* (all test builds of a config, i.e. many protected targets) and
    *per build* (one target, averaged over the test builds). k is either the true number of
    operations (an oracle) or chosen without labels by the best silhouette over a k grid; the
    pooled k sweep is stored too. Scores: NMI, AMI and ARI against the true operation, macro-F1
    after naming each cluster by its majority operation (many-to-one: rises with k, an upper bound
    for an analyst who names clusters by inspection) and after a one-to-one (Hungarian) naming.
(b) **Fewer training programs** (T2, T3). Learning curve of the random forest over 2/4/8/16
    training programs; per draw a random program order, the first n programs (nested subsets),
    ten draws, training seed = draw. The spread is over program choice and training seed.
(c) **Less trace of the target** (T2, T3). The test builds are restricted to their first 1/3/6/12
    inputs (training builds complete = *mismatched*, or restricted alike = *matched*), or every
    run is truncated to its first 10/30/100 % of steps. Truncated runs are recomputed from the
    truncated event list (the dataflow features look ahead, slicing the cached arrays would leak
    the rest of the run). Coverage and a coverage-adjusted score (bytes / sites of the complete
    trace that are missing count as wrong / not flagged) are stored with the score on what is seen.

Configs ``permute``/``full`` (T2) and ``junk``/``full`` (T3) of ``dataset_ladder``; level given by
``--visibility``. Labels define the experiment only.

    PYTHONPATH=. python -m ml.analysis.weak_attacker --visibility L0

Writes ``<results-dir>/analysis/weak_attacker_<level>.json``.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score,
                             roc_auc_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from ml.data import visibility
from ml.data.behavior import BuildBehavior, build_behavior, compute_behavior
from ml.data.features import SEMANTIC_OPS, FeatureTable, _concat, T2_GROUPS, T2_NAMES, T3_GROUPS, \
    T3_NAMES, extract, t2_build_table, t3_build_table
from ml.data.loader import SPLITS, Build, Dataset, assert_disjoint_programs
from ml.eval.metrics import best_f1_threshold, classification_metrics, mean_std
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

SEEDS = (1, 2, 3)
DRAWS = tuple(range(1, 11))
N_PROGRAMS = (2, 4, 8, 16)
N_INPUTS = (1, 3, 6, 12)
TRUNC = (0.1, 0.3, 1.0)
K_GRID = (4, 6, 8, 12, 16, 20, 24, 32, 48)
TASKS = {"t2": ("semantic_op", ("permute", "full")), "t3": ("is_dummy", ("junk", "full"))}
LABS = list(range(len(SEMANTIC_OPS)))


# ------------------------------------------------------------------------------- scoring

def fit_predict(task: str, label: str, tr: FeatureTable, va: FeatureTable, hp: dict, seed: int):
    """Fitted predictor ``X -> labels`` (T3: threshold fitted on validation)."""
    set_seed(seed)
    if task == "t2":
        m = ClassicalModel("random_forest", seed=seed, **hp).fit(tr.X, tr.y[label])
        return lambda X: (m.predict(X), None)
    m = ClassicalModel("random_forest", seed=seed, balance=True, **hp)
    m.fit(tr.X, tr.y[label], va.X, va.y[label])
    thr = best_f1_threshold(va.y[label], m.positive_proba(va.X))
    return lambda X: ((m.positive_proba(X) >= thr).astype(int), m.positive_proba(X))


def _keys(t: FeatureTable, task: str) -> np.ndarray:
    col = ("byte",) if task == "t2" else ("fid", "ip")
    return np.array(["|".join([str(b)] + [str(t.meta[c][i]) for c in col])
                     for i, b in enumerate(t.meta["build"])])


def evaluate(task: str, label: str, predict, te: FeatureTable, full: FeatureTable | None = None) -> dict:
    """Score on the rows seen; with ``full`` (the complete-trace test table) also coverage and the
    coverage-adjusted score: rows of ``full`` missing from ``te`` count as wrong (T2) / not flagged (T3)."""
    y = te.y[label]
    pred, prob = predict(te.X)
    out = {}
    if task == "t2":
        out["score"] = classification_metrics(y, pred, labels=LABS)["macro_f1"]
    else:
        out["score"] = classification_metrics(y, pred, labels=[0, 1])["f1"]
        out["roc_auc"] = float(roc_auc_score(y, prob)) if 0 < y.sum() < len(y) else float("nan")
    if full is not None:
        seen = dict(zip(_keys(te, task), pred))
        fk = _keys(full, task)
        fy = full.y[label]
        fp = np.array([seen.get(k, -1 if task == "t2" else 0) for k in fk])
        out["coverage"] = float(np.isin(fk, list(seen)).mean())
        out["score_full_coverage"] = (classification_metrics(fy, fp, labels=LABS)["macro_f1"] if task == "t2"
                                      else classification_metrics(fy, fp, labels=[0, 1])["f1"])
    return out


def summarise(rows: list[dict]) -> dict:
    return {k: mean_std([r[k] for r in rows]) for k in rows[0]}


# ------------------------------------------------------------------------------- (a) clustering

def name_majority(y: np.ndarray, c: np.ndarray) -> np.ndarray:
    named = np.zeros_like(y)
    for cl in np.unique(c):
        vals, cnt = np.unique(y[c == cl], return_counts=True)
        named[c == cl] = vals[cnt.argmax()]
    return named


def name_hungarian(y: np.ndarray, c: np.ndarray) -> np.ndarray:
    """One-to-one cluster -> operation naming maximising the matched bytes; unmatched clusters -1."""
    cl, ops = np.unique(c), np.unique(y)
    cont = np.array([[np.sum((c == a) & (y == b)) for b in ops] for a in cl])
    r, k = linear_sum_assignment(-cont)
    m = {cl[i]: ops[j] for i, j in zip(r, k)}
    return np.array([m.get(x, -1) for x in c])


def cluster_scores(y: np.ndarray, c: np.ndarray) -> dict:
    return {"nmi": normalized_mutual_info_score(y, c), "ami": adjusted_mutual_info_score(y, c),
            "ari": adjusted_rand_score(y, c),
            "majority_macro_f1": classification_metrics(y, name_majority(y, c), labels=LABS)["macro_f1"],
            "hungarian_macro_f1": classification_metrics(y, name_hungarian(y, c), labels=LABS)["macro_f1"]}


def _kmeans(X, k, s):
    return KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X)


def _ward(X, k, s):
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)


ALGOS = {"kmeans": (_kmeans, SEEDS), "ward": (_ward, SEEDS[:1])}


def silhouette_k(X: np.ndarray, algo, grid) -> int:
    """k with the best silhouette (label-free choice); first seed only."""
    best, best_k = -2.0, grid[0]
    for k in grid:
        c = algo(X, k, SEEDS[0])
        if len(np.unique(c)) < 2:
            continue
        s = silhouette_score(X, c)
        if s > best:
            best, best_k = s, k
    return best_k


def clustering(te: FeatureTable) -> dict:
    X = StandardScaler().fit_transform(np.nan_to_num(te.X))
    y = te.y["semantic_op"]
    k_true = int(len(np.unique(y)))
    out = {"n_bytes": int(len(y)), "k_true": k_true, "pooled": {}, "per_build": {}, "k_sweep": {}}
    for name, (algo, seeds) in ALGOS.items():
        sweep = {}
        for k in K_GRID:
            c = algo(X, k, SEEDS[0])
            sweep[str(k)] = {**cluster_scores(y, c), "silhouette": float(silhouette_score(X, c))}
        out["k_sweep"][name] = sweep
        k_sil = max(K_GRID, key=lambda k: sweep[str(k)]["silhouette"])
        out["pooled"][name] = {"k_silhouette": int(k_sil)}
        for mode, k in (("oracle_k", k_true), ("silhouette_k", k_sil)):
            out["pooled"][name][mode] = summarise([cluster_scores(y, algo(X, k, s)) for s in seeds])
        # one target build at a time (standardised within the build)
        per = {"oracle_k": [], "silhouette_k": []}
        for b in np.unique(te.meta["build"]):
            m = te.meta["build"] == b
            Xb, yb = StandardScaler().fit_transform(np.nan_to_num(te.X[m])), y[m]
            grid = [k for k in K_GRID if k < len(yb)]
            kb = {"oracle_k": int(len(np.unique(yb))), "silhouette_k": silhouette_k(Xb, algo, grid)}
            for mode, k in kb.items():
                per[mode].append({**summarise([cluster_scores(yb, algo(Xb, k, s)) for s in seeds]), "k": (k, 0.0)})
        out["per_build"][name] = {mode: {k: mean_std([r[k][0] for r in rows]) for k in rows[0]}
                                  for mode, rows in per.items()}
    return out


# ------------------------------------------------------------------------------- (c) restrictions

def restricted(bb: BuildBehavior, n_inputs: int | None = None) -> BuildBehavior:
    """The first ``n_inputs`` input runs (every per-run array is run-local, so slicing is exact)."""
    return BuildBehavior(bb.runs[:n_inputs] if n_inputs else list(bb.runs))


def truncated_events(events: list[dict], frac: float) -> list[dict]:
    """Prefix of a run that holds its first ``max(1, int(n_steps * frac))`` steps."""
    n = sum(1 for e in events if e["type"] == "step")
    keep, seen = max(1, int(n * frac)), 0
    if keep >= n:
        return events
    for i, e in enumerate(events):
        if e["type"] == "step":
            seen += 1
            if seen == keep:
                return events[:i + 1]
    return events


def _init(level: str) -> None:
    visibility.set_level(level)


def _truncated(args) -> dict[float, BuildBehavior]:
    build, fracs = args
    traces = build.traces()
    return {f: BuildBehavior([compute_behavior(truncated_events(ev, f)) for ev in traces]) for f in fracs}


def table(builds: list[Build], task: str, bbs: list[BuildBehavior]) -> FeatureTable:
    fn, names, groups = ((t2_build_table, T2_NAMES, T2_GROUPS) if task == "t2"
                         else (t3_build_table, T3_NAMES, T3_GROUPS))
    return _concat([t for t in (fn(b, bb) for b, bb in zip(builds, bbs)) if len(t)], names, groups)


# ------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--workers", type=int, default=3, help="processes for recomputing truncated runs")
    ap.add_argument("--n-jobs", type=int, default=3, help="random-forest threads (results do not depend on it)")
    args = ap.parse_args()
    visibility.set_level(args.visibility)
    ds = Dataset(args.dataset)
    hp = dict(load_hparams(None)["classical"]["random_forest"], n_jobs=args.n_jobs)
    res: dict = {"level": args.visibility, "dataset_hash": ds.content_hash, "seeds": list(SEEDS),
                 "draws": list(DRAWS), "clustering": {}, "programs": {}, "inputs": {}, "truncation": {}}
    for task, (label, configs) in TASKS.items():
        for c in configs:
            b = {s: ds.builds(s, [c]) for s in SPLITS}
            assert_disjoint_programs(b["train"], b["val"], b["test"])
            bbs = {s: [build_behavior(x, CACHE_DIR, ds.content_hash) for x in bs] for s, bs in b.items()}
            t = {s: extract(bs, task, CACHE_DIR, ds.content_hash) for s, bs in b.items()}
            key = f"{task}/{c}"
            if task == "t2":
                res["clustering"][c] = cl = clustering(t["test"])
                print(f"[e8] {args.visibility} cluster {c}: k_true {cl['k_true']} | " + " | ".join(
                    f"{a} {mode}: ami {cl['pooled'][a][mode]['ami'][0]:.3f} maj-f1 "
                    f"{cl['pooled'][a][mode]['majority_macro_f1'][0]:.3f} hung-f1 "
                    f"{cl['pooled'][a][mode]['hungarian_macro_f1'][0]:.3f}"
                    for a in ALGOS for mode in ("oracle_k", "silhouette_k"))
                    + f" | k_sil {cl['pooled']['kmeans']['k_silhouette']}", flush=True)
            # (b) learning curve over training programs: nested random subsets, ten draws
            progs = sorted({x.program for x in b["train"]})
            curve = {}
            for n in N_PROGRAMS:
                rows = []
                for d in DRAWS:
                    pick = [str(p) for p in np.random.default_rng(d).permutation(progs)[:n]]
                    tr = t["train"].select(np.isin(t["train"].meta["program"], pick))
                    rows.append({**evaluate(task, label, fit_predict(task, label, tr, t["val"], hp, d), t["test"]),
                                 "programs": pick})
                curve[str(n)] = {**summarise([{k: v for k, v in r.items() if k != "programs"} for r in rows]),
                                 "per_draw": [{"programs": r["programs"], "score": r["score"]} for r in rows]}
            res["programs"][key] = curve
            print(f"[e8] {args.visibility} programs {key}: " +
                  " ".join(f"{n}:{v['score'][0]:.3f}±{v['score'][1]:.3f}" for n, v in curve.items()), flush=True)
            # (c) less trace of the target
            full = {s: [fit_predict(task, label, t["train"], t["val"], hp, s)] for s in SEEDS}
            inp = {"mismatched": {}, "matched": {}}
            for n in N_INPUTS:
                te = table(b["test"], task, [restricted(x, n) for x in bbs["test"]])
                inp["mismatched"][str(n)] = summarise([evaluate(task, label, full[s][0], te, t["test"])
                                                       for s in SEEDS])
                if n < max(N_INPUTS):
                    tr = table(b["train"], task, [restricted(x, n) for x in bbs["train"]])
                    va = table(b["val"], task, [restricted(x, n) for x in bbs["val"]])
                    inp["matched"][str(n)] = summarise([evaluate(task, label, fit_predict(task, label, tr, va, hp, s),
                                                                 te, t["test"]) for s in SEEDS])
                else:
                    inp["matched"][str(n)] = inp["mismatched"][str(n)]
            fr = [f for f in TRUNC if f < 1.0]
            with Pool(args.workers, initializer=_init, initargs=(args.visibility,)) as pool:
                tb = pool.map(_truncated, [(x, fr) for x in b["test"]], chunksize=1)
            trc = {}
            for f in TRUNC:
                te = t["test"] if f == 1.0 else table(b["test"], task, [d[f] for d in tb])
                trc[str(f)] = summarise([evaluate(task, label, full[s][0], te, t["test"]) for s in SEEDS])
            res["inputs"][key], res["truncation"][key] = inp, trc
            fmt = lambda d: " ".join(f"{n}:{v['score'][0]:.3f}(cov {v['coverage'][0]:.2f}, adj "
                                     f"{v['score_full_coverage'][0]:.3f})" for n, v in d.items())
            print(f"[e8] {args.visibility} inputs {key} mismatched: {fmt(inp['mismatched'])}\n"
                  f"[e8] {args.visibility} inputs {key} matched:    {fmt(inp['matched'])}\n"
                  f"[e8] {args.visibility} trunc  {key}: {fmt(trc)}", flush=True)
    write_json(Path(args.results_dir) / "analysis" / f"weak_attacker_{args.visibility}.json", res)


if __name__ == "__main__":
    main()
