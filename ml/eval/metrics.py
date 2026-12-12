"""Metric definitions (docs/06_evaluation.md). Pure NumPy / scikit-learn, deterministic."""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support)


# ------------------------------------------------------------------------ classification

def pr_auc(y_true, y_prob) -> float:
    """Precision-recall AUC (average precision) of the positive class; NaN without positives."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.size == 0 or y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, np.asarray(y_prob, dtype=float)))


def classification_metrics(y_true, y_pred, y_prob=None, labels: Sequence | None = None) -> dict:
    """Accuracy, precision, recall, F1 (macro + weighted, and binary when two classes),
    confusion matrix.

    Macro averages run over the classes with >= 1 sample in ``y_true`` (docs/06). ``y_prob``
    (positive-class scores) adds PR-AUC for binary problems.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.size == 0:
        return {"n": 0, "accuracy": float("nan"), "macro_f1": float("nan")}
    present = sorted(set(y_true.tolist()))
    all_labels = list(labels) if labels is not None else sorted(set(present) | set(y_pred.tolist()))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro",
                                                 zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=present,
                                                    average="weighted", zero_division=0)
    out = {
        "n": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p), "recall": float(r), "f1": float(f), "macro_f1": float(f),
        "weighted_precision": float(wp), "weighted_recall": float(wr), "weighted_f1": float(wf),
        "labels": [x.item() if hasattr(x, "item") else x for x in all_labels],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=all_labels).tolist(),
    }
    if set(all_labels) <= {0, 1}:
        bp, br, bf, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average=None,
                                                        zero_division=0)
        out.update(precision=float(bp[0]), recall=float(br[0]), f1=float(bf[0]),
                   prevalence=float(np.mean(y_true == 1)))
        if y_prob is not None:
            out["pr_auc"] = pr_auc(y_true, y_prob)
    return out


def best_f1_threshold(y_true, y_prob) -> float:
    """Threshold maximizing positive-class F1 (to be fitted on **validation** data only)."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.size == 0 or y_true.sum() == 0:
        return 0.5
    prec, rec, thr = precision_recall_curve(y_true, np.asarray(y_prob, dtype=float))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))]) if len(thr) else 0.5


def pr_curve(y_true, y_prob, n_points: int = 200) -> dict:
    """Down-sampled PR curve for plotting."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.size == 0 or y_true.sum() == 0:
        return {"precision": [], "recall": []}
    prec, rec, _ = precision_recall_curve(y_true, np.asarray(y_prob, dtype=float))
    idx = np.unique(np.linspace(0, len(prec) - 1, n_points).astype(int))
    return {"precision": prec[idx].tolist(), "recall": rec[idx].tolist()}


def t2_extra_metrics(y_true, y_pred, exec_share, build) -> dict:
    """Execution-weighted accuracy and build-level exact recovery (docs/06)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    w, build = np.asarray(exec_share, dtype=float), np.asarray(build)
    if y_true.size == 0:
        return {"exec_weighted_accuracy": float("nan"), "build_exact_recovery": float("nan")}
    ok = y_true == y_pred
    builds = np.unique(build)
    return {"exec_weighted_accuracy": float(np.mean([np.sum(w[build == b] * ok[build == b])
                                                    / max(np.sum(w[build == b]), 1e-12)
                                                    for b in builds])),
            "build_exact_recovery": float(np.mean([ok[build == b].all() for b in builds]))}


def per_group(fn, groups, *arrays) -> dict:
    """Apply ``fn(*arrays[mask])`` per distinct value of ``groups`` (e.g. per test program)."""
    groups = np.asarray(groups)
    return {str(g): fn(*(np.asarray(a)[groups == g] for a in arrays)) for g in np.unique(groups)}


# ------------------------------------------------------------------------ sequences

def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance over tokens."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def corpus_bleu(preds: Sequence[Sequence], refs: Sequence[Sequence], max_n: int = 4) -> float:
    """Corpus BLEU-4 with brevity penalty (single reference, no smoothing)."""
    match, total = [0] * max_n, [0] * max_n
    len_p = len_r = 0
    for p, r in zip(preds, refs):
        len_p += len(p)
        len_r += len(r)
        for n in range(1, max_n + 1):
            pc = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
            rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            match[n - 1] += sum(min(c, rc[g]) for g, c in pc.items())
            total[n - 1] += max(0, len(p) - n + 1)
    if len_p == 0 or min(match) == 0:
        return 0.0
    log_prec = sum(math.log(m / t) for m, t in zip(match, total)) / max_n
    bp = 1.0 if len_p > len_r else math.exp(1 - len_r / len_p)
    return float(bp * math.exp(log_prec))


def _group_instructions(tokens: Sequence[str]) -> list[tuple]:
    out: list[list] = []
    for t in tokens:
        if isinstance(t, str) and (t.startswith("VM_") or t == "<unk-op>") or not out:
            out.append([t])
        else:
            out[-1].append(t)
    return [tuple(i) for i in out]


def sequence_metrics(pred_seqs: Sequence[Sequence], true_seqs: Sequence[Sequence]) -> dict:
    """Exact match, token edit distance, normalized edit similarity (T1 headline), BLEU-4 and
    instruction ("sequence") accuracy: fraction of reference instructions (mnemonic + operands)
    reproduced at the aligned position."""
    n = len(true_seqs)
    if n == 0:
        return {"n": 0, "exact_match": float("nan"), "edit_similarity": float("nan"),
                "edit_distance": float("nan"), "bleu": float("nan"),
                "sequence_accuracy": float("nan")}
    exact, dist, sim = 0, [], []
    hit = tot = 0
    for p, r in zip(pred_seqs, true_seqs):
        p, r = list(p), list(r)
        exact += p == r
        d = edit_distance(p, r)
        dist.append(d)
        sim.append(1.0 - d / max(len(p), len(r)) if (p or r) else 1.0)
        pi, ri = _group_instructions(p), _group_instructions(r)
        tot += len(ri)
        hit += sum(1 for k, ins in enumerate(ri) if k < len(pi) and pi[k] == ins)
    return {"n": n, "exact_match": exact / n, "edit_distance": float(np.mean(dist)),
            "edit_similarity": float(np.mean(sim)), "bleu": corpus_bleu(pred_seqs, true_seqs),
            "sequence_accuracy": hit / tot if tot else 1.0}


# ------------------------------------------------------------------------ graphs

def graph_metrics(pred_nodes: Sequence[Sequence[int]], true_nodes: Sequence[Sequence[int]]) -> dict:
    """Node accuracy / macro-F1 over all nodes, and graph accuracy (all nodes of a graph right).

    Both arguments are lists with one label array per graph.
    """
    if len(true_nodes) == 0:
        return {"n_graphs": 0, "node_accuracy": float("nan"), "macro_f1": float("nan"),
                "graph_accuracy": float("nan")}
    yt = np.concatenate([np.asarray(t) for t in true_nodes])
    yp = np.concatenate([np.asarray(p) for p in pred_nodes])
    cm = classification_metrics(yt, yp)
    return {"n_graphs": len(true_nodes), "n_nodes": int(yt.size), "node_accuracy": cm["accuracy"],
            "macro_f1": cm["macro_f1"], "labels": cm["labels"],
            "confusion_matrix": cm["confusion_matrix"],
            "graph_accuracy": float(np.mean([np.array_equal(np.asarray(p), np.asarray(t))
                                             for p, t in zip(pred_nodes, true_nodes)]))}


def edge_metrics(pred_edges: set, true_edges: set, n_blocks: int) -> dict:
    """Edge F1 and graph-edit similarity ``1 - GED / (n_blocks + n_true_edges)`` (node set given)."""
    tp = len(pred_edges & true_edges)
    p = tp / len(pred_edges) if pred_edges else 0.0
    r = tp / len(true_edges) if true_edges else 0.0
    ged = len(pred_edges ^ true_edges)
    return {"edge_precision": p, "edge_recall": r, "edge_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "graph_edit_similarity": 1.0 - ged / max(1, n_blocks + len(true_edges)),
            "exact": pred_edges == true_edges}


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))],
                   dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=0))
