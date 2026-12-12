"""T1 (trace -> IR) task constants and shared scoring. Hyperparameter values live in
``ml/configs/defaults.yaml``."""
from __future__ import annotations

import numpy as np

from ml.eval.metrics import sequence_metrics

TASK = "t1_trace2ir"
HEADLINE = "edit_similarity"   # normalized token edit similarity on test programs
NEURAL_ARCHS = ("transformer", "lstm")
# Length buckets by number of non-noise steps in the 64-step source window (docs/06); the
# empty bucket is separate because an empty target scores 1.0 against an empty prediction.
BUCKETS = ((0, 0), (1, 16), (17, 32), (33, 48), (49, 64))
# Pre-registered targets (docs/06, ADR-018)
TARGETS = {"P": 0.80, "full": 0.55}


def score(preds: list[list[str]], refs: list[list[str]], n_signal: np.ndarray,
          program: np.ndarray) -> dict:
    """Sequence metrics + per-length buckets + per-program headline.

    The headline is computed on windows whose target is non-empty (ADR-026): under opaque
    predicates and flattening most 64-step windows contain no original instruction, and
    emitting nothing would otherwise score perfectly on them. Metrics over all windows are
    kept under ``all_windows``."""
    nonempty = np.array([len(r) > 0 for r in refs], bool)
    ne = np.nonzero(nonempty)[0]
    m = sequence_metrics([preds[i] for i in ne], [refs[i] for i in ne])
    m["all_windows"] = sequence_metrics(preds, refs)
    m["empty_target_share"] = float(1.0 - nonempty.mean()) if len(refs) else float("nan")
    m["empty_target_correct"] = (float(np.mean([len(preds[i]) == 0 for i in
                                                np.nonzero(~nonempty)[0]]))
                                 if (~nonempty).any() else float("nan"))
    m["buckets"] = {}
    for lo, hi in BUCKETS:
        idx = np.nonzero((n_signal >= lo) & (n_signal <= hi))[0]
        if len(idx):
            b = sequence_metrics([preds[i] for i in idx], [refs[i] for i in idx])
            m["buckets"][f"{lo}-{hi}"] = {"n": b["n"], HEADLINE: b[HEADLINE],
                                          "exact_match": b["exact_match"]}
    m["per_program"] = {}
    for p in np.unique(program):
        idx = np.nonzero((program == p) & nonempty)[0]
        if len(idx):
            m["per_program"][str(p)] = sequence_metrics([preds[i] for i in idx],
                                                        [refs[i] for i in idx])[HEADLINE]
    return m


def result(rung: str, preds: list[list[str]], w, mask: np.ndarray, **extra) -> dict:
    """Metrics dict for the windows selected by ``mask`` of a ``T1Windows`` split."""
    idx = np.nonzero(mask)[0]
    m = score([preds[i] for i in idx], [w.targets[i] for i in idx], w.n_signal[idx],
              w.meta["program"][idx])
    return {"rung": rung, "headline_name": HEADLINE, "headline": m[HEADLINE],
            "per_program": m["per_program"], "test": m, **extra}


def predictions(preds: list[list[str]], w) -> dict:
    """Test predictions and references as space-joined token strings (saved with the ``all`` group
    so that T1 can be re-scored without retraining, ADR-037)."""
    return {"pred": np.array([" ".join(p) for p in preds]),
            "ref": np.array([" ".join(r) for r in w.targets]),
            "config": w.meta["config"], "program": w.meta["program"], "build": w.meta["build"]}
