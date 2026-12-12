"""E7 (ADR-035), Transformer arm: consolidates the cloud runs of the dose series into the same views
as the random forest (``ml.analysis.dose``). No training here; reads

    ml/results/dose/<level>/{t2_neural,t3_neural}/<task>/transformer/<config>/seed=*/
    ml/results/capability/<level>/t2_neural/t2_opcode/transformer/permute/seed=*/   (T2 dose 0)

* T2: macro-F1 (headline), and from the saved predictions joined back to their ``(build, byte)``
  rows: macro-F1 on bytes the original code executes, original-step accuracy and accuracy per byte
  category (``ml.analysis.dose.t2_views``).
* T3: the label of the series (``is_noise`` for junk+opaque, else ``is_dummy``) from the run's
  ``variants``: F1 at the validation threshold, prevalence, average precision, F1 with precision
  standardised to ``pi_ref`` (``is_dummy`` prevalence of ``junk``); for ``is_dummy`` also ROC-AUC and
  the best F1 at ``pi_ref`` from the saved scores (only the ``is_dummy`` scores are saved).

    PYTHONPATH=. python -m ml.analysis.dose_neural

Writes ``<results-dir>/analysis/dose_neural.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from ml.analysis.dose import SERIES, T2_ANCHORS, byte_origin, series_configs, t2_views
from ml.analysis.interactions import prev_std_f1
from ml.data.behavior import build_behavior
from ml.data.features import OP_INDEX
from ml.data.loader import Dataset
from ml.eval.metrics import mean_std
from ml.utils.config import CACHE_DIR
from ml.utils.logging import write_json

LEVELS = ("L0", "L3")


def _runs(d: Path) -> list[Path]:
    runs = sorted(d.glob("seed=*"))
    assert len(runs) == 3, f"{d}: {len(runs)} seeds"
    return runs


def _rows(ds: Dataset, config: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(build key, byte, label) of every T2 test row, in the order of ``ml.data.windows.t2_contexts``."""
    keys, bytes_, ys = [], [], []
    for b in ds.builds("test", [config]):
        phys = build_behavior(b, CACHE_DIR, ds.content_hash).concat("phys_op")
        for x in sorted(set(phys.tolist())):
            sem = b.labels.semantic_of_byte(int(x))
            if sem in OP_INDEX:
                keys.append(b.key), bytes_.append(int(x)), ys.append(OP_INDEX[sem])
    return np.array(keys), np.array(bytes_), np.array(ys)


class _Rows:
    def __init__(self, y, build, byte):
        self.y, self.meta = {"semantic_op": y}, {"build": build, "byte": byte}


def t2_cell(ds: Dataset, config: str, d: Path) -> dict:
    keys, bytes_, ys = _rows(ds, config)
    origin = byte_origin(ds, ds.builds("test", [config]))
    per_seed = []
    for r in _runs(d):
        z = np.load(r / "predictions.npz", allow_pickle=True)
        assert np.array_equal(z["build"], keys) and np.array_equal(z["y_true"], ys), f"{r}: row order"
        v = t2_views(_Rows(ys, keys, bytes_), z["y_pred"], origin)
        m = json.loads((r / "metrics.json").read_text())
        assert abs(m["headline"] - v["macro_f1"]) < 1e-9, (r, m["headline"], v["macro_f1"])
        per_seed.append(v)
    return {k: mean_std([s[k] for s in per_seed]) for k in per_seed[0]} | {
        "values": [s["macro_f1"] for s in per_seed]}


def t3_cell(d: Path, label: str, pi_ref: float) -> dict:
    per_seed = []
    for r in _runs(d):
        m = json.loads((r / "metrics.json").read_text())
        te = m["variants"][label]["test"]
        (tn, fp), (fn, tp) = te["confusion_matrix"]
        pi = te["prevalence"]
        v = {"f1": te["f1"], "precision": te["precision"], "recall": te["recall"],
             "fpr": fp / max(fp + tn, 1), "prevalence": pi, "all_positive_f1": 2 * pi / (1 + pi),
             "ap": te["pr_auc"], "f1_prev_std": prev_std_f1(np.array([tp, fp, fn, tn]), pi_ref)}
        if label == "is_dummy":
            z = np.load(r / "predictions.npz", allow_pickle=True)
            y, p = z["y_true"].astype(int), z["y_prob"]
            assert abs(y.mean() - pi) < 1e-9
            f, t, _ = roc_curve(y, p)
            prec = pi_ref * t / np.maximum(pi_ref * t + (1 - pi_ref) * f, 1e-12)
            v["roc_auc"] = float(roc_auc_score(y, p))
            v["f1_prev_std_best"] = float(np.max(2 * prec * t / np.maximum(prec + t, 1e-12)))
        per_seed.append(v)
    return {k: mean_std([s[k] for s in per_seed]) for k in per_seed[0]} | {
        "values": [s["f1"] for s in per_seed]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_dose")
    ap.add_argument("--anchor-dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    args = ap.parse_args()
    ds, ads = Dataset(args.dataset), Dataset(args.anchor_dataset)
    root = Path(args.results_dir)
    res: dict = {"dataset_hash": ds.content_hash, "anchor_dataset_hash": ads.content_hash, "levels": {}}
    for level in LEVELS:
        base = root / "dose" / level
        pi_ref = mean_std([json.loads((r / "metrics.json").read_text())["variants"]["is_dummy"]["test"]["prevalence"]
                           for r in _runs(base / "t3_neural/t3_dummy/transformer/junk")])[0]
        out = {"pi_ref": pi_ref, "series": {}}
        for sbase, param, grid, task, label, anchor in SERIES:
            rows = []
            for v, c in series_configs(ds, sbase, param, grid, anchor):
                if task == "t2":
                    d = (root / "capability" / level / "t2_neural/t2_opcode/transformer" / c if c in T2_ANCHORS
                         else base / "t2_neural/t2_opcode/transformer" / c)
                    cell = t2_cell(ads if c in T2_ANCHORS else ds, c, d)
                    head = "macro_f1"
                    extra = (f"orig-bytes {cell['macro_f1_orig_bytes'][0]:.3f} "
                             f"orig-steps {cell['orig_step_accuracy'][0]:.3f}")
                else:
                    cell = t3_cell(base / "t3_neural/t3_dummy/transformer" / c, label, pi_ref)
                    head = "f1"
                    extra = (f"prev {cell['prevalence'][0]:.3f} ap {cell['ap'][0]:.3f} "
                             f"prev-std {cell['f1_prev_std'][0]:.3f}"
                             + (f" auc {cell['roc_auc'][0]:.3f} best@pi {cell['f1_prev_std_best'][0]:.3f}"
                                if "roc_auc" in cell else ""))
                rows.append({"value": v, "config": c, "score": cell[head], "views": cell})
                print(f"[e7-tf] {level} {sbase} {param}={v}: {task} {cell[head][0]:.3f}±{cell[head][1]:.3f} | {extra}",
                      flush=True)
            out["series"][f"{sbase}:{param}"] = {"task": task, "label": label, "rows": rows}
        res["levels"][level] = out
    write_json(root / "analysis" / "dose_neural.json", res)


if __name__ == "__main__":
    main()
