"""E1 (ADR-035) with the Transformer: consolidates the cloud runs into seen / unseen / reference / gap.

The cloud script ``scripts/vastai_e1_neural.sh`` trains the T2 and T3 Transformers on every training
config of the hold-out design (seeds 1-3) and scores each trained model also on the test programs of
the held-out configs (``--cross``; ``metrics.json`` field ``cross``, threshold fitted on the
validation programs of the training config). The arms are those of
:mod:`ml.analysis.template_holdout`:

* ``seen``      -- model of ``<base>`` scored on ``<base>@only<k>``;
* ``unseen``    -- model of ``<base>@no<k>`` (n > 2) or ``<base>@only<j>``, j != k (n = 2), on
                   ``<base>@only<k>``;
* ``reference`` -- the unseen model on its own test programs (its in-distribution level; other test
                   builds, so not paired with seen / unseen).

``gap = seen - unseen`` is paired by training seed. T2: macro-F1. T3: F1 of the fold's label and the
recall on the sites of the held-out pass (``recall_by``) and its paired gap; prevalence and
all-positive F1 of the label are in the random forest results (same test builds). The equal-template-count arm (``seen_matched``) of the random
forest analysis needs models that were not scored across configs in the cloud and is not available.

    PYTHONPATH=. python -m ml.analysis.template_holdout_neural

Reads ``<results-dir>/template_holdout/<level>/{t2_neural,t3_neural}/...``, writes
``<results-dir>/analysis/template_holdout_neural.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.eval.metrics import mean_std
from ml.utils.logging import write_json

SEEDS = (1, 2, 3)
LEVELS = ("L0", "L3")
ARCH = "transformer"
# (task dir, task name, base config, pass, #templates, label, held-out site key in recall_by)
FOLDS = (
    ("t2_neural", "t2_opcode", "opaque+permute", "opaque", 3, "semantic_op", None),
    ("t2_neural", "t2_opcode", "encode+permute", "encode", 2, "semantic_op", None),
    ("t3_neural", "t3_dummy", "junk+opaque", "opaque", 3, "is_noise", "origin=opaque"),
    ("t3_neural", "t3_dummy", "junk+bogus", "bogus", 3, "is_dummy", "dummy_kind=bogus_loop"),
)


def _load(root: Path, level: str, tdir: str, task: str, config: str) -> list[dict]:
    out = []
    for s in SEEDS:
        f = root / "template_holdout" / level / tdir / task / ARCH / config / f"seed={s}" / "metrics.json"
        if not f.exists():
            raise SystemExit(f"missing Transformer run: {f}")
        out.append(json.loads(f.read_text()))
    return out


def _cross(m: dict, test_cfg: str, label: str, site_key: str | None) -> tuple[float, float]:
    """(score, held-out-site recall) of one run on ``test_cfg``."""
    c = m["cross"][test_cfg]
    if label == "semantic_op":
        return float(c["headline"]), float("nan")
    c = c[label]
    return float(c["f1"]), float(c["recall_by"].get(site_key, float("nan")))


def _own(m: dict, label: str) -> float:
    if label == "semantic_op":
        return float(m["test"]["macro_f1"])
    return float(m["variants"][label]["test"]["f1"])


def run_fold(root: Path, level: str, tdir: str, task: str, base: str, n: int, k: int, label: str,
             site_key: str | None) -> dict:
    test_cfg = f"{base}@only{k}"
    unseen_cfg = f"{base}@no{k}" if n > 2 else f"{base}@only{1 - k}"
    seen_runs, unseen_runs = _load(root, level, tdir, task, base), _load(root, level, tdir, task, unseen_cfg)
    seen = [_cross(m, test_cfg, label, site_key) for m in seen_runs]
    unseen = [_cross(m, test_cfg, label, site_key) for m in unseen_runs]
    ref = [_own(m, label) for m in unseen_runs]
    out = {"test_config": test_cfg, "unseen_train_config": unseen_cfg, "label": label,
           "n_test": int(seen_runs[0]["cross"][test_cfg]["n"] if label == "semantic_op"
                         else seen_runs[0]["cross"][test_cfg][label]["n"]),
           "seen": {"score": mean_std([v[0] for v in seen]), "values": [v[0] for v in seen]},
           "unseen": {"score": mean_std([v[0] for v in unseen]), "values": [v[0] for v in unseen]},
           "reference": {"score": mean_std(ref), "values": ref},
           "gap": mean_std([a[0] - b[0] for a, b in zip(seen, unseen)])}
    if site_key is not None:
        out["heldout_sites"] = site_key
        for arm, vals in (("seen", seen), ("unseen", unseen)):
            out[arm]["recall_heldout_pass"] = mean_std([v[1] for v in vals])
        out["recall_gap"] = mean_std([a[1] - b[1] for a, b in zip(seen, unseen)])
    if label == "semantic_op":
        out["seen"]["per_program"] = {p: float(np.mean([m["cross"][test_cfg]["per_program"][p]
                                                         for m in seen_runs]))
                                      for p in seen_runs[0]["cross"][test_cfg]["per_program"]}
        out["unseen"]["per_program"] = {p: float(np.mean([m["cross"][test_cfg]["per_program"][p]
                                                           for m in unseen_runs]))
                                        for p in unseen_runs[0]["cross"][test_cfg]["per_program"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="ml/results")
    args = ap.parse_args()
    root = Path(args.results_dir)
    res: dict = {"model": ARCH, "seeds": list(SEEDS)}
    for level in LEVELS:
        res[level] = {"t2": {}, "t3": {}}
        for tdir, task, base, pss, n, label, site_key in FOLDS:
            folds = {str(k): run_fold(root, level, tdir, task, base, n, k, label, site_key)
                     for k in range(n)}
            res[level][task[:2]][base] = {"pass": pss, "n_templates": n, "label": label, "folds": folds,
                                          "mean_gap": float(np.mean([f["gap"][0] for f in folds.values()]))}
            for k, f in folds.items():
                rec = (f" rec {f['seen']['recall_heldout_pass'][0]:.3f}/{f['unseen']['recall_heldout_pass'][0]:.3f}"
                       if site_key else "")
                print(f"[e1-tf] {level} {task[:2]} {base} hold {k}: seen {f['seen']['score'][0]:.3f} "
                      f"unseen {f['unseen']['score'][0]:.3f} ref {f['reference']['score'][0]:.3f} "
                      f"gap {f['gap'][0]:+.3f}{rec}", flush=True)
    write_json(root / "analysis" / "template_holdout_neural.json", res)


if __name__ == "__main__":
    main()
