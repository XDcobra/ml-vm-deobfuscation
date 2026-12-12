"""Review note (E9): size and effect of the ``is_noise`` label inconsistency on ``full_extended``.

The label writer gives the decode span of a constant that the substitution pass inserted
(``diff_*_zero``: ``VM_IMM 0``, ``mul_neg1``: ``VM_IMM -1``) ``origin_uid = null``, so ``is_noise``
marks code the substitution needs (docs/11, E9 review; root cause in
``minivm/tools/datagen/backend_minivm.go``). This module measures, on ``dataset_ladder`` (builds
identical to ``dataset_v2``):

* the affected spans, static and executed sites, executed steps, per split and program;
* the T3 secondary result (F1 of the original class, ``tab:results:original``) of the main-study
  random forest refitted on the T3 features, seeds 1-3, threshold fitted on validation as in
  ``ml/tasks/t3_dummy/train_classical.py``: labels as shipped, labels corrected for evaluation
  only, and labels corrected for training and evaluation;
* the E3-style removal statistics (threshold 0.5, step-weighted): needed steps removed and
  inserted steps kept per needed step.

    PYTHONPATH=. python -m ml.analysis.label_subst_encode

Writes ``<results-dir>/analysis/label_subst_encode.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ml.analysis.functional import SITE, subst_encode_sites
from ml.data.behavior import build_behavior
from ml.data.features import extract
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from ml.eval.metrics import best_f1_threshold, mean_std
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

CONFIG = "full_extended"


def _orig_f1(y_noise: np.ndarray, pred_noise: np.ndarray) -> float:
    yo, po = y_noise == 0, pred_noise == 0
    tp, fp, fn = int((yo & po).sum()), int((~yo & po).sum()), int((yo & ~po).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--seeds", default="1,2,3")
    args = ap.parse_args()
    ds = Dataset(args.dataset)
    builds = {s: ds.builds(s, [CONFIG]) for s in SPLITS}
    assert_disjoint_programs(builds["train"], builds["val"], builds["test"])
    tabs = {s: extract(builds[s], "t3", CACHE_DIR, ds.content_hash) for s in SPLITS}
    out: dict = {"dataset": {"name": args.dataset, "hash": ds.content_hash}, "config": CONFIG,
                 "counts": {}, "per_program": {}}
    aff, steps = {}, {}
    n_spans = Counter()
    for s in SPLITS:
        by_key = {b.key: b for b in builds[s]}
        sites = {k: subst_encode_sites(b) for k, b in by_key.items()}
        t = tabs[s]
        code = t.meta["fid"].astype(np.int64) * SITE + t.meta["ip"].astype(np.int64)
        aff[s] = np.array([c in sites[k] for k, c in zip(t.meta["build"], code.tolist())])
        cnt = {}
        for k, b in by_key.items():
            bb = build_behavior(b, CACHE_DIR, ds.content_hash)
            cs = bb.concat("fid").astype(np.int64) * SITE + bb.concat("ip").astype(np.int64)
            cnt[k] = Counter(cs.tolist())
            for f in b.labels.raw.get("functions") or []:
                n_spans[s] += sum(1 for g in f.get("substitutions") or []
                                  for u in g["span_uids"] if u not in
                                  {x["uid"] for x in f["instructions"]})
        steps[s] = np.array([cnt[k][c] for k, c in zip(t.meta["build"], code.tolist())])
        noise = t.y["is_noise"] == 1
        out["counts"][s] = {
            "affected_spans": int(n_spans[s]),
            "affected_static_sites": int(sum(len(v) for v in sites.values())),
            "executed_sites": int(len(t)), "executed_original_sites": int((~noise).sum()),
            "executed_affected_sites": int(aff[s].sum()),
            "steps_original": int(steps[s][~noise].sum()),
            "steps_affected": int(steps[s][aff[s]].sum())}
        for p in np.unique(t.meta["program"]):
            m = t.meta["program"] == p
            out["per_program"][str(p)] = {"executed_affected_sites": int(aff[s][m].sum()),
                                          "executed_original_sites": int((~noise[m]).sum()),
                                          "steps_affected": int(steps[s][m & aff[s]].sum())}
    hp = dict(load_hparams(None)["classical"]["random_forest"])
    arms = {"shipped": (False, False), "eval_fix": (False, True), "train_eval_fix": (True, True)}
    vals: dict = {a: {"orig_f1": [], "affected_removed": [], "e3_signal_removed": [],
                      "e3_noise_kept_per_signal": []} for a in arms}
    for seed in [int(x) for x in args.seeds.split(",")]:
        set_seed(seed)
        y = {s: tabs[s].y["is_noise"].astype(int) for s in SPLITS}
        yf = {s: (y[s] & ~aff[s]).astype(int) for s in SPLITS}
        models = {}
        for tf in (False, True):
            models[tf] = ClassicalModel("random_forest", seed=seed, balance=True, **hp).fit(
                tabs["train"].X, yf["train"] if tf else y["train"])
        for arm, (tf, lf) in arms.items():
            m = models[tf]
            p = {s: m.positive_proba(tabs[s].X) for s in ("val", "test")}
            lab = yf if lf else y
            thr = best_f1_threshold(lab["val"], p["val"])
            pt = (p["test"] >= thr).astype(int)
            vals[arm]["orig_f1"].append(_orig_f1(lab["test"], pt))
            vals[arm]["affected_removed"].append(float(pt[aff["test"]].mean()))
            p5 = p["test"] >= 0.5
            sig, w = lab["test"] == 0, steps["test"]
            vals[arm]["e3_signal_removed"].append(float((w * (sig & p5)).sum() / (w * sig).sum()))
            vals[arm]["e3_noise_kept_per_signal"].append(
                float((w * (~sig & ~p5)).sum() / (w * sig).sum()))
        print(f"[label] seed {seed}: " + " ".join(
            f"{a}={vals[a]['orig_f1'][-1]:.3f}" for a in arms), flush=True)
    out["t3_random_forest"] = {a: {k: mean_std(v) for k, v in d.items()} for a, d in vals.items()}
    write_json(Path(args.results_dir) / "analysis" / "label_subst_encode.json", out)


if __name__ == "__main__":
    main()
