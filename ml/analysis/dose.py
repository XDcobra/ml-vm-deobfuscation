"""E7 (ADR-035): attack success against the cost of the protection, as the insertion intensity of one
pass is varied (dataset ``dataset_dose``, configs ``<base>@<param><percent>`` plus the grid value).

Per config: the random forest of T2 (``+permute`` series) or T3 (``is_dummy`` for junk and bogus,
``is_noise`` for opaque, whose code is not dead but has no original counterpart), trained and tested
on that config (matched regime, seeds 1-3, threshold on validation), at the capability level given;
and the cost: median ratio of executed steps to ``plain`` (same program and input) and the ratio of
emitted instructions to ``plain``. Dose 0 anchors: ``permute`` (from ``--anchor-dataset``, identical
builds) for the T2 series, ``junk`` for the junk+opaque / junk+bogus series.

Raw scores move with the composition of the test set, so every row also carries views that hold it
fixed (review, docs/11 E7 design revisions):

* T2: macro-F1 on all executed bytes (headline), macro-F1 on the bytes the *original* code executes
  (label origin ``orig``; inserted-only bytes dropped), accuracy weighted by original-code
  executions (share of original steps whose byte is named correctly), accuracy per byte category
  (orig-only / mixed / inserted-only) and the share of test bytes per category.
* T3: F1 at the validation threshold, test prevalence, all-positive F1 ``2p/(1+p)``, ROC-AUC,
  average precision, and F1 at the validation threshold with precision standardised to a fixed
  prevalence (``pi_ref`` = ``is_dummy`` prevalence of ``junk``; ``ml.analysis.interactions``), and
  the best F1 over all thresholds at that prevalence (from the test ROC curve: a diagnostic of the
  ranking alone, not an attacker operating point); per kind of positive (dummy kind or
  inserting pass): their share, recall, and ROC-AUC against all negatives.

Labels only define the experiment and these views; the models see the visible trace only.

    PYTHONPATH=. python -m ml.analysis.dose --dataset dataset_dose --visibility L0

Writes ``<results-dir>/analysis/dose_<level>.json``.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from ml.analysis.interactions import prev_std_f1
from ml.analysis.t2_mechanism import origin_mask
from ml.data import visibility
from ml.data.behavior import build_behavior
from ml.data.features import SEMANTIC_OPS, extract
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from ml.eval.metrics import best_f1_threshold, classification_metrics, mean_std
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

SEEDS = (1, 2, 3)
# series: (base config, varied parameter, grid value, task, label, dose-0 anchor config or None)
SERIES = (
    ("opaque+permute", "opaque_prob", 0.5, "t2", "semantic_op", "permute"),
    ("encode+permute", "encode_prob", 0.5, "t2", "semantic_op", "permute"),
    ("junk+permute", "junk_density", 0.3, "t2", "semantic_op", "permute"),
    ("junk", "junk_density", 0.3, "t3", "is_dummy", None),
    ("junk+opaque", "opaque_prob", 0.5, "t3", "is_noise", "junk"),
    ("junk+bogus", "bogus_density", 0.08, "t3", "is_dummy", "junk"),
)
T2_ANCHORS = {"permute"}          # taken from --anchor-dataset (dataset_dose has no `permute`)
CATS = ("orig_only", "mixed", "inserted_only")


def series_configs(ds: Dataset, base: str, param: str, grid: float, anchor: str | None
                   ) -> list[tuple[float, str]]:
    out = [(grid, base)] + ([(0.0, anchor)] if anchor else [])
    for c in ds.configs():
        m = re.fullmatch(re.escape(base) + "@" + param + r"(\d+)", c)
        if m:
            out.append((int(m.group(1)) / 100.0, c))
    return sorted(out)


def byte_origin(ds: Dataset, builds) -> dict[tuple[str, int], tuple[int, int]]:
    """(build key, byte) -> (executions at original-code sites, all executions). Labels only."""
    out = {}
    for b in builds:
        bb = build_behavior(b, CACHE_DIR, ds.content_hash)
        phys, orig = bb.concat("phys_op"), origin_mask(b, bb)
        for x in np.unique(phys):
            m = phys == x
            out[(b.key, int(x))] = (int((m & orig).sum()), int(m.sum()))
    return out


def t2_views(te, pred: np.ndarray, origin: dict) -> dict:
    y = te.y["semantic_op"]
    o = np.array([origin[(k, int(x))] for k, x in zip(te.meta["build"], te.meta["byte"])])
    n_orig, n_all = o[:, 0].astype(float), o[:, 1].astype(float)
    cat = np.where(n_orig == n_all, 0, np.where(n_orig > 0, 1, 2))
    ok = (y == pred).astype(float)
    labs = list(range(len(SEMANTIC_OPS)))
    v = {"macro_f1": classification_metrics(y, pred, labels=labs)["macro_f1"],
         "macro_f1_orig_bytes": classification_metrics(y[cat < 2], pred[cat < 2], labels=labs)["macro_f1"],
         "orig_step_accuracy": float((ok * n_orig).sum() / max(n_orig.sum(), 1.0)),
         "n_ops": int(len(np.unique(y))), "n_ops_orig_bytes": int(len(np.unique(y[cat < 2])))}
    for c, name in enumerate(CATS):
        v[f"share_{name}"] = float((cat == c).mean())
        v[f"accuracy_{name}"] = float(ok[cat == c].mean()) if (cat == c).any() else float("nan")
    return v


def site_origin(ds: Dataset, te) -> np.ndarray:
    """Kind of every T3 test row: the dummy kind for dummies (``dead_store``, ``bogus_loop``, ...),
    else the label origin (``orig``, ``opaque``, ...). Labels only."""
    by_key = {b.key: b for b in ds.builds("test")}
    sites = [by_key[k].labels.site(int(f), int(i)) or {}
             for k, f, i in zip(te.meta["build"], te.meta["fid"], te.meta["ip"])]
    return np.array([s.get("dummy_kind") or s.get("origin", "?") for s in sites])


def t3_views(y: np.ndarray, prob: np.ndarray, thr: float, pi_ref: float, origin: np.ndarray) -> dict:
    p = (prob >= thr).astype(int)
    m = classification_metrics(y, p, labels=[0, 1])
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    pi = float(y.mean())
    fpr_c, tpr_c, _ = roc_curve(y, prob)
    prec_c = pi_ref * tpr_c / np.maximum(pi_ref * tpr_c + (1 - pi_ref) * fpr_c, 1e-12)
    best = float(np.max(2 * prec_c * tpr_c / np.maximum(prec_c + tpr_c, 1e-12)))
    return {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
            "fpr": fp / max(fp + tn, 1), "prevalence": pi, "all_positive_f1": 2 * pi / (1 + pi),
            "roc_auc": float(roc_auc_score(y, prob)), "ap": float(average_precision_score(y, prob)),
            "f1_prev_std": prev_std_f1(np.array([tp, fp, fn, tn]), pi_ref),
            "f1_prev_std_best": best, "pi_ref": pi_ref,
            # positives split by the pass that inserted them: AUC against all negatives, recall
            **{f"auc_{o}": float(roc_auc_score(np.r_[np.zeros((y == 0).sum()), np.ones(((y == 1) & (origin == o)).sum())],
                                               np.r_[prob[y == 0], prob[(y == 1) & (origin == o)]]))
               for o in np.unique(origin[y == 1])},
            **{f"recall_{o}": float(p[(y == 1) & (origin == o)].mean()) for o in np.unique(origin[y == 1])},
            **{f"share_{o}": float(((y == 1) & (origin == o)).sum() / max(y.sum(), 1)) for o in np.unique(origin[y == 1])}}


def score(ds: Dataset, config: str, task: str, label: str, hp: dict, pi_ref: float) -> list[dict]:
    b = {s: ds.builds(s, [config]) for s in SPLITS}
    assert_disjoint_programs(b["train"], b["val"], b["test"])
    t = {s: extract(bs, task, CACHE_DIR, ds.content_hash) for s, bs in b.items()}
    origin = byte_origin(ds, b["test"]) if task == "t2" else site_origin(ds, t["test"])
    out, per_prog = [], []
    prog = t["test"].meta["program"]
    for seed in SEEDS:
        set_seed(seed)
        if task == "t2":
            m = ClassicalModel("random_forest", seed=seed, **hp).fit(t["train"].X, t["train"].y[label])
            pred = m.predict(t["test"].X)
            out.append(t2_views(t["test"], pred, origin))
            y = t["test"].y[label]
            per_prog.append({p: classification_metrics(y[prog == p], pred[prog == p], labels=list(range(
                len(SEMANTIC_OPS))))["macro_f1"] for p in np.unique(prog)})
        else:
            m = ClassicalModel("random_forest", seed=seed, balance=True, **hp)
            m.fit(t["train"].X, t["train"].y[label], t["val"].X, t["val"].y[label])
            thr = best_f1_threshold(t["val"].y[label], m.positive_proba(t["val"].X))
            prob, y = m.positive_proba(t["test"].X), t["test"].y[label]
            out.append(t3_views(y, prob, thr, pi_ref, origin))
            per_prog.append({p: float(roc_auc_score(y[prog == p], prob[prog == p]))
                             for p in np.unique(prog) if 0 < y[prog == p].sum() < (prog == p).sum()})
    # per test program, mean over seeds: T2 macro-F1, T3 ROC-AUC
    return out, {p: float(np.mean([d[p] for d in per_prog])) for p in per_prog[0]}


def cost(ds: Dataset, config: str, base_ds: Dataset) -> dict:
    builds = [b for s in SPLITS for b in ds.builds(s, [config])]
    base = {b.program: b for s in SPLITS for b in base_ds.builds(s, ["plain"])}
    steps, instrs = [], []
    for b in builds:
        p = base[b.program]
        n = [len(r) for r in build_behavior(b, CACHE_DIR, ds.content_hash).runs]
        n0 = [len(r) for r in build_behavior(p, CACHE_DIR, base_ds.content_hash).runs]
        assert len(n) == len(n0), (b.key, len(n), len(n0))
        steps.extend(np.array(n) / np.maximum(np.array(n0), 1))
        ni = sum(len(f.instructions) for f in b.labels.functions)
        n0i = sum(len(f.instructions) for f in p.labels.functions)
        instrs.append(ni / max(n0i, 1))
    return {"steps_ratio_median": float(np.median(steps)), "steps_ratio_p90": float(np.quantile(steps, 0.9)),
            "instructions_ratio_median": float(np.median(instrs))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_dose")
    ap.add_argument("--anchor-dataset", default="dataset_ladder",
                    help="dataset holding `permute` (same builds; build seeds are config-independent)")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--n-jobs", type=int, default=3, help="random-forest threads (results do not depend on it)")
    args = ap.parse_args()
    visibility.set_level(args.visibility)
    ds, ads = Dataset(args.dataset), Dataset(args.anchor_dataset)
    hp = dict(load_hparams(None)["classical"]["random_forest"], n_jobs=args.n_jobs)
    pi_ref = float(extract(ds.builds("test", ["junk"]), "t3", CACHE_DIR, ds.content_hash).y["is_dummy"].mean())
    res: dict = {"level": args.visibility, "dataset_hash": ds.content_hash,
                 "anchor_dataset_hash": ads.content_hash, "seeds": list(SEEDS), "pi_ref": pi_ref,
                 "series": {}}
    for base, param, grid, task, label, anchor in SERIES:
        rows = []
        for v, c in series_configs(ds, base, param, grid, anchor):
            src = ads if c in T2_ANCHORS else ds
            per_seed, per_program = score(src, c, task, label, hp, pi_ref)
            views = {k: mean_std([s.get(k, float("nan")) for s in per_seed]) for k in per_seed[0]}
            head = "macro_f1" if task == "t2" else "f1"
            row = {"value": v, "config": c, "source": "anchor" if src is ads else "dose",
                   "score": views[head], "values": [s[head] for s in per_seed], "views": views,
                   "per_program": per_program,
                   **cost(src, c, ds)}
            rows.append(row)
            extra = (f"orig-bytes {views['macro_f1_orig_bytes'][0]:.3f} orig-steps "
                     f"{views['orig_step_accuracy'][0]:.3f} inserted-only {views['share_inserted_only'][0]:.2f}"
                     if task == "t2" else
                     f"prev {views['prevalence'][0]:.3f} allpos {views['all_positive_f1'][0]:.3f} "
                     f"auc {views['roc_auc'][0]:.4f} ap {views['ap'][0]:.3f} prev-std {views['f1_prev_std'][0]:.3f} best@pi {views['f1_prev_std_best'][0]:.3f} "
                     + " ".join(f"{k[4:]}:auc {views[k][0]:.3f}/rec {views['recall_' + k[4:]][0]:.2f}/share "
                                f"{views['share_' + k[4:]][0]:.2f}" for k in views if k.startswith("auc_")))
            print(f"[e7] {args.visibility} {base} {param}={v}: {task} {row['score'][0]:.3f} | {extra} | "
                  f"steps x{row['steps_ratio_median']:.2f} instrs x{row['instructions_ratio_median']:.2f}",
                  flush=True)
        res["series"][f"{base}:{param}"] = {"task": task, "label": label, "rows": rows}
    write_json(Path(args.results_dir) / "analysis" / f"dose_{args.visibility}.json", res)


if __name__ == "__main__":
    main()
