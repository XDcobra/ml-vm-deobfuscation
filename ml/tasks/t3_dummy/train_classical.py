"""T3 -- dummy detection, classical rung: LR / RF / XGBoost on D1..D4 features per executed
instruction site (binary, class-imbalanced), matched regime per config.

Imbalance handling: ``--imbalance class_weight`` (default; class weights / scale_pos_weight)
or ``--imbalance smote`` (SMOTE oversampling of the training set only).
Baselines: all-negative, prevalence-rate random, the dataflow rule, Isolation Forest.

    python -m ml.tasks.t3_dummy.train_classical --dataset dataset/ --seeds 1,2,3
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from ml.data.features import FeatureTable, extract
from ml.eval.metrics import best_f1_threshold, classification_metrics, per_group, pr_curve
from ml.models.classical import ClassicalModel
from ml.tasks.common import Context, base_parser
from ml.utils.logging import save_run
from ml.utils.seeds import set_seed

from . import config as C


def binary_eval(y: np.ndarray, prob: np.ndarray, thr: float, program: np.ndarray) -> dict:
    pred = (prob >= thr).astype(int)
    m = classification_metrics(y, pred, prob, labels=[0, 1])
    m["threshold"] = float(thr)
    m["per_program"] = per_group(
        lambda a, b: classification_metrics(a, b, labels=[0, 1])["f1"], program, y, pred)
    return m


def score_splits(splits: dict[str, FeatureTable], probs: dict[str, np.ndarray], label: str,
                 fixed_thr: float | None = None) -> dict:
    """Threshold fitted on val (never on test), then every split is scored once."""
    ref = "val" if "val" in probs and splits["val"].y[label].sum() > 0 else "train"
    thr = fixed_thr if fixed_thr is not None else (
        best_f1_threshold(splits[ref].y[label], probs[ref]) if ref in probs else 0.5)
    out = {s: binary_eval(splits[s].y[label], p, thr, splits[s].meta["program"])
           for s, p in probs.items()}
    out["threshold_fitted_on"] = None if fixed_thr is not None else ref
    return out


def result(rung: str, splits, probs_by_label: dict[str, dict[str, np.ndarray]],
           fixed_thr: float | None = None, **extra) -> dict:
    variants = {lab: score_splits(splits, probs, lab, fixed_thr)
                for lab, probs in probs_by_label.items()}
    main = variants[C.LABELS[0]]
    te = splits["test"]
    return {"rung": rung, "headline_name": C.HEADLINE, "headline": main["test"]["f1"],
            "per_program": main["test"]["per_program"], "n_train": len(splits["train"]),
            "prevalence_test": float(te.y[C.LABELS[0]].mean()),
            "pr_curve": pr_curve(te.y[C.LABELS[0]], probs_by_label[C.LABELS[0]]["test"]),
            "coverage": te.info, **{k: v for k, v in main.items()}, "variants": variants, **extra}


def run_config(ctx: Context, config: str, imbalance: str) -> None:
    builds = ctx.builds([config])
    splits = {s: extract(b, "t3", ctx.cache_dir, ctx.hash) for s, b in builds.items()}
    tr, te = splits["train"], splits["test"]
    if not len(tr) or not len(te) or tr.y["is_dummy"].sum() == 0:
        print(f"[t3] config {config}: no usable train/test samples, skipped")
        return
    ev = {s: t for s, t in splits.items() if len(t)}
    common = dict(dataset_dir=ctx.ds.root)

    # --- baselines ---------------------------------------------------------------------
    rng = np.random.default_rng(0)
    zeros = {lab: {s: np.zeros(len(t)) for s, t in ev.items()} for lab in C.LABELS}
    save_run(ctx.results_dir, C.TASK, "baseline_all_negative", config, 0,
             metrics=result("baseline", splits, zeros, fixed_thr=0.5), **common)
    rand = {lab: {s: (rng.random(len(t)) < tr.y[lab].mean()).astype(float) for s, t in ev.items()}
            for lab in C.LABELS}
    save_run(ctx.results_dir, C.TASK, "baseline_random", config, 0,
             metrics=result("baseline", splits, rand, fixed_thr=0.5), **common)
    rule = {lab: {s: t.meta["rule"].astype(float) for s, t in ev.items()} for lab in C.LABELS}
    save_run(ctx.results_dir, C.TASK, "baseline_dataflow_rule", config, 0,
             metrics=result("baseline", splits, rule, fixed_thr=0.5), **common)
    iso_hp = ctx.hp["classical"]["isolation_forest"]
    iso = IsolationForest(n_estimators=iso_hp["n_estimators"], random_state=0, n_jobs=-1,
                          contamination=float(np.clip(tr.y["is_dummy"].mean(), 1e-3, 0.5)))
    iso.fit(tr.X)   # unsupervised reference: no labels used for fitting
    iso_scores = {lab: {s: -iso.score_samples(t.X) for s, t in ev.items()} for lab in C.LABELS}
    save_run(ctx.results_dir, C.TASK, "isolation_forest", config, 0,
             metrics=result("classical", splits, iso_scores), hparams=iso_hp, **common)

    # --- supervised models, with and without the dataflow group -------------------------
    for mtype in C.CLASSICAL_MODELS:
        hp = dict(ctx.hp["classical"][mtype])
        for variant, drop in (("", ()), ("_nodataflow", (C.DATAFLOW_GROUP,))):
            cols = tr.columns(drop)
            for seed in ctx.seeds:
                set_seed(seed)
                probs: dict[str, dict[str, np.ndarray]] = {}
                extra = {}
                for lab in C.LABELS:
                    Xtr, ytr = tr.X[:, cols], tr.y[lab]
                    if ytr.sum() == 0 or ytr.sum() == len(ytr):
                        continue
                    balance = True
                    if imbalance == "smote":
                        from imblearn.over_sampling import SMOTE
                        k = int(min(5, ytr.sum() - 1, (1 - ytr).sum() - 1))
                        if k >= 1:
                            Xtr, ytr = SMOTE(random_state=seed, k_neighbors=k).fit_resample(Xtr, ytr)
                            balance = False
                    model = ClassicalModel(mtype, seed=seed, balance=balance, **hp)
                    va = splits["val"]
                    model.fit(Xtr, ytr, va.X[:, cols] if len(va) else None,
                              va.y[lab] if len(va) else None)
                    probs[lab] = {s: model.positive_proba(t.X[:, cols]) for s, t in ev.items()}
                    imp = model.feature_importances_
                    if lab == C.LABELS[0] and imp is not None and not variant:
                        extra["group_importance"] = {g: float(imp[i].sum())
                                                     for g, i in tr.groups.items()}
                if C.LABELS[0] not in probs:
                    continue
                if mtype == "random_forest" and not variant and seed == ctx.seeds[0]:
                    abl = {}
                    for g in C.FEATURE_GROUPS:
                        c2 = tr.columns((g,))
                        m2 = ClassicalModel(mtype, seed=seed, **hp).fit(tr.X[:, c2], tr.y["is_dummy"])
                        p2 = {s: m2.positive_proba(t.X[:, c2]) for s, t in ev.items()}
                        abl[g] = score_splits(splits, p2, "is_dummy")["test"]["f1"]
                    extra["feature_group_ablation"] = abl
                save_run(ctx.results_dir, C.TASK, mtype + variant, config, seed,
                         metrics=result("classical", splits, probs, imbalance=imbalance, **extra),
                         hparams=hp, predictions={"y_true": te.y["is_dummy"],
                                                  "y_prob": probs["is_dummy"]["test"],
                                                  "program": te.meta["program"]}, **common)


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--imbalance", choices=("class_weight", "smote"), default="class_weight")
    args = ap.parse_args()
    ctx = Context(args)
    configs = ctx.configs(C.REQUIRED_PASS)
    if not configs:
        raise SystemExit("no dataset config contains the junk pass (J); nothing to do")
    for config in configs:
        run_config(ctx, config, args.imbalance)


if __name__ == "__main__":
    main()
