"""T2 -- opcode meaning, classical rung: LR / RF / XGBoost on G1..G5 features per
``(build, physical byte)``, in the *matched* regime (train and test on the same config).

Also writes the baselines: majority class, uniform random, frequency-rank matching.

    python -m ml.tasks.t2_opcode.train_classical --dataset dataset/ --seeds 1,2,3
"""
from __future__ import annotations

import numpy as np

from ml.data.features import SEMANTIC_OPS, FeatureTable, extract
from ml.eval.metrics import classification_metrics, per_group, t2_extra_metrics
from ml.models.classical import ClassicalModel, MajorityBaseline, RandomBaseline
from ml.tasks.common import Context, base_parser
from ml.utils.logging import save_run
from ml.utils.seeds import set_seed

from . import config as C


def evaluate(t: FeatureTable, y_pred: np.ndarray) -> dict:
    """All T2 metrics for one split."""
    y = t.y["semantic_op"]
    m = classification_metrics(y, y_pred, labels=list(range(len(SEMANTIC_OPS))))
    m.update(t2_extra_metrics(y, y_pred, t.meta["exec_share"], t.meta["build"]))
    m["per_program"] = per_group(lambda a, b: classification_metrics(a, b)["macro_f1"],
                                 t.meta["program"], y, y_pred)
    m["per_build_accuracy"] = per_group(lambda a, b: float(np.mean(a == b)), t.meta["build"],
                                        y, y_pred)
    return m


def result(rung: str, splits: dict[str, FeatureTable], preds: dict[str, np.ndarray], **extra) -> dict:
    out = {s: evaluate(splits[s], preds[s]) for s in preds}
    return {"rung": rung, "headline_name": C.HEADLINE, "headline": out["test"][C.HEADLINE],
            "class_names": SEMANTIC_OPS, "n_train": len(splits["train"]),
            "per_program": out["test"]["per_program"], **out, **extra}


def frequency_rank(train: FeatureTable, t: FeatureTable) -> np.ndarray:
    """Substitution-cipher baseline: the build's i-th most executed byte gets the i-th most
    executed semantic op of the training set."""
    y, w = train.y["semantic_op"], train.meta["exec_share"]
    ops = np.unique(y)
    order = ops[np.argsort([-w[y == o].sum() for o in ops], kind="stable")]
    pred = np.full(len(t), order[0])
    for b in np.unique(t.meta["build"]):
        idx = np.nonzero(t.meta["build"] == b)[0]
        ranked = idx[np.argsort(-t.meta["exec_share"][idx], kind="stable")]
        for rank, i in enumerate(ranked):
            pred[i] = order[min(rank, len(order) - 1)]
    return pred


def run_config(ctx: Context, config: str) -> None:
    builds = ctx.builds([config])
    splits = {s: extract(b, "t2", ctx.cache_dir, ctx.hash) for s, b in builds.items()}
    tr, va, te = splits["train"], splits["val"], splits["test"]
    if not len(tr) or not len(te):
        print(f"[t2] config {config}: no train/test samples, skipped")
        return
    y_tr = tr.y["semantic_op"]
    common = dict(dataset_dir=ctx.ds.root)
    ev = {"val": va, "test": te} if len(va) else {"test": te}

    # --- baselines ---------------------------------------------------------------------
    for name, model in (("baseline_majority", MajorityBaseline()),
                        ("baseline_random", RandomBaseline("uniform", seed=0))):
        model.fit(tr.X, y_tr)
        save_run(ctx.results_dir, C.TASK, name, config, 0,
                 metrics=result("baseline", splits, {s: model.predict(t.X) for s, t in ev.items()}),
                 **common)
    save_run(ctx.results_dir, C.TASK, "baseline_frequency_rank", config, 0,
             metrics=result("baseline", splits, {s: frequency_rank(tr, t) for s, t in ev.items()}),
             **common)

    # --- models, with and without the arithmetic probes ---------------------------------
    for mtype in C.CLASSICAL_MODELS:
        hp = dict(ctx.hp["classical"][mtype])
        for variant, drop in (("", ()), ("_noprobes", (C.PROBE_GROUP,))):
            cols = tr.columns(drop)
            for seed in ctx.seeds:
                set_seed(seed)
                model = ClassicalModel(mtype, seed=seed, **hp)
                model.fit(tr.X[:, cols], y_tr, va.X[:, cols] if len(va) else None,
                          va.y["semantic_op"] if len(va) else None)
                preds = {s: model.predict(t.X[:, cols]) for s, t in {"train": tr, **ev}.items()}
                extra = {}
                if mtype == "random_forest" and not variant and seed == ctx.seeds[0]:
                    # feature-group ablation: drop each group in turn (docs/06)
                    abl = {}
                    for g in C.FEATURE_GROUPS:
                        c2 = tr.columns((g,))
                        m2 = ClassicalModel(mtype, seed=seed, **hp).fit(tr.X[:, c2], y_tr)
                        abl[g] = classification_metrics(te.y["semantic_op"],
                                                        m2.predict(te.X[:, c2]))["macro_f1"]
                    extra["feature_group_ablation"] = abl
                    imp = model.feature_importances_
                    if imp is not None:
                        extra["group_importance"] = {g: float(imp[idx].sum())
                                                     for g, idx in tr.groups.items()}
                save_run(ctx.results_dir, C.TASK, mtype + variant, config, seed,
                         metrics=result("classical", splits, preds, **extra), hparams=hp,
                         predictions={"y_true": te.y["semantic_op"], "y_pred": preds["test"],
                                      "program": te.meta["program"], "build": te.meta["build"]},
                         **common)


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0])
    ctx = Context(ap.parse_args())
    configs = ctx.configs(C.REQUIRED_PASS)
    if not configs:
        raise SystemExit("no dataset config contains the permutation pass (P); nothing to do")
    for config in configs:
        run_config(ctx, config)


if __name__ == "__main__":
    main()
