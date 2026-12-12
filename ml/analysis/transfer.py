"""Cross-configuration transfer: train the random forest on one configuration and test it on
every other one, to measure how much the matched-training assumption (the analyst knows the
passes in use) inflates the results. Threshold (T3) is fitted on the validation programs of
the training configuration; test programs are scored once per (train, test) pair.

    python -m ml.analysis.transfer --dataset dataset/ --task t3 --train-configs junk,full

Writes ``<results-dir>/analysis/transfer_<task>.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

from ml.data.features import extract
from ml.eval.metrics import best_f1_threshold, classification_metrics
from ml.models.classical import ClassicalModel
from ml.tasks.common import Context, base_parser
from ml.utils.seeds import set_seed

TASKS = {"t3": ("J", "is_dummy"), "t2": ("P", "semantic_op")}


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0], default_seeds="1")
    ap.add_argument("--task", choices=tuple(TASKS), required=True)
    ap.add_argument("--train-configs", required=True)
    args = ap.parse_args()
    ctx = Context(args)
    letter, label = TASKS[args.task]
    test_cfgs = ctx.configs(letter)
    seed = ctx.seeds[0]
    hp = ctx.hp["classical"]["random_forest"]
    feats = "t3" if args.task == "t3" else "t2"
    tests = {c: extract(ctx.builds([c])["test"], feats, ctx.cache_dir, ctx.hash) for c in test_cfgs}
    out = {"task": args.task, "model": "random_forest", "seed": seed, "matrix": {}}
    for a in args.train_configs.split(","):
        b = ctx.builds([a])
        tr = extract(b["train"], feats, ctx.cache_dir, ctx.hash)
        va = extract(b["val"], feats, ctx.cache_dir, ctx.hash)
        set_seed(seed)
        model = ClassicalModel("random_forest", seed=seed, balance=True, **hp)
        model.fit(tr.X, tr.y[label], va.X, va.y[label])
        row = {}
        if args.task == "t3":
            thr = best_f1_threshold(va.y[label], model.positive_proba(va.X))
            for c, te in tests.items():
                pred = (model.positive_proba(te.X) >= thr).astype(int)
                row[c] = classification_metrics(te.y[label], pred, labels=[0, 1])["f1"]
        else:
            for c, te in tests.items():
                # macro-F1 over the classes present in this test set, as in the matched runs
                row[c] = classification_metrics(te.y[label], model.predict(te.X))["macro_f1"]
        out["matrix"][a] = row
        print(f"[transfer/{args.task}] train {a}: "
              + ", ".join(f"{c}={v:.3f}" for c, v in row.items()), flush=True)
    path = Path(args.results_dir) / "analysis" / f"transfer_{args.task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
