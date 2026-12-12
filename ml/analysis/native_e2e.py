"""Full E6 model check (docs/11_e6_native_stack.md, "Full E6"): do the trained L3 classifiers
predict the same on natively recovered traces as on the VM traces?

The random forests of T2 (opcode meaning, per (build, byte)) and T3 (dummy code, per executed
site) are trained once per config on the ``dataset_ladder`` training programs (all build seeds,
training seed 1, hyperparameters of ``ml/configs/defaults.yaml``, level L3). Each is then applied
to the four test programs (build seed 0, 12 inputs) twice: with the dataset's VM traces and with
the native dataset written by ``ml.analysis.native_stack_full`` (same labels, recovered traces).
Reported per config, task and binary: identical feature matrices, identical labels, identical
predictions (T2 classes, T3 probabilities; exact, largest absolute difference, and the decisions
at 0.5), and the scores on both versions. Because the forest predicts in parallel, a probability
can differ in its last bits between two calls on the same input; this is measured on the VM table
(``vm_repeat_*``) so that it is not mistaken for a difference of the traces.

The behaviour cache of ``ml/.cache`` is only read (training builds, when every entry exists);
test-build features are always computed from the traces.

    PYTHONPATH=. python -m ml.analysis.native_e2e
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data.behavior import CACHE_VERSION
from ml.data.features import SEMANTIC_OPS, FeatureTable, extract
from ml.data.loader import Build, Dataset
from ml.eval.metrics import classification_metrics
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, has_pass, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

T3_LABELS = ("is_dummy", "is_noise")


def cached(builds: list[Build], content_hash: str) -> bool:
    """True if every build has a behaviour-cache entry (then ``extract`` only reads)."""
    root = CACHE_DIR / f"behavior-v{CACHE_VERSION}" / content_hash[:16]
    return all((root / b.program / b.config / f"seed={b.seed}.npz").exists() for b in builds)


def same(a: FeatureTable, b: FeatureTable) -> dict:
    return {"rows": [len(a), len(b)],
            "X_equal": bool(a.X.shape == b.X.shape and np.array_equal(a.X, b.X, equal_nan=True)),
            "y_equal": bool(all(np.array_equal(a.y[k], b.y[k]) for k in a.y)),
            "builds_equal": bool(np.array_equal(a.meta["build"], b.meta["build"]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ladder", default="dataset_ladder")
    ap.add_argument("--native", default="native_pilot/out/e6/full/native_dataset")
    ap.add_argument("--binaries", default="leak,hard")
    ap.add_argument("--configs", default="permute,full,full_extended")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--out", default="ml/results/analysis/native_stack_e6_e2e.json")
    args = ap.parse_args()
    ds = Dataset(args.ladder)
    hp = dict(load_hparams()["classical"]["random_forest"])
    natives = {b: Dataset(Path(args.native) / b) for b in args.binaries.split(",")}
    out: dict = {"seed": args.seed, "hparams": hp, "configs": {}}
    for cfg in args.configs.split(","):
        train = ds.builds("train", [cfg])
        test = [b for b in ds.builds("test", [cfg]) if b.seed == 0]
        use_cache = cached(train, ds.content_hash)
        res: dict = {"train_builds": len(train), "test_builds": len(test),
                     "train_features_from_cache": use_cache}
        for task in ("t2", "t3"):
            if task == "t3" and not has_pass(cfg, "J"):
                continue
            tr = extract(train, task, CACHE_DIR if use_cache else None, ds.content_hash)
            te_vm = extract(test, task)
            models = {}
            if task == "t2":
                set_seed(args.seed)
                models["semantic_op"] = ClassicalModel("random_forest", seed=args.seed,
                                                       n_jobs=args.n_jobs, **hp).fit(
                    tr.X, tr.y["semantic_op"])
            else:
                for lab in T3_LABELS:
                    set_seed(args.seed)
                    models[lab] = ClassicalModel("random_forest", seed=args.seed, balance=True,
                                                 n_jobs=args.n_jobs, **hp).fit(tr.X, tr.y[lab])

            def predict(t: FeatureTable) -> dict:
                if task == "t2":
                    return {"semantic_op": models["semantic_op"].predict(t.X)}
                return {lab: m.positive_proba(t.X) for lab, m in models.items()}

            def score(t: FeatureTable, p: dict) -> dict:
                if task == "t2":
                    return {"macro_f1": classification_metrics(
                        t.y["semantic_op"], p["semantic_op"],
                        labels=list(range(len(SEMANTIC_OPS))))["macro_f1"]}
                return {f"{lab}_f1@0.5": classification_metrics(
                    t.y[lab], (p[lab] >= 0.5).astype(int))["f1"] for lab in models}

            p_vm = predict(te_vm)
            # the forest's parallel predict_proba sums tree outputs in a thread-dependent order,
            # so even the same input can differ in the last bits: measure that on the VM table
            p_vm2 = predict(te_vm)
            r = {"n_train": len(tr), "vm": score(te_vm, p_vm),
                 "vm_repeat_identical": bool(all(np.array_equal(p_vm[k], p_vm2[k]) for k in p_vm)),
                 "vm_repeat_max_abs_diff": max(float(np.max(np.abs(
                     p_vm[k].astype(float) - p_vm2[k].astype(float)), initial=0)) for k in p_vm)}
            for b, nds in natives.items():
                nb = [x for x in nds.builds("test", [cfg]) if x.seed == 0]
                te_n = extract(nb, task)
                p_n = predict(te_n)
                r[b] = {**same(te_vm, te_n), **score(te_n, p_n),
                        "predictions_identical": bool(
                            all(len(p_vm[k]) == len(p_n[k]) and np.array_equal(p_vm[k], p_n[k])
                                for k in p_vm)),
                        "max_abs_diff": max(float(np.max(np.abs(
                            p_vm[k].astype(float) - p_n[k].astype(float)), initial=0))
                            for k in p_vm) if all(len(p_vm[k]) == len(p_n[k]) for k in p_vm)
                        else None,
                        "decisions_identical": bool(all(
                            len(p_vm[k]) == len(p_n[k]) and np.array_equal(
                                p_vm[k] if task == "t2" else p_vm[k] >= 0.5,
                                p_n[k] if task == "t2" else p_n[k] >= 0.5) for k in p_vm)),
                        "native_builds": len(nb)}
            res[task] = r
            print(f"[e2e] {cfg} {task}: " + str(r), flush=True)
        out["configs"][cfg] = res
    write_json(Path(args.out), out)


if __name__ == "__main__":
    main()
