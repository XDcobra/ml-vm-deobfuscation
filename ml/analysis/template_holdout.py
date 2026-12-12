"""E1 (ADR-035): does the signature of inserted code generalise to templates the model never saw?

For a pass with n templates and a held-out template k, the test builds are identical in every arm
(config ``<base>@only<k>``, test programs):

* ``seen``      -- trained on ``<base>`` (all templates, so k included);
* ``unseen``    -- trained on ``<base>@no<k>`` (n > 2) or ``<base>@only<j>``, j != k (n = 2);
* ``reference`` -- trained and tested on the unseen arm's training config (its in-distribution level).

* ``seen_matched`` (n > 2, review revision) -- trained on ``<base>@no<j>`` for each j != k: two
  templates, k among them, so template count and exposure equal the unseen arm's.

``gap = seen - unseen`` measures what template polymorphism would take from the attacker;
``gap_matched = seen_matched - unseen`` is the same at equal template count. T2: random
forest on the per-byte table, macro-F1, configs ``<pass>+permute``. T3: random forest on the
per-site table, threshold fitted on the validation programs of the training config. The label is
the one under which the held-out pass's code is positive: opaque guards and dead blocks are not
dummies (they have no original counterpart, label ``is_noise``), bogus loops are dummies of kind
``bogus_loop`` (``is_dummy``). Reported: F1 of that label and the recall on the sites the held-out
pass inserted, together with what makes these readable: prevalence and all-positive F1 of the label,
the specificity on label-negative sites, the ROC-AUC of held-out-pass sites against label-negative
sites (threshold-free), the recall per test program, and the recall on the *validation* programs of
the test config (extra programs for folds with few test programs; the seen arm's threshold was fitted
on the same programs under another config, so this is a supplementary number). T2 adds the F1 per
operation and the macro-F1 restricted to the operations of the held-out template's guard / encoding
(``TEMPLATE_OPS``) and to the other operations (dilution check).
Seeds 1-3; the capability level is set with ``--visibility``.

    PYTHONPATH=. python -m ml.analysis.template_holdout --dataset dataset_tmpl --visibility L0

Writes ``<results-dir>/analysis/template_holdout_<level>.json``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data import visibility
from ml.data.features import SEMANTIC_OPS, FeatureTable, extract
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from sklearn.metrics import roc_auc_score

from ml.eval.metrics import best_f1_threshold, classification_metrics, mean_std
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

SEEDS = (1, 2, 3)
# (task, base config, pass whose templates are held out, (site label field, value) selecting the
# sites the pass inserted, #templates, T3 label).
# Junk is not folded: its net_zero kind needs VM_DROP in the original code, which no corpus program
# uses, so junk has a single realised template (dead_store) and the junk@only<k> configs are degenerate.
FOLDS = (
    ("t2", "opaque+permute", "opaque", ("origin", "opaque"), 3, None),
    ("t2", "encode+permute", "encode", ("origin", "encode"), 2, None),
    ("t3", "junk+opaque", "opaque", ("origin", "opaque"), 3, "is_noise"),
    ("t3", "junk+bogus", "bogus", ("dummy_kind", "bogus_loop"), 3, "is_dummy"),
)

# Executed operations of each template (minivm/compiler/obfuscate/opaque.go, encode.go): the guard of
# an opaque family plus its VM_BRT, the instructions of an encoding scheme.
TEMPLATE_OPS = {
    "opaque": (("VM_LDL", "VM_PRDI", "VM_DIFI", "VM_IMM", "VM_REMI", "VM_TEQ", "VM_BRT"),  # sq_minus_x_even
               ("VM_LDL", "VM_PRDI", "VM_IMM", "VM_REMI", "VM_TNE", "VM_BRT"),            # sq_mod4_ne2
               ("VM_LDL", "VM_PRDI", "VM_SUMI", "VM_IMM", "VM_REMI", "VM_TNE", "VM_BRT")),  # sq_plus_x_plus1_odd
    "encode": (("VM_IMM", "VM_SUMI"),                                                    # split_add
               ("VM_IMM", "VM_PRDI", "VM_SUMI")),                                        # affine
}


def _subset_macro(per_op: dict[str, float], ops, inside: bool) -> float:
    v = [f for o, f in per_op.items() if (o in ops) == inside]
    return float(np.mean(v)) if v else float("nan")


class Tables:
    """Feature tables per (task, config, split), extracted once."""

    def __init__(self, ds: Dataset):
        self.ds, self._t = ds, {}

    def get(self, task: str, config: str) -> dict[str, FeatureTable]:
        if (task, config) not in self._t:
            b = {s: self.ds.builds(s, [config]) for s in SPLITS}
            assert_disjoint_programs(b["train"], b["val"], b["test"])
            self._t[task, config] = {s: extract(bs, task, CACHE_DIR, self.ds.content_hash)
                                     for s, bs in b.items()}
            self._t[task, config]["_builds"] = b
        return self._t[task, config]


def origins(builds, table: FeatureTable, field: str) -> np.ndarray:
    """Label field ``field`` (e.g. ``origin``, ``dummy_kind``) of every site of ``table``."""
    by_key = {b.key: b for b in builds}
    out = []
    for key, fid, ip in zip(table.meta["build"], table.meta["fid"], table.meta["ip"]):
        ins = by_key[key].labels.site(int(fid), int(ip))
        out.append(str(ins.get(field, "?")) if ins else "?")
    return np.array(out)


def t2_score(tr: FeatureTable, te: FeatureTable, hp: dict, seed: int, ops=()) -> dict:
    set_seed(seed)
    model = ClassicalModel("random_forest", seed=seed, **hp).fit(tr.X, tr.y["semantic_op"])
    pred = model.predict(te.X)
    y = te.y["semantic_op"]
    m = classification_metrics(y, pred, labels=list(range(len(SEMANTIC_OPS))))
    per_op = {}
    for k, name in enumerate(SEMANTIC_OPS):
        tp, fp, fn = (int(((pred == k) & (y == k)).sum()), int(((pred == k) & (y != k)).sum()),
                      int(((pred != k) & (y == k)).sum()))
        if tp + fn:
            per_op[name] = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"score": m["macro_f1"], "per_op": per_op,
            "template_ops_f1": _subset_macro(per_op, ops, True),
            "other_ops_f1": _subset_macro(per_op, ops, False)}


def t3_score(tr: FeatureTable, va: FeatureTable, te: FeatureTable, org: np.ndarray, origin: str,
             hp: dict, seed: int, label: str, extra: tuple | None = None) -> dict:
    """``extra`` = (table, origins) of further programs (validation programs of the test config) on
    which only the recall of the held-out pass's sites is reported."""
    set_seed(seed)
    model = ClassicalModel("random_forest", seed=seed, balance=True, **hp)
    model.fit(tr.X, tr.y[label], va.X if len(va) else None, va.y[label] if len(va) else None)
    ref = va if len(va) and va.y[label].sum() > 0 else tr
    thr = best_f1_threshold(ref.y[label], model.positive_proba(ref.X))
    prob = model.positive_proba(te.X)
    pred = (prob >= thr).astype(int)
    y = te.y[label]
    m = classification_metrics(y, pred, labels=[0, 1])
    sel = (org == origin) & (y == 1)
    neg = y == 0
    prev = float(y.mean())
    out = {"score": m["f1"], "threshold": float(thr),
           "recall_heldout_pass": float(pred[sel].mean()) if sel.any() else float("nan"),
           "n_heldout_pass_dummies": int(sel.sum()),
           "prevalence": prev, "all_positive_f1": 2 * prev / (1 + prev),
           "specificity": float(1 - pred[neg].mean()) if neg.any() else float("nan"),
           "auc_heldout_vs_negative": (float(roc_auc_score(np.r_[np.ones(sel.sum()), np.zeros(neg.sum())],
                                                           np.r_[prob[sel], prob[neg]]))
                                       if sel.any() and neg.any() else float("nan"))}
    prog = np.array([str(b).split("/")[0] for b in te.meta["build"]])
    out["recall_heldout_by_program"] = {p: float(pred[sel & (prog == p)].mean())
                                        for p in sorted(set(prog[sel]))}
    if extra is not None and len(extra[0]):
        xt, xo = extra
        xs = (xo == origin) & (xt.y[label] == 1)
        xpred = (model.positive_proba(xt.X) >= thr).astype(int)
        xprog = np.array([str(b).split("/")[0] for b in xt.meta["build"]])
        out["recall_heldout_val_programs"] = float(xpred[xs].mean()) if xs.any() else float("nan")
        out["recall_heldout_val_by_program"] = {p: float(xpred[xs & (xprog == p)].mean())
                                                for p in sorted(set(xprog[xs]))}
    return out


def _agg_t3(runs: list[dict]) -> dict:
    out = {"recall_heldout_pass": mean_std([r["recall_heldout_pass"] for r in runs]),
           "n_heldout_pass_dummies": runs[0]["n_heldout_pass_dummies"],
           "prevalence": runs[0]["prevalence"], "all_positive_f1": runs[0]["all_positive_f1"],
           "specificity": mean_std([r["specificity"] for r in runs]),
           "auc_heldout_vs_negative": mean_std([r["auc_heldout_vs_negative"] for r in runs]),
           "recall_heldout_by_program": {p: mean_std([r["recall_heldout_by_program"][p] for r in runs])
                                         for p in runs[0]["recall_heldout_by_program"]}}
    if "recall_heldout_val_programs" in runs[0]:
        out["recall_heldout_val_programs"] = mean_std([r["recall_heldout_val_programs"] for r in runs])
        out["recall_heldout_val_by_program"] = {
            p: mean_std([r["recall_heldout_val_by_program"][p] for r in runs])
            for p in runs[0]["recall_heldout_val_by_program"]}
    return out


def _agg_t2(runs: list[dict]) -> dict:
    ops = sorted({o for r in runs for o in r["per_op"]})
    return {"per_op": {o: float(np.mean([r["per_op"].get(o, np.nan) for r in runs])) for o in ops},
            "template_ops_f1": mean_std([r["template_ops_f1"] for r in runs]),
            "other_ops_f1": mean_std([r["other_ops_f1"] for r in runs])}


def run_fold(tabs: Tables, task: str, base: str, pss: str, sel: tuple[str, str], n: int, k: int,
             hp: dict, label: str | None) -> dict:
    field, origin = sel
    test_cfg = f"{base}@only{k}"
    unseen_cfg = f"{base}@no{k}" if n > 2 else f"{base}@only{1 - k}"
    te_t = tabs.get(task, test_cfg)
    te = te_t["test"]
    org = origins(te_t["_builds"]["test"], te, field) if task == "t3" else None
    extra = (te_t["val"], origins(te_t["_builds"]["val"], te_t["val"], field)) if task == "t3" else None
    ops = TEMPLATE_OPS.get(pss, ((),) * n)[k] if task == "t2" else ()
    out = {"test_config": test_cfg, "unseen_train_config": unseen_cfg, "n_test": int(len(te)),
           "label": label or "semantic_op", "heldout_sites": f"{field}={origin}"}
    if task == "t2":
        out["template_ops"] = list(ops)
    # arm -> list of (training config, test config); several entries are pooled (seen_matched)
    arms = {"seen": [(base, test_cfg)], "unseen": [(unseen_cfg, test_cfg)],
            "reference": [(unseen_cfg, unseen_cfg)]}
    if n > 2:
        arms["seen_matched"] = [(f"{base}@no{j}", test_cfg) for j in range(n) if j != k]
        out["seen_matched_train_configs"] = [c for c, _ in arms["seen_matched"]]
    per_seed: dict[str, list[float]] = {}
    for arm, pairs in arms.items():
        runs = []
        for trc, tec in pairs:
            tr_t = tabs.get(task, trc)
            te_arm = tabs.get(task, tec)["test"]
            org_arm = org if tec == test_cfg else (origins(tabs.get(task, tec)["_builds"]["test"], te_arm,
                                                           field) if task == "t3" else None)
            for s in SEEDS:
                if task == "t2":
                    runs.append(t2_score(tr_t["train"], te_arm, hp, s, ops))
                else:
                    runs.append(t3_score(tr_t["train"], tr_t["val"], te_arm, org_arm, origin, hp, s, label,
                                         extra if tec == test_cfg else None))
        vals = [r["score"] for r in runs]
        # per-seed value (pooled over the training configs of the arm) for paired gaps
        per_seed[arm] = [float(np.mean(vals[i::len(SEEDS)])) for i in range(len(SEEDS))]
        out[arm] = {"score": mean_std(vals), "values": vals}
        out[arm].update(_agg_t3(runs) if task == "t3" else _agg_t2(runs))
        if task == "t2":
            out[arm]["template_ops_values"] = [r["template_ops_f1"] for r in runs]
        else:
            out[arm]["recall_values"] = [r["recall_heldout_pass"] for r in runs]
    out["gap"] = mean_std([a - b for a, b in zip(per_seed["seen"], per_seed["unseen"])])
    if "seen_matched" in per_seed:
        out["gap_matched"] = mean_std([a - b for a, b in zip(per_seed["seen_matched"], per_seed["unseen"])])
    msg = (f"[e1] {task} {base} hold {k}: seen {out['seen']['score'][0]:.3f} unseen "
           f"{out['unseen']['score'][0]:.3f} ref {out['reference']['score'][0]:.3f} "
           f"gap {out['gap'][0]:+.3f}")
    if "gap_matched" in out:
        msg += f" matched {out['seen_matched']['score'][0]:.3f} gap_m {out['gap_matched'][0]:+.3f}"
    print(msg, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_tmpl")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--only", default=None, help="comma-separated base configs (debug)")
    ap.add_argument("--jobs", type=int, default=-1,
                    help="random-forest worker threads (results do not depend on it)")
    args = ap.parse_args()
    visibility.set_level(args.visibility)
    ds = Dataset(args.dataset)
    hp = dict(load_hparams(None)["classical"]["random_forest"], n_jobs=args.jobs)
    tabs = Tables(ds)
    res: dict = {"level": args.visibility, "dataset_hash": ds.content_hash, "seeds": list(SEEDS),
                 "t2": {}, "t3": {}}
    for task, base, pss, sel, n, label in FOLDS:
        if args.only and base not in args.only.split(","):
            continue
        res[task][base] = {"pass": pss, "n_templates": n, "label": label or "semantic_op",
                           "folds": {str(k): run_fold(tabs, task, base, pss, sel, n, k, hp, label)
                                     for k in range(n)}}
        gaps = [f["gap"][0] for f in res[task][base]["folds"].values()]
        res[task][base]["mean_gap"] = float(np.mean(gaps))
        if n > 2:
            res[task][base]["mean_gap_matched"] = float(np.mean(
                [f["gap_matched"][0] for f in res[task][base]["folds"].values()]))
    write_json(Path(args.results_dir) / "analysis" / f"template_holdout_{args.visibility}.json", res)


if __name__ == "__main__":
    main()
