"""E1b (ADR-035): is a *structurally new* opaque predicate detected by models that only saw the
default families?

E1 held out one of three opaque families that share a skeleton (squaring, ``VM_BRT``). E1b adds
``self_compare`` (mask bit 3, ``minivm/compiler/obfuscate/opaque.go``): an always-false comparison of
a local with itself, built only from operations the original code uses, ending in the program's own
``VM_BRF``. Arms, all on the identical test builds ``<base>@only3`` (dataset ``dataset_tmpl_novel``):

* ``unseen``    -- trained on ``<base>`` (the three default families);
* ``seen_mix``  -- trained on ``<base>`` builds of seed index 0, 2, 4 and ``<base>@only3`` builds of
                   seed index 1, 3 (all four families, five builds per program as in the other arms;
                   validation programs pooled the same way);
* ``reference`` -- trained on ``<base>@only3`` (the new family only; in-distribution level).

Gaps (paired by training seed): ``reference - unseen`` and ``seen_mix - unseen``.
T2 on ``opaque+permute`` (macro-F1, F1 per operation, macro-F1 over the operations of the
self_compare guard and over the others); T3 on ``junk+opaque`` with label ``is_noise``: F1,
prevalence and all-positive F1, specificity on original sites, recall and ROC-AUC on
``origin=opaque`` sites, per test program and on the validation programs (threshold on the
validation programs of the training config). Random forest, seeds 1-3, level ``--visibility``.
Coverage (labels only): self_compare predicates per split and program. ``--h4`` adds the
constant-branch rule of E4 (``ml.analysis.heuristics.h4``; L0 ``varying``/``varying+forward``,
L2 ``pops``) on the test builds of ``junk+opaque`` and ``junk+opaque@only3``.

    PYTHONPATH=. python -m ml.analysis.novel_family --visibility L0 --jobs 3
    PYTHONPATH=. python -m ml.analysis.novel_family --h4

Writes ``<results-dir>/analysis/novel_family_<level>.json`` (``novel_family_h4.json`` with ``--h4``).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ml.analysis import heuristics
from ml.analysis.template_holdout import SEEDS, Tables, _agg_t2, _agg_t3, origins, t2_score, t3_score
from ml.data import visibility
from ml.data.features import extract
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from ml.eval.metrics import mean_std
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json

SELF_COMPARE_OPS = ("VM_LDL", "VM_TLT", "VM_TGT", "VM_TNE", "VM_DIFI", "VM_IMM", "VM_BRF")
MIX = ((0, 2, 4), (1, 3))          # seed indices taken from <base> and from <base>@only3


def mixed(ds: Dataset, task: str, base: str) -> dict:
    """Feature tables of the ``seen_mix`` training set (per split)."""
    out = {}
    b = {}
    for s in SPLITS:
        b[s] = ([x for x in ds.builds(s, [base]) if x.seed in MIX[0]]
                + [x for x in ds.builds(s, [f"{base}@only3"]) if x.seed in MIX[1]])
    assert_disjoint_programs(b["train"], b["val"], b["test"])
    for s in SPLITS:
        out[s] = extract(b[s], task, CACHE_DIR, ds.content_hash)
    return out


def coverage(ds: Dataset, config: str) -> dict:
    """Labels only: self_compare predicates per split and program (seed index 0 builds)."""
    out: dict = {}
    for s in SPLITS:
        cnt = Counter()
        for b in ds.builds(s, [config]):
            if b.seed != 0:
                continue
            for raw in b.labels.raw.get("functions") or []:
                cnt[b.program] += sum(p.get("family") == "self_compare"
                                      for p in raw.get("opaque_predicates") or [])
        out[s] = dict(sorted(cnt.items()))
    return out


def _gap(a: list[float], b: list[float]) -> tuple[float, float]:
    return mean_std([x - y for x, y in zip(a, b)])


def run_models(ds: Dataset, hp: dict) -> dict:
    tabs = Tables(ds)
    res: dict = {}
    # T2
    te = tabs.get("t2", "opaque+permute@only3")["test"]
    trains = {"unseen": tabs.get("t2", "opaque+permute")["train"],
              "seen_mix": mixed(ds, "t2", "opaque+permute")["train"],
              "reference": tabs.get("t2", "opaque+permute@only3")["train"]}
    t2: dict = {"n_test": int(len(te)), "template_ops": list(SELF_COMPARE_OPS)}
    for arm, tr in trains.items():
        runs = [t2_score(tr, te, hp, s, SELF_COMPARE_OPS) for s in SEEDS]
        t2[arm] = {"score": mean_std([r["score"] for r in runs]), "values": [r["score"] for r in runs],
                   **_agg_t2(runs)}
    for arm in ("reference", "seen_mix"):
        t2[f"gap_{arm}"] = _gap(t2[arm]["values"], t2["unseen"]["values"])
    res["t2"] = t2
    print(f"[e1b] T2 unseen {t2['unseen']['score'][0]:.3f} seen_mix {t2['seen_mix']['score'][0]:.3f} "
          f"reference {t2['reference']['score'][0]:.3f}", flush=True)
    # T3
    tt = tabs.get("t3", "junk+opaque@only3")
    te3 = tt["test"]
    org = origins(tt["_builds"]["test"], te3, "origin")
    extra = (tt["val"], origins(tt["_builds"]["val"], tt["val"], "origin"))
    tr3 = {"unseen": tabs.get("t3", "junk+opaque"), "seen_mix": mixed(ds, "t3", "junk+opaque"),
           "reference": tt}
    t3: dict = {"n_test": int(len(te3))}
    for arm, tr in tr3.items():
        runs = [t3_score(tr["train"], tr["val"], te3, org, "opaque", hp, s, "is_noise", extra) for s in SEEDS]
        t3[arm] = {"score": mean_std([r["score"] for r in runs]), "values": [r["score"] for r in runs],
                   "recall_values": [r["recall_heldout_pass"] for r in runs], **_agg_t3(runs)}
    for arm in ("reference", "seen_mix"):
        t3[f"gap_{arm}"] = _gap(t3[arm]["values"], t3["unseen"]["values"])
        t3[f"recall_gap_{arm}"] = _gap(t3[arm]["recall_values"], t3["unseen"]["recall_values"])
    res["t3"] = t3
    for arm in tr3:
        x = t3[arm]
        print(f"[e1b] T3 {arm}: F1 {x['score'][0]:.3f} recall {x['recall_heldout_pass'][0]:.3f} "
              f"AUC {x['auc_heldout_vs_negative'][0]:.3f} spec {x['specificity'][0]:.3f} "
              f"(prevalence {x['prevalence']:.3f}, all-positive F1 {x['all_positive_f1']:.3f})", flush=True)
    return res


def run_h4(ds: Dataset) -> dict:
    heuristics._HASH = ds.content_hash
    out: dict = {}
    for level, rules in (("L0", ("varying", "varying+forward")), ("L2", ("pops",))):
        visibility.set_level(level)
        for c in ("junk+opaque", "junk+opaque@only3"):
            for rule in rules:
                r = heuristics.h4(ds.builds("test", [c]), rule)
                out.setdefault(f"{level}:{rule}", {})[c] = r
                print(f"[e1b] H4 {level} {rule} {c}: branch {r['branch']}"
                      + (f" sites {r['opaque_sites']}" if "opaque_sites" in r else ""), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_tmpl_novel")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--visibility", default="L3")
    ap.add_argument("--jobs", type=int, default=-1, help="random-forest threads (results do not depend on it)")
    ap.add_argument("--h4", action="store_true", help="run the constant-branch rule instead of the models")
    args = ap.parse_args()
    ds = Dataset(args.dataset)
    out_dir = Path(args.results_dir) / "analysis"
    if args.h4:
        write_json(out_dir / "novel_family_h4.json",
                   {"dataset_hash": ds.content_hash, "h4": run_h4(ds)})
        return
    visibility.set_level(args.visibility)
    hp = dict(load_hparams(None)["classical"]["random_forest"], n_jobs=args.jobs)
    res: dict = {"level": args.visibility, "dataset_hash": ds.content_hash, "seeds": list(SEEDS),
                 "mix_seed_indices": {"base": list(MIX[0]), "only3": list(MIX[1])},
                 "coverage": {c: coverage(ds, c) for c in ("opaque+permute@only3", "junk+opaque@only3")}}
    res.update(run_models(ds, hp))
    write_json(out_dir / f"novel_family_{args.visibility}.json", res)


if __name__ == "__main__":
    main()
