"""E9 revision 8, exploratory diagnostic (labels for scoring only): which inserted code stays in the
verifying attacker's reconstructions of `junk+opaque+flatten+encode` after stage 4.

Reruns `functional_budget.collect_budget` unchanged for random-forest seed 1, protocol heldout, the
point 3200:1600, and adds to every record the kept inserted sites by label `origin` (wrapping
`functional.cleanliness`). The pipeline is the published one; the summary first checks that the
`verify` / `verify_dse` records reproduce the cloud run's seed-1 records exactly (records carry no
fold id; per (arm, build) both runs emit the heldout folds in the same order, so they are paired in
emission order). Origin classes: the label `origin` of each kept inserted site, with decode spans
split by what their constant belonged to: `encode:junk` (the encoded constant is junk, `is_dummy`)
and `encode:control` (an inserted, non-junk constant: flattening state ids, opaque-predicate
operands).

    PYTHONPATH=. ml/.venv/bin/python scripts/e9_rules/diag_r8_leftover.py run DATASET SPLIT k/n OUT.json
    PYTHONPATH=. ml/.venv/bin/python scripts/e9_rules/diag_r8_leftover.py summary RESULTS_DIR OUT1.json ...
    (stored result, one build per shard k/20 merged: ml/results/analysis/functional_dse_leftover_L3_seed1.json)

DATASET holds the `junk+opaque+flatten+encode` builds of dataset_v2
(`go run ./tools/datagen -configs junk+opaque+flatten+encode -output DATASET -max-steps 1000000`;
build seeds derive from the base seed per (function, seed index), independent of the config, so the
builds are those of dataset_v2).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

CFG = "junk+opaque+flatten+encode"
POINT = "3200:1600"
KEYS = ("ok", "n", "verified", "start", "inserted", "inserted_kept", "needed", "needed_removed")


def run(dataset: str, split: str, shard: str, out: str) -> None:
    from ml.analysis import functional as F
    from ml.analysis import functional_budget as FB
    from ml.data import visibility
    from ml.data.loader import Dataset
    from ml.utils.config import load_hparams

    sys.setrecursionlimit(50_000)
    visibility.set_level("L3")
    FB.PROTOS = ("heldout",)
    FB.CACHE_DIR = Path(dataset) / ".cache"  # keep the derived features next to the subset dataset
    import numpy as np
    clean0, err0 = F.cleanliness, F.removal_errors

    def removal_errors(build, runs, okept, kept, steps=None):
        e = err0(build, runs, okept, kept, steps)
        sites = np.unique(np.concatenate([r.site for r in runs])) if runs else np.zeros(0, np.int64)
        need, kp = set(okept.tolist()), set(kept.tolist())
        by = collections.Counter()
        for s_ in sites.tolist():
            if s_ in need or s_ not in kp:
                continue
            ins = build.labels.site(s_ // F.SITE, s_ % F.SITE)
            if ins is None:
                continue
            o = str(ins.get("origin", "?"))
            if o == "encode":
                o = "encode:junk" if ins.get("is_dummy") else "encode:control"
            by[o] += 1
        e = collections.Counter(e)
        for k_ in [k_ for k_ in e if k_.startswith("inserted_kept:")]:
            del e[k_]
        for o, v in by.items():
            e[f"inserted_kept:{o}"] = v
        return e

    def cleanliness(err):
        c = clean0(err)
        c["kept_by_origin"] = {k.split(":", 1)[1]: v for k, v in err.items()
                               if k.startswith("inserted_kept:") and v}
        c["needed_removed_by_origin"] = {k.split(":", 1)[1]: v for k, v in err.items()
                                         if k.startswith("needed_removed:") and v}
        return c

    F.removal_errors, F.cleanliness = removal_errors, cleanliness
    k, n = (int(x) for x in shard.split("/"))
    hp = dict(load_hparams(None)["classical"]["random_forest"])
    acc = FB.collect_budget(CFG, Dataset(dataset), hp, [1], split, caps=(3200,), shard=(k, n), jobs=1,
                            verify_points=[(3200, 1600)], verify_protos=("heldout",), dse=True)
    recs = [r for r in acc["records"] if r["arm"] in ("verify", "verify_dse")]
    json.dump({"split": split, "records": recs}, open(out, "w"), indent=1)


def summary(results_dir: str, outs: list[str]) -> None:
    mine = collections.defaultdict(list)
    for o in outs:
        d = json.load(open(o))
        if "splits" in d:  # merged file ml/results/analysis/functional_dse_leftover_L3_seed1.json
            for sp, rs in d["splits"].items():
                mine[sp] += rs
        else:
            mine[d["split"]] += d["records"]
    for split, recs in sorted(mine.items()):
        tag = "" if split == "test" else "_val"
        cloud = json.load(open(f"{results_dir}/functional_budget_L3{tag}_dse.json"))["configs"][CFG]["records"]
        def group(rs):
            g = collections.defaultdict(list)
            for r in rs:
                g[(r["arm"], r["build"])].append(tuple(r[x] for x in KEYS))
            return g
        ref = group([r for r in cloud if r.get("arm") in ("verify", "verify_dse") and r["seed"] == 1
                     and r["proto"] == "heldout" and r["cap"] == POINT])
        got = group(recs)
        same = sum(a == b for k_ in got for a, b in zip(got[k_], ref.get(k_, [])))
        print(f"{split}: {same}/{len(recs)} records reproduce the cloud run in emission order "
              f"(seed 1, {POINT}); cloud has {sum(map(len, ref.values()))}, keys equal: {set(got) == set(ref)}")
        for arm in ("verify", "verify_dse"):
            rs = [r for r in recs if r["arm"] == arm]
            for start in ("repair", "keep_all"):
                g = [r for r in rs if r["start"] == start]
                pure = [r for r in g if purity(r) <= 0.05]
                left = collections.Counter()
                for r in g:
                    if purity(r) > 0.05:
                        left.update(r["kept_by_origin"])
                nrm = collections.Counter()
                for r in g:
                    nrm.update(r["needed_removed_by_origin"])
                tot = sum(left.values())
                print(f"  {arm:10s} start={start:8s} n={len(g):2d} pure={len(pure):2d} "
                      f"impure kept inserted sites={tot} by origin "
                      f"{ {o: round(v / tot, 2) for o, v in left.most_common()} if tot else {} } "
                      f"| reconstructions with needed_removed>0: {sum(r['needed_removed'] > 0 for r in g)} "
                      f"({dict(nrm)})")
                imp = [r for r in g if purity(r) > 0.05]
                if imp:
                    per = collections.defaultdict(collections.Counter)
                    for r in imp:
                        per[r["program"]].update(r["kept_by_origin"])
                    print("      impure by program (count, kept inserted sites by origin):",
                          {p_: (sum(r["program"] == p_ for r in imp), dict(c)) for p_, c in per.items()})


def purity(r: dict) -> float:
    k = r["inserted_kept"] + r["needed"] - r["needed_removed"]
    return r["inserted_kept"] / k if k else 0.0


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:6])
    else:
        summary(sys.argv[2], sys.argv[3:])
