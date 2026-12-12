"""Why does opcode meaning stay recoverable from opcode bytes alone under the full stack? (ADR-034)

At capability level L0 (opcode byte + ip only) the random forest reaches a T2 macro-F1 of 0.53 on
``permute`` but 0.93 on ``full``. Hypothesis: the code the passes insert, not the original program,
makes the operations recognisable. Three analyses test it on the L0 view:

1. *Counterfactual aggregation.* The per-byte features are computed (a) from every execution
   (observed), (b) only from executions of original-code instructions, (c) only from executions of
   inserted instructions. Build, permutation and original program stay the same; only the
   contribution of the inserted code is removed (b) or isolated (c). Labels decide which step is
   original -- they define the experiment, the attacker never sees them. Neighbour context is
   still taken from the full trace, so (b) is an upper bound of what remains without the
   inserted code. Scored on all bytes of the arm and on the bytes present in every arm.
2. *Per-operation F1* on ``permute`` and ``full`` from the saved predictions of the L0 runs.
3. *Feature-group ablation* for every seed: frequency/position (G1), stack effect (G2), operands
   and control (G3), neighbour context (G4), probes (G5).

    PYTHONPATH=. python -m ml.analysis.t2_mechanism --dataset dataset_ladder
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.data import visibility
from ml.data.behavior import build_behavior
from ml.data.features import SEMANTIC_OPS, FeatureTable, _concat, T2_GROUPS, T2_NAMES, t2_build_table
from ml.data.loader import SPLITS, Dataset, assert_disjoint_programs
from ml.eval.metrics import classification_metrics, mean_std
from ml.models.classical import ClassicalModel
from ml.utils.config import CACHE_DIR, load_hparams
from ml.utils.logging import write_json
from ml.utils.seeds import set_seed

ARMS = ("observed", "original", "inserted")
SEEDS = (1, 2, 3)


def origin_mask(build, bb) -> np.ndarray:
    """True for steps executing an original-code instruction (label origin ``orig``)."""
    fid, ip = bb.concat("fid"), bb.concat("ip")
    site = fid.astype(np.int64) * 1_000_003 + ip
    uniq, inv = np.unique(site, return_inverse=True)
    orig = np.array([(build.labels.site(int(s // 1_000_003), int(s % 1_000_003)) or {}).get("origin") == "orig"
                     for s in uniq])
    return orig[inv]


def tables(ds: Dataset, config: str) -> dict[str, dict[str, FeatureTable]]:
    out = {arm: {} for arm in ARMS}
    builds = {s: ds.builds(s, [config]) for s in SPLITS}
    assert_disjoint_programs(builds["train"], builds["val"], builds["test"])
    for split, bs in builds.items():
        per = {arm: [] for arm in ARMS}
        for b in bs:
            bb = build_behavior(b, CACHE_DIR, ds.content_hash)
            orig = origin_mask(b, bb)
            for arm, mask in (("observed", None), ("original", orig), ("inserted", ~orig)):
                t = t2_build_table(b, bb, mask)
                if len(t):
                    per[arm].append(t)
        for arm in ARMS:
            out[arm][split] = _concat(per[arm], T2_NAMES, T2_GROUPS)
    return out


def _keys(t: FeatureTable) -> np.ndarray:
    if not len(t):
        return np.array([], dtype=str)
    return np.array([f"{b}|{x}" for b, x in zip(t.meta["build"], t.meta["byte"])])


def fit_score(tr: FeatureTable, te: FeatureTable, hp: dict, seed: int, cols=None,
              subset: set | None = None) -> float:
    cols = np.arange(tr.X.shape[1]) if cols is None else cols
    set_seed(seed)
    model = ClassicalModel("random_forest", seed=seed, **hp).fit(tr.X[:, cols], tr.y["semantic_op"])
    pred = model.predict(te.X[:, cols])
    y = te.y["semantic_op"]
    if subset is not None:
        keep = np.isin(_keys(te), list(subset))
        y, pred = y[keep], pred[keep]
    return classification_metrics(y, pred, labels=list(range(len(SEMANTIC_OPS))))["macro_f1"]


def per_operation(results_dir: Path, config: str) -> dict[str, float]:
    """F1 per semantic operation of the L0 random forest, pooled over seeds."""
    ys, ps = [], []
    for p in sorted((results_dir / "capability/L0/t2_classical/t2_opcode/random_forest" / config).glob("seed=*/predictions.npz")):
        with np.load(p) as z:
            ys.append(z["y_true"])
            ps.append(z["y_pred"])
    if not ys:
        return {}
    y, pr = np.concatenate(ys), np.concatenate(ps)
    out = {}
    for k, name in enumerate(SEMANTIC_OPS):
        tp, fp, fn = int(((pr == k) & (y == k)).sum()), int(((pr == k) & (y != k)).sum()), int(((pr != k) & (y == k)).sum())
        if tp + fn:
            out[name] = 2 * tp / max(2 * tp + fp + fn, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="dataset_ladder")
    ap.add_argument("--results-dir", default="ml/results")
    ap.add_argument("--configs", default="permute,full,full_extended")
    args = ap.parse_args()
    visibility.set_level("L0")
    ds = Dataset(args.dataset)
    hp = dict(load_hparams(None)["classical"]["random_forest"])
    res: dict = {"level": "L0", "counterfactual": {}, "feature_groups": {}, "per_operation": {}}
    for config in args.configs.split(","):
        tb = tables(ds, config)
        arms = [a for a in ARMS if len(tb[a]["train"]) and len(tb[a]["test"])]
        common = set.intersection(*(set(_keys(tb[a]["test"])) for a in arms))
        cf = {}
        for arm in arms:
            tr, te = tb[arm]["train"], tb[arm]["test"]
            allv = [fit_score(tr, te, hp, s) for s in SEEDS]
            comv = [fit_score(tr, te, hp, s, subset=common) for s in SEEDS]
            cf[arm] = {"macro_f1": mean_std(allv), "macro_f1_common": mean_std(comv),
                       "test_bytes": int(len(te)), "common_bytes": len(common), "values": allv}
            print(f"[t2-mech] {config} {arm:9s} all={mean_std(allv)[0]:.3f} common={mean_std(comv)[0]:.3f} "
                  f"(bytes {len(te)}, common {len(common)})", flush=True)
        res["counterfactual"][config] = cf
        tr, te = tb["observed"]["train"], tb["observed"]["test"]
        full = [fit_score(tr, te, hp, s) for s in SEEDS]
        fg = {"all": mean_std(full)}
        for g in T2_GROUPS:
            cols = tr.columns((g,))
            drops = [f - fit_score(tr, te, hp, s, cols=cols) for f, s in zip(full, SEEDS)]
            fg[g] = mean_std(drops)
        res["feature_groups"][config] = fg
        print(f"[t2-mech] {config} group drops: " + ", ".join(f"{g}={v[0]:+.3f}±{v[1]:.3f}"
                                                         for g, v in fg.items() if g != "all"), flush=True)
        res["per_operation"][config] = per_operation(Path(args.results_dir), config)
    write_json(Path(args.results_dir) / "analysis" / "t2_mechanism.json", res)


if __name__ == "__main__":
    main()
